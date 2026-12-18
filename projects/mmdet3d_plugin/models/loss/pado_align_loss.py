from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.models.builder import LOSSES

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover
    linear_sum_assignment = None

DET_CLASS_NAMES = (
    'car',
    'truck',
    'construction_vehicle',
    'bus',
    'trailer',
    'barrier',
    'motorcycle',
    'bicycle',
    'pedestrian',
    'traffic_cone',
)

OCC_CLASS_NAMES = (
    'noise',
    'barrier',
    'bicycle',
    'bus',
    'car',
    'construction_vehicle',
    'motorcycle',
    'pedestrian',
    'traffic_cone',
    'trailer',
    'truck',
    'driveable_surface',
    'other_flat',
    'sidewalk',
    'terrain',
    'manmade',
    'vegetation',
)

_OCC_NAME_TO_LOGIT = {name: idx for idx, name in enumerate(OCC_CLASS_NAMES)}
DET_TO_OCC_LOGIT = torch.tensor(
    [_OCC_NAME_TO_LOGIT[name] for name in DET_CLASS_NAMES],
    dtype=torch.long,
)
_DET_OCC_TO_DET_LOGIT = {
    int(occ_idx): det_idx
    for det_idx, occ_idx in enumerate(DET_TO_OCC_LOGIT.tolist())
}


def _as_box_tensor(boxes, device: torch.device):
    if boxes is None:
        return torch.empty((0, 7), dtype=torch.float32, device=device)
    if hasattr(boxes, 'tensor'):
        boxes = boxes.tensor
    boxes = torch.as_tensor(boxes, dtype=torch.float32, device=device)
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 7))
    if boxes.ndim != 2 or boxes.size(-1) < 7:
        raise ValueError(
            f'gt_bboxes_3d must have shape [N, >=7], but got {tuple(boxes.shape)}.')
    return boxes[:, :7].contiguous()


def _as_label_tensor(labels, device: torch.device):
    if labels is None:
        return torch.empty((0,), dtype=torch.long, device=device)
    labels = torch.as_tensor(labels, dtype=torch.long, device=device)
    if labels.numel() == 0:
        return labels.new_zeros((0,), dtype=torch.long)
    return labels.reshape(-1).contiguous()


def _as_margin_tensor(box_margin, device: torch.device, dtype: torch.dtype):
    if isinstance(box_margin, (list, tuple)):
        if len(box_margin) != 3:
            raise ValueError(
                f'box_margin must be a scalar or length-3 sequence, got {box_margin}.')
        margin = torch.tensor(box_margin, dtype=dtype, device=device)
    else:
        margin = torch.full((3,), float(box_margin), dtype=dtype, device=device)
    return margin.clamp_min(0.0)


def _empty_query_match_result(gt_boxes: torch.Tensor):
    empty = gt_boxes.new_zeros((0,), dtype=torch.long)
    return {
        'gt_indices': empty,
        'q_indices': empty,
        'gt_occ_lbls': empty,
        'costs': gt_boxes.new_zeros((0,), dtype=torch.float32),
    }


def _empty_primitive_assign_result(gt_boxes: torch.Tensor):
    empty_long = gt_boxes.new_zeros((0,), dtype=torch.long)
    empty_float = gt_boxes.new_zeros((0,), dtype=torch.float32)
    empty_xyz = gt_boxes.new_zeros((0, 3), dtype=torch.float32)
    return {
        'gt_indices': empty_long,
        'gt_rows': empty_long,
        'prim_indices': empty_long,
        'q_indices': empty_long,
        'prim_local_indices': empty_long,
        'gt_occ_lbls': empty_long,
        'pred_occ_lbls': empty_long,
        'pred_det_labels': empty_long,
        'distance': empty_float,
        'inside_ratio': empty_float,
        'class_prob': empty_float,
        'spill': empty_float,
        'inside_loss': empty_float,
        'prim_opacity': empty_float,
        'prim_centers_world': empty_xyz,
        'num_valid_gt': 0,
        'num_covered_gt': 0,
    }


def greedy_match_gt_rows_to_q_cols(cost: torch.Tensor, large_cost: float = 1e6):
    if cost.numel() == 0:
        empty = cost.new_zeros((0,), dtype=torch.long)
        return empty, empty

    num_gt, num_q = cost.shape
    used_q = cost.new_zeros((num_q,), dtype=torch.bool)
    matched_gt = []
    matched_q = []

    min_cost_per_gt = cost.min(dim=1).values
    gt_order = torch.argsort(min_cost_per_gt)

    for gt_row in gt_order.tolist():
        row_cost = cost[gt_row].clone()
        row_cost = row_cost.masked_fill(used_q, large_cost)
        best_cost, best_q = row_cost.min(dim=0)
        if float(best_cost) >= float(large_cost):
            continue
        best_q = int(best_q.item())
        used_q[best_q] = True
        matched_gt.append(gt_row)
        matched_q.append(best_q)

    if not matched_gt:
        empty = cost.new_zeros((0,), dtype=torch.long)
        return empty, empty

    return (
        torch.tensor(matched_gt, dtype=torch.long, device=cost.device),
        torch.tensor(matched_q, dtype=torch.long, device=cost.device),
    )


# batch prep
def prepare_gt_box_and_label_batch(gt_bboxes_3d, gt_labels_3d, device: torch.device):
    if isinstance(gt_bboxes_3d, (list, tuple)):
        box_items = list(gt_bboxes_3d)
    else:
        box_items = [gt_bboxes_3d]

    if isinstance(gt_labels_3d, (list, tuple)):
        label_items = list(gt_labels_3d)
    else:
        label_items = [gt_labels_3d]

    if len(box_items) != len(label_items):
        raise ValueError(
            f'Mismatched gt batch lengths: {len(box_items)} boxes vs '
            f'{len(label_items)} labels.')

    box_batch = [_as_box_tensor(boxes, device=device) for boxes in box_items]
    label_batch = [_as_label_tensor(labels, device=device) for labels in label_items]
    return box_batch, label_batch


def build_q_match_summary(cls_scores: torch.Tensor, sqs: torch.Tensor, eps: float = 1e-6):
    if cls_scores.ndim != 3 or sqs.ndim != 3:
        raise ValueError(
            'Expected cls_scores/sqs with shape [Q, R, ...], got '
            f'{tuple(cls_scores.shape)} and {tuple(sqs.shape)}.')

    prim_centers = sqs[..., :3]
    prim_opa = sqs[..., 10].clamp_min(eps)
    q_center = prim_centers.mean(dim=1)
    q_logits = cls_scores.mean(dim=1)
    q_probs = q_logits.softmax(dim=-1)
    q_top_lbls = q_probs.argmax(dim=-1)

    return {
        'q_center': q_center,
        'q_logits': q_logits,
        'q_probs': q_probs,
        'q_top_lbls': q_top_lbls,
        'prim_centers': prim_centers,
        'prim_opa': prim_opa,
    }


def build_primitive_match_summary(cls_scores: torch.Tensor, sqs: torch.Tensor, eps: float = 1e-6):
    q_summary = build_q_match_summary(cls_scores=cls_scores, sqs=sqs, eps=eps)
    num_query, num_prim = sqs.shape[:2]
    device = sqs.device

    prim_query_indices = torch.arange(
        num_query, dtype=torch.long, device=device).repeat_interleave(num_prim)
    prim_local_indices = torch.arange(
        num_prim, dtype=torch.long, device=device).repeat(num_query)

    return {
        'q_center': q_summary['q_center'],
        'q_logits': q_summary['q_logits'],
        'q_probs': q_summary['q_probs'],
        'q_top_lbls': q_summary['q_top_lbls'],
        'prim_centers_world': sqs[..., :3].reshape(-1, 3),
        'prim_scales': sqs[..., 3:6].clamp_min(eps).reshape(-1, 3),
        'prim_quats': sqs[..., 6:10].reshape(-1, 4),
        'prim_opa': sqs[..., 10].clamp_min(eps).reshape(-1),
        'prim_query_indices': prim_query_indices,
        'prim_local_indices': prim_local_indices,
        'prim_cls_probs': q_summary['q_probs'][prim_query_indices],
        'prim_top_lbls': q_summary['q_top_lbls'][prim_query_indices],
        'num_query': num_query,
        'num_prim_per_query': num_prim,
    }


def match_qs_to_gt_boxes(
    gt_boxes: torch.Tensor,
    gt_det_labels: torch.Tensor,
    q_match_summary,
    class_aware: bool = True,
    use_hungarian: bool = True,
    center_cost_weight: float = 1.0,
    cls_cost_weight: float = 0.25,
    large_cost: float = 1e6,
):
    gt_occ_lbls = map_det_labels_to_occ_labels(gt_det_labels)
    valid_gt_mask = gt_occ_lbls >= 0
    if not valid_gt_mask.any():
        return _empty_query_match_result(gt_boxes)

    valid_gt_boxes = gt_boxes[valid_gt_mask]
    valid_gt_lbls = gt_occ_lbls[valid_gt_mask]
    valid_gt_idx = valid_gt_mask.nonzero(as_tuple=False).squeeze(-1)

    q_box_cost = build_q_box_match_cost(
        q_center=q_match_summary['q_center'],
        q_probs=q_match_summary['q_probs'],
        q_top_lbls=q_match_summary['q_top_lbls'],
        gt_boxes=valid_gt_boxes,
        gt_occ_lbls=valid_gt_lbls,
        center_cost_weight=center_cost_weight,
        cls_cost_weight=cls_cost_weight,
        class_aware=class_aware,
        large_cost=large_cost,
    )

    if q_box_cost.numel() == 0:
        return _empty_query_match_result(gt_boxes)

    if use_hungarian and linear_sum_assignment is not None:
        matched_gt_rows, matched_q_cols = linear_sum_assignment(
            q_box_cost.detach().cpu().numpy())
        matched_gt_rows = torch.as_tensor(
            matched_gt_rows, dtype=torch.long, device=q_box_cost.device)
        matched_q_cols = torch.as_tensor(
            matched_q_cols, dtype=torch.long, device=q_box_cost.device)
    else:
        matched_gt_rows, matched_q_cols = greedy_match_gt_rows_to_q_cols(
            cost=q_box_cost,
            large_cost=large_cost,
        )

    if matched_gt_rows.numel() == 0:
        return _empty_query_match_result(gt_boxes)

    matched_costs = q_box_cost[matched_gt_rows, matched_q_cols]
    keep_mask = matched_costs < large_cost
    matched_gt_rows = matched_gt_rows[keep_mask]
    matched_q_cols = matched_q_cols[keep_mask]
    matched_costs = matched_costs[keep_mask]

    return {
        'gt_indices': valid_gt_idx[matched_gt_rows],
        'q_indices': matched_q_cols,
        'gt_occ_lbls': valid_gt_lbls[matched_gt_rows],
        'costs': matched_costs,
    }


def map_det_labels_to_occ_labels(det_labels: torch.Tensor):
    det_labels = det_labels.long()
    occ_lbls = det_labels.new_full(det_labels.shape, -1)
    valid_mask = (det_labels >= 0) & (det_labels < DET_TO_OCC_LOGIT.numel())
    if valid_mask.any():
        occ_lbls[valid_mask] = DET_TO_OCC_LOGIT.to(det_labels.device)[det_labels[valid_mask]]
    return occ_lbls


def map_occ_labels_to_det_labels(occ_labels: torch.Tensor):
    occ_labels = occ_labels.long()
    det_lbls = occ_labels.new_full(occ_labels.shape, -1)
    for occ_idx, det_idx in _DET_OCC_TO_DET_LOGIT.items():
        det_lbls[occ_labels == int(occ_idx)] = int(det_idx)
    return det_lbls


def build_q_box_match_cost(
    q_center: torch.Tensor,
    q_probs: torch.Tensor,
    q_top_lbls: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_occ_lbls: torch.Tensor,
    center_cost_weight: float,
    cls_cost_weight: float,
    class_aware: bool,
    large_cost: float = 1e6,
):
    q_center_box = transform_points_to_box_frame(q_center, gt_boxes)
    half_dims = (0.5 * gt_boxes[:, None, 3:6]).clamp_min(1e-3)
    center_cost = ((q_center_box / half_dims) ** 2).sum(dim=-1)

    num_gt, num_q = center_cost.shape
    expanded_q_probs = q_probs[None, :, :].expand(num_gt, -1, -1)
    gt_cls_idx = gt_occ_lbls[:, None, None].expand(-1, num_q, 1)
    matched_cls_prob = expanded_q_probs.gather(dim=-1, index=gt_cls_idx).squeeze(-1)
    cls_cost = -torch.log(matched_cls_prob.clamp_min(1e-6))
    total_cost = center_cost_weight * center_cost + cls_cost_weight * cls_cost

    if class_aware:
        same_cls_mask = q_top_lbls[None, :] == gt_occ_lbls[:, None]
        has_same_cls = same_cls_mask.any(dim=1, keepdim=True)
        invalid_mask = (~same_cls_mask) & has_same_cls
        total_cost = total_cost.masked_fill(invalid_mask, large_cost)

    return total_cost


def transform_points_to_box_frame(points: torch.Tensor, boxes: torch.Tensor):
    if boxes.ndim == 1:
        boxes = boxes.unsqueeze(0)
    if points.ndim == 2:
        points = points.unsqueeze(0)

    if points.ndim != 3 or boxes.ndim != 2 or points.size(-1) != 3 or boxes.size(-1) < 7:
        raise ValueError(
            f'Expected points [M, K, 3] and boxes [M, >=7], got '
            f'{tuple(points.shape)} and {tuple(boxes.shape)}.')

    if points.size(0) not in (1, boxes.size(0)):
        raise ValueError(
            f'points first dim must be 1 or equal to boxes first dim, got '
            f'{points.size(0)} vs {boxes.size(0)}.')

    dx = points[..., 0] - boxes[:, None, 0]
    dy = points[..., 1] - boxes[:, None, 1]
    dz = points[..., 2] - boxes[:, None, 2]

    yaw = boxes[:, None, 6]
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)

    local_x = dx * cos_yaw + dy * sin_yaw
    local_y = -dx * sin_yaw + dy * cos_yaw
    local_z = dz

    return torch.stack([local_x, local_y, local_z], dim=-1)



@LOSSES.register_module()
class PaDOAlignLoss(nn.Module):
    """Align matched occupancy and detection query representations.

    The VF branch always uses marginal cosine plus marginal distance-matrix
    similarity together. The KL branch aligns det-10 semantic distributions.
    """

    def __init__(self, embed_dims=256):
        super().__init__()
        self.use_vf = True
        self.use_kl = True
        self.vf_weight = 0.05
        self.kl_weight = 0.01
        self.margin_cos = 0.5
        self.margin_dist = 0.25
        self.kl_temperature = 2.0
        self.detach_det = True
        self.layer_indices = (-1,)
        self.class_aware = True
        self.center_cost_weight = 1.0
        self.cls_cost_weight = 0.25
        self.max_pairs = 64
        self.warmup_iters = 1000
        self.large_cost = 1e6
        self.eps = 1e-6
        self.proj_dim = int(embed_dims)

        self.occ_proj = nn.Linear(embed_dims, embed_dims, bias=False)
        self.det_proj = nn.Identity()

        self.register_buffer('det_to_occ_logit', DET_TO_OCC_LOGIT.clone())
        self.register_buffer(
            '_num_updates',
            torch.zeros((), dtype=torch.long),
            persistent=True,
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Inference-only and older checkpoints do not carry the training counter.
        if prefix + '_num_updates' not in state_dict:
            state_dict[prefix + '_num_updates'] = torch.zeros_like(self._num_updates)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, preds_dicts, gt_bboxes_3d, gt_labels_3d,
                det_assigner=None, det_sampler=None):
        del det_sampler
        if det_assigner is None:
            raise ValueError('PaDOAlignLoss requires det_assigner from the head.')

        all_occ_query_feats = preds_dicts.get('all_occ_query_feats', None)
        all_det_query_feats = preds_dicts.get('all_det_query_feats', None)
        all_occ_cls_scores = preds_dicts.get('all_cls_scores', None)
        all_sqs = preds_dicts.get('all_sqs', None)
        all_det_cls_scores = preds_dicts.get('all_det_cls_scores', None)
        all_det_bbox_preds = preds_dicts.get('all_det_bbox_preds', None)

        required = {
            'all_occ_query_feats': all_occ_query_feats,
            'all_det_query_feats': all_det_query_feats,
            'all_cls_scores': all_occ_cls_scores,
            'all_sqs': all_sqs,
            'all_det_cls_scores': all_det_cls_scores,
            'all_det_bbox_preds': all_det_bbox_preds,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise KeyError(f'PaDOAlignLoss missing preds_dicts keys: {missing}')

        num_layers = min(
            len(all_occ_query_feats),
            len(all_det_query_feats),
            len(all_occ_cls_scores),
            len(all_sqs),
            len(all_det_cls_scores),
            len(all_det_bbox_preds),
        )
        layer_indices = self._resolve_layer_indices(num_layers)
        zero = all_det_cls_scores[-1].sum() * 0.0
        device = all_det_cls_scores[-1].device

        gt_box_batch, gt_label_batch = prepare_gt_box_and_label_batch(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            device=device,
        )
        det_gt_box_batch = self._prepare_det_box_batch(gt_bboxes_3d, device)

        total_mcos = zero
        total_mdms = zero
        total_kl = zero
        num_mcos_pairs = zero
        num_mdms_groups = zero
        num_kl_pairs = zero
        num_pairs_total = zero

        for layer_idx in layer_indices:
            occ_feats = all_occ_query_feats[layer_idx]
            det_feats = all_det_query_feats[layer_idx]
            occ_cls_scores = all_occ_cls_scores[layer_idx]
            sqs = all_sqs[layer_idx]
            det_cls_scores = all_det_cls_scores[layer_idx]
            det_bbox_preds = all_det_bbox_preds[layer_idx]

            for batch_idx, (gt_boxes, det_gt_boxes, gt_labels) in enumerate(
                    zip(gt_box_batch, det_gt_box_batch, gt_label_batch)):
                occ_inds, det_inds = self._match_occ_det_queries(
                    occ_cls_scores=occ_cls_scores[batch_idx],
                    sqs=sqs[batch_idx],
                    det_cls_scores=det_cls_scores[batch_idx],
                    det_bbox_preds=det_bbox_preds[batch_idx],
                    gt_boxes=gt_boxes,
                    det_gt_boxes=det_gt_boxes,
                    gt_labels=gt_labels,
                    det_assigner=det_assigner,
                )
                if occ_inds.numel() == 0:
                    continue

                if self.max_pairs > 0 and occ_inds.numel() > self.max_pairs:
                    keep = torch.randperm(
                        occ_inds.numel(), device=occ_inds.device)[:self.max_pairs]
                    occ_inds = occ_inds[keep]
                    det_inds = det_inds[keep]

                num_pairs = occ_inds.new_tensor(
                    float(occ_inds.numel()), dtype=zero.dtype)
                num_pairs_total = num_pairs_total + num_pairs

                if self.use_vf:
                    mcos, mdms, has_mdms = self._loss_vf(
                        occ_feats[batch_idx, occ_inds],
                        det_feats[batch_idx, det_inds],
                    )
                    total_mcos = total_mcos + mcos.sum()
                    num_mcos_pairs = num_mcos_pairs + num_pairs
                    if has_mdms:
                        total_mdms = total_mdms + mdms
                        num_mdms_groups = num_mdms_groups + zero.new_tensor(1.0)

                if self.use_kl:
                    kl_per_pair = self._loss_kl(
                        occ_cls_scores[batch_idx, occ_inds],
                        det_cls_scores[batch_idx, det_inds],
                    )
                    total_kl = total_kl + kl_per_pair.sum()
                    num_kl_pairs = num_kl_pairs + num_pairs

        loss_mcos = total_mcos / num_mcos_pairs.clamp_min(1.0)
        loss_mdms = total_mdms / num_mdms_groups.clamp_min(1.0)
        loss_vf = loss_mcos + loss_mdms
        loss_kl = total_kl / num_kl_pairs.clamp_min(1.0)

        warmup = self._warmup_factor(zero)
        loss_align = warmup * (
            self.vf_weight * loss_vf +
            self.kl_weight * loss_kl
        ) + self._zero_vf_param_anchor(zero)

        return {
            'loss_align_v2': loss_align,
            'align_v2_vf': loss_vf.detach(),
            'align_v2_mcos': loss_mcos.detach(),
            'align_v2_mdms': loss_mdms.detach(),
            'align_v2_kl': loss_kl.detach(),
            'align_v2_num_pairs': num_pairs_total.detach(),
            'align_v2_warmup': warmup.detach(),
        }

    def _resolve_layer_indices(self, num_layers):
        indices = []
        for layer_idx in self.layer_indices:
            resolved_idx = int(layer_idx)
            if resolved_idx < 0:
                resolved_idx = num_layers + resolved_idx
            if 0 <= resolved_idx < num_layers:
                indices.append(resolved_idx)
        if not indices:
            indices.append(num_layers - 1)
        return tuple(dict.fromkeys(indices))

    def _warmup_factor(self, zero):
        if self.training:
            with torch.no_grad():
                self._num_updates.add_(1)
        if self.warmup_iters <= 0:
            return zero.new_tensor(1.0)
        warmup = self._num_updates.to(device=zero.device, dtype=zero.dtype)
        return (warmup / float(self.warmup_iters)).clamp(max=1.0)

    def _zero_vf_param_anchor(self, zero):
        anchor = zero
        if not self.use_vf:
            return anchor
        for module in (self.occ_proj, self.det_proj):
            if module is None:
                continue
            for param in module.parameters():
                anchor = anchor + param.sum() * 0.0
        return anchor

    @staticmethod
    def _prepare_det_box_batch(gt_bboxes_3d, device):
        if isinstance(gt_bboxes_3d, (list, tuple)):
            box_items = list(gt_bboxes_3d)
        else:
            box_items = [gt_bboxes_3d]

        det_boxes = []
        for boxes in box_items:
            if boxes is None:
                det_boxes.append(torch.empty((0, 7), dtype=torch.float32, device=device))
                continue
            if hasattr(boxes, 'gravity_center') and hasattr(boxes, 'tensor'):
                box_tensor = torch.cat((boxes.gravity_center, boxes.tensor[:, 3:]), dim=1)
            elif hasattr(boxes, 'tensor'):
                box_tensor = boxes.tensor
            else:
                box_tensor = torch.as_tensor(boxes)
            box_tensor = box_tensor.to(device=device, dtype=torch.float32)
            if box_tensor.numel() == 0:
                box_tensor = box_tensor.new_zeros((0, 7))
            det_boxes.append(box_tensor.contiguous())
        return det_boxes

    def _match_occ_det_queries(self,
                               occ_cls_scores,
                               sqs,
                               det_cls_scores,
                               det_bbox_preds,
                               gt_boxes,
                               det_gt_boxes,
                               gt_labels,
                               det_assigner):
        empty = gt_labels.new_zeros((0,), dtype=torch.long)
        if gt_boxes.numel() == 0 or gt_labels.numel() == 0:
            return empty, empty

        q_summary = build_q_match_summary(
            cls_scores=occ_cls_scores,
            sqs=sqs,
            eps=self.eps,
        )
        occ_match = match_qs_to_gt_boxes(
            gt_boxes=gt_boxes,
            gt_det_labels=gt_labels,
            q_match_summary=q_summary,
            class_aware=self.class_aware,
            use_hungarian=True,
            center_cost_weight=self.center_cost_weight,
            cls_cost_weight=self.cls_cost_weight,
            large_cost=self.large_cost,
        )
        if occ_match['q_indices'].numel() == 0:
            return empty, empty

        assign_result = det_assigner.assign(
            det_bbox_preds,
            det_cls_scores,
            det_gt_boxes,
            gt_labels,
            gt_bboxes_ignore=None,
        )
        assigned_gt_inds = assign_result.gt_inds
        det_pos_inds = (assigned_gt_inds > 0).nonzero(as_tuple=False).reshape(-1)
        if det_pos_inds.numel() == 0:
            return empty, empty
        det_gt_inds = assigned_gt_inds[det_pos_inds] - 1

        det_by_gt = {
            int(gt_idx): int(det_idx)
            for gt_idx, det_idx in zip(det_gt_inds.tolist(), det_pos_inds.tolist())
        }
        occ_inds = []
        det_inds = []
        for gt_idx, occ_idx in zip(
                occ_match['gt_indices'].tolist(),
                occ_match['q_indices'].tolist()):
            det_idx = det_by_gt.get(int(gt_idx))
            if det_idx is None:
                continue
            occ_inds.append(int(occ_idx))
            det_inds.append(det_idx)

        if not occ_inds:
            return empty, empty
        return (
            torch.tensor(occ_inds, dtype=torch.long, device=gt_labels.device),
            torch.tensor(det_inds, dtype=torch.long, device=gt_labels.device),
        )

    def _loss_vf(self, occ_feat, det_feat):
        if self.detach_det:
            det_feat = det_feat.detach()
        occ_embed = F.normalize(self.occ_proj(occ_feat), p=2, dim=-1)
        det_embed = F.normalize(self.det_proj(det_feat), p=2, dim=-1)

        cos_sim = (occ_embed * det_embed).sum(dim=-1)
        loss_mcos = F.relu(1.0 - self.margin_cos - cos_sim)

        if occ_embed.size(0) <= 1:
            return loss_mcos, occ_embed.sum() * 0.0, False

        occ_dist = torch.matmul(occ_embed, occ_embed.transpose(0, 1))
        det_dist = torch.matmul(det_embed, det_embed.transpose(0, 1))
        dist_gap = (occ_dist - det_dist).abs()
        loss_mdms = F.relu(dist_gap - self.margin_dist).mean()
        return loss_mcos, loss_mdms, True


    def _loss_kl(self, occ_cls_scores, det_cls_scores):
        temperature = max(self.kl_temperature, self.eps)
        occ_logits = occ_cls_scores.mean(dim=1)
        occ_det_logits = occ_logits[:, self.det_to_occ_logit.to(occ_logits.device)]

        log_prob_occ = F.log_softmax(occ_det_logits / temperature, dim=-1)
        prob_det = F.softmax(det_cls_scores / temperature, dim=-1)
        if self.detach_det:
            prob_det = prob_det.detach()

        loss_kl = F.kl_div(
            log_prob_occ,
            prob_det,
            reduction='none',
        ).sum(dim=-1)
        return loss_kl * (temperature ** 2)
