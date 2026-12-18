import torch
import torch.distributed as dist
import queue
import numpy as np
from mmcv.runner import force_fp32, auto_fp16
from mmcv.runner import get_dist_info
from mmcv.runner.fp16_utils import cast_tensor_type
from mmdet.models import DETECTORS
from mmdet3d.core import bbox3d2result
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
from projects.mmdet3d_plugin.models.utils.aug import GpuPhotoMetricDistortion


@DETECTORS.register_module()
class PaDO(MVXTwoStageDetector):
    def __init__(self,
                 data_aug=None,
                 stop_prev_grad=0,
                 pts_voxel_layer=None,
                 pts_voxel_encoder=None,
                 pts_middle_encoder=None,
                 pts_fusion_layer=None,
                 img_backbone=None,
                 pts_backbone=None,
                 img_neck=None,
                 pts_neck=None,
                 pts_bbox_head=None,
                 img_roi_head=None,
                 img_rpn_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 seq_mode=False,
                 online_test=False,
                 pretrained=None,
                 **kwargs):
        super(PaDO, self).__init__(pts_voxel_layer, pts_voxel_encoder,
                             pts_middle_encoder, pts_fusion_layer,
                             img_backbone, pts_backbone, img_neck, pts_neck,
                             pts_bbox_head, img_roi_head, img_rpn_head,
                             train_cfg, test_cfg, pretrained)
        self.data_aug = data_aug
        self.stop_prev_grad = stop_prev_grad
        self.color_aug = GpuPhotoMetricDistortion()

        self.prev_scene_token = None
        self.seq_mode = seq_mode
        self.online_test = online_test
        self.memory = {}
        self.queue = queue.Queue()
        self.enable_train_vis = False
        self.latest_train_vis = None
        if kwargs:
            raise TypeError(f'PaDO got unsupported config keys: {sorted(kwargs)}')

    # fix for val to train bug
    def _reset_temporal_state(self):
        self.prev_scene_token = None
        if hasattr(self.pts_bbox_head, 'reset_memory'):
            self.pts_bbox_head.reset_memory()

    @auto_fp16(apply_to=('img'), out_fp32=True)
    def extract_img_feat(self, img):
        """
        Args:
            img: (B*N, 3, img_H, img_W)
        Returns:
            img_feats: Tuple((B*N, C=256, H2, W2), (B*N, C=256, H3, W3), (B*N, C=256, H4, W4), (B*N, C=256, H5, W5))
        """
        # Tuple((B*N, C2, H2, W2), (B*N, C3, H3, W3), (B*N, C4, H4, W4), (B*N, C5, H5, W5))
        img_feats = self.img_backbone(img)

        if isinstance(img_feats, dict):
            img_feats = list(img_feats.values())

        if self.with_img_neck:
            # Tuple((B*N, C=256, H2, W2), (B*N, C=256, H3, W3), (B*N, C=256, H4, W4), (B*N, C=256, H5, W5))
            img_feats = self.img_neck(img_feats)

        return img_feats

    def extract_feat(self, img, img_metas):
        """
        Args:
            img: (B, N=N_sweep*N_views, 3, H, W)
        Returns:
            img_feats_reshaped: List[(B, N, C=256, H2, W2), ..., (B, N, C=256, H5, W5)]
        """
        if isinstance(img, list):
            img = torch.stack(img, dim=0)   # (B, N, 3, H, W)

        assert img.dim() == 5

        B, N, C, H, W = img.size()
        img = img.view(B * N, C, H, W)      # (B*N, C=3, H, W)
        img = img.float()

        # move some augmentations to GPU
        if self.data_aug is not None:
            if 'img_color_aug' in self.data_aug and self.data_aug['img_color_aug'] and self.training:
                img = self.color_aug(img)

            if 'img_norm_cfg' in self.data_aug:
                img_norm_cfg = self.data_aug['img_norm_cfg']

                norm_mean = torch.tensor(img_norm_cfg['mean'], device=img.device)
                norm_std = torch.tensor(img_norm_cfg['std'], device=img.device)

                if img_norm_cfg['to_rgb']:
                    img = img[:, [2, 1, 0], :, :]  # BGR to RGB

                img = img - norm_mean.reshape(1, 3, 1, 1)
                img = img / norm_std.reshape(1, 3, 1, 1)

            for b in range(B):
                img_shape = (img.shape[2], img.shape[3], img.shape[1])
                img_metas[b]['img_shape'] = [img_shape for _ in range(N)]
                img_metas[b]['ori_shape'] = [img_shape for _ in range(N)]

            # if 'img_pad_cfg' in self.data_aug:
            #     img_pad_cfg = self.data_aug['img_pad_cfg']
            #     img = pad_multiple(img, img_metas, size_divisor=img_pad_cfg['size_divisor'])

        input_shape = img.shape[-2:]
        # update real input shape of each single img
        for img_meta in img_metas:
            img_meta.update(input_shape=input_shape)

        if self.training and self.stop_prev_grad > 0:
            H, W = input_shape
            img = img.reshape(B, -1, 6, C, H, W)

            img_grad = img[:, :self.stop_prev_grad]
            img_nograd = img[:, self.stop_prev_grad:]

            all_img_feats = [self.extract_img_feat(img_grad.reshape(-1, C, H, W))]

            with torch.no_grad():
                self.eval()
                for k in range(img_nograd.shape[1]):
                    all_img_feats.append(self.extract_img_feat(img_nograd[:, k].reshape(-1, C, H, W)))
                self.train()

            img_feats = []
            for lvl in range(len(all_img_feats[0])):
                C, H, W = all_img_feats[0][lvl].shape[1:]
                img_feat = torch.cat([feat[lvl].reshape(B, -1, 6, C, H, W) for feat in all_img_feats], dim=1)
                img_feat = img_feat.reshape(-1, C, H, W)
                img_feats.append(img_feat)
        else:
            # img_feats: Tuple((B*N, C=256, H2, W2), (B*N, C=256, H3, W3), (B*N, C=256, H4, W4), (B*N, C=256, H5, W5))
            img_feats = self.extract_img_feat(img)

        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))

        return img_feats_reshaped

    @force_fp32(apply_to=('img', 'points'))
    def forward(self, return_loss=True, **data):
        """Calls either forward_train or forward_test depending on whether
        return_loss=True.
        Note this setting will change the expected inputs. When
        `return_loss=True`, img and img_metas are single-nested (i.e.
        torch.Tensor and list[dict]), and when `resturn_loss=False`, img and
        img_metas should be double nested (i.e.  list[torch.Tensor],
        list[list[dict]]), with the outer list indicating test time
        augmentations.
        """
        if return_loss:
            return self.forward_train(**data)
        else:
            return self.forward_test(**data)

    @staticmethod
    def _loss_zero(losses):
        for loss_value in losses.values():
            if torch.is_tensor(loss_value):
                return loss_value.sum() * 0.0
            if isinstance(loss_value, list):
                for _loss in loss_value:
                    if torch.is_tensor(_loss):
                        return _loss.sum() * 0.0
        raise ValueError('Cannot infer device for an empty loss dict.')

    def _sync_loss_keys(self, losses):
        if not (dist.is_available() and dist.is_initialized()):
            return losses

        local_count = torch.tensor(
            len(losses),
            device=self._loss_zero(losses).device,
            dtype=torch.long,
        )
        total_count = local_count.clone()
        dist.all_reduce(total_count)
        world_size = dist.get_world_size()
        if total_count.item() == local_count.item() * world_size:
            return losses

        gathered_keys = [None for _ in range(world_size)]
        dist.all_gather_object(gathered_keys, list(losses.keys()))
        synced_keys = []
        seen = set()
        for keys in gathered_keys:
            for key in keys:
                if key not in seen:
                    synced_keys.append(key)
                    seen.add(key)

        zero = self._loss_zero(losses)
        return {key: losses.get(key, zero) for key in synced_keys}

    def train_step(self, data, optimizer):
        losses = self(**data)
        losses = self._sync_loss_keys(losses)
        loss, log_vars = self._parse_losses(losses)

        outputs = dict(
            loss=loss,
            log_vars=log_vars,
            num_samples=len(data['img_metas']))

        return outputs

    def forward_train(self,
                      img_metas=None,
                      voxel_semantics=None,
                      mask_camera=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      voxel_instances=None,
                      voxel_thing_instances=None,
                      instance_class_ids=None,
                      **data):
        if self.seq_mode and not isinstance(self.prev_scene_token, list):
            self._reset_temporal_state()

        img = data['img']
        B = data['img'].shape[0]
        img_feats = self.extract_feat(img, img_metas)
        data['img_feats'] = img_feats

        if self.seq_mode:
            if self.prev_scene_token is None:
                prev_exists = [0] * B
            else:
                prev_exists = [
                    int(img_metas[i]['scene_token'] == self.prev_scene_token[i])
                    for i in range(B)
                ]
            self.prev_scene_token = [meta['scene_token'] for meta in img_metas]
            data['prev_exists'] = data['img'].new_tensor(prev_exists)

        outs = self.pts_bbox_head(img_metas, **data)
        raw_losses = self.pts_bbox_head.loss(
            voxel_semantics,
            mask_camera,
            outs,
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            voxel_instances=voxel_instances,
            voxel_thing_instances=voxel_thing_instances,
            instance_class_ids=instance_class_ids,
            img_metas=img_metas,
        )
        losses = raw_losses

        if self.enable_train_vis:
            self.latest_train_vis = self._build_train_vis_payload(
                img=img,
                img_metas=img_metas,
                voxel_semantics=voxel_semantics,
                mask_camera=mask_camera,
                gt_bboxes_3d=gt_bboxes_3d,
                gt_labels_3d=gt_labels_3d,
                outs=outs,
                losses=raw_losses,
            )
        return losses


    def forward_test(self, img_metas, rescale, **data):
        for var, name in [(img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))
        for key in data:
            data[key] = data[key][0]
        return self.simple_test(img_metas[0], **data)

    def simple_test_pts(self, img_metas, **data):
        outs = self.pts_bbox_head(img_metas, **data)
        occ_list = self.pts_bbox_head.get_occ(outs, img_metas)
        bbox_list = self.pts_bbox_head.get_bboxes(outs, img_metas, rescale=False)

        results = []
        for batch_idx, occ_pred in enumerate(occ_list):
            result = dict(occ_pred=occ_pred.cpu())
            if bbox_list is not None:
                bboxes, scores, labels = bbox_list[batch_idx]
                result['pts_bbox'] = bbox3d2result(bboxes, scores, labels)
            results.append(result)
        return results


    def simple_test(self, img_metas, **data):
        """Test function of point cloud branch."""
        if isinstance(self.prev_scene_token, list):
            self._reset_temporal_state()

        if img_metas[0]['scene_token'] != self.prev_scene_token:
            self.prev_scene_token = img_metas[0]['scene_token']
            data['prev_exists'] = data['img'].new_zeros(1)
            self.pts_bbox_head.reset_memory()
        else:
            data['prev_exists'] = data['img'].new_ones(1)

        world_size = get_dist_info()[1]
        if world_size == 1 and self.online_test:  # FPS measurement
            return self.simple_test_online(img_metas, **data)
        else:
            return self.simple_test_offline(img_metas, **data)

    def simple_test_offline(self, img_metas, **data):
        img = data['img']
        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        data['img_feats'] = img_feats
        return self.simple_test_pts(img_metas, **data)

    def simple_test_online(self, img_metas, **data):
        self.fp16_enabled = False
        assert len(img_metas) == 1  # batch_size = 1
        img = data['img']

        B, N, C, H, W = img.shape
        img = img.reshape(B, N // 6, 6, C, H, W)

        img_filenames = img_metas[0]['filename']
        num_frames = len(img_filenames) // 6

        img_shape = (H, W, C)
        img_metas[0]['img_shape'] = [img_shape for _ in range(len(img_filenames))]
        img_metas[0]['ori_shape'] = [img_shape for _ in range(len(img_filenames))]
        img_metas[0]['pad_shape'] = [img_shape for _ in range(len(img_filenames))]

        img_feats_list, img_metas_list = [], []

        # extract feature frame by frame
        for i in range(num_frames):
            img_indices = list(np.arange(i * 6, (i + 1) * 6))

            img_metas_curr = [{}]
            for k in img_metas[0].keys():
                item = img_metas[0][k]
                if isinstance(item, list) and (len(item) == 6 * num_frames):
                    img_metas_curr[0][k] = [item[j] for j in img_indices]
                else:
                    img_metas_curr[0][k] = item

            if img_filenames[img_indices[0]] in self.memory:
                # found in memory
                img_feats_curr = self.memory[img_filenames[img_indices[0]]]
            else:
                # extract feature and put into memory
                img_feats_curr = self.extract_feat(img[:, i], img_metas_curr)
                self.memory[img_filenames[img_indices[0]]] = img_feats_curr
                self.queue.put(img_filenames[img_indices[0]])
                while self.queue.qsize() > 16:  # avoid OOM
                    pop_key = self.queue.get()
                    self.memory.pop(pop_key)

            img_feats_list.append(img_feats_curr)
            img_metas_list.append(img_metas_curr)

        # reorganize
        feat_levels = len(img_feats_list[0])
        img_feats_reorganized = []
        for j in range(feat_levels):
            feat_l = torch.cat([img_feats_list[i][j] for i in range(len(img_feats_list))], dim=0)
            feat_l = feat_l.flatten(0, 1)[None, ...]
            img_feats_reorganized.append(feat_l)

        img_metas_reorganized = img_metas_list[0]
        for i in range(1, len(img_metas_list)):
            for k, v in img_metas_list[i][0].items():
                if isinstance(v, list):
                    img_metas_reorganized[0][k].extend(v)

        img_feats = img_feats_reorganized
        img_metas = img_metas_reorganized
        img_feats = cast_tensor_type(img_feats, torch.half, torch.float32)
        data['img_feats'] = img_feats

        # run occupancy predictor
        return self.simple_test_pts(img_metas, **data)

    # added for visualization
    def _build_train_vis_payload(self, img, img_metas, voxel_semantics, mask_camera, gt_bboxes_3d=None, gt_labels_3d=None, outs=None, losses=None):
        with torch.no_grad():
            vis_img = img if not isinstance(img, list) else torch.stack(img, dim=0)
            pred_occ = self.pts_bbox_head.get_occ(outs, img_metas)[0]
            image_keys = img_metas[0].get('filename', [])
            if isinstance(image_keys, (tuple, list)):
                image_keys = list(image_keys[:6])
            else:
                image_keys = []

            pc_range = getattr(self.pts_bbox_head, 'pc_range', getattr(self.pts_bbox_head, 'point_cloud_range', None))
            if hasattr(pc_range, 'detach'):
                pc_range = pc_range.detach().cpu()

            payload = dict(
                images=vis_img[0, :6].detach().cpu(),
                image_keys=image_keys,
                gt_occ=voxel_semantics[0].detach().cpu(),
                pred_occ=pred_occ.detach().cpu(),
                mask_camera=mask_camera[0].detach().cpu(),
                scene_token=img_metas[0].get('scene_token', 'scene'),
                pc_range=pc_range,
                empty_label=getattr(self.pts_bbox_head, 'empty_label', 17),
                ignore_label=getattr(self.pts_bbox_head, 'ignore_label', None),
            )

            if gt_bboxes_3d is None or gt_labels_3d is None:
                return payload

            payload['sample_token'] = img_metas[0].get('sample_idx', img_metas[0].get('token', 'sample'))
            if losses is not None:
                payload['loss_metrics'] = {
                    key: float(value.detach().cpu().item()) if hasattr(value, 'detach') else float(value)
                    for key, value in losses.items()
                }

            det_summaries = self.pts_bbox_head.build_det_train_vis(
                outs,
                gt_bboxes_3d=gt_bboxes_3d,
                gt_labels_3d=gt_labels_3d,
                layer_idx=-1,
            )
            if not det_summaries:
                return payload

            det_summary = det_summaries[0]
            pred_bboxes, pred_scores, pred_labels = self.pts_bbox_head.get_det_bboxes(outs, img_metas)[0]
            payload.update(
                gt_boxes=det_summary['gt_bboxes_world'],
                gt_box_labels=det_summary['gt_labels'],
                pred_boxes=det_summary['bbox_preds_world'],
                pred_box_labels=det_summary['pred_labels'],
                pred_box_scores=det_summary['pred_scores'],
                det_summary=det_summary,
                gt_det_boxes=det_summary['gt_bboxes_world'],
                gt_det_labels=det_summary['gt_labels'],
                pred_det_boxes=det_summary['bbox_preds_world'],
                pred_det_scores=det_summary['pred_scores'],
                pred_det_labels=det_summary['pred_labels'],
                post_det_boxes=pred_bboxes.tensor.detach().cpu(),
                post_det_scores=pred_scores.detach().cpu(),
                post_det_labels=pred_labels.detach().cpu(),
                det_names=getattr(self.pts_bbox_head, 'det_class_names', None),
                pc_range=self.pts_bbox_head.pc_range.detach().cpu(),
            )
        return payload
