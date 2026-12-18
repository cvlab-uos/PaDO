import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.ops import knn
from mmcv.runner import BaseModule, force_fp32
from mmdet.core import build_assigner, build_sampler, multi_apply, reduce_mean
from mmdet.models import HEADS
from mmdet.models.builder import build_loss
from mmdet.models.utils import build_transformer
from mmdet3d.core.bbox.coders import build_bbox_coder

from projects.mmdet3d_plugin.core.bbox.util import decode_points, denormalize_bbox, normalize_bbox
from projects.mmdet3d_plugin.models.loss import lovasz_softmax
from projects.mmdet3d_plugin.models.loss.pado_align_loss import PaDOAlignLoss  # noqa: F401
from projects.mmdet3d_plugin.models.utils.misc import (
    DUMP,
    get_rotation_matrix,
    memory_refresh,
    safe_sigmoid,
    topk_gather,
    transform_reference_points,
)
from projects.mmdet3d_plugin.models.utils.positional_encoding import NerfPositionalEncoder
from projects.mmdet3d_plugin.ops import LocalAggregator


PADO_ALIGN_LOSS = dict(type='PaDOAlignLoss')

class _PaDOOccupancyHead(BaseModule):
    def __init__(self,
                 num_classes,
                 in_channels,
                 num_query,
                 memory_len,
                 topk_proposals=500,
                 num_propagated=500,
                 prop_query=False,
                 temp_fusion=False,
                 with_ego_pos=False,
                 transformer=None,
                 empty_label=17,
                 ignore_label=255,
                 pc_range=[],
                 voxel_size=[],
                 scale_range=[0.01, 3.2],
                 u_range=[0.1, 2],
                 v_range=[0.1, 2],
                 nusc_class_frequencies=[],
                 manual_class_weight=None,
                 score_thres=None,
                 loss_occ=None,
                 loss_pts=None,
                 train_cfg=dict(),
                 test_cfg=dict(),
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg)
        self.num_query = num_query
        self.memory_len = memory_len
        self.topk_proposals = topk_proposals
        self.num_propagated = num_propagated
        self.prop_query = prop_query
        self.temp_fusion = temp_fusion
        self.with_ego_pos = with_ego_pos
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.fp16_enabled = False
        self.empty_label = empty_label
        self.transformer = build_transformer(transformer)
        self.num_refines = self.transformer.num_refines
        self.embed_dims = self.transformer.embed_dims
        self.score_thres = score_thres

        self.scale_range = scale_range
        self.u_range = u_range
        self.v_range = v_range
        self.ignore_label = ignore_label

        # prepare scene
        pc_range = torch.tensor(pc_range)
        scene_size = pc_range[3:] - pc_range[:3]
        voxel_size = torch.tensor(voxel_size)
        voxel_num = (scene_size / voxel_size).long()

        self.aggregator = LocalAggregator(
            scale_multiplier=3,
            H=voxel_num[0],
            W=voxel_num[1],
            D=voxel_num[2],
            pc_min=pc_range[:3],
            grid_size=voxel_size[0],
        )
        self.register_buffer('pc_range', pc_range)
        self.register_buffer('scene_size', scene_size)
        self.register_buffer('voxel_size', voxel_size)
        self.register_buffer('voxel_num', voxel_num)
        xyz = self.get_meshgrid(pc_range, voxel_num, voxel_size)
        self.register_buffer('gt_xyz', torch.tensor(xyz))

        self._init_layers()

        if manual_class_weight is not None:
            self.class_weights = torch.tensor(manual_class_weight, dtype=torch.float)
            self.cls_weights = (num_classes + 1) * F.normalize(self.class_weights, 1, -1)
        else:
            class_freqs = nusc_class_frequencies
            self.cls_weights = torch.from_numpy(1 / np.log(np.array(class_freqs[:num_classes+1]) + 0.001))

        loss_occ['class_weight'] = self.cls_weights
        loss_occ['ignore_label'] = self.ignore_label
        self.loss_occ = build_loss(loss_occ)
        self.loss_pts = build_loss(loss_pts)
        self.reset_memory()

    def _init_layers(self):
        self.init_points = nn.Embedding(self.num_query, 3)
        nn.init.uniform_(self.init_points.weight, 0, 1)

        # encoding ego pose
        if self.with_ego_pos:
            self.nerf_encoder = NerfPositionalEncoder(num_encoding_functions=6)
            self.ego_pose_memory = MLN(156)

    def init_weights(self):
        self.transformer.init_weights()

    def get_meshgrid(self, ranges, grid, reso):
        xxx = torch.arange(grid[0], dtype=torch.float) * reso[0] + 0.5 * reso[0] + ranges[0]
        yyy = torch.arange(grid[1], dtype=torch.float) * reso[1] + 0.5 * reso[1] + ranges[1]
        zzz = torch.arange(grid[2], dtype=torch.float) * reso[2] + 0.5 * reso[2] + ranges[2]

        xxx = xxx[:, None, None].expand(*grid)
        yyy = yyy[None, :, None].expand(*grid)
        zzz = zzz[None, None, :].expand(*grid)

        xyz = torch.stack([
            xxx, yyy, zzz
        ], dim=-1).numpy()  # （Dx， Dy, Dz, 3)
        return xyz

    def reset_memory(self):
        self.memory_embedding = None
        self.memory_reference_point = None
        self.memory_timestamp = None
        self.memory_egopose = None
        # fix for val to train bug
        self.memory_mask = None 

    def pre_update_memory(self, data):
        x = data['prev_exists']
        B = x.size(0)
        # refresh the memory when the scene changes
        # init to zero
        if self.memory_embedding is None or self.memory_embedding.size(0) != B:
            self.memory_embedding = x.new_zeros(B, self.memory_len, self.embed_dims).float()
            self.memory_reference_point = x.new_zeros(B, self.memory_len, 3).float()
            self.memory_timestamp = x.new_zeros(B, self.memory_len, 1).float()
            self.memory_egopose = x.new_zeros(B, self.memory_len, 4, 4).float()
            self.memory_mask = x.new_zeros(B, self.memory_len).int()
        else:
            # update past so that current frame can use
            self.memory_timestamp += data['timestamp'].unsqueeze(-1).unsqueeze(-1)
            self.memory_egopose = data['ego_pose_inv'].unsqueeze(1) @ self.memory_egopose
            self.memory_reference_point, _ = transform_reference_points(self.memory_reference_point, data['ego_pose_inv'], reverse=False)

            self.memory_timestamp = memory_refresh(self.memory_timestamp[:, :self.memory_len], x)
            self.memory_reference_point = memory_refresh(self.memory_reference_point[:, :self.memory_len], x)
            self.memory_embedding = memory_refresh(self.memory_embedding[:, :self.memory_len], x)
            self.memory_egopose = memory_refresh(self.memory_egopose[:, :self.memory_len], x)
            self.memory_mask = memory_refresh(self.memory_mask[:, :self.memory_len], x)
    
    # save current frame's query
    # rec = recent
    def post_update_memory(self, data, rec_ego_pose, all_query_feats, all_cls_scores, all_sq_preds):
        sq_mean = decode_points(all_sq_preds[-1][..., 0:3], self.pc_range)  # (B, Q，N_refine, 3)
        # avg multi superquadric's center points
        rec_reference_points = torch.mean(sq_mean, dim=2)       # (B, Q, 3)

        rec_memory = all_query_feats[-1]    # (B, Q, C)
        rec_timestamp = torch.zeros_like(rec_memory[..., 0:1], dtype=torch.float64)
        mem_mask = torch.ones_like(rec_memory[..., 0], dtype=torch.int)

        scales = all_sq_preds[-1][..., 3:6]         # (B, Q，N_refine, 3)
        s = scales.max(dim=-1)[0].max(dim=-1)[0]    # (B, Q)
        # select top-k big in scale
        _, topk_indexes = torch.topk(s, self.topk_proposals, dim=1)

        # only save top-k queries
        rec_timestamp = topk_gather(rec_timestamp, topk_indexes)
        rec_reference_points = topk_gather(rec_reference_points, topk_indexes).detach()
        rec_memory = topk_gather(rec_memory, topk_indexes).detach()
        rec_ego_pose = topk_gather(rec_ego_pose, topk_indexes)

        # concat new memory in front of old memory
        self.memory_embedding = torch.cat([rec_memory, self.memory_embedding], dim=1)
        self.memory_timestamp = torch.cat([rec_timestamp, self.memory_timestamp], dim=1)
        self.memory_egopose = torch.cat([rec_ego_pose, self.memory_egopose], dim=1)
        self.memory_reference_point = torch.cat([rec_reference_points, self.memory_reference_point], dim=1)
        self.memory_reference_point, _ = transform_reference_points(self.memory_reference_point, data['ego_pose'], reverse=False)
        self.memory_mask = torch.cat([mem_mask, self.memory_mask], dim=1)

        self.memory_timestamp -= data['timestamp'].unsqueeze(-1).unsqueeze(-1)
        self.memory_egopose = data['ego_pose'].unsqueeze(1) @ self.memory_egopose

    def prop_queries(self, query_feat, reference_points, temp_memory, temp_reference_point, data):
        """
        Args:
            query_feat: (B, Q, C)
            reference_points: (B, Q, 3)
            temp_memory: (B, Mem, C)
            temp_reference_point: (B, Mem, 3)

        Returns:
            new_query_feat: (B, Q, C)
            new_reference_points: (B, Q, 3)
        """
        B, Q, C = query_feat.shape
        # current query = propagated query + new query
        num_prop = self.num_propagated
        num_keep = Q - num_prop

        prev_exists = data["prev_exists"].view(B, 1, 1)
        # past queries (propagated queries)
        # slice num_prop queries from memory bank as propagated queries, the rest are new queries
        prop_feat = temp_memory[:, :num_prop]  # (B, num_prop, C)
        prop_reference_points = temp_reference_point[:, :num_prop]  # (B, num_prop, 3)

        real_prop_reference_points = decode_points(prop_reference_points, self.pc_range)  # (B, N_prop，3)
        real_reference_points = decode_points(reference_points, self.pc_range)  # (B, N_init，3)

        # (B, num_prop, Q, 3)
        # from new queries choose queries that are far from prop queries
        diff = real_prop_reference_points[:, :, None, :] - real_reference_points[:, None, :, :]
        dist2 = (diff ** 2).sum(-1)   # (B, num_prop, Q)
        min_dist2 = dist2.min(dim=1).values     # (B, Q)
        far_mask = min_dist2 > 1.0      # (B, Q)

        # randomly select from far_mask queries
        rand = torch.rand_like(far_mask.float())
        score = rand.masked_fill(~far_mask, -1e8)
        _, idx = score.topk(num_keep, dim=1)  # (B, num_keep)
        idx_feat = idx[..., None].expand(-1, -1, C)
        idx_ref = idx[..., None].expand(-1, -1, 3)

        selected_feat = query_feat.gather(1, idx_feat)
        selected_points = reference_points.gather(1, idx_ref)
        merged_feat = torch.cat([prop_feat, selected_feat], dim=1)  # (B,Q,C)
        merged_ref = torch.cat([prop_reference_points, selected_points], dim=1)  # (B,Q,3)

        new_query_feat = torch.where(prev_exists, merged_feat, query_feat)
        new_reference_points = torch.where(prev_exists, merged_ref, reference_points)

        return new_query_feat, new_reference_points

    def temporal_alignment(self, query_feat, reference_points, data):
        B = query_feat.size(0)
        # world to [0, 1], for transformer
        temp_reference_point = (self.memory_reference_point - self.pc_range[:3]) / (self.pc_range[3:6] - self.pc_range[0:3])
        # past features
        temp_memory = self.memory_embedding
        memory_mask = self.memory_mask
        rec_ego_pose = torch.eye(4, device=query_feat.device).unsqueeze(0).unsqueeze(0).repeat(B, query_feat.size(1), 1, 1)

        if self.with_ego_pos:
            # reference_points: (B, Q, 3), rec_ego_pose: (B, Q, 3, 4) -> flatten(-2) -> (B, Q, 12), concat: (B, Q, 13) 
            rec_ego_motion = torch.cat([torch.zeros_like(reference_points[..., :1]), rec_ego_pose[..., :3, :].flatten(-2)], dim=-1)
            # positional encoding
            rec_ego_motion = self.nerf_encoder(rec_ego_motion)
            # MLN (inject ego motion into query features)
            query_feat = self.ego_pose_memory(query_feat, rec_ego_motion)
            memory_ego_motion = torch.cat([self.memory_timestamp.float(), self.memory_egopose[..., :3, :].flatten(-2)], dim=-1)
            # positional encoding
            memory_ego_motion = self.nerf_encoder(memory_ego_motion)
            # MLN (inject ego motion into memory features)
            temp_memory = self.ego_pose_memory(temp_memory, memory_ego_motion)
            # by MLN, query feature and memory feature are both motion conditioned feature

        if self.prop_query:
            # query becomes temporal
            query_feat, reference_points = self.prop_queries(query_feat, reference_points, temp_memory, temp_reference_point, data)
            # removes propagated queries in memory bank
            temp_memory = temp_memory[:, self.num_propagated:]
            temp_reference_point = temp_reference_point[:, self.num_propagated:]
            memory_mask = memory_mask[:, self.num_propagated:]

        return query_feat, reference_points, temp_memory, temp_reference_point, memory_mask, rec_ego_pose

    def forward(self, img_metas,  **data):
        if self.temp_fusion:
            self.pre_update_memory(data)

        mlvl_feats = data['img_feats']
        B, Q, = mlvl_feats[0].shape[0], self.num_query
        # (N_query, 3) --> (B, N_query, 3)
        init_points = self.init_points.weight[None, :, :].repeat(B, 1, 1)
        # (B, N_query, C)
        query_feat = init_points.new_zeros(B, Q, self.embed_dims)

        if self.temp_fusion:
            query_feat, reference_points, temp_memory, temp_reference_point, memory_mask, rec_ego_pose = \
                self.temporal_alignment(query_feat, init_points, data)
        else:
            reference_points = init_points
            temp_memory = None
            temp_reference_point = None
            memory_mask = None

        # query_feats: List[(B, N_query, C), (B, N_query, C), ...]
        # cls_scores: List[(B, N_query, n_refine_1, n_cls), (B, N_query, n_refine_2, n_cls), ...]
        # refine_sqs: List[(B, N_query, n_refine_1, 13), (B, N_query, n_refine_2, 13), ...]
        # transformer input, output
        query_feats, cls_scores, refine_sqs = self.transformer(
            query_feat,  # (B, N_query, C)
            reference_points.unsqueeze(dim=2),  # (B, N_query, 1, 3)
            temp_memory,  # (B, Mem, C)
            temp_reference_point,  # (B, N_query, 3)
            memory_mask,
            mlvl_feats,  # List[(B, N, C=256, H2, W2), ..., (B, N, C=256, H5, W5)]
            data,
            img_metas=img_metas,
        )

        cls_scores_list = []   # (B, N_query, n_refine, n_cls)
        refine_sqs_list = []   # (B, N_query, n_refine, 13)
        pred_occ_list = []     # (B, Dx, Dy, Dz, sem_dim=18)
        for i in range(len(refine_sqs)):
            # train: supervision for each refine layer
            # inference: use the last refine layer
            if not self.training:
                if i < (len(refine_sqs) - 1):
                    continue
            sq_mean = decode_points(refine_sqs[i][..., 0:3], self.pc_range)  # (B, Q，N_refine, 3)
            sq_scales = safe_sigmoid(refine_sqs[i][..., 3:6])  # (B, Q，N_refine, 3)
            sq_scales = self.scale_range[0] + (self.scale_range[1] - self.scale_range[0]) * sq_scales  # (B, Q，N_refine, 3)
            rot = refine_sqs[i][..., 6:10]  # (B, Q，N_refine, 4)
            opa = safe_sigmoid(refine_sqs[i][..., 10:11])  # (B, Q，N_refine, 1)
            uv = safe_sigmoid(refine_sqs[i][..., 11:13])  # (B, Q，N_refine, 2)
            u = self.u_range[0] + (self.u_range[1] - self.u_range[0]) * uv[..., :1]  # (B, Q，N_refine, 1)
            v = self.v_range[0] + (self.v_range[1] - self.v_range[0]) * uv[..., 1:]  # (B, Q，N_refine, 1)
            sqs = torch.cat([sq_mean, sq_scales, rot, opa, u, v], dim=-1)
            cls_score = cls_scores[i]
            refine_sqs_list.append(sqs)
            cls_scores_list.append(cls_score)

            occ_pred = self.sq2occ(cls_score, sqs)
            pred_occ_list.append(occ_pred)

            if DUMP.enabled and i == (len(refine_sqs) - 1):
                scene_name = img_metas[0]['scene_name']
                sample_idx = img_metas[0]['sample_idx']

                save_path = '{}/{}/{}'.format(DUMP.out_dir, scene_name, sample_idx)
                if not os.path.exists(save_path):
                    os.makedirs(save_path, exist_ok=True)

                import numpy as np
                np.savez_compressed(f'{save_path}/pred_superquadrics.npz', sqs=sqs.detach().cpu().numpy())
                np.savez_compressed(f'{save_path}/pred_semantics.npz', cls_score=cls_score.detach().cpu().numpy())
                np.savez_compressed(f'{save_path}/pred_occupancy.npz', occ_pred=occ_pred.detach().cpu().numpy().astype(np.uint8))

        # save current frame's query by scale
        if self.temp_fusion:
            self.post_update_memory(data, rec_ego_pose, query_feats, cls_scores, refine_sqs)

        return dict(init_points=init_points,
                    all_cls_scores=cls_scores,
                    all_refine_sqs=refine_sqs,
                    all_pred_occ_list=pred_occ_list)

    # multi sq to occ
    def sq2occ(self, cls_scores, refine_sqs):
        """
        :param cls_scores: (B, N_query, n_refine, n_cls)
        :param refine_sqs: (B, N_query, n_refine, 13)
        :return:
        """
        num_imgs = cls_scores.size(0)

        # all primitives
        cls_scores = cls_scores.flatten(1, 2)  # (B, Q*N_refine, 17)
        refine_sqs = refine_sqs.flatten(1, 2)  # (B, Q*N_refine, 13)

        # params for all primitives
        gs_mean = refine_sqs[..., :3]  # (B, Q*N_refine, 3)
        scales = refine_sqs[..., 3:6]  # (B, Q*N_refine, 3)
        rot = refine_sqs[..., 6:10]  # (B, Q*N_refine, 4)
        origi_opa = refine_sqs[..., 10:11]  # (B, Q*N_refine, 1)
        u = refine_sqs[..., 11:12]  # (B, Q*N_refine, 1)
        v = refine_sqs[..., 12:13]  # (B, Q*N_refine, 1)

        rots = get_rotation_matrix(rot)  # (B, Q*N_refine, 4, 4)
        origi_opa = origi_opa.flatten(1, 2)  # (B, Q*N_refine)
        # aggregator expects scalar vector
        u = u.flatten(1, 2)  # (B, Q*N_refine)
        v = v.flatten(1, 2)  # (B, Q*N_refine)

        opacities = cls_scores.softmax(dim=-1)  # (B, Q*N_refine, sem_dim=17)
        # opacities = torch.sigmoid(cls_scores)  # (B, Q*N_refine, sem_dim=17)
        opacities = torch.cat([opacities, torch.zeros_like(opacities[..., :1])],
                              dim=-1)  # (B, Q*N_refine, sem_dim=18),  18:(cls0, cls1, ..., free)

        # voxel center coordinates
        gt_xyz = self.gt_xyz[None, ...].repeat([num_imgs, 1, 1, 1, 1])
        sampled_xyz = gt_xyz.flatten(1, 3).float()  # (B, Dx*Dy*Dz, 3)

        import time
        semantics = []
        for i in range(num_imgs):
            # logits: (Dx*Dy*Dz, sem_dim=18)
            # bin_logits: (Dx*Dy*Dz, )
            # density: (Dx*Dy*Dz, )
            # calculate voxel semantic by sq params
            semantic = self.aggregator(
                sampled_xyz[i:(i + 1)],
                gs_mean[i:(i + 1)],
                origi_opa[i:(i + 1)],
                u[i:(i + 1)],
                v[i:(i + 1)],
                opacities[i:(i + 1)],
                scales[i:(i + 1)],
                rots[i:(i + 1)])

            # semanticc[0]: semantic per voxel
            # semanticc[1]: occupancy probability per voxel
            sem = semantic[0][:, :-1] * semantic[1].unsqueeze(-1)  # (Dx*Dy*Dz, 17)
            # empty = 1 - occupancy
            geo = 1 - semantic[1].unsqueeze(-1)  # (Dx*Dy*Dz, 1),  empty_prop
            geosem = torch.cat([sem, geo], dim=-1)  # (Dx*Dy*Dz, 18), 18: (cls0, cls1, ..., empty)
            # voxel grid
            geosem = geosem.reshape(self.voxel_num[0], self.voxel_num[1], self.voxel_num[2], -1)

            semantics.append(geosem)
        occ_pred = torch.stack(semantics, dim=0)  # (B, Dx*Dy*Dz, 18)

        return occ_pred

    # ce + lovasz
    def loss_single(self,
                    pred_occ,
                    voxel_semantics,
                    ):
        """
        Args:
            cls_scores: (B, Dx, Dy, Dz, n_cls)
            voxel_semantics: (B, Dx=200, Dy=200, Dz=16)
        """
        voxel_semantics = voxel_semantics.long()  # (B, Dx, Dy, Dz)
        preds = pred_occ.permute(0, 4, 1, 2, 3).contiguous()  # (B, n_cls, Dx, Dy, Dz)
        preds = torch.clamp(preds, 1e-6, 1. - 1e-6)

        num_total_samples = 0
        for i in range(self.num_classes + 1):
            if i == self.ignore_label:  # 跳过忽略的类别
                continue
            num_total_samples += (voxel_semantics == i).sum() * self.cls_weights[i]
        loss_occ = self.loss_occ(
            preds,
            voxel_semantics,
            avg_factor=num_total_samples
        )

        loss_voxel_lovasz = lovasz_softmax(preds, voxel_semantics, ignore=self.ignore_label)

        return loss_occ, loss_voxel_lovasz

    # init query points supervision
    # point matching loss
    def loss_pts_single(self,
                        reference_points,
                        gt_points_list,
                        ):
        """
        Args:
            reference_points: (B, N_q, 3)
            gt_points_list: List[(N_occ0, 3), (N_occ1, 3), ...]
        """
        num_imgs = reference_points.size(0)
        reference_points = reference_points.reshape(num_imgs, -1, 3).contiguous()     # (B, N_q, 3)
        reference_points_list = [reference_points[i] for i in range(num_imgs)]   # List[(Q, 3), (Q, 3), ...]

        (gt_paired_pts, pred_paired_pts) = multi_apply(
            self._get_paired_pts, reference_points_list, gt_points_list)

        gt_pts = torch.cat(gt_points_list)  # (N_gt=N_occ0+N_occ1+..., 3)
        gt_paired_pts = torch.cat(gt_paired_pts)  # (N_gt=N_occ0+N_occ1+..., )
        pred_pts = torch.cat(reference_points_list)  # (N_pred=B*Q, 3)
        pred_paired_pts = torch.cat(pred_paired_pts)  # (N_pred=B*Q, 3)
        # calculate loss pts
        loss_pts = pred_pts.new_tensor(0)
        loss_pts += self.loss_pts(gt_pts,
                                  gt_paired_pts,
                                  avg_factor=gt_pts.shape[0]
                                  )

        loss_pts += self.loss_pts(pred_pts,
                                  pred_paired_pts,
                                  avg_factor=pred_pts.shape[0])
        return (loss_pts, )

    # total loss
    @force_fp32(apply_to=('preds_dicts'))
    def loss(self, voxel_semantics, mask_camera, preds_dicts):
        """
        Args:
            voxel_semantics: (B, Dx=200, Dy=200, Dz=16)
            mask_camera:
            preds_dicts: dict{
                'init_points': (B, N_query, 1, 3),
                'cls_scores': List[(B, N_query, n_cls), (B, N_query, n_cls), ...]
                'refine_sqs': List[(B, N_query, n_refine_1, 13), (B, N_query, n_refine_2, 13), ...]
                'all_pred_occ_list': List[(B, Dx, Dy, Dz, 18), (B, Dx, Dy, Dz, 18), ...]
            }
        """
        all_pred_occ_list = preds_dicts['all_pred_occ_list']  # List[(B, Dx, Dy, Dz, 18), (B, Dx, Dy, Dz, 18), ...]

        num_dec_layers = len(all_pred_occ_list)
        voxel_semantics_list = [voxel_semantics for _ in range(num_dec_layers)]

        losses_occ, losses_voxel_lovasz = multi_apply(
            self.loss_single,
            all_pred_occ_list,  # List[(B, Dx, Dy, Dz, 18), (B, Dx, Dy, Dz, 18), ...]
            voxel_semantics_list,  # List[(B, Dx=200, Dy=200, Dz=16), (B, Dx=200, Dy=200, Dz=16), ...]
        )

        loss_dict = dict()

        # loss from the last decoder layer
        loss_dict['loss_occ'] = losses_occ[-1]
        loss_dict['loss_voxel_lovasz'] = losses_voxel_lovasz[-1]

        # loss from other decoder layers
        num_dec_layer = 0
        for loss_occ_i, loss_voxel_lovasz_i in zip(losses_occ[:-1], losses_voxel_lovasz[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_occ'] = loss_occ_i
            loss_dict[f'd{num_dec_layer}.loss_voxel_lovasz'] = loss_voxel_lovasz_i
            num_dec_layer += 1

        # gt_points_list: List[(N_occ0, 3), (N_occ1, 3), ...]
        # gt_labels_list: List[(N_occ0,), (N_occ1,), ...]
        gt_points_list, gt_labels_list = \
            self.get_sparse_voxels(voxel_semantics)
        init_points = preds_dicts['init_points']  # (B, Q, 3)
        init_points = decode_points(init_points, self.pc_range)  # (B, Q, 3)
        init_loss_pts = self.loss_pts_single(init_points, gt_points_list)[0]
        loss_dict['init_loss_pts'] = init_loss_pts

        return loss_dict

    # nearest point between predicted points and gt points, for point matching loss
    def _get_paired_pts(self, pts, gt_points):
        """
        :param pts: (Q, 3）
        :param gt_points: (N_gt, 3)
        :return:
        """
        gt_paired_idx = knn(1, pts[None, ...], gt_points[None, ...])  # (1, 1, N_gt)
        gt_paired_idx = gt_paired_idx.permute(0, 2, 1).reshape(-1).long()  # (N_gt, )
        pred_paired_idx = knn(1, gt_points[None, ...], pts[None, ...])  # (1, 1, N_pred)
        pred_paired_idx = pred_paired_idx.permute(0, 2, 1).reshape(-1).long()  # (N_pred, )
        gt_paired_pts = pts[gt_paired_idx]  # (N_gt, 3)
        pred_paired_pts = gt_points[pred_paired_idx]  # (N_pred, 3)

        # empty_dist_thr = 2.0
        # empty_weights = 5.0
        # gt_pts_weights = pts.new_ones(gt_paired_pts.shape[0])  # (N_gt, )
        # dist = torch.norm(gt_points - gt_paired_pts, dim=-1)  # (N_gt, )
        # mask = (dist > empty_dist_thr)
        # gt_pts_weights[mask] = empty_weights

        return gt_paired_pts, pred_paired_pts

    # exclude empty and ignore voxels
    def get_sparse_voxels(self, voxel_semantics):
        """
        Args:
            voxel_semantics: (B, Dx, Dy, Dz)
        Returns:
            gt_points: List[(N_occ0, 3), (N_occ1, 3), ...]
            gt_labels: List[(N_occ0, ), (N_occ1, ), ...]
        """
        coors = self.gt_xyz
        voxel_semantics = voxel_semantics.long()

        gt_points, gt_masks, gt_labels = [], [], []
        for i in range(len(voxel_semantics)):
            mask = (voxel_semantics[i] != self.empty_label) & (voxel_semantics[i] != self.ignore_label)  # (Dx, Dy, Dz)
            gt_points.append(coors[mask])  # (N_occ, 3)
            gt_labels.append(voxel_semantics[i][mask])  # (N_occ, )

        return gt_points, gt_labels

    # inference output
    def get_occ(self, pred_dicts, img_metas, rescale=False):
        occ_pred = pred_dicts['all_pred_occ_list'][-1]

        if self.score_thres is None:
            occ_res = occ_pred.argmax(-1).to(torch.uint8)      # (B, Dx, Dy, Dz)
        else:
            fg_prob = occ_pred[..., :-1]  # (B, Dx, Dy, Dz, 17)
            score, occ_res = fg_prob.max(dim=-1)  # (B, Dx, Dy, Dz)
            score_mask = score < self.score_thres
            occ_res = occ_res.to(torch.uint8)
            occ_res[score_mask] = 17

        return list(occ_res)

# modulated layer norm
class MLN(nn.Module):
    '''
    Args:
        c_dim (int): dimension of latent code c
        f_dim (int): feature dimension
    '''

    def __init__(self, c_dim, f_dim=256, use_ln=True):
        super().__init__()
        self.c_dim = c_dim
        self.f_dim = f_dim
        self.use_ln = use_ln

        self.reduce = nn.Sequential(
            nn.Linear(c_dim, f_dim),
            nn.ReLU(),
        )
        self.gamma = nn.Linear(f_dim, f_dim)
        self.beta = nn.Linear(f_dim, f_dim)
        if self.use_ln:
            self.ln = nn.LayerNorm(f_dim, elementwise_affine=False)
        self.init_weight()

    def init_weight(self):
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x, c):
        if self.use_ln:
            x = self.ln(x)
        c = self.reduce(c)
        gamma = self.gamma(c)
        beta = self.beta(c)
        # change feature x according to conditional info c
        # gamma: scale, beta: shift
        out = gamma * x + beta

        return out


@HEADS.register_module()
class PaDOHead(_PaDOOccupancyHead):
    """Final PaDO head with occupancy, detection, and fixed occ-det alignment."""

    def __init__(self,
                 det_num_classes,
                 num_det_query,
                 bbox_coder,
                 det_assigner,
                 loss_det_cls,
                 loss_det_bbox,
                 det_pc_range=None,
                 det_class_names=None,
                 det_scale_range=None,
                 det_scale_init_range=None,
                 det_num_propagated=None,
                 det_size_min=None,
                 det_size_prior=None,
                 det_size_max=None,
                 sync_cls_avg_factor=True,
                 code_weights=None,
                 loss_panoptic=None,
                 panoptic_thing_class_ids=(2, 3, 4, 5, 6, 7, 9, 10),
                 panoptic_max_voxels=65536,
                 panoptic_loss_layers=(-1,),
                 panoptic_mask_logit_scale=10.0,
                 **kwargs):
        blocked = sorted(key for key in ('align_loss', 'use_occ_det_align_loss') if key in kwargs)
        if blocked:
            raise TypeError(f'PaDOHead got unsupported config keys: {blocked}')

        align_loss = PADO_ALIGN_LOSS.copy()
        use_occ_det_align_loss = True

        self.det_num_classes = det_num_classes
        self.num_det_query = num_det_query
        if det_pc_range is None:
            det_pc_range = bbox_coder.get('pc_range', kwargs.get('pc_range'))
        if det_pc_range is None:
            raise ValueError('det_pc_range must be provided or inferable from bbox_coder.pc_range.')
        self._det_pc_range_cfg = det_pc_range
        if kwargs.get('transformer') is not None:
            kwargs['transformer'] = kwargs['transformer'].copy()
            kwargs['transformer'].setdefault('det_pc_range', det_pc_range)
        bbox_coder = bbox_coder.copy()
        bbox_coder['pc_range'] = det_pc_range
        det_assigner = det_assigner.copy()
        det_assigner['pc_range'] = det_pc_range

        self.det_class_names = list(det_class_names) if det_class_names is not None else None
        self.panoptic_thing_class_ids = tuple(panoptic_thing_class_ids)
        self.panoptic_max_voxels = panoptic_max_voxels
        self.panoptic_loss_layers = tuple(panoptic_loss_layers)
        self.panoptic_mask_logit_scale = panoptic_mask_logit_scale
        self.det_scale_range = det_scale_range
        self.det_scale_init_range = det_scale_init_range
        self.sync_cls_avg_factor = sync_cls_avg_factor
        self.bg_cls_weight = 0
        if code_weights is None:
            code_weights = [1.0] * 8 + [0.2, 0.2]
        self.code_weights = torch.tensor(code_weights, requires_grad=False)

        if self.det_scale_init_range is not None and self.det_scale_range is None:
            raise ValueError('det_scale_init_range requires det_scale_range to be set.')
        if self.det_scale_range is not None:
            if len(self.det_scale_range) != 2:
                raise ValueError(f'det_scale_range must have 2 elements, but got {self.det_scale_range}.')
            scale_min, scale_max = map(float, self.det_scale_range)
            if scale_min <= 0.0 or scale_max <= scale_min:
                raise ValueError(
                    f'det_scale_range must satisfy 0 < min < max, but got [{scale_min}, {scale_max}].'
                )
            self.det_scale_range = [scale_min, scale_max]

            if self.det_scale_init_range is None:
                init_scale_min, init_scale_max = scale_min, scale_max
            else:
                if len(self.det_scale_init_range) != 2:
                    raise ValueError(
                        f'det_scale_init_range must have 2 elements, but got {self.det_scale_init_range}.'
                    )
                init_scale_min, init_scale_max = map(float, self.det_scale_init_range)
                if init_scale_min <= 0.0 or init_scale_max <= init_scale_min:
                    raise ValueError(
                        'det_scale_init_range must satisfy '
                        f'0 < min < max, but got [{init_scale_min}, {init_scale_max}].'
                    )
                if init_scale_min < scale_min or init_scale_max > scale_max:
                    raise ValueError(
                        'det_scale_init_range must lie within det_scale_range, but got '
                        f'init_range=[{init_scale_min}, {init_scale_max}] and '
                        f'det_scale_range=[{scale_min}, {scale_max}].'
                    )
            self.det_scale_init_range = [init_scale_min, init_scale_max]

        if det_size_min is None:
            det_size_min = [[0.3, 0.3, 0.8] for _ in range(det_num_classes)]
        if det_size_prior is None:
            det_size_prior = [[4.0, 1.8, 1.7] for _ in range(det_num_classes)]
        if det_size_max is None:
            det_size_max = [[15.0, 4.0, 5.0] for _ in range(det_num_classes)]

        self._det_size_min_init = torch.tensor(det_size_min, dtype=torch.float)
        self._det_size_prior_init = torch.tensor(det_size_prior, dtype=torch.float)
        self._det_size_max_init = torch.tensor(det_size_max, dtype=torch.float)

        super().__init__(**kwargs)
        det_prop_ratio = float(self.num_propagated) / max(1, self.num_query)
        det_topk_ratio = float(self.topk_proposals) / max(1, self.num_query)
        det_num_propagated = (
            int(round(self.num_det_query * det_prop_ratio))
            if det_num_propagated is None else int(det_num_propagated)
        )
        self.det_num_propagated = min(
            max(det_num_propagated, 0),
            max(self.num_det_query - 1, 0),
        )
        self.det_topk_proposals = min(
            max(1, int(round(self.num_det_query * det_topk_ratio))),
            self.num_det_query,
        )

        self.det_bbox_coder = build_bbox_coder(bbox_coder)
        self.det_assigner = build_assigner(det_assigner)
        self.det_sampler = build_sampler(dict(type='PseudoSampler'), context=self)
        self.loss_det_cls = build_loss(loss_det_cls)
        self.loss_det_bbox = build_loss(loss_det_bbox)
        self.loss_panoptic = build_loss(loss_panoptic) if loss_panoptic is not None else None
        self.use_occ_det_align_loss = use_occ_det_align_loss
        if self.use_occ_det_align_loss and align_loss is not None:
            align_loss = align_loss.copy()
            align_loss.setdefault('embed_dims', self.embed_dims)
            self.align_loss = build_loss(align_loss)
        else:
            self.align_loss = None
        self.panoptic_occ_to_det_class = self._build_panoptic_occ_to_det_class()
        self.code_weights = nn.Parameter(self.code_weights, requires_grad=False)
        self.register_buffer('det_pc_range', self.pc_range.new_tensor(det_pc_range))
        self.register_buffer('det_size_min', self._det_size_min_init.clone())
        self.register_buffer('det_size_prior', self._det_size_prior_init.clone())
        self.register_buffer('det_size_max', self._det_size_max_init.clone())

    def _build_panoptic_occ_to_det_class(self):
        occ_class_names = [
            'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
            'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
            'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
            'vegetation', 'free'
        ]
        det_class_names = self.det_class_names
        if det_class_names is None:
            det_class_names = [
                'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
            ]
        mapping = {}
        for occ_class_id in self.panoptic_thing_class_ids:
            class_name = occ_class_names[occ_class_id]
            if class_name in det_class_names:
                mapping[int(occ_class_id)] = int(det_class_names.index(class_name))
        return mapping

    @staticmethod
    def _inverse_sigmoid(x):
        x = x.clamp(min=1e-4, max=1 - 1e-4)
        return torch.log(x / (1 - x))

    def _init_layers(self):
        _PaDOOccupancyHead._init_layers(self)
        # MLN 156 -> 180 for det, vel + timestamp + ego pose MLN, streampetr style
        if self.with_ego_pos:
            self.det_ego_pose_memory = MLN(180)
        self.det_init_anchors = nn.Embedding(self.num_det_query, 10)
        with torch.no_grad():
            self.det_init_anchors.weight.zero_()
            det_pc_range = self.pc_range.new_tensor(self._det_pc_range_cfg)
            center_unit = torch.rand(self.num_det_query, 3, device=self.det_init_anchors.weight.device)
            center_world = center_unit * (det_pc_range[3:6] - det_pc_range[0:3]) + det_pc_range[0:3]
            self.det_init_anchors.weight[:, :3].copy_(center_world)
            if self.det_scale_range is not None:
                det_scale_fraction = self._sample_det_scale_fraction(
                    self.num_det_query,
                    device=self.det_init_anchors.weight.device,
                    dtype=self.det_init_anchors.weight.dtype,
                )
                self.det_init_anchors.weight[:, 3:6].copy_(self._inverse_sigmoid(det_scale_fraction))
            else:
                global_size_prior = self._det_size_prior_init.mean(dim=0, keepdim=True)
                global_size_min = self._det_size_min_init.min(dim=0).values
                global_size_max = self._det_size_max_init.max(dim=0).values
                det_init_sizes = global_size_prior.repeat(self.num_det_query, 1)
                noise = 0.05 * torch.randn_like(det_init_sizes) * global_size_prior
                det_init_sizes.add_(noise)
                det_init_sizes.clamp_(min=global_size_min, max=global_size_max)
                self.det_init_anchors.weight[:, 3:6].copy_(det_init_sizes.log())
            self.det_init_anchors.weight[:, 6].zero_()
            self.det_init_anchors.weight[:, 7].fill_(1.0)
            self.det_init_anchors.weight[:, 8:10].zero_()

    def _sample_det_scale_fraction(self, num_det_query, device=None, dtype=torch.float32):
        if self.det_scale_range is None:
            raise ValueError('det_scale_range must be provided when sampling det scale fractions.')

        scale_min, scale_max = self.det_scale_range
        if self.det_scale_init_range is None:
            return torch.full((num_det_query, 3), 0.5, device=device, dtype=dtype)

        init_scale_min, init_scale_max = self.det_scale_init_range
        if np.isclose(init_scale_min, scale_min) and np.isclose(init_scale_max, scale_max):
            det_scale_fraction = torch.rand(num_det_query, 3, device=device, dtype=dtype)
        else:
            log_init_min = float(np.log(init_scale_min))
            log_init_max = float(np.log(init_scale_max))
            det_scale_abs = torch.rand(num_det_query, 3, device=device, dtype=dtype)
            det_scale_abs = torch.exp(det_scale_abs * (log_init_max - log_init_min) + log_init_min)
            det_scale_fraction = (det_scale_abs - scale_min) / max(scale_max - scale_min, 1e-6)
        return det_scale_fraction.clamp(min=1e-4, max=1 - 1e-4)

    def reset_memory(self):
        _PaDOOccupancyHead.reset_memory(self)
        self.det_memory_embedding = None
        self.det_memory_anchor = None
        self.det_memory_timestamp = None
        self.det_memory_egopose = None
        self.det_memory_mask = None
        self.token_memory = None

    def pre_update_memory(self, data):
        _PaDOOccupancyHead.pre_update_memory(self, data)

        # pre update det
        # occ: center point to memory
        # det: anchor (center + size + rot) to memory
        x = data['prev_exists']
        B = x.size(0)
        if self.det_memory_embedding is None or self.det_memory_embedding.size(0) != B:
            self.det_memory_embedding = x.new_zeros(B, self.memory_len, self.embed_dims).float()
            self.det_memory_anchor = x.new_zeros(B, self.memory_len, 10).float()
            self.det_memory_timestamp = x.new_zeros(B, self.memory_len, 1).float()
            self.det_memory_egopose = x.new_zeros(B, self.memory_len, 4, 4).float()
            self.det_memory_mask = x.new_zeros(B, self.memory_len).int()
            self.token_memory = None
            return

        self.det_memory_timestamp += data['timestamp'].unsqueeze(-1).unsqueeze(-1)
        self.det_memory_egopose = data['ego_pose_inv'].unsqueeze(1) @ self.det_memory_egopose
        self.det_memory_anchor = self._transform_det_anchor(self.det_memory_anchor, data['ego_pose_inv'])

        self.det_memory_timestamp = memory_refresh(self.det_memory_timestamp[:, :self.memory_len], x)
        self.det_memory_anchor = memory_refresh(self.det_memory_anchor[:, :self.memory_len], x)
        self.det_memory_embedding = memory_refresh(self.det_memory_embedding[:, :self.memory_len], x)
        self.det_memory_egopose = memory_refresh(self.det_memory_egopose[:, :self.memory_len], x)
        self.det_memory_mask = memory_refresh(self.det_memory_mask[:, :self.memory_len], x)

    def _transform_det_anchor(self, det_anchor, ego_pose):
        transformed_anchor = det_anchor.clone()
        transformed_anchor[..., :3], _ = transform_reference_points(
            transformed_anchor[..., :3],
            ego_pose,
            reverse=False,
        )
        return transformed_anchor

    # propagate center, size, and rot
    def det_temporal_alignment(self, query_feat, query_anchor, data):
        B = query_feat.size(0)
        temp_memory = self.det_memory_embedding
        memory_mask = self.det_memory_mask
        temp_anchor = self.det_memory_anchor
        rec_ego_pose = torch.eye(
            4,
            device=query_feat.device,
        ).unsqueeze(0).unsqueeze(0).repeat(B, query_feat.size(1), 1, 1)

        if self.with_ego_pos:
            rec_ego_motion = torch.cat(
                [torch.zeros_like(query_anchor[..., :3]), rec_ego_pose[..., :3, :].flatten(-2)],
                dim=-1,
            )
            rec_ego_motion = self.nerf_encoder(rec_ego_motion)
            query_feat = self.det_ego_pose_memory(query_feat, rec_ego_motion)

            # vel + timestamp + ego pose, streampert style
            memory_ego_motion = torch.cat(
                [
                    temp_anchor[..., 8:10],
                    self.det_memory_timestamp.float(),
                    self.det_memory_egopose[..., :3, :].flatten(-2),
                ],
                dim=-1,
            )
            memory_ego_motion = self.nerf_encoder(memory_ego_motion)
            temp_memory = self.det_ego_pose_memory(temp_memory, memory_ego_motion)

        if self.prop_query:
            query_feat, query_anchor = self._prop_det_queries(
                query_feat,
                query_anchor,
                temp_memory,
                temp_anchor,
                data,
            )
            temp_memory = temp_memory[:, self.det_num_propagated:]
            memory_mask = memory_mask[:, self.det_num_propagated:]

        return query_feat, query_anchor, rec_ego_pose

    def _prop_det_queries(self,
                          query_feat,
                          query_anchor,
                          temp_memory,
                          temp_anchor,
                          data):
        B, Q, C = query_feat.shape
        num_prop = min(self.det_num_propagated, temp_memory.size(1), Q)
        if num_prop <= 0:
            return query_feat, query_anchor

        num_keep = Q - num_prop
        prev_exists = data['prev_exists'].view(B, 1, 1).bool()

        prop_feat = temp_memory[:, :num_prop]       # [B, num_prop, C]
        prop_anchor = temp_anchor[:, :num_prop]     # [B, num_prop, 10]

        # keep propagated queries and sample fresh queries far from them
        # det query xyz are already world coordinates 
        if num_keep > 0:
            diff = prop_anchor[:, :, None, :3] - query_anchor[:, None, :, :3]
            dist2 = (diff ** 2).sum(-1)
            min_dist2 = dist2.min(dim=1).values
            far_mask = min_dist2 > 1.0

            rand = torch.rand_like(far_mask.float())
            score = rand.masked_fill(~far_mask, -1e8)
            _, idx = score.topk(num_keep, dim=1)

            idx_feat = idx[..., None].expand(-1, -1, C)
            idx_anchor = idx[..., None].expand(-1, -1, query_anchor.size(-1))

            selected_feat = query_feat.gather(1, idx_feat)
            selected_anchor = query_anchor.gather(1, idx_anchor)

            merged_feat = torch.cat([prop_feat, selected_feat], dim=1)
            merged_anchor = torch.cat([prop_anchor, selected_anchor], dim=1)
        else:
            merged_feat = prop_feat
            merged_anchor = prop_anchor

        new_query_feat = torch.where(prev_exists, merged_feat, query_feat)
        new_query_anchor = torch.where(prev_exists, merged_anchor, query_anchor)
        return new_query_feat, new_query_anchor

    def post_update_det_memory(self,
                               data,
                               rec_ego_pose,
                               all_det_query_feats,
                               all_det_cls_scores,
                               all_det_query_anchors,
                               all_det_bbox_preds):
        del all_det_bbox_preds
        det_query_feat = all_det_query_feats[-1]
        det_cls_score = all_det_cls_scores[-1]
        det_query_anchor = all_det_query_anchors[-1]

        rec_anchor = det_query_anchor
        rec_memory = det_query_feat
        rec_timestamp = torch.zeros_like(rec_memory[..., 0:1], dtype=torch.float64)
        mem_mask = torch.ones_like(rec_memory[..., 0], dtype=torch.int)

        rec_score = det_cls_score.sigmoid().max(dim=-1, keepdim=True).values
        num_keep = min(self.det_topk_proposals, rec_memory.size(1), self.memory_len)
        _, topk_indexes = torch.topk(rec_score, num_keep, dim=1)

        rec_timestamp = topk_gather(rec_timestamp, topk_indexes)
        rec_anchor = topk_gather(rec_anchor, topk_indexes).detach()
        rec_memory = topk_gather(rec_memory, topk_indexes).detach()
        rec_ego_pose = topk_gather(rec_ego_pose, topk_indexes)
        mem_mask = topk_gather(mem_mask.unsqueeze(-1), topk_indexes).squeeze(-1)

        self.det_memory_embedding = torch.cat([rec_memory, self.det_memory_embedding], dim=1)
        self.det_memory_timestamp = torch.cat([rec_timestamp, self.det_memory_timestamp], dim=1)
        self.det_memory_egopose = torch.cat([rec_ego_pose, self.det_memory_egopose], dim=1)
        self.det_memory_anchor = torch.cat([rec_anchor, self.det_memory_anchor], dim=1)
        self.det_memory_anchor = self._transform_det_anchor(self.det_memory_anchor, data['ego_pose'])
        self.det_memory_mask = torch.cat([mem_mask, self.det_memory_mask], dim=1)

        self.det_memory_timestamp -= data['timestamp'].unsqueeze(-1).unsqueeze(-1)
        self.det_memory_egopose = data['ego_pose'].unsqueeze(1) @ self.det_memory_egopose

    def forward(self, img_metas, **data):
        if self.temp_fusion:
            self.pre_update_memory(data)

        mlvl_feats = data['img_feats']
        B = mlvl_feats[0].shape[0]

        # init occ query
        init_points = self.init_points.weight[None, :, :].repeat(B, 1, 1)
        query_feat = init_points.new_zeros(B, self.num_query, self.embed_dims)

        # init det query
        det_init_anchor = self.det_init_anchors.weight[None, :, :].repeat(B, 1, 1)
        det_query_feat = det_init_anchor.new_zeros(B, self.num_det_query, self.embed_dims)

        if self.temp_fusion:
            query_feat, reference_points, temp_memory, temp_reference_point, memory_mask, rec_ego_pose = \
                self.temporal_alignment(query_feat, init_points, data)
            det_query_feat, det_init_anchor, det_rec_ego_pose = self.det_temporal_alignment(
                det_query_feat,
                det_init_anchor,
                data,
            )
            # after alignment occ: query feature and center point, det: query feature and anchor (center + size + rot)
        else:
            reference_points = init_points
            temp_memory = None
            temp_reference_point = None
            memory_mask = None
            rec_ego_pose = None
            det_rec_ego_pose = None

        prev_tokens = self.token_memory
        prev_exists = data['prev_exists']

        (occ_query_feats, cls_scores, refine_sqs, det_query_feats,
         det_cls_scores, det_query_anchors, det_bbox_preds, tokens) = self.transformer(
            query_feat,
            reference_points.unsqueeze(dim=2),
            temp_memory,
            temp_reference_point,
            memory_mask,
            mlvl_feats,
            data,
            img_metas=img_metas,
            det_query_feat=det_query_feat,
            det_query_anchors=det_init_anchor,
            prev_tokens=prev_tokens,
            prev_exists=prev_exists,
        )

        pred_occ_list = []
        all_sqs = []
        for i in range(len(refine_sqs)):
            if (not self.training) and i < (len(refine_sqs) - 1):
                continue

            sq_mean = decode_points(refine_sqs[i][..., 0:3], self.pc_range)
            sq_scales = safe_sigmoid(refine_sqs[i][..., 3:6])
            sq_scales = self.scale_range[0] + (self.scale_range[1] - self.scale_range[0]) * sq_scales
            rot = refine_sqs[i][..., 6:10]
            opa = safe_sigmoid(refine_sqs[i][..., 10:11])
            uv = safe_sigmoid(refine_sqs[i][..., 11:13])
            u = self.u_range[0] + (self.u_range[1] - self.u_range[0]) * uv[..., :1]
            v = self.v_range[0] + (self.v_range[1] - self.v_range[0]) * uv[..., 1:]
            sqs = torch.cat([sq_mean, sq_scales, rot, opa, u, v], dim=-1)
            occ_pred = self.sq2occ(cls_scores[i], sqs)
            all_sqs.append(sqs)
            pred_occ_list.append(occ_pred)

        if self.temp_fusion:
            self.post_update_memory(data, rec_ego_pose, occ_query_feats, cls_scores, refine_sqs)
            self.post_update_det_memory(
                data,
                det_rec_ego_pose,
                det_query_feats,
                det_cls_scores,
                det_query_anchors,
                det_bbox_preds,
            )

            self.token_memory = tokens.detach() if tokens is not None else None

        return dict(
            init_points=init_points,
            det_init_points=det_init_anchor[..., :3],
            det_init_sizes=det_init_anchor[..., 3:6],
            det_init_anchors=det_init_anchor,
            all_cls_scores=cls_scores,
            all_refine_sqs=refine_sqs,
            all_sqs=all_sqs,
            all_pred_occ_list=pred_occ_list,
            all_occ_query_feats=occ_query_feats,
            all_det_query_feats=det_query_feats,
            all_det_cls_scores=det_cls_scores,
            all_det_query_sizes=[anchor[..., 3:6] for anchor in det_query_anchors],
            all_det_query_anchors=det_query_anchors,
            all_det_bbox_preds=det_bbox_preds,
        )

    @force_fp32(apply_to=('preds_dicts',))
    def loss(self,
             voxel_semantics,
             mask_camera,
             preds_dicts,
             gt_bboxes_3d=None,
             gt_labels_3d=None,
             voxel_instances=None,
             voxel_thing_instances=None,
             instance_class_ids=None,
             img_metas=None):
        del img_metas
        loss_dict = _PaDOOccupancyHead.loss(self, voxel_semantics, mask_camera, preds_dicts)
        if gt_bboxes_3d is not None and gt_labels_3d is not None:
            loss_dict.update(self.loss_det(gt_bboxes_3d, gt_labels_3d, preds_dicts))
            det_init_points = preds_dicts.get('det_init_points', None)
            if det_init_points is not None:
                gt_center_list = [gt_bboxes.gravity_center.to(det_init_points.device) for gt_bboxes in gt_bboxes_3d]
                valid_indices = [i for i, gt_centers in enumerate(gt_center_list) if gt_centers.numel() > 0]
                if valid_indices:
                    init_det_loss_pts = self.loss_pts_single(
                        det_init_points[valid_indices],
                        [gt_center_list[i] for i in valid_indices],
                    )[0]
                else:
                    init_det_loss_pts = det_init_points.sum() * 0.0
                loss_dict['init_det_loss_pts'] = init_det_loss_pts
            if self.use_occ_det_align_loss and self.align_loss is not None:
                loss_dict.update(self.align_loss(
                    preds_dicts,
                    gt_bboxes_3d,
                    gt_labels_3d,
                    det_assigner=self.det_assigner,
                    det_sampler=self.det_sampler,
                ))
        if self.loss_panoptic is not None:
            panoptic_losses = self.loss_panoptic_occ(
                voxel_semantics=voxel_semantics,
                mask_camera=mask_camera,
                preds_dicts=preds_dicts,
                voxel_instances=voxel_thing_instances
                if voxel_thing_instances is not None else voxel_instances,
                instance_class_ids=instance_class_ids,
            )
            loss_dict.update(panoptic_losses)
        return loss_dict

    def _get_instance_class_ids(self, instance_class_ids, batch_idx):
        if isinstance(instance_class_ids, (list, tuple)):
            return instance_class_ids[batch_idx]
        if instance_class_ids.dim() == 1:
            return instance_class_ids
        return instance_class_ids[batch_idx]

    def _sample_panoptic_voxels(self,
                                voxel_instances,
                                voxel_semantics,
                                mask_camera,
                                batch_idx):
        flat_instances = voxel_instances[batch_idx].reshape(-1).long()
        flat_semantics = voxel_semantics[batch_idx].reshape(-1).long()

        valid_mask = flat_semantics != self.ignore_label
        if mask_camera is not None:
            valid_mask = valid_mask & mask_camera[batch_idx].reshape(-1).bool()

        positive_mask = (flat_instances > 0) & valid_mask
        positive_indices = positive_mask.nonzero(as_tuple=False).reshape(-1)
        negative_indices = (valid_mask & ~positive_mask).nonzero(as_tuple=False).reshape(-1)

        max_voxels = int(self.panoptic_max_voxels) if self.panoptic_max_voxels else 0
        if max_voxels <= 0:
            return valid_mask.nonzero(as_tuple=False).reshape(-1)

        if positive_indices.numel() >= max_voxels:
            perm = torch.randperm(positive_indices.numel(), device=positive_indices.device)
            return positive_indices[perm[:max_voxels]]

        num_negative = min(max_voxels - positive_indices.numel(), negative_indices.numel())
        if num_negative > 0:
            perm = torch.randperm(negative_indices.numel(), device=negative_indices.device)
            sampled = torch.cat([positive_indices, negative_indices[perm[:num_negative]]], dim=0)
        else:
            sampled = positive_indices

        if sampled.numel() == 0:
            return sampled
        perm = torch.randperm(sampled.numel(), device=sampled.device)
        return sampled[perm]

    def _build_panoptic_target_single(self,
                                      selected_instances,
                                      instance_class_ids):
        target_instances = selected_instances.new_full(
            selected_instances.shape, 255, dtype=torch.long)
        target_classes = []

        raw_instance_ids = torch.unique(selected_instances)
        raw_instance_ids = raw_instance_ids[raw_instance_ids > 0]
        for raw_instance_id in raw_instance_ids:
            raw_id_int = int(raw_instance_id.item())
            if raw_id_int >= instance_class_ids.numel():
                continue
            occ_class_id = int(instance_class_ids[raw_id_int].item())
            det_class_id = self.panoptic_occ_to_det_class.get(occ_class_id, None)
            if det_class_id is None:
                continue
            compact_id = len(target_classes)
            target_instances[selected_instances == raw_instance_id] = compact_id
            target_classes.append(det_class_id)

        if target_classes:
            target_classes = selected_instances.new_tensor(target_classes, dtype=torch.long)
        else:
            target_classes = selected_instances.new_empty(0, dtype=torch.long)
        return target_instances, target_classes

    def _bbox_to_mask_logits(self, bbox_preds, points):
        if points.numel() == 0:
            return bbox_preds.new_zeros(bbox_preds.shape[0], 0)

        boxes = denormalize_bbox(bbox_preds, self.det_pc_range)
        centers = boxes[:, 0:3]
        sizes = boxes[:, 3:6].clamp(min=1e-3)
        yaw = boxes[:, 6]

        rel = points.unsqueeze(0) - centers.unsqueeze(1)
        cos_yaw = torch.cos(yaw).unsqueeze(1)
        sin_yaw = torch.sin(yaw).unsqueeze(1)
        local_x = cos_yaw * rel[..., 0] + sin_yaw * rel[..., 1]
        local_y = -sin_yaw * rel[..., 0] + cos_yaw * rel[..., 1]
        local_z = rel[..., 2]

        half_size = sizes.unsqueeze(1) * 0.5
        normalized_dist = torch.stack([
            local_x.abs() / half_size[..., 0].clamp(min=1e-3),
            local_y.abs() / half_size[..., 1].clamp(min=1e-3),
            local_z.abs() / half_size[..., 2].clamp(min=1e-3),
        ], dim=-1)
        margin = 1.0 - normalized_dist.max(dim=-1).values
        logits = margin * float(self.panoptic_mask_logit_scale)
        return logits.clamp(min=-20.0, max=20.0)

    def _resolve_panoptic_loss_layers(self, num_layers):
        layer_indices = []
        for layer_idx in self.panoptic_loss_layers:
            if layer_idx < 0:
                layer_idx = num_layers + layer_idx
            if 0 <= layer_idx < num_layers and layer_idx not in layer_indices:
                layer_indices.append(layer_idx)
        return layer_indices

    @force_fp32(apply_to=('preds_dicts',))
    def loss_panoptic_occ(self,
                          voxel_semantics,
                          mask_camera,
                          preds_dicts,
                          voxel_instances=None,
                          instance_class_ids=None):
        if voxel_instances is None or instance_class_ids is None:
            return {}

        all_det_cls_scores = preds_dicts['all_det_cls_scores']
        all_det_bbox_preds = preds_dicts['all_det_bbox_preds']
        num_layers = len(all_det_cls_scores)
        layer_indices = self._resolve_panoptic_loss_layers(num_layers)
        if not layer_indices:
            return {}

        B = voxel_instances.shape[0]
        flat_points = self.gt_xyz.reshape(-1, 3).to(voxel_instances.device)
        mask_targets = []
        class_targets = []
        sampled_points = []

        for batch_idx in range(B):
            sample_indices = self._sample_panoptic_voxels(
                voxel_instances=voxel_instances,
                voxel_semantics=voxel_semantics,
                mask_camera=mask_camera,
                batch_idx=batch_idx,
            )
            sample_instances = voxel_instances[batch_idx].reshape(-1)[sample_indices].long()
            sample_instance_class_ids = self._get_instance_class_ids(
                instance_class_ids, batch_idx).to(voxel_instances.device).long()
            target_instances, target_classes = self._build_panoptic_target_single(
                sample_instances, sample_instance_class_ids)
            mask_targets.append(target_instances)
            class_targets.append(target_classes)
            sampled_points.append(flat_points[sample_indices])

        loss_dict = {}
        for layer_idx in layer_indices:
            mask_preds = []
            for batch_idx in range(B):
                mask_preds.append(self._bbox_to_mask_logits(
                    all_det_bbox_preds[layer_idx][batch_idx],
                    sampled_points[batch_idx],
                ))

            layer_losses = self.loss_panoptic(
                mask_preds=mask_preds,
                class_preds=all_det_cls_scores[layer_idx],
                mask_gts=mask_targets,
                class_gts=class_targets,
                mask_cameras=None,
            )

            is_last = layer_idx == num_layers - 1
            for loss_name, loss_value in layer_losses.items():
                if is_last:
                    loss_dict[loss_name] = loss_value
                else:
                    loss_dict[f'd{layer_idx}.{loss_name}'] = loss_value
        return loss_dict

    @force_fp32(apply_to=('preds_dicts',))
    def loss_det(self, gt_bboxes_list, gt_labels_list, preds_dicts, gt_bboxes_ignore=None):
        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports gt_bboxes_ignore=None.'

        all_cls_scores = preds_dicts['all_det_cls_scores']
        all_bbox_preds = preds_dicts['all_det_bbox_preds']
        num_dec_layers = len(all_cls_scores)
        device = all_cls_scores[-1].device

        gt_bboxes_list = [
            torch.cat((gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]), dim=1).to(device)
            for gt_bboxes in gt_bboxes_list
        ]
        gt_labels_list = [labels.to(device) for labels in gt_labels_list]
        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        all_gt_bboxes_ignore_list = [gt_bboxes_ignore for _ in range(num_dec_layers)]

        losses_cls, losses_bbox = multi_apply(
            self.loss_det_single,
            all_cls_scores,
            all_bbox_preds,
            all_gt_bboxes_list,
            all_gt_labels_list,
            all_gt_bboxes_ignore_list,
        )

        loss_dict = {
            'loss_det_cls': losses_cls[-1],
            'loss_det_bbox': losses_bbox[-1],
        }
        for i, (loss_cls_i, loss_bbox_i) in enumerate(zip(losses_cls[:-1], losses_bbox[:-1])):
            loss_dict[f'd{i}.loss_det_cls'] = loss_cls_i
            loss_dict[f'd{i}.loss_det_bbox'] = loss_bbox_i
        return loss_dict

    def loss_det_single(self,
                        cls_scores,
                        bbox_preds,
                        gt_bboxes_list,
                        gt_labels_list,
                        gt_bboxes_ignore_list=None):
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        cls_reg_targets = self.get_det_targets(
            cls_scores_list, bbox_preds_list, gt_bboxes_list, gt_labels_list, gt_bboxes_ignore_list)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets

        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        cls_scores = cls_scores.reshape(-1, self.det_num_classes)
        cls_avg_factor = num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(cls_scores.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_det_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.det_pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights
        loss_bbox = self.loss_det_bbox(
            bbox_preds[isnotnan, :10],
            normalized_bbox_targets[isnotnan, :10],
            bbox_weights[isnotnan, :10],
            avg_factor=num_total_pos,
        )

        return torch.nan_to_num(loss_cls), torch.nan_to_num(loss_bbox)

    def get_det_targets(self,
                        cls_scores_list,
                        bbox_preds_list,
                        gt_bboxes_list,
                        gt_labels_list,
                        gt_bboxes_ignore_list=None):
        assert gt_bboxes_ignore_list is None, \
            'Only supports gt_bboxes_ignore=None.'
        num_imgs = len(cls_scores_list)
        gt_bboxes_ignore_list = [gt_bboxes_ignore_list for _ in range(num_imgs)]

        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         pos_inds_list, neg_inds_list) = multi_apply(
            self._get_det_target_single,
            cls_scores_list,
            bbox_preds_list,
            gt_labels_list,
            gt_bboxes_list,
            gt_bboxes_ignore_list,
        )
        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return labels_list, label_weights_list, bbox_targets_list, bbox_weights_list, num_total_pos, num_total_neg

    def _get_det_target_single(self,
                               cls_score,
                               bbox_pred,
                               gt_labels,
                               gt_bboxes,
                               gt_bboxes_ignore=None):
        num_bboxes = bbox_pred.size(0)
        assign_result = self.det_assigner.assign(
            bbox_pred, cls_score, gt_bboxes, gt_labels, gt_bboxes_ignore)
        sampling_result = self.det_sampler.sample(assign_result, bbox_pred, gt_bboxes)
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds

        labels = gt_bboxes.new_full((num_bboxes,), self.det_num_classes, dtype=torch.long)
        label_weights = gt_bboxes.new_ones(num_bboxes)

        code_size = gt_bboxes.size(1)
        bbox_targets = gt_bboxes.new_zeros((num_bboxes, code_size))
        bbox_weights = bbox_pred.new_zeros((num_bboxes, bbox_pred.size(-1)))
        if sampling_result.num_gts > 0:
            labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
            bbox_weights[pos_inds] = 1.0
            bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes
        return labels, label_weights, bbox_targets, bbox_weights, pos_inds, neg_inds

    # vis
    @force_fp32(apply_to=('preds_dicts',))
    def build_det_train_vis(self,
                            preds_dicts,
                            gt_bboxes_3d,
                            gt_labels_3d,
                            layer_idx=-1):
        if gt_bboxes_3d is None or gt_labels_3d is None:
            return None

        all_det_cls_scores = preds_dicts.get('all_det_cls_scores', None)
        all_det_bbox_preds = preds_dicts.get('all_det_bbox_preds', None)
        if not all_det_cls_scores or not all_det_bbox_preds:
            return None

        num_layers = len(all_det_cls_scores)
        if layer_idx < 0:
            layer_idx = num_layers + layer_idx
        layer_idx = max(0, min(layer_idx, num_layers - 1))

        layer_cls_scores = all_det_cls_scores[layer_idx]
        layer_bbox_preds = all_det_bbox_preds[layer_idx]
        summaries = []

        for batch_idx in range(layer_cls_scores.size(0)):
            cls_scores = layer_cls_scores[batch_idx].detach().float()
            bbox_preds = layer_bbox_preds[batch_idx].detach().float()
            gt_bboxes = self.bbox3d_to_det_targets(gt_bboxes_3d[batch_idx]).to(cls_scores.device)
            gt_labels = gt_labels_3d[batch_idx].to(cls_scores.device)
            summary = self._build_det_match_summary(
                cls_scores=cls_scores,
                bbox_preds=bbox_preds,
                gt_bboxes=gt_bboxes,
                gt_labels=gt_labels,
            )
            summary['layer_index'] = int(layer_idx)
            summaries.append(summary)

        return summaries

    def bbox3d_to_det_targets(self, gt_bboxes_3d):
        return torch.cat((gt_bboxes_3d.gravity_center, gt_bboxes_3d.tensor[:, 3:]), dim=1)

    def _build_det_match_summary(self,
                                 cls_scores,
                                 bbox_preds,
                                 gt_bboxes,
                                 gt_labels):
        pred_scores, pred_labels = cls_scores.sigmoid().max(dim=-1)

        assign_result = self.det_assigner.assign(
            bbox_preds,
            cls_scores,
            gt_bboxes,
            gt_labels,
            gt_bboxes_ignore=None,
        )
        sampling_result = self.det_sampler.sample(assign_result, bbox_preds, gt_bboxes)
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds
        pos_gt_inds = sampling_result.pos_assigned_gt_inds

        bbox_preds_world = denormalize_bbox(bbox_preds, self.det_pc_range)
        bbox_preds_loss_space = bbox_preds
        gt_bboxes_world = gt_bboxes
        gt_bboxes_loss_space = normalize_bbox(gt_bboxes, self.det_pc_range)

        pred_scores_np = pred_scores.detach().cpu().numpy()
        pred_labels_np = pred_labels.detach().cpu().numpy().astype(np.int64, copy=False)
        bbox_preds_world_np = bbox_preds_world.detach().cpu().numpy()
        bbox_preds_loss_space_np = bbox_preds_loss_space.detach().cpu().numpy()
        gt_bboxes_world_np = gt_bboxes_world.detach().cpu().numpy()
        gt_bboxes_loss_space_np = gt_bboxes_loss_space.detach().cpu().numpy()
        gt_labels_np = gt_labels.detach().cpu().numpy().astype(np.int64, copy=False)

        matched_pairs = []
        for pred_idx_t, gt_idx_t in zip(pos_inds, pos_gt_inds):
            pred_idx = int(pred_idx_t.item())
            gt_idx = int(gt_idx_t.item())

            pred_norm_row = bbox_preds_loss_space_np[pred_idx]
            gt_norm_row = gt_bboxes_loss_space_np[gt_idx]
            pred_world = bbox_preds_world_np[pred_idx]
            gt_world = gt_bboxes_world_np[gt_idx]

            pair = {
                'query_index': pred_idx,
                'gt_index': gt_idx,
                'pred_label': int(pred_labels_np[pred_idx]),
                'gt_label': int(gt_labels_np[gt_idx]),
                'score': float(pred_scores_np[pred_idx]),
                'center_l1_loss_space': float(np.abs(pred_norm_row[0:3] - gt_norm_row[0:3]).sum()),
                'size_l1_loss_space': float(np.abs(pred_norm_row[3:6] - gt_norm_row[3:6]).sum()),
                'yaw_l1_loss_space': float(np.abs(pred_norm_row[6:8] - gt_norm_row[6:8]).sum()),
                'center_l2_decoded_world': float(np.linalg.norm(pred_world[0:3] - gt_world[0:3])),
                'size_l1_decoded_world': float(np.abs(pred_world[3:6] - gt_world[3:6]).sum()),
                'yaw_abs_error': float(abs(np.arctan2(np.sin(pred_world[6] - gt_world[6]),
                                                       np.cos(pred_world[6] - gt_world[6])))),
            }
            if pred_norm_row.shape[0] >= 10 and gt_norm_row.shape[0] >= 10:
                pair['velo_l1_loss_space'] = float(np.abs(pred_norm_row[8:10] - gt_norm_row[8:10]).sum())
            if pred_world.shape[0] >= 9 and gt_world.shape[0] >= 9:
                pair['velo_l2_decoded_world'] = float(np.linalg.norm(pred_world[7:9] - gt_world[7:9]))
            matched_pairs.append(pair)

        return {
            'pred_scores': pred_scores_np,
            'pred_labels': pred_labels_np,
            'bbox_preds_world': bbox_preds_world_np,
            'bbox_preds_loss_space': bbox_preds_loss_space_np,
            'gt_bboxes_world': gt_bboxes_world_np,
            'gt_bboxes_loss_space': gt_bboxes_loss_space_np,
            'gt_labels': gt_labels_np,
            'matched_query_indices': [int(idx.item()) for idx in pos_inds],
            'matched_pairs': matched_pairs,
            'num_pos': int(pos_inds.numel()),
            'num_neg': int(neg_inds.numel()),
            'num_gt': int(gt_bboxes.size(0)),
            'num_gt_total': int(gt_bboxes.size(0)),
            'num_gt_filtered_out': 0,
            'top_score': float(pred_scores_np.max()) if pred_scores_np.size else 0.0,
        }

    @force_fp32(apply_to=('preds_dicts',))
    def get_det_bboxes(self, preds_dicts, img_metas, rescale=False):
        del rescale
        decoded = self.det_bbox_coder.decode(dict(
            all_cls_scores=preds_dicts['all_det_cls_scores'],
            all_bbox_preds=preds_dicts['all_det_bbox_preds'],
        ))
        ret_list = []
        for i, preds in enumerate(decoded):
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))
            ret_list.append([bboxes, preds['scores'], preds['labels']])
        return ret_list

    get_bboxes = get_det_bboxes
