import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Scale, bias_init_with_prob
from mmcv.cnn.bricks.transformer import FFN, MultiheadAttention
from mmcv.runner import BaseModule, ModuleList
from mmdet.models.utils.builder import TRANSFORMER
from mmdet.models.utils.transformer import inverse_sigmoid

from projects.mmdet3d_plugin.core.bbox.util import decode_points, encode_points
from projects.mmdet3d_plugin.models.utils.misc import DUMP, safe_sigmoid
from projects.mmdet3d_plugin.ops import MSMV_CUDA, msmv_sampling

from .checkpoint import checkpoint as cp


PADO_NUM_TOKENS = 50
PADO_LATEST_FRAME_IDX = 0


def make_sample_points(query_points, offset, pc_range):
    '''
    query_points: [B, Q, P, 3] (x, y, z)
    offset: [B, Q, G, P, 3]
    '''
    xyz = decode_points(query_points, pc_range)  # [B, Q, 3]
    xyz = xyz[..., None, None, :]  # [B, Q, 1, 1, 3]
    sample_xyz = xyz + offset  # [B, Q, G, P, 3]
    return sample_xyz


def sampling_4d(sample_points, mlvl_feats, scale_weights, occ2img, image_h, image_w, num_views=6, eps=1e-5):
    """
    Args:
        sample_points: 3D sampling points in shape [B, Q, T, G, P, 3]
        mlvl_feats: list of multi-scale features from neck, each in shape [B*T*G, C, N, H, W]
        scale_weights: weights for multi-scale aggregation, [B, Q, G, T, P, L]
        occ2img: 4x4 projection matrix in shape [B, TN, 4, 4]
    Symbol meaning:
        B: batch size
        Q: num of queries
        T: num of frames
        G: num of groups (we follow the group sampling mechanism of AdaMixer)
        P: num of sampling points per frame per group
        N: num of views (six for nuScenes)
        L: num of layers of feature pyramid (typically it is 4: C2, C3, C4, C5)
    """

    B, Q, T, G, P, _ = sample_points.shape  # (B, Q, T, G, P, 3)
    N = num_views
    
    sample_points = sample_points.reshape(B, Q, T, G * P, 3)    # (B, Q, T, G*P, 3)

    # get the projection matrix
    occ2img = occ2img[:, :, None, None, :, :]  # (B, T*N, 1, 1, 4, 4)
    occ2img = occ2img.expand(B, T*N, Q, G * P, 4, 4)     # (B, T*N, Q, G*P, 4, 4)
    occ2img = occ2img.reshape(B, T, N, Q, G*P, 4, 4)     # (B, T, N, Q, G*P, 4, 4)

    # expand the points
    ones = torch.ones_like(sample_points[..., :1])
    sample_points = torch.cat([sample_points, ones], dim=-1)  # (B, Q, T, G*P, 4)  4:(x, y, z, 1)
    sample_points = sample_points[:, :, None, ..., None]      # (B, Q, 1, T, G*P, 4, 1)
    sample_points = sample_points.expand(B, Q, N, T, G * P, 4, 1)   # (B, Q, N, T, G*P, 4, 1)
    sample_points = sample_points.transpose(1, 3)   # (B, T, N, Q, G*P, 4, 1)

    # project 3d sampling points to N views
    sample_points_cam = torch.matmul(occ2img, sample_points).squeeze(-1)  # (B, T, N, Q, G*P, 4)

    # homo coord -> pixel coord
    homo = sample_points_cam[..., 2:3]
    homo_nonzero = torch.maximum(homo, torch.zeros_like(homo) + eps)
    sample_points_cam = sample_points_cam[..., 0:2] / homo_nonzero  # (B, T, N, Q, G*P, 2)

    # normalize
    sample_points_cam[..., 0] /= image_w
    sample_points_cam[..., 1] /= image_h

    # check if out of image
    valid_mask = ((homo > eps) \
        & (sample_points_cam[..., 1:2] > 0.0)
        & (sample_points_cam[..., 1:2] < 1.0)
        & (sample_points_cam[..., 0:1] > 0.0)
        & (sample_points_cam[..., 0:1] < 1.0)
    ).squeeze(-1).float()  # (B, T, N, Q, G*P)

    # for visualization only
    # if DUMP.enabled:
    #     torch.save(torch.cat([sample_points_cam, homo_nonzero], dim=-1).cpu(),
    #                '{}/sample_points_cam_stage{}.pth'.format(DUMP.out_dir, DUMP.stage_count))
    #     torch.save(valid_mask.cpu(),
    #                '{}/sample_points_cam_valid_mask_stage{}.pth'.format(DUMP.out_dir, DUMP.stage_count))

    valid_mask = valid_mask.permute(0, 1, 3, 4, 2)  # (B, T, Q, G*P, N)
    sample_points_cam = sample_points_cam.permute(0, 1, 3, 4, 2, 5)  # (B, T, Q, G*P, N, 2)

    # prepare batched indexing
    i_batch = torch.arange(B, dtype=torch.long, device=sample_points.device)
    i_query = torch.arange(Q, dtype=torch.long, device=sample_points.device)
    i_time = torch.arange(T, dtype=torch.long, device=sample_points.device)
    i_point = torch.arange(G * P, dtype=torch.long, device=sample_points.device)
    i_batch = i_batch.view(B, 1, 1, 1, 1).expand(B, T, Q, G * P, 1)
    i_time = i_time.view(1, T, 1, 1, 1).expand(B, T, Q, G * P, 1)
    i_query = i_query.view(1, 1, Q, 1, 1).expand(B, T, Q, G * P, 1)
    i_point = i_point.view(1, 1, 1, G * P, 1).expand(B, T, Q, G * P, 1)
    
    # we only keep at most one valid sampling point, see https://zhuanlan.zhihu.com/p/654821380
    i_view = torch.argmax(valid_mask, dim=-1)[..., None]  # (B, T, Q, G*P, 1)

    # index the only one sampling point and its valid flag
    sample_points_cam = sample_points_cam[i_batch, i_time, i_query, i_point, i_view, :]  # (B, T, Q, G*P, 1, 2)
    valid_mask = valid_mask[i_batch, i_time, i_query, i_point, i_view]  # (B, T, Q, G*P)

    # treat the view index as a new axis for grid_sample and normalize the view index to [0, 1]
    # (B, T, Q, G*P, 1, 3)
    sample_points_cam = torch.cat([sample_points_cam, i_view[..., None].float() / (N - 1)], dim=-1)

    # reorganize the tensor to stack T and G to the batch dim for better parallelism
    sample_points_cam = sample_points_cam.reshape(B, T, Q, G, P, 1, 3)
    sample_points_cam = sample_points_cam.permute(0, 1, 3, 2, 4, 5, 6)
    sample_points_cam = sample_points_cam.reshape(B*T*G, Q, P, 3)     # (B*T*G, Q, P, 3)
    sample_points_cam = sample_points_cam.contiguous()

    # reorganize the tensor to stack T and G to the batch dim for better parallelism
    scale_weights = scale_weights.reshape(B, Q, G, T, P, -1)
    scale_weights = scale_weights.permute(0, 2, 3, 1, 4, 5)
    scale_weights = scale_weights.reshape(B*G*T, Q, P, -1)
    scale_weights = scale_weights.contiguous()       # (B*T*G, Q, P, L)

    # multi-scale multi-view grid sample
    final = msmv_sampling(mlvl_feats, sample_points_cam, scale_weights)     # (B*T*G, Q, C, P)

    # reorganize the sampled features
    C = final.shape[2]
    final = final.reshape(B, T, G, Q, C, P)     # (B*T*G, Q, C, P) --> (B, T, G, Q, C, P)
    final = final.permute(0, 3, 2, 1, 5, 4)     # (B, Q, G, T, P, C)
    final = final.flatten(3, 4)  # (B, Q, G, T, P, C) --> (B, Q, G, T*P, C)

    return final


class PaDOOccSampling(BaseModule):
    """Adaptive Spatio-temporal Sampling"""
    def __init__(self,
                 embed_dims=256,
                 num_frames=4,
                 num_views=6,
                 num_groups=4,
                 num_points=8,
                 num_levels=4,
                 pc_range=[],
                 init_cfg=None):
        super().__init__(init_cfg)

        self.num_frames = num_frames
        self.num_points = num_points
        self.num_views = num_views
        self.num_groups = num_groups
        self.num_levels = num_levels
        self.pc_range = pc_range

        self.sampling_offset = nn.Linear(embed_dims, num_groups * num_points * 3)
        self.scale_weights = nn.Linear(embed_dims, num_groups * num_points * num_levels)

    def init_weights(self):
        bias = self.sampling_offset.bias.data.view(self.num_groups * self.num_points, 3)
        nn.init.zeros_(self.sampling_offset.weight)
        nn.init.uniform_(bias[:, 0:3], -0.5, 0.5)

    def inner_forward(self, query_feat, query_pos, query_points, mlvl_feats, occ2img, img_metas):
        '''
        Args:
            query_feat: (B, N_query, C)
            query_pos: (B, N_query, C)
            query_points: (B, N_query, N_refine, 3)
            mlvl_feats: List[(B*T*G, N_view, H2, W2, C), (B*T*G, N_view, H2, W2, C), ...]
            occ2img: (B, N=T*N_view, 4, 4)
        Returns:
            sampled_feats: (B, N_query, n_group, T*n_points, C)
        '''
        query_feat = query_feat + query_pos
        B, Q = query_points.shape[:2]
        image_h, image_w, _ = img_metas[0]['img_shape'][0]

        # query points
        query_points = decode_points(query_points, self.pc_range)   # (B, N_query, N_refine, 3)
        if query_points.shape[2] == 1:
            query_center = query_points
            query_scale = torch.zeros_like(query_center)
        else:
            # for multi superquadric, avg center, std scale
            query_center = query_points.mean(dim=2, keepdim=True)
            query_scale = query_points.std(dim=2, keepdim=True)

        # sampling offset of all frames
        # (B, N_query, C=256) --> (B, N_query, n_group*n_points*3=48)
        sampling_offset = self.sampling_offset(query_feat) # linear layer
        # (B, N_query, N_group*N_points*3=48) --> (B, N_query, N_group*N_points=4x4=16, 3)
        sampling_offset = sampling_offset.view(B, Q, -1, 3)

        # sampling_points = query_center + sampling_offset * query_scale  # (B, N_query, N_group*N_points, 3)
        sampling_points = query_center + sampling_offset  # (B, N_query, N_group*N_points, 3)
        # (B, N_query, N_group*N_points, 3) --> (B, N_query, N_group=4, N_points=4, 3)
        sampling_points = sampling_points.view(B, Q, self.num_groups, self.num_points, 3)
        # (B, N_query, N_group=4, N_points=4, 3) --> (B, N_query, 1, N_group=4, N_points=4, 3)
        sampling_points = sampling_points.reshape(B, Q, 1, self.num_groups, self.num_points, 3)
        # (B, N_query, 1, N_group=4, N_points=4, 3) --> (B, N_query, T, N_group=4, N_points=4, 3)
        sampling_points = sampling_points.expand(B, Q, self.num_frames, self.num_groups, self.num_points, 3)

        # scale weights used for choosing FPN level feature
        # (B, N_query, C=256) --> (B, N_query, n_group*n_points*n_levels)
        # --> (B, N_query, n_group, 1, n_points, n_levels)
        scale_weights = self.scale_weights(query_feat).view(B, Q, self.num_groups, 1, self.num_points, self.num_levels) # by group, by point, by level weights
        scale_weights = torch.softmax(scale_weights, dim=-1) # dim=-1: num_levels
        # (B, N_query, n_group, T, n_points, n_levels)
        scale_weights = scale_weights.expand(B, Q, self.num_groups, self.num_frames, self.num_points, self.num_levels)

        # sampling
        sampled_feats = sampling_4d(
            sampling_points,    # (B, N_query, T, N_group=4, N_points=4, 3)
            mlvl_feats,         # List[(B*T*G, N_view, H2, W2, C), (B*T*G, N_view, H2, W2, C), ...]
            scale_weights,      # (B, N_query, n_group=4, T, n_points, n_levels)
            occ2img,            # (B, N=T*N_view, 4, 4)
            image_h, image_w,
            self.num_views
        )  # (B, N_query, n_group, T*n_points, C)

        return sampled_feats

    def forward(self, query_feat, query_pos, query_points, mlvl_feats, occ2img, img_metas):
        if self.training and query_feat.requires_grad:
            return cp(self.inner_forward, query_feat, query_pos, query_points, mlvl_feats,
                      occ2img, img_metas, use_reentrant=False)
        else:
            return self.inner_forward(query_feat, query_pos, query_points, mlvl_feats,
                                      occ2img, img_metas)


class AdaptiveMixing(nn.Module):
    """Adaptive Mixing"""
    def __init__(self, in_dim, in_points, n_groups=1, query_dim=None, out_dim=None, out_points=None):
        super().__init__()

        out_dim = out_dim if out_dim is not None else in_dim
        out_points = out_points if out_points is not None else in_points
        query_dim = query_dim if query_dim is not None else in_dim

        self.query_dim = query_dim
        self.in_dim = in_dim
        self.in_points = in_points
        self.n_groups = n_groups
        self.out_dim = out_dim
        self.out_points = out_points

        self.eff_in_dim = in_dim // n_groups
        self.eff_out_dim = out_dim // n_groups

        self.m_parameters = self.eff_in_dim * self.eff_out_dim
        self.s_parameters = self.in_points * self.out_points
        self.total_parameters = self.m_parameters + self.s_parameters

        self.parameter_generator = nn.Linear(self.query_dim, self.n_groups * self.total_parameters)
        self.out_proj = nn.Linear(self.eff_out_dim * self.out_points * self.n_groups, self.query_dim)
        self.act = nn.ReLU(inplace=True)

    @torch.no_grad()
    def init_weights(self):
        nn.init.zeros_(self.parameter_generator.weight)

    def inner_forward(self, x, query, query_pos):
        """
        Args:
            x: (B, Q, G, P=N_frames*N_points, C)
            query: (B, Q, C)
            query_pos: (B, Q, C)
        Returns:
            out: (B, Q, C)
        """
        B, Q, G, P, C = x.shape
        assert G == self.n_groups
        assert P == self.in_points
        assert C == self.eff_in_dim

        '''generate mixing parameters'''
        # (B, N_query, C)  --> (B, Q, G*(64*64+32*32))
        params = self.parameter_generator(query + query_pos) # linear layer
        params = params.reshape(B*Q, G, -1)     # (B, Q, G, 64*64+32*32=5120)
        out = x.reshape(B*Q, G, P, C)   # (B*Q, G, P, C)

        # M: channel mixing mat, S: point mixing mat
        M, S = params.split([self.m_parameters, self.s_parameters], 2)
        M = M.reshape(B*Q, G, self.eff_in_dim, self.eff_out_dim)    # (B*Q, G, C_in=64, C_out=64)
        S = S.reshape(B*Q, G, self.out_points, self.in_points)      # (B*Q, G, out_points=32, in_points=32)

        '''adaptive channel mixing'''
        # (B*Q, G, P, C_in) @ (B*Q, G, C_in, C_out) --> (B*Q, G, P, C_out)
        out = torch.matmul(out, M)
        out = F.layer_norm(out, [out.size(-2), out.size(-1)])
        out = self.act(out)

        '''adaptive point mixing'''
        # (B*Q, G, out_P, in_P) @ (B*Q, G, in_P, C_out) --> (B*Q, G, out_P, C_out)
        out = torch.matmul(S, out)  # implicitly transpose and matmul
        out = F.layer_norm(out, [out.size(-2), out.size(-1)])
        out = self.act(out)

        '''linear transfomation to query dim'''
        out = out.reshape(B, Q, -1)     # (B*Q, G, out_P, C_out) --> (B, Q, G*out_P*C_out)
        out = self.out_proj(out)        # (B, Q, G*out_P*C_out) --> (B, Q, C)
        out = query + out               # residual update after mixing

        return out

    def forward(self, x, query, query_pos):
        if self.training and x.requires_grad:
            return cp(self.inner_forward, x, query, query_pos, use_reentrant=False)
        else:
            return self.inner_forward(x, query, query_pos)

# distance-based self attention
class PaDOSelfAttention(BaseModule):
    """Scale-adaptive Self Attention"""
    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 dropout=0.1,
                 pc_range=[],
                 init_cfg=None):
        super().__init__(init_cfg)
        self.pc_range = pc_range
        self.num_heads = num_heads

        self.attention = MultiheadAttention(embed_dims, num_heads, dropout, batch_first=True)
        self.gen_tau = nn.Linear(embed_dims, num_heads) # weight for distance

    @torch.no_grad()
    def init_weights(self):
        nn.init.zeros_(self.gen_tau.weight)
        nn.init.uniform_(self.gen_tau.bias, 0.0, 2.0)

    def inner_forward(self, query_feat, query_pos, reference_points):
        """
        Args:
            query_feat: (B, Q, C)
            query_pos:  (B, Q, C)
            reference_points: (B, Q, n_refine, 3)

        Return:
            query_feat: (B, Q, C)
        """
        # avg multi sq center
        reference_points = reference_points.mean(dim=2)
        temp_key = temp_value = query_feat
        temp_reference_points = reference_points
        temp_pos = query_pos

        # near: less minus (bigger)
        # far: more minus (smaller)
        # far points have disadvantages 
        dist = self.calc_points_dists(reference_points, temp_reference_points)     # (B, Q, K)
        tau = self.gen_tau(query_feat)  # (B, Q, n_head)

        # if DUMP.enabled:
        #     torch.save(tau.cpu(), '{}/sasa_tau_stage{}.pth'.format(DUMP.out_dir, DUMP.stage_count))

        # tau: control distance weight
        tau = tau.permute(0, 2, 1)      # (B, n_head, Q)
        attn_mask = dist[:, None, :, :] * tau[..., None]  # (B, n_head, Q, K): bias based on distance from query i to query j from head h from batch b
        attn_mask = attn_mask.flatten(0, 1)  # (Bxn_head, Q, K)

        return self.attention(query_feat, temp_key, temp_value, identity=None, query_pos=query_pos,
                              key_pos=temp_pos, attn_mask=attn_mask, key_padding_mask=None)

    def forward(self, query_feat, query_pos, query_points):
        if self.training and query_feat.requires_grad:
            return cp(self.inner_forward, query_feat, query_pos, query_points, use_reentrant=False)
        else:
            return self.inner_forward(query_feat, query_pos, query_points)

    @torch.no_grad()
    def calc_points_dists(self, points, temp_points):
        """
        Args:
            points: (B, Q, 3)
            temp_points: (B, K, 3)
        Returns:
            -dist: (B, Q, K)
        """
        points = decode_points(points, self.pc_range)   # (B, Q, 3)
        temp_points = decode_points(temp_points, self.pc_range)   # (B, K, 3)
        # (B, Q, 1, 3) - (B, 1, K, 3)  --> (B, Q, K)
        dist = torch.norm(points.unsqueeze(-2) - temp_points.unsqueeze(-3), dim=-1)
        return -dist # minus dist so that near points have bigger attention weights


def _build_position_encoder(in_dims, embed_dims):
    return nn.Sequential(
        nn.Linear(in_dims, embed_dims),
        nn.LayerNorm(embed_dims),
        nn.ReLU(inplace=True),
        nn.Linear(embed_dims, embed_dims),
        nn.LayerNorm(embed_dims),
        nn.ReLU(inplace=True),
    )


class TokenGenerator(BaseModule):
    """Generate image-update tokens from occ/det queries.

        Attention:
        Q = learnable tokens or previous tokens
        K = concat(occ_query_feat, det_query_feat)
        V = concat(occ_query_feat, det_query_feat)
    """

    def __init__(self,
                 embed_dims,
                 num_heads=8,
                 dropout=0.1,
                 init_cfg=None):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_tokens = PADO_NUM_TOKENS

        # Learnable image-update tokens [num_tokens, C]
        self.tokens = nn.Embedding(self.num_tokens, embed_dims)

        # basic structure: attn -> residual -> LN -> ffn -> residual -> LN

        # token to occ/det query cross-attention
        # q: [B, num_tokens, C]
        # k/v: [B, Q_occ + Q_det, C]
        # output: [B, num_tokens, C]
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dims,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, embed_dims * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dims * 2, embed_dims),
            nn.Dropout(dropout),
        )

        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)

    def forward(self, occ_query_feat, det_query_feat, prev_tokens=None, prev_exists=None):
        """
        Args:
            occ_query_feat: occupancy query feature [B, Q_occ, C]
            det_query_feat: detection query feature [B, Q_det, C]
            prev_tokens: previous tokens [B, num_tokens, C]

        Returns:
            query-aware tokens [B, num_tokens, C]
        """
        B = occ_query_feat.size(0)

        # learnable token = fresh token state
        base_tokens = self.tokens.weight.unsqueeze(0).expand(B, -1, -1)

        if prev_tokens is None:
            tokens = base_tokens
        else:
            prev_exists = prev_exists.view(B, 1, 1).bool()

            # same scene: use previous tokens
            # new scene: restart as learnable tokens
            tokens = torch.where(
                prev_exists,
                prev_tokens,
                base_tokens,
            )

        # concat occ/det as k/v set
        # [B, Q_occ + Q_det, C]
        query_feat = torch.cat([occ_query_feat, det_query_feat], dim=1)

        # token ← occ/det query
        attn_out, _ = self.attn(
            query=tokens,
            key=query_feat,
            value=query_feat,
            need_weights=False,
        )

        # residual works as correction
        # residual + LN
        tokens = self.norm1(tokens + attn_out)

        # ffn + residual + LN
        tokens = self.norm2(tokens + self.ffn(tokens))

        return tokens


class ImgUpdater(BaseModule):
    """Update image features using image-update tokens.

    Attention:
        Q = img_feats
        K = tokens
        V = tokens

    Input:
        mlvl_feats[l]: [B, T*N, C, H, W]
        tokens: [B, K, C]

    Output:
        updated_mlvl_feats[l]: [B, T*N, C, H, W]
    """

    def __init__(self,
                 embed_dims,
                 num_frames=8,
                 num_levels=4,
                 num_heads=8,
                 dropout=0.1,
                 init_cfg=None):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_frames = num_frames

        # basic structure: attn -> residual -> LN -> ffn -> residual -> LN

        # attn layer per fpn levels
        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=embed_dims,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            for _ in range(num_levels)
        ])

        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dims, embed_dims * 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(embed_dims * 2, embed_dims),
                nn.Dropout(dropout),
            )
            for _ in range(num_levels)
        ])

        self.norm1_layers = nn.ModuleList([
            nn.LayerNorm(embed_dims) for _ in range(num_levels)
        ])

        self.norm2_layers = nn.ModuleList([
            nn.LayerNorm(embed_dims) for _ in range(num_levels)
        ])

    def forward(self, mlvl_feats, tokens):
        """Forward.

        Args:
            mlvl_feats:
                Multi-level image features before _prepare_mlvl_feats() [B, T*N, C, H, W]

            tokens:
                Query-aware image-update tokens [B, K, C]

        Returns:
            list:
                Updated multi-level image features [B, T*N, C, H, W]
        """
        T = self.num_frames
        updated_img_feats = []

        # ex) level_idx=0, feat = mlvl_feats[0] ...
        for level_idx, feat in enumerate(mlvl_feats):
            B, TN, C, H, W = feat.shape
            N = TN // T

            if C != self.embed_dims:
                raise ValueError(
                    f'Expected C={self.embed_dims}, but got C={C}.'
                )

            # reshape to [B, T, N, C, H, W] for per frame processing
            feat_frames = feat.reshape(B, T, N, C, H, W)
            frame_results = []

            for t in range(T):
                frame_slice = feat_frames[:, t] # [B, N, C, H, W]

                # checkpoint per frame: attn/FFN intermediates are not saved during forward;
                # only frame_slice and tokens are retained for recomputation on backward
                # memory reduced but extra computation time

                # fs: frame_slice, tk: tokens
                # ao: attn output
                def _fwd(fs, tk, _li=level_idx, _B=B, _N=N, _H=H, _W=W, _C=C):
                    ff = fs.permute(0, 1, 3, 4, 2).reshape(_B, _N * _H * _W, _C) # [B, N, C, H, W] -> [B, N*H*W, C]
                    # q: fs flatten, k/v: tk
                    ao, _ = self.attn_layers[_li](query=ff, key=tk, value=tk, need_weights=False)
                    # residual + LN + ffn + residual + LN
                    ff = self.norm1_layers[_li](ff + ao)
                    ff = self.norm2_layers[_li](ff + self.ffn_layers[_li](ff))
                    # back to img feat shape
                    return ff.reshape(_B, _N, _H, _W, _C).permute(0, 1, 4, 2, 3)

                if self.training and frame_slice.requires_grad:
                    result = cp(_fwd, frame_slice, tokens, use_reentrant=False)
                else:
                    result = _fwd(frame_slice, tokens)

                frame_results.append(result)

            # for OOM
            # torch.cuda.empty_cache()
            output = torch.stack(frame_results, dim=1).reshape(B, TN, C, H, W) # T * [B, N, C, H, W] -> [B, T*N, C, H, W]
            del frame_results
            # for OOM
            # torch.cuda.empty_cache()
            updated_img_feats.append(output.contiguous())

        return updated_img_feats


class PaDOOccDecoderLayer(BaseModule):
    def __init__(self,
                 embed_dims,
                 num_frames=1,
                 num_views=6,
                 num_points=4,
                 num_levels=4,
                 num_classes=17,
                 num_groups=4,
                 num_refines=16,
                 last_refines=16,
                 num_cls_fcs=2,
                 num_reg_fcs=2,
                 pc_range=[],
                 init_cfg=None):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_classes = num_classes
        self.pc_range = pc_range
        self.num_refines = num_refines
        self.last_refines = last_refines

        self.position_encoder = _build_position_encoder(3 * self.last_refines, self.embed_dims)
        self.sampling = PaDOOccSampling(
            embed_dims=embed_dims,
            num_frames=num_frames,
            num_views=num_views,
            num_groups=num_groups,
            num_points=num_points,
            num_levels=num_levels,
            pc_range=pc_range,
        )
        self.mixing = AdaptiveMixing(
            in_dim=embed_dims,
            in_points=num_points * num_frames,
            n_groups=num_groups,
            out_points=num_points * num_frames,
        )
        self.self_attn = PaDOSelfAttention(embed_dims, num_heads=8, dropout=0.1, pc_range=pc_range)
        self.ffn = FFN(embed_dims, feedforward_channels=512, ffn_drop=0.1)

        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)

        cls_branch = []
        for _ in range(num_cls_fcs):
            cls_branch.extend([
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.LayerNorm(self.embed_dims),
                nn.ReLU(inplace=True),
            ])
        cls_branch.append(nn.Linear(self.embed_dims, self.num_classes))
        self.cls_branch = nn.Sequential(*cls_branch)

        reg_branch = []
        for _ in range(num_reg_fcs):
            reg_branch.extend([
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.ReLU(inplace=True),
            ])
        reg_branch.append(nn.Linear(self.embed_dims, 13 * self.num_refines))
        self.reg_branch = nn.Sequential(*reg_branch)

        self.output_dim = 13
        self.scale = Scale([1.0] * self.output_dim)
        self.register_buffer('unit_xyz', torch.tensor([3.0, 3.0, 3.0], dtype=torch.float))

    @torch.no_grad()
    def init_weights(self):
        self.sampling.init_weights()
        self.mixing.init_weights()
        self.self_attn.init_weights()
        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.cls_branch[-1].bias, bias_init)

    def forward_features(self, query_feat, query_points, mlvl_feats, occ2img, img_metas):
        # query point as position encoding
        query_pos = self.position_encoder(query_points.flatten(2, 3))
        # sample img feat around query points
        sampled_feat = self.sampling(
            query_feat, query_pos, query_points, mlvl_feats, occ2img, img_metas)
        # mix img feat with query feat
        query_feat = self.norm1(self.mixing(sampled_feat, query_feat, query_pos))
        query_feat = self.norm2(self.self_attn(query_feat, query_pos, query_points))
        query_feat = self.norm3(self.ffn(query_feat))
        return query_feat, query_pos

    def refine_sqs(self, points_proposal, points_delta):
        B, Q = points_delta.shape[:2]
        points_delta = points_delta.reshape(B, Q, self.num_refines, 13)

        points_proposal = decode_points(points_proposal, self.pc_range)
        points_proposal = points_proposal.mean(dim=2, keepdim=True)
        delta_xyz = (2 * safe_sigmoid(points_delta[..., :3]) - 1.0) * self.unit_xyz[None, None, None]
        new_points = points_proposal + delta_xyz

        xyz = encode_points(new_points, self.pc_range).clamp(min=1e-6, max=1 - 1e-6)
        scale = points_delta[..., 3:6]
        rot = F.normalize(points_delta[..., 6:10], p=2, dim=-1)
        feat = points_delta[..., 10:]
        return torch.cat([xyz, scale, rot, feat], dim=-1)

    def predict(self, query_feat, query_points):
        B, Q = query_points.shape[:2]
        cls_score = self.cls_branch(query_feat)
        reg_offset = self.reg_branch(query_feat).reshape(B, Q, self.num_refines, -1)
        reg_offset = self.scale(reg_offset)
        cls_score = cls_score.unsqueeze(dim=2).repeat(1, 1, self.num_refines, 1)
        refine_sqs = self.refine_sqs(query_points, reg_offset)
        return cls_score, refine_sqs


class PaDODetDecoderLayer(BaseModule):
    def __init__(self,
                 embed_dims,
                 num_frames=1,
                 num_views=6,
                 num_points=4,
                 num_levels=4,
                 num_classes=10,
                 num_groups=4,
                 last_refines=1,
                 num_cls_fcs=2,
                 num_reg_fcs=2,
                 det_scale_range=None,
                 det_size_min=None,
                 det_size_prior=None,
                 det_size_max=None,
                 pc_range=[],
                 init_cfg=None):
        super().__init__(init_cfg)
        self.embed_dims = embed_dims
        self.num_classes = num_classes
        self.pc_range = pc_range
        self.last_refines = last_refines
        self.det_scale_range = det_scale_range
        if det_size_min is None:
            det_size_min = [[0.3, 0.3, 0.8] for _ in range(num_classes)]
        if det_size_prior is None:
            det_size_prior = [[4.0, 1.8, 1.7] for _ in range(num_classes)]
        if det_size_max is None:
            det_size_max = [[15.0, 4.0, 5.0] for _ in range(num_classes)]

        self.position_encoder = _build_position_encoder(3 * self.last_refines, self.embed_dims)
        self.size_encoder = _build_position_encoder(3, self.embed_dims)
        self.rot_encoder = _build_position_encoder(2, self.embed_dims)
        self.sampling = PaDODetSampling(
            embed_dims=embed_dims,
            num_frames=num_frames,
            num_views=num_views,
            num_groups=num_groups,
            num_points=num_points,
            num_levels=num_levels,
            det_scale_range=det_scale_range,
            pc_range=pc_range,
        )
        self.mixing = AdaptiveMixing(
            in_dim=embed_dims,
            in_points=num_points * num_frames,
            n_groups=num_groups,
            out_points=num_points * num_frames,
        )
        self.self_attn = PaDOSelfAttention(embed_dims, num_heads=8, dropout=0.1, pc_range=pc_range)
        self.ffn = FFN(embed_dims, feedforward_channels=512, ffn_drop=0.1)

        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)

        cls_branch = []
        for _ in range(num_cls_fcs):
            cls_branch.extend([
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.LayerNorm(self.embed_dims),
                nn.ReLU(inplace=True),
            ])
        cls_branch.append(nn.Linear(self.embed_dims, self.num_classes))
        self.cls_branch = nn.Sequential(*cls_branch)

        reg_branch = []
        for _ in range(num_reg_fcs):
            reg_branch.extend([
                nn.Linear(self.embed_dims, self.embed_dims),
                nn.ReLU(inplace=True),
            ])
        reg_branch.append(nn.Linear(self.embed_dims, 10))
        self.reg_branch = nn.Sequential(*reg_branch)

        self.register_buffer('center_range', torch.tensor([3.0, 3.0, 2.0], dtype=torch.float))
        self.register_buffer('class_size_min', torch.tensor(det_size_min, dtype=torch.float))
        self.register_buffer('class_size_prior', torch.tensor(det_size_prior, dtype=torch.float))
        self.register_buffer('class_size_max', torch.tensor(det_size_max, dtype=torch.float))
        if self.det_scale_range is not None:
            scale_min, scale_max = self.det_scale_range
            self.register_buffer('global_size_min', torch.full((3,), float(scale_min), dtype=torch.float))
            self.register_buffer('global_size_max', torch.full((3,), float(scale_max), dtype=torch.float))
        else:
            self.global_size_min = None
            self.global_size_max = None

    @torch.no_grad()
    def init_weights(self):
        self.sampling.init_weights()
        self.mixing.init_weights()
        self.self_attn.init_weights()
        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.cls_branch[-1].bias, bias_init)

    def _get_size_statistics(self, cls_score):
        if self.det_scale_range is not None:
            size_min = self.global_size_min[None, None].expand(cls_score.shape[0], cls_score.shape[1], 3)
            size_max = self.global_size_max[None, None].expand(cls_score.shape[0], cls_score.shape[1], 3)
            size_prior = 0.5 * (size_min + size_max)
            return size_min, size_prior, size_max

        cls_prob = cls_score.sigmoid()
        cls_prob = cls_prob / cls_prob.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        size_min = torch.matmul(cls_prob, self.class_size_min)
        size_prior = torch.matmul(cls_prob, self.class_size_prior)
        size_max = torch.matmul(cls_prob, self.class_size_max)
        size_max = torch.maximum(size_max, size_min + 1e-3)
        return size_min, size_prior, size_max

    def _size_to_logit(self, query_sizes, size_min, size_max):
        size_ratio = (query_sizes - size_min) / (size_max - size_min).clamp(min=1e-6)
        size_ratio = size_ratio.clamp(min=1e-4, max=1 - 1e-4)
        return inverse_sigmoid(size_ratio)

    def _decode_query_sizes(self, query_sizes):
        if self.det_scale_range is not None:
            scale_min, scale_max = self.det_scale_range
            return float(scale_min) + (float(scale_max) - float(scale_min)) * query_sizes.sigmoid()
        return query_sizes.exp()

    # normalize points for transformer
    def anchor_to_query_points(self, query_anchor):
        # normalize points
        query_points = encode_points(query_anchor[..., :3], self.pc_range).clamp(min=1e-6, max=1 - 1e-6)
        return query_points.unsqueeze(2)

    def anchor_to_bbox(self, query_anchor):
        size = self._decode_query_sizes(query_anchor[..., 3:6])
        rot = F.normalize(query_anchor[..., 6:8], p=2, dim=-1)
        vel = query_anchor[..., 8:10]
        return torch.cat([
            query_anchor[..., 0:1],
            query_anchor[..., 1:2],
            query_anchor[..., 2:3],
            size[..., 0:1].log(),
            size[..., 1:2].log(),
            size[..., 2:3].log(),
            rot[..., 0:1],
            rot[..., 1:2],
            vel[..., 0:1],
            vel[..., 1:2],
        ], dim=-1)

    def forward_features(self, query_feat, query_anchor, mlvl_feats, occ2img, img_metas):
        # query anchor as position encoding
        query_points = self.anchor_to_query_points(query_anchor)
        center_pos = self.position_encoder(query_points.flatten(2, 3))
        size_pos_input = query_anchor[..., 3:6]
        size_pos = self.size_encoder(size_pos_input)
        rot_pos = self.rot_encoder(F.normalize(query_anchor[..., 6:8], p=2, dim=-1))

        # use center, size, rot as position encoding
        query_pos = center_pos + size_pos + rot_pos
        sampled_feat = self.sampling(
            query_feat, query_pos, query_anchor, mlvl_feats, occ2img, img_metas)
        query_feat = self.norm1(self.mixing(sampled_feat, query_feat, query_pos))
        query_feat = self.norm2(self.self_attn(query_feat, query_pos, query_points))
        query_feat = self.norm3(self.ffn(query_feat))
        return query_feat, query_pos, query_points

    def refine_anchor(self, query_anchor, anchor_delta):
        reference_points = query_anchor[..., :3]
        delta_xyz = (2 * safe_sigmoid(anchor_delta[..., :3]) - 1.0) * self.center_range[None, None]
        new_center = reference_points + delta_xyz
        scale_state = anchor_delta[..., 3:6]
        rot_state = F.normalize(anchor_delta[..., 6:8], p=2, dim=-1)
        vel = anchor_delta[..., 8:10]
        return torch.cat([new_center, scale_state, rot_state, vel], dim=-1)

    def predict(self, query_feat, query_anchor):
        cls_score = self.cls_branch(query_feat)
        anchor_delta = self.reg_branch(query_feat)
        new_query_anchor = self.refine_anchor(query_anchor, anchor_delta)
        bbox_pred = self.anchor_to_bbox(new_query_anchor)
        return cls_score, bbox_pred, new_query_anchor


class PaDODetSampling(PaDOOccSampling):
    """Det-only sampling that expands offsets with decoded box size."""

    def __init__(self, *args, det_scale_range=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.det_scale_range = det_scale_range

    def _decode_query_scales(self, query_anchor):
        scale_state = query_anchor[..., 3:6]
        if self.det_scale_range is None:
            return scale_state.exp()
        scale_min, scale_max = self.det_scale_range
        return float(scale_min) + (float(scale_max) - float(scale_min)) * scale_state.sigmoid()

    def inner_forward(self, query_feat, query_pos, query_anchor, mlvl_feats, occ2img, img_metas):
        query_feat = query_feat + query_pos
        B, Q = query_anchor.shape[:2]
        image_h, image_w, _ = img_metas[0]['img_shape'][0]

        query_center = query_anchor[..., :3].unsqueeze(2)
        query_scale = self._decode_query_scales(query_anchor).clamp(min=1e-3).unsqueeze(2)
        query_rot = F.normalize(query_anchor[..., 6:8], p=2, dim=-1)
        sampling_offset = self.sampling_offset(query_feat).view(B, Q, -1, 3)

        # consider size
        scaled_offset = sampling_offset * query_scale
        rot_sin = query_rot[..., 0:1].unsqueeze(2)
        rot_cos = query_rot[..., 1:2].unsqueeze(2)
        # consider rot
        rotated_x = rot_cos * scaled_offset[..., 0:1] - rot_sin * scaled_offset[..., 1:2]
        rotated_y = rot_sin * scaled_offset[..., 0:1] + rot_cos * scaled_offset[..., 1:2]
        rotated_offset = torch.cat([rotated_x, rotated_y, scaled_offset[..., 2:3]], dim=-1)
        sampling_points = query_center + rotated_offset
        sampling_points = sampling_points.view(B, Q, self.num_groups, self.num_points, 3)
        sampling_points = sampling_points.reshape(B, Q, 1, self.num_groups, self.num_points, 3)
        sampling_points = sampling_points.expand(B, Q, self.num_frames, self.num_groups, self.num_points, 3)

        scale_weights = self.scale_weights(query_feat).view(
            B, Q, self.num_groups, 1, self.num_points, self.num_levels)
        scale_weights = torch.softmax(scale_weights, dim=-1)
        scale_weights = scale_weights.expand(
            B, Q, self.num_groups, self.num_frames, self.num_points, self.num_levels)

        sampled_feats = sampling_4d(
            sampling_points,
            mlvl_feats,
            scale_weights,
            occ2img,
            image_h,
            image_w,
            self.num_views,
        )
        return sampled_feats

    def forward(self, query_feat, query_pos, query_anchor, mlvl_feats, occ2img, img_metas):
        if self.training and query_feat.requires_grad:
            return cp(
                self.inner_forward,
                query_feat,
                query_pos,
                query_anchor,
                mlvl_feats,
                occ2img,
                img_metas,
                use_reentrant=False,
            )
        return self.inner_forward(
            query_feat,
            query_pos,
            query_anchor,
            mlvl_feats,
            occ2img,
            img_metas,
        )


class JointQueryTokenSelfAttention(BaseModule):
    """Bidirectional occ/det/token self-attention used by final PaDO."""

    def __init__(self, embed_dims, num_heads=8, dropout=0.1, init_cfg=None):
        super().__init__(init_cfg)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dims,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dims)

    def inner_forward(self,
                      occ_query_feat,
                      occ_query_pos,
                      det_query_feat,
                      det_query_pos,
                      tokens):
        num_occ = occ_query_feat.size(1)
        num_det = det_query_feat.size(1)
        token_pos = tokens.new_zeros(tokens.shape)
        joint_feat = torch.cat([occ_query_feat, det_query_feat, tokens], dim=1)
        joint_pos = torch.cat([occ_query_pos, det_query_pos, token_pos], dim=1)
        query_key = joint_feat + joint_pos
        attn_out, _ = self.attn(
            query=query_key,
            key=query_key,
            value=joint_feat,
            need_weights=False,
        )
        joint_feat = self.norm1(joint_feat + attn_out)
        occ_query_feat = joint_feat[:, :num_occ]
        det_query_feat = joint_feat[:, num_occ:num_occ + num_det]
        tokens = joint_feat[:, num_occ + num_det:]
        return occ_query_feat, det_query_feat, tokens

    def forward(self,
                occ_query_feat,
                occ_query_pos,
                det_query_feat,
                det_query_pos,
                tokens):
        if self.training and occ_query_feat.requires_grad:
            return cp(
                self.inner_forward,
                occ_query_feat,
                occ_query_pos,
                det_query_feat,
                det_query_pos,
                tokens,
                use_reentrant=False,
            )
        return self.inner_forward(
            occ_query_feat,
            occ_query_pos,
            det_query_feat,
            det_query_pos,
            tokens,
        )


class FrameSplitMlvlFeats:
    """Prepared 8-frame image features with latest frame replaced by updated features."""

    def __init__(self, history_frame_feats, latest_frame_feats, latest_frame_idx):
        self.history_frame_feats = history_frame_feats
        self.latest_frame_feats = latest_frame_feats
        self.latest_frame_idx = latest_frame_idx

    def get_frame_feats(self, frame_idx):
        if frame_idx == self.latest_frame_idx:
            return self.latest_frame_feats
        return self.history_frame_feats[frame_idx]

# current frame = updated img feature
# history frames = original img features
class FrameSplitSamplingMixin:
    def _sample_4d_frame_split(self,
                               sampling_points,
                               mlvl_feats,
                               scale_weights,
                               occ2img,
                               image_h,
                               image_w):
        if not isinstance(mlvl_feats, FrameSplitMlvlFeats):
            return sampling_4d(
                sampling_points,
                mlvl_feats,
                scale_weights,
                occ2img,
                image_h,
                image_w,
                self.num_views,
            )

        B = sampling_points.size(0)
        frame_occ2img = occ2img.reshape(B, self.num_frames, self.num_views, 4, 4)
        sampled_frames = []
        for frame_idx in range(self.num_frames):
            sampled_frame = sampling_4d(
                sampling_points[:, :, frame_idx:frame_idx + 1],
                mlvl_feats.get_frame_feats(frame_idx),
                scale_weights[:, :, :, frame_idx:frame_idx + 1],
                frame_occ2img[:, frame_idx],
                image_h,
                image_w,
                self.num_views,
            )
            sampled_frames.append(sampled_frame)
        return torch.cat(sampled_frames, dim=3)


class FrameSplitOccSampling(FrameSplitSamplingMixin, PaDOOccSampling):
    def inner_forward(self, query_feat, query_pos, query_points, mlvl_feats, occ2img, img_metas):
        query_feat = query_feat + query_pos
        B, Q = query_points.shape[:2]
        image_h, image_w, _ = img_metas[0]['img_shape'][0]

        query_points = decode_points(query_points, self.pc_range)
        if query_points.shape[2] == 1:
            query_center = query_points
        else:
            query_center = query_points.mean(dim=2, keepdim=True)

        sampling_offset = self.sampling_offset(query_feat).view(B, Q, -1, 3)
        sampling_points = query_center + sampling_offset
        sampling_points = sampling_points.view(B, Q, self.num_groups, self.num_points, 3)
        sampling_points = sampling_points.reshape(B, Q, 1, self.num_groups, self.num_points, 3)
        sampling_points = sampling_points.expand(
            B, Q, self.num_frames, self.num_groups, self.num_points, 3)

        scale_weights = self.scale_weights(query_feat).view(
            B, Q, self.num_groups, 1, self.num_points, self.num_levels)
        scale_weights = torch.softmax(scale_weights, dim=-1)
        scale_weights = scale_weights.expand(
            B, Q, self.num_groups, self.num_frames, self.num_points, self.num_levels)

        return self._sample_4d_frame_split(
            sampling_points,
            mlvl_feats,
            scale_weights,
            occ2img,
            image_h,
            image_w,
        )


class FrameSplitDetSampling(FrameSplitSamplingMixin, PaDODetSampling):
    def inner_forward(self, query_feat, query_pos, query_anchor, mlvl_feats, occ2img, img_metas):
        query_feat = query_feat + query_pos
        B, Q = query_anchor.shape[:2]
        image_h, image_w, _ = img_metas[0]['img_shape'][0]

        query_center = query_anchor[..., :3].unsqueeze(2)
        query_scale = self._decode_query_scales(query_anchor).clamp(min=1e-3).unsqueeze(2)
        query_rot = F.normalize(query_anchor[..., 6:8], p=2, dim=-1)
        sampling_offset = self.sampling_offset(query_feat).view(B, Q, -1, 3)

        scaled_offset = sampling_offset * query_scale
        rot_sin = query_rot[..., 0:1].unsqueeze(2)
        rot_cos = query_rot[..., 1:2].unsqueeze(2)
        rotated_x = rot_cos * scaled_offset[..., 0:1] - rot_sin * scaled_offset[..., 1:2]
        rotated_y = rot_sin * scaled_offset[..., 0:1] + rot_cos * scaled_offset[..., 1:2]
        rotated_offset = torch.cat([rotated_x, rotated_y, scaled_offset[..., 2:3]], dim=-1)
        sampling_points = query_center + rotated_offset
        sampling_points = sampling_points.view(B, Q, self.num_groups, self.num_points, 3)
        sampling_points = sampling_points.reshape(B, Q, 1, self.num_groups, self.num_points, 3)
        sampling_points = sampling_points.expand(
            B, Q, self.num_frames, self.num_groups, self.num_points, 3)

        scale_weights = self.scale_weights(query_feat).view(
            B, Q, self.num_groups, 1, self.num_points, self.num_levels)
        scale_weights = torch.softmax(scale_weights, dim=-1)
        scale_weights = scale_weights.expand(
            B, Q, self.num_groups, self.num_frames, self.num_points, self.num_levels)

        return self._sample_4d_frame_split(
            sampling_points,
            mlvl_feats,
            scale_weights,
            occ2img,
            image_h,
            image_w,
        )


class LatestFrameImgUpdater(ImgUpdater):
    """Update only the latest/current frame with image-update tokens."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latest_frame_idx = PADO_LATEST_FRAME_IDX

    def forward(self, mlvl_feats, tokens):
        updated_img_feats = []

        for level_idx, feat in enumerate(mlvl_feats):
            B, N, C, H, W = feat.shape

            if C != self.embed_dims:
                raise ValueError(f'Expected C={self.embed_dims}, but got C={C}.')

            def _fwd(fs, tk, _li=level_idx, _B=B, _N=N, _H=H, _W=W, _C=C):
                ff = fs.permute(0, 1, 3, 4, 2).reshape(_B, _N * _H * _W, _C)
                attn_out, _ = self.attn_layers[_li](
                    query=ff,
                    key=tk,
                    value=tk,
                    need_weights=False,
                )
                ff = self.norm1_layers[_li](ff + attn_out)
                ff = self.norm2_layers[_li](ff + self.ffn_layers[_li](ff))
                return ff.reshape(_B, _N, _H, _W, _C).permute(0, 1, 4, 2, 3)

            if self.training and feat.requires_grad:
                feat = cp(_fwd, feat, tokens, use_reentrant=False)
            else:
                feat = _fwd(feat, tokens)
            updated_img_feats.append(feat.contiguous())

        return updated_img_feats


class PaDOTransformerDecoder(BaseModule):
    def __init__(self,
                 embed_dims,
                 num_frames=1,
                 num_views=6,
                 num_points=4,
                 num_layers=6,
                 num_levels=4,
                 num_classes=17,
                 det_num_classes=10,
                 num_refines=16,
                 num_groups=4,
                 det_scale_range=None,
                 det_size_min=None,
                 det_size_prior=None,
                 det_size_max=None,
                 use_ego=True,
                 pc_range=[],
                 det_pc_range=None,
                 init_cfg=None):
        super().__init__(init_cfg)
        self.num_layers = num_layers
        self.pc_range = pc_range
        if det_pc_range is None:
            det_pc_range = pc_range
        self.det_pc_range = det_pc_range
        self.num_frames = num_frames
        self.num_views = num_views
        self.num_groups = num_groups
        self.use_ego = use_ego
        self.num_tokens = PADO_NUM_TOKENS
        self.latest_frame_idx = PADO_LATEST_FRAME_IDX

        if not isinstance(num_refines, list):
            num_refines = [num_refines]
        if len(num_refines) == 1:
            num_refines = num_refines * num_layers
        last_refines = [1] + num_refines
        self.tokens = nn.Embedding(self.num_tokens, embed_dims)
        self.joint_layers = ModuleList([
            JointQueryTokenSelfAttention(
                embed_dims,
                num_heads=8,
                dropout=0.1,
            )
            for _ in range(num_layers)
        ])
        self.img_updater = LatestFrameImgUpdater(
            embed_dims=embed_dims,
            num_frames=num_frames,
            num_levels=num_levels,
            num_heads=8,
            dropout=0.1,
        )

        self.occ_decoder_layers = ModuleList()
        self.det_decoder_layers = ModuleList()
        for i in range(num_layers):
            occ_layer = PaDOOccDecoderLayer(
                embed_dims=embed_dims,
                num_frames=num_frames,
                num_views=num_views,
                num_points=num_points,
                num_levels=num_levels,
                num_classes=num_classes,
                num_groups=num_groups,
                num_refines=num_refines[i],
                last_refines=last_refines[i],
                pc_range=pc_range,
            )
            occ_layer.sampling = FrameSplitOccSampling(
                embed_dims=embed_dims,
                num_frames=num_frames,
                num_views=num_views,
                num_groups=num_groups,
                num_points=num_points,
                num_levels=num_levels,
                pc_range=pc_range,
            )
            self.occ_decoder_layers.append(occ_layer)

            det_layer = PaDODetDecoderLayer(
                embed_dims=embed_dims,
                num_frames=num_frames,
                num_views=num_views,
                num_points=num_points,
                num_levels=num_levels,
                num_classes=det_num_classes,
                num_groups=num_groups,
                last_refines=1,
                det_scale_range=det_scale_range,
                det_size_min=det_size_min,
                det_size_prior=det_size_prior,
                det_size_max=det_size_max,
                pc_range=det_pc_range,
            )
            det_layer.sampling = FrameSplitDetSampling(
                embed_dims=embed_dims,
                num_frames=num_frames,
                num_views=num_views,
                num_groups=num_groups,
                num_points=num_points,
                num_levels=num_levels,
                det_scale_range=det_scale_range,
                pc_range=det_pc_range,
            )
            self.det_decoder_layers.append(det_layer)

    @torch.no_grad()
    def init_weights(self):
        self.occ_decoder_layers.init_weights()
        self.det_decoder_layers.init_weights()

    def _init_tokens(self, occ_query_feat, prev_tokens=None, prev_exists=None):
        if self.tokens is None:
            return None
        B = occ_query_feat.size(0)
        base_tokens = self.tokens.weight.unsqueeze(0).expand(B, -1, -1)
        if prev_tokens is None:
            return base_tokens
        if prev_exists is None:
            return base_tokens

        if prev_tokens.shape[1:] != base_tokens.shape[1:]:
            return base_tokens

        prev_exists = prev_exists.view(B, 1, 1).bool()
        return torch.where(prev_exists, prev_tokens, base_tokens)

    def _prepare_single_frame_mlvl_feats(self, mlvl_feats):
        prepared_feats = []
        for feat in mlvl_feats:
            B, N, GC, H, W = feat.shape
            G, C = self.num_groups, GC // self.num_groups
            assert N == self.num_views
            feat = feat.reshape(B, N, G, C, H, W)
            if MSMV_CUDA:
                feat = feat.permute(0, 2, 1, 4, 5, 3).reshape(B * G, N, H, W, C)
            else:
                feat = feat.permute(0, 2, 3, 1, 4, 5).reshape(B * G, C, N, H, W)
            prepared_feats.append(feat.contiguous())
        return prepared_feats

    def _extract_latest_mlvl_feats(self, mlvl_feats, latest_frame_idx):
        latest_feats = []
        for feat in mlvl_feats:
            B, TN, C, H, W = feat.shape
            T, N = self.num_frames, self.num_views
            assert T * N == TN
            feat = feat.reshape(B, T, N, C, H, W)
            latest_feats.append(feat[:, latest_frame_idx].contiguous())
        return latest_feats

    def _prepare_history_frame_mlvl_feats(self, mlvl_feats, latest_frame_idx):
        prepared_by_frame = [[] for _ in range(self.num_frames)]
        for feat in mlvl_feats:
            B, TN, GC, H, W = feat.shape
            T, N = self.num_frames, self.num_views
            G, C = self.num_groups, GC // self.num_groups
            assert T * N == TN
            feat = feat.reshape(B, T, N, G, C, H, W)
            for frame_idx in range(T):
                if frame_idx == latest_frame_idx:
                    prepared_by_frame[frame_idx].append(None)
                    continue
                frame_feat = feat[:, frame_idx]
                if MSMV_CUDA:
                    frame_feat = frame_feat.permute(0, 2, 1, 4, 5, 3).reshape(
                        B * G, N, H, W, C)
                else:
                    frame_feat = frame_feat.permute(0, 2, 3, 1, 4, 5).reshape(
                        B * G, C, N, H, W)
                prepared_by_frame[frame_idx].append(frame_feat.contiguous())
        return prepared_by_frame

    def _build_det_query_pos(self, det_layer, det_query_anchors):
        det_query_points = det_layer.anchor_to_query_points(det_query_anchors)
        center_pos = det_layer.position_encoder(det_query_points.flatten(2, 3))
        size_pos = det_layer.size_encoder(det_query_anchors[..., 3:6])
        rot_pos = det_layer.rot_encoder(F.normalize(det_query_anchors[..., 6:8], p=2, dim=-1))
        return center_pos + size_pos + rot_pos

    def forward(self,
                occ_query_feat,
                occ_query_points,
                det_query_feat,
                det_query_anchors,
                mlvl_feats,
                data,
                img_metas,
                prev_tokens=None,
                prev_exists=None):
        occ_cls_scores_list, occ_refine_sqs_list, occ_query_feat_list = [], [], []
        det_cls_scores_list, det_query_anchor_list, det_bbox_preds_list, det_query_feat_list = [], [], [], []

        occ2img = data['ego2img'] if self.use_ego else data['lidar2img']
        mlvl_feats = list(mlvl_feats)
        latest_frame_idx = self.latest_frame_idx % self.num_frames
        history_frame_feats = self._prepare_history_frame_mlvl_feats(
            mlvl_feats,
            latest_frame_idx,
        )
        latest_mlvl_feats = self._extract_latest_mlvl_feats(
            mlvl_feats,
            latest_frame_idx,
        )
        tokens = self._init_tokens(
            occ_query_feat,
            prev_tokens=prev_tokens,
            prev_exists=prev_exists,
        )

        for i in range(self.num_layers):
            DUMP.stage_count = i

            occ_query_points = occ_query_points.detach()
            det_query_anchors = det_query_anchors.detach()

            occ_query_pos = self.occ_decoder_layers[i].position_encoder(
                occ_query_points.flatten(2, 3))
            det_query_pos = self._build_det_query_pos(
                self.det_decoder_layers[i],
                det_query_anchors,
            )

            occ_query_feat, det_query_feat, tokens = self.joint_layers[i](
                occ_query_feat=occ_query_feat,
                occ_query_pos=occ_query_pos,
                det_query_feat=det_query_feat,
                det_query_pos=det_query_pos,
                tokens=tokens,
            )

            latest_mlvl_feats = self.img_updater(latest_mlvl_feats, tokens)
            prepared_mlvl_feats = FrameSplitMlvlFeats(
                history_frame_feats,
                self._prepare_single_frame_mlvl_feats(latest_mlvl_feats),
                latest_frame_idx,
            )

            occ_query_feat, occ_query_pos = self.occ_decoder_layers[i].forward_features(
                occ_query_feat,
                occ_query_points,
                prepared_mlvl_feats,
                occ2img,
                img_metas,
            )

            det_query_feat, det_query_pos, det_query_points = self.det_decoder_layers[i].forward_features(
                det_query_feat,
                det_query_anchors,
                prepared_mlvl_feats,
                occ2img,
                img_metas,
            )

            occ_cls_score, occ_refine_sqs = self.occ_decoder_layers[i].predict(
                occ_query_feat, occ_query_points)
            det_cls_score, det_bbox_pred, det_query_anchors = \
                self.det_decoder_layers[i].predict(
                    det_query_feat, det_query_anchors)

            occ_query_points = occ_refine_sqs[..., :3]

            occ_cls_scores_list.append(occ_cls_score)
            occ_refine_sqs_list.append(occ_refine_sqs)
            occ_query_feat_list.append(occ_query_feat)
            det_cls_scores_list.append(det_cls_score)
            det_query_anchor_list.append(det_query_anchors)
            det_bbox_preds_list.append(det_bbox_pred)
            det_query_feat_list.append(det_query_feat)

        return (occ_query_feat_list, occ_cls_scores_list, occ_refine_sqs_list,
                det_query_feat_list, det_cls_scores_list, det_query_anchor_list, det_bbox_preds_list,
                tokens)


@TRANSFORMER.register_module()
class PaDOTransformer(BaseModule):
    """Final PaDO transformer with fixed bidirectional self-attention and token image update."""

    def __init__(self,
                 embed_dims,
                 num_frames=8,
                 num_views=6,
                 num_points=4,
                 num_layers=6,
                 num_levels=4,
                 num_classes=17,
                 det_num_classes=10,
                 num_groups=4,
                 num_refines=[1, 2, 4, 8, 16, 32],
                 det_scale_range=None,
                 det_size_min=None,
                 det_size_prior=None,
                 det_size_max=None,
                 use_ego=True,
                 pc_range=[],
                 det_pc_range=None,
                 init_cfg=None,
                 **kwargs):
        if kwargs:
            raise TypeError(f'PaDOTransformer got unsupported config keys: {sorted(kwargs)}')

        assert init_cfg is None, 'init_cfg is not allowed to be set'
        super().__init__(init_cfg=init_cfg)

        self.embed_dims = embed_dims
        self.pc_range = pc_range
        if det_pc_range is None:
            det_pc_range = pc_range
        self.det_pc_range = det_pc_range
        self.num_refines = num_refines

        self.decoder = PaDOTransformerDecoder(
            embed_dims=embed_dims,
            num_frames=num_frames,
            num_views=num_views,
            num_points=num_points,
            num_layers=num_layers,
            num_levels=num_levels,
            num_classes=num_classes,
            det_num_classes=det_num_classes,
            num_refines=num_refines,
            num_groups=num_groups,
            det_scale_range=det_scale_range,
            det_size_min=det_size_min,
            det_size_prior=det_size_prior,
            det_size_max=det_size_max,
            use_ego=use_ego,
            pc_range=pc_range,
            det_pc_range=det_pc_range,
        )

    @torch.no_grad()
    def init_weights(self):
        self.decoder.init_weights()

    def forward(self,
                query_feat,
                query_points,
                temp_memory,
                temp_reference_points,
                memory_mask,
                mlvl_feats,
                data,
                img_metas,
                det_query_feat,
                det_query_anchors,
                prev_tokens=None,
                prev_exists=None):
        del temp_memory, temp_reference_points, memory_mask
        outputs = self.decoder(
            occ_query_feat=query_feat,
            occ_query_points=query_points,
            det_query_feat=det_query_feat,
            det_query_anchors=det_query_anchors,
            mlvl_feats=mlvl_feats,
            data=data,
            img_metas=img_metas,
            prev_tokens=prev_tokens,
            prev_exists=prev_exists,
        )
        (occ_query_feats, occ_cls_scores, occ_refine_sqs, det_query_feats,
         det_cls_scores, det_query_anchors, det_bbox_preds, tokens) = outputs

        occ_cls_scores = [torch.nan_to_num(score) for score in occ_cls_scores]
        occ_refine_sqs = [torch.nan_to_num(sqs) for sqs in occ_refine_sqs]
        det_cls_scores = [torch.nan_to_num(score) for score in det_cls_scores]
        det_query_anchors = [torch.nan_to_num(anchor) for anchor in det_query_anchors]
        det_bbox_preds = [torch.nan_to_num(box) for box in det_bbox_preds]

        return (occ_query_feats, occ_cls_scores, occ_refine_sqs,
                det_query_feats, det_cls_scores, det_query_anchors, det_bbox_preds, tokens)
