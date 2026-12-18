# Acknowledgments: https://github.com/tarashakhurana/4d-occ-forecasting
# Modified by Haisong Liu
import os
import sys
import math
import copy
import shutil
from pathlib import Path
import numpy as np
import torch
from torch.utils.cpp_extension import CUDA_HOME, load
from tqdm import tqdm
from prettytable import PrettyTable
from .ray_pq import Metric_RayPQ


def _cuda_runtime_ldflags():
    roots = [sys.prefix, os.environ.get("CONDA_PREFIX"), CUDA_HOME]
    lib_dirs = []
    for root in roots:
        if not root:
            continue
        for lib_dir in (
            Path(root) / "lib64",
            Path(root) / "lib",
            Path(root) / "targets" / "x86_64-linux" / "lib",
        ):
            if (lib_dir / "libcudart.so").exists() and lib_dir not in lib_dirs:
                lib_dirs.append(lib_dir)
    return [f"-L{lib_dir}" for lib_dir in lib_dirs]


def _cuda_host_compiler_flags():
    candidates = [
        os.environ.get("CXX"),
        Path(sys.prefix) / "bin" / "x86_64-conda-linux-gnu-g++",
        shutil.which("g++"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        candidate = Path(candidate)
        if candidate.exists():
            return [f"-ccbin={candidate}"]
    return []


_REPO_ROOT = Path(__file__).resolve().parents[4]
dvr = load(
    "dvr",
    sources=[
        str(_REPO_ROOT / "lib" / "dvr" / "dvr.cpp"),
        str(_REPO_ROOT / "lib" / "dvr" / "dvr.cu"),
    ],
    verbose=True,
    extra_cuda_cflags=["-allow-unsupported-compiler"] + _cuda_host_compiler_flags(),
    extra_ldflags=_cuda_runtime_ldflags(),
)
_pc_range = [-40, -40, -1.0, 40, 40, 5.4]
_voxel_size = 0.4

occ_class_names = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk',
    'terrain', 'manmade', 'vegetation', 'free'
]

# https://github.com/tarashakhurana/4d-occ-forecasting/blob/ff986082cd6ea10e67ab7839bf0e654736b3f4e2/test_fgbg.py#L29C1-L46C16
def get_rendered_pcds(origin, points, tindex, pred_dist):
    pcds = []
    
    for t in range(len(origin)):
        mask = (tindex == t)
        # skip the ones with no data
        if not mask.any():
            continue
        _pts = points[mask, :3]
        # use ground truth lidar points for the raycasting direction
        v = _pts - origin[t][None, :]
        d = v / np.sqrt((v ** 2).sum(axis=1, keepdims=True))
        pred_pts = origin[t][None, :] + d * pred_dist[mask][:, None]
        pcds.append(torch.from_numpy(pred_pts))
        
    return pcds


def meshgrid3d(occ_size, pc_range):
    W, H, D = occ_size
    
    xs = torch.linspace(0.5, W - 0.5, W).view(W, 1, 1).expand(W, H, D) / W
    ys = torch.linspace(0.5, H - 0.5, H).view(1, H, 1).expand(W, H, D) / H
    zs = torch.linspace(0.5, D - 0.5, D).view(1, 1, D).expand(W, H, D) / D
    xs = xs * (pc_range[3] - pc_range[0]) + pc_range[0]
    ys = ys * (pc_range[4] - pc_range[1]) + pc_range[1]
    zs = zs * (pc_range[5] - pc_range[2]) + pc_range[2]
    xyz = torch.stack((xs, ys, zs), -1)

    return xyz


def generate_lidar_rays():
    # prepare lidar ray angles
    pitch_angles = []
    for k in range(10):
        angle = math.pi / 2 - math.atan(k + 1)
        pitch_angles.append(-angle)
    
    # nuscenes lidar fov: [0.2107773983152201, -0.5439104895672159] (rad)
    while pitch_angles[-1] < 0.21:
        delta = pitch_angles[-1] - pitch_angles[-2]
        pitch_angles.append(pitch_angles[-1] + delta)

    lidar_rays = []
    for pitch_angle in pitch_angles:
        for azimuth_angle in np.arange(0, 360, 1):
            azimuth_angle = np.deg2rad(azimuth_angle)

            x = np.cos(pitch_angle) * np.cos(azimuth_angle)
            y = np.cos(pitch_angle) * np.sin(azimuth_angle)
            z = np.sin(pitch_angle)

            lidar_rays.append((x, y, z))

    return np.array(lidar_rays, dtype=np.float32)


def _resolve_voxel_size(voxel_size):
    if np.isscalar(voxel_size):
        scalar = float(voxel_size)
        return [scalar, scalar, scalar], scalar
    if len(voxel_size) != 3:
        raise ValueError(f'voxel_size must be a scalar or length-3 sequence, got {voxel_size}')
    voxel_size = [float(v) for v in voxel_size]
    if not np.allclose(voxel_size, voxel_size[0]):
        raise ValueError('RayIoU/RayPQ currently requires isotropic voxels.')
    return voxel_size, voxel_size[0]


def process_one_sample(sem_pred,
                       lidar_rays,
                       output_origin,
                       instance_pred=None,
                       pc_range=None,
                       voxel_size=None,
                       occ_size=None):
    # lidar origin in ego coordinate
    # lidar_origin = torch.tensor([[[0.9858, 0.0000, 1.8402]]])
    T = output_origin.shape[1]
    pred_pcds_t = []

    free_id = len(occ_class_names) - 1 
    occ_pred = copy.deepcopy(sem_pred)
    occ_pred[sem_pred < free_id] = 1
    occ_pred[sem_pred == free_id] = 0
    occ_pred = occ_pred.permute(2, 1, 0)
    occ_pred = occ_pred[None, None, :].contiguous().float()

    pc_range = _pc_range if pc_range is None else pc_range
    voxel_size, voxel_size_scalar = _resolve_voxel_size(
        _voxel_size if voxel_size is None else voxel_size)
    occ_size = list(sem_pred.shape) if occ_size is None else list(occ_size)
    render_shape = [1, int(occ_size[2]), int(occ_size[1]), int(occ_size[0])]

    offset = torch.Tensor(pc_range[:3])[None, None, :]
    scaler = torch.Tensor(voxel_size)[None, None, :]

    lidar_tindex = torch.zeros([1, lidar_rays.shape[0]])
    
    for t in range(T): 
        lidar_origin = output_origin[:, t:t+1, :]  # [1, 1, 3]
        lidar_endpts = lidar_rays[None] + lidar_origin  # [1, 15840, 3]

        output_origin_render = ((lidar_origin - offset) / scaler).float()  # [1, 1, 3]
        output_points_render = ((lidar_endpts - offset) / scaler).float()  # [1, N, 3]
        output_tindex_render = lidar_tindex  # [1, N], all zeros

        with torch.no_grad():
            pred_dist, _, coord_index = dvr.render_forward(
                occ_pred.cuda(),
                output_origin_render.cuda(),
                output_points_render.cuda(),
                output_tindex_render.cuda(),
                render_shape,
                "test"
            )
            pred_dist *= voxel_size_scalar

        pred_pcds = get_rendered_pcds(
            lidar_origin[0].cpu().numpy(),
            lidar_endpts[0].cpu().numpy(),
            lidar_tindex[0].cpu().numpy(),
            pred_dist[0].cpu().numpy()
        )
        coord_index = coord_index[0, :, :].long().cpu()  # [N, 3]

        pred_label = sem_pred[coord_index[:, 0], coord_index[:, 1], coord_index[:, 2]][:, None]  # [N, 1]
        pred_dist = pred_dist[0, :, None].cpu()
        
        if instance_pred is not None:
            pred_instance = instance_pred[coord_index[:, 0], coord_index[:, 1], coord_index[:, 2]][:, None]  # [N, 1]
            pred_pcds = torch.cat([pred_label.float(), pred_instance.float(), pred_dist], dim=-1)
        else:
            pred_pcds = torch.cat([pred_label.float(), pred_dist], dim=-1)

        pred_pcds_t.append(pred_pcds)

    pred_pcds_t = torch.cat(pred_pcds_t, dim=0)
   
    return pred_pcds_t.numpy()


class RayEvaluator:
    def __init__(self, rayiou=True, raypq=False, pc_range=None, voxel_size=None):
        self.rays = torch.from_numpy(generate_lidar_rays())
        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.rayiou = rayiou
        self.thresholds = (1, 2, 4)
        self.pq = Metric_RayPQ(len(occ_class_names), self.thresholds) if raypq else None
        self.gt = np.zeros(len(occ_class_names), dtype=np.int64)
        self.pred = np.zeros_like(self.gt)
        self.tp = np.zeros((len(self.thresholds), len(self.gt)), dtype=np.int64)

    def update(self, sem_pred, sem_gt, origins, inst_pred=None, inst_gt=None):
        kwargs = dict(pc_range=self.pc_range, voxel_size=self.voxel_size)
        def render(semantic, instances):
            instances = torch.as_tensor(instances) if instances is not None else None
            return process_one_sample(torch.as_tensor(semantic), self.rays, origins,
                                      instance_pred=instances, **kwargs)

        pred = render(sem_pred, inst_pred)
        gt = render(sem_gt, inst_gt)
        valid = gt[:, 0] != len(occ_class_names) - 1
        pred, gt = pred[valid], gt[valid]
        if not len(gt):
            return
        p, g = pred[:, 0].astype(np.int32), gt[:, 0].astype(np.int32)
        error = np.abs(pred[:, -1] - gt[:, -1])
        if self.pq is not None:
            self.pq.add_batch(p, g, pred[:, 1].astype(np.int32), gt[:, 1].astype(np.int32), error)
        if self.rayiou:
            count = len(self.gt)
            self.gt += np.bincount(g, minlength=count)
            self.pred += np.bincount(p, minlength=count)
            for i, threshold in enumerate(self.thresholds):
                match = (p == g) & (error < threshold)
                self.tp[i] += np.bincount(g[match], minlength=count)

    def results(self):
        result = self.pq.count_pq() if self.pq is not None else {}
        if self.rayiou:
            union = self.gt + self.pred - self.tp
            values = np.full_like(self.tp, np.nan, dtype=float)
            np.divide(self.tp, union, out=values, where=union != 0)
            result.update(_format_rayiou(values[:, :-1]))
        return result


def _format_rayiou(iou_list):
    rayiou = np.nanmean(iou_list)
    rayiou_0 = np.nanmean(iou_list[0])
    rayiou_1 = np.nanmean(iou_list[1])
    rayiou_2 = np.nanmean(iou_list[2])
    
    table = PrettyTable([
        'Class Names',
        'RayIoU@1', 'RayIoU@2', 'RayIoU@4'
    ])
    table.float_format = '.3'

    for i in range(len(occ_class_names) - 1):
        table.add_row([
            occ_class_names[i],
            iou_list[0][i], iou_list[1][i], iou_list[2][i]
        ], divider=(i == len(occ_class_names) - 2))
    
    table.add_row(['MEAN', rayiou_0, rayiou_1, rayiou_2])

    print(table)

    torch.cuda.empty_cache()

    return {
        'RayIoU': rayiou,
        'RayIoU@1': rayiou_0,
        'RayIoU@2': rayiou_1,
        'RayIoU@4': rayiou_2,
    }
