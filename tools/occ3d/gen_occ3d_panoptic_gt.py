import argparse
import glob
import multiprocessing as mp
import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import tqdm
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import points_in_box
from pyquaternion import Quaternion


OCC_CLASS_NAMES = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation', 'free',
]

# Keep SparseOcc compatibility: these classes may receive per-box ids in the
# raw `instances` grid, while the loader decides which classes are thing/stuff.
DET_CLASS_NAMES = [
    'car', 'truck', 'trailer', 'bus', 'construction_vehicle',
    'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone', 'barrier',
]

POINT_CLOUD_RANGE = [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]
OCC_SIZE = [200, 200, 16]
FREE_LABEL = len(OCC_CLASS_NAMES) - 1


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate Occ3D panoptic labels with SparseOcc-compatible instances.')
    parser.add_argument('--nusc-root', default='data/nuscenes')
    parser.add_argument('--occ-root', default='data/nuscenes/gts')
    parser.add_argument('--output-dir', default='data/nuscenes/occ3d_panoptic')
    parser.add_argument(
        '--info-files',
        nargs='+',
        default=[
            'nuscenes_infos_train_sweep.pkl',
            'nuscenes_infos_val_sweep.pkl',
        ],
        help='Info pkl files relative to --nusc-root, or absolute paths.')
    parser.add_argument('--workers', type=int, default=max(mp.cpu_count() - 1, 1))
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--box-margin', type=float, default=0.8)
    return parser.parse_args()


def load_infos(info_path):
    with open(info_path, 'rb') as f:
        data = pickle.load(f)
    if isinstance(data, dict) and 'infos' in data:
        return data['infos']
    return data


def build_token_to_path(occ_root):
    token_to_path = {}
    for gt_path in glob.glob(os.path.join(occ_root, '*', '*', 'labels.npz')):
        token_to_path[Path(gt_path).parent.name] = gt_path
    return token_to_path


def meshgrid3d(occ_size, pc_range):
    xs = np.linspace(0.5, occ_size[0] - 0.5, occ_size[0], dtype=np.float32)
    ys = np.linspace(0.5, occ_size[1] - 0.5, occ_size[1], dtype=np.float32)
    zs = np.linspace(0.5, occ_size[2] - 0.5, occ_size[2], dtype=np.float32)
    xs = xs / occ_size[0] * (pc_range[3] - pc_range[0]) + pc_range[0]
    ys = ys / occ_size[1] * (pc_range[4] - pc_range[1]) + pc_range[1]
    zs = zs / occ_size[2] * (pc_range[5] - pc_range[2]) + pc_range[2]
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing='ij'), axis=-1)
    return grid


def convert_to_nusc_box(bboxes, lift_center=False, wlh_margin=0.0):
    boxes = []
    for bbox in bboxes:
        bbox = bbox.copy()
        if lift_center:
            bbox[2] += bbox[5] * 0.5

        bbox_yaw = -bbox[6] - np.pi / 2
        orientation = Quaternion(axis=[0, 0, 1], radians=bbox_yaw).inverse
        boxes.append(Box(
            center=[bbox[0], bbox[1], bbox[2]],
            size=[
                bbox[3] + wlh_margin,
                bbox[4] + wlh_margin,
                bbox[5] + wlh_margin,
            ],
            orientation=orientation,
        ))
    return boxes


def resolve_occ_path(sample, token_to_path):
    occ_path = sample.get('occ_path')
    if occ_path is not None and os.path.exists(occ_path):
        return occ_path
    token = sample.get('token') or sample.get('lidar_token')
    if token in token_to_path:
        return token_to_path[token]
    raise FileNotFoundError(f'Cannot find Occ3D labels for token={token}')


def get_output_path(sample, occ_path, output_dir):
    scene_name = sample.get('scene_name')
    if scene_name is None:
        scene_name = Path(occ_path).parents[1].name
    token = Path(occ_path).parent.name
    return os.path.join(output_dir, scene_name, token, 'labels.npz')


def process_sample(task):
    sample, occ_path, output_dir, overwrite, box_margin = task
    save_path = get_output_path(sample, occ_path, output_dir)

    if os.path.exists(save_path) and not overwrite:
        return 'skip'

    occ_labels = np.load(occ_path)
    semantics = occ_labels['semantics'].copy()

    gt_boxes = sample['gt_boxes']
    gt_names = sample['gt_names']
    boxes = convert_to_nusc_box(gt_boxes)

    instance_gt = np.zeros(semantics.shape, dtype=np.int32)
    instance_id = 1

    instance_gt_indices = [-1]
    instance_class_ids = [FREE_LABEL]
    instance_names = ['free']

    pts = meshgrid3d(OCC_SIZE, POINT_CLOUD_RANGE)
    valid_idx = np.where(semantics < FREE_LABEL)
    flatten_semantics = semantics[valid_idx]
    flatten_instances = instance_gt[valid_idx]
    flatten_pts = pts[valid_idx]

    instance_boxes = []
    object_instance_ids = []
    object_class_ids = []

    for gt_idx, gt_name in enumerate(gt_names):
        gt_name = str(gt_name)
        if gt_name not in OCC_CLASS_NAMES:
            continue

        occ_class_id = OCC_CLASS_NAMES.index(gt_name)

        box = boxes[gt_idx]
        box.rotate(Quaternion(sample['lidar2ego_rotation']))
        box.translate(np.array(sample['lidar2ego_translation']))

        mask = points_in_box(box, flatten_pts.transpose(1, 0))
        mask[mask] = flatten_semantics[mask] == occ_class_id
        mask[mask] = flatten_instances[mask] == 0

        if mask.sum() == 0:
            continue

        flatten_instances[mask] = instance_id

        expanded_box = box.copy()
        expanded_box.wlh = expanded_box.wlh + box_margin
        instance_boxes.append(expanded_box)
        object_instance_ids.append(instance_id)
        object_class_ids.append(occ_class_id)

        instance_gt_indices.append(gt_idx)
        instance_class_ids.append(occ_class_id)
        instance_names.append(gt_name)
        instance_id += 1

    # SparseOcc also keeps non-detection stuff as class-level segments. The
    # current PaDO loader can rebuild these from semantics, but storing them
    # here makes the npz self-contained for panoptic debugging.
    all_class_ids = set(np.unique(semantics).tolist())
    for class_id, class_name in enumerate(OCC_CLASS_NAMES):
        if class_name in DET_CLASS_NAMES or class_name == 'free':
            continue
        if class_id not in all_class_ids:
            continue
        flatten_instances[flatten_semantics == class_id] = instance_id
        instance_gt_indices.append(-1)
        instance_class_ids.append(class_id)
        instance_names.append(class_name)
        instance_id += 1

    # Assign uncovered object voxels to the nearest enlarged same-class box.
    uncovered_idx = np.where(flatten_instances == 0)
    uncovered_pts = flatten_pts[uncovered_idx]
    uncovered_semantics = flatten_semantics[uncovered_idx]
    uncovered_instances = np.zeros_like(uncovered_semantics, dtype=np.int32)
    uncovered_dist = np.ones_like(uncovered_semantics, dtype=np.float32) * 1e8

    for box, inst_id, class_id in zip(instance_boxes, object_instance_ids, object_class_ids):
        mask = points_in_box(box, uncovered_pts.transpose(1, 0))
        mask[uncovered_semantics != class_id] = False
        dist = np.sum((box.center - uncovered_pts) ** 2, axis=-1)
        mask[dist >= uncovered_dist] = False
        uncovered_dist[mask] = dist[mask]
        uncovered_instances[mask] = inst_id

    flatten_instances[uncovered_idx] = uncovered_instances
    instance_gt[valid_idx] = flatten_instances

    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok=True)

    retained = {
        key: occ_labels[key]
        for key in ('semantics', 'mask_lidar', 'mask_camera')
        if key in occ_labels.files
    }
    retained['instances'] = instance_gt
    retained['instance_gt_indices'] = np.asarray(instance_gt_indices, dtype=np.int32)
    retained['instance_class_ids'] = np.asarray(instance_class_ids, dtype=np.int32)
    retained['instance_names'] = np.asarray(instance_names)
    with NamedTemporaryFile(dir=os.path.dirname(save_path), suffix='.npz', delete=False) as tmp:
        try:
            np.savez_compressed(tmp, **retained)
            tmp.flush()
            os.replace(tmp.name, save_path)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
    return 'write'


def main():
    args = parse_args()
    token_to_path = build_token_to_path(args.occ_root)

    infos = []
    for info_file in args.info_files:
        info_path = info_file if os.path.isabs(info_file) else os.path.join(args.nusc_root, info_file)
        infos.extend(load_infos(info_path))

    if args.limit is not None:
        infos = infos[:args.limit]

    tasks = [
        (sample, resolve_occ_path(sample, token_to_path), args.output_dir, args.overwrite, args.box_margin)
        for sample in infos
    ]

    os.makedirs(args.output_dir, exist_ok=True)
    counts = {'write': 0, 'skip': 0}
    with mp.Pool(args.workers) as pool:
        iterator = pool.imap_unordered(process_sample, tasks)
        for status in tqdm.tqdm(iterator, total=len(tasks)):
            counts[status] = counts.get(status, 0) + 1

    print(f'Wrote {counts.get("write", 0)} files, skipped {counts.get("skip", 0)} files.')
    print(f'Output: {args.output_dir}')


if __name__ == '__main__':
    main()
