import os.path as osp

import numpy as np
from prettytable import PrettyTable


PANOCC_LIDAR_CLASS_NAMES = [
    'ignore', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation'
]

PANOCC_THING_CLASS_IDS = list(range(1, 11))
PANOCC_STUFF_CLASS_IDS = list(range(11, 17))

NUSCENES_LIDARSEG_LEARNING_MAP = {
    0: 0,
    1: 0,
    2: 7,
    3: 7,
    4: 7,
    5: 0,
    6: 7,
    7: 0,
    8: 0,
    9: 1,
    10: 0,
    11: 0,
    12: 8,
    13: 0,
    14: 2,
    15: 3,
    16: 3,
    17: 4,
    18: 5,
    19: 0,
    20: 0,
    21: 6,
    22: 9,
    23: 10,
    24: 11,
    25: 12,
    26: 13,
    27: 14,
    28: 15,
    29: 0,
    30: 16,
    31: 0,
}


def _learning_map_array():
    mapping = np.zeros(max(NUSCENES_LIDARSEG_LEARNING_MAP) + 1, dtype=np.int32)
    for key, value in NUSCENES_LIDARSEG_LEARNING_MAP.items():
        mapping[key] = value
    return mapping


_LEARNING_MAP_ARRAY = _learning_map_array()


def _get_lidar_top_token(nusc, sample_token):
    sample = nusc.get('sample', sample_token)
    sample_data = sample.get('data', None)
    if isinstance(sample_data, dict) and 'LIDAR_TOP' in sample_data:
        return sample_data['LIDAR_TOP']

    cache_name = '_pado_lidar_top_by_sample'
    if not hasattr(nusc, cache_name):
        lidar_top_by_sample = {}
        for record in nusc.sample_data:
            is_lidar_top = (
                record.get('channel', None) == 'LIDAR_TOP' or
                record.get('filename', '').startswith('samples/LIDAR_TOP/'))
            if record.get('is_key_frame', False) and is_lidar_top:
                lidar_top_by_sample[record['sample_token']] = record['token']
        setattr(nusc, cache_name, lidar_top_by_sample)

    try:
        return getattr(nusc, cache_name)[sample_token]
    except KeyError as err:
        raise KeyError(
            'Cannot find LIDAR_TOP sample_data for nuScenes sample token {}'
            .format(sample_token)) from err


def fast_hist(pred, label, num_classes):
    mask = (label >= 0) & (label < num_classes)
    bin_count = np.bincount(
        num_classes * label[mask].astype(int) + pred[mask],
        minlength=num_classes**2)
    return bin_count[:num_classes**2].reshape(num_classes, num_classes)


def per_class_iou(hist):
    denom = hist.sum(1) + hist.sum(0) - np.diag(hist)
    return np.diag(hist) / np.maximum(denom, 1e-15)


def map_nuscenes_fine_to_panocc(fine_labels):
    fine_labels = np.asarray(fine_labels, dtype=np.int32)
    mapped = np.zeros_like(fine_labels, dtype=np.int32)
    valid = (fine_labels >= 0) & (fine_labels < _LEARNING_MAP_ARRAY.shape[0])
    mapped[valid] = _LEARNING_MAP_ARRAY[fine_labels[valid]]
    return mapped


def load_nuscenes_lidar_panoptic(info,
                                 data_root,
                                 nusc=None,
                                 panoptic_root=None,
                                 version='v1.0-trainval'):
    """Load one nuScenes LiDAR frame and point-level panoptic labels.

    The returned points are in ego coordinates to match PaDO occupancy
    grids. GT semantics follow PanoOcc's 17-label lidarseg mapping where
    0 is ignored and 1..16 are evaluated.
    """
    lidar_path = info['lidar_path']
    if not osp.isabs(lidar_path):
        lidar_path = osp.join(data_root, lidar_path)
    points_lidar = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]

    from nuscenes.eval.common.utils import Quaternion
    rotation = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    translation = np.asarray(info['lidar2ego_translation'], dtype=np.float32)
    points_ego = points_lidar @ rotation.T + translation[None, :]

    if nusc is None:
        from nuscenes import NuScenes
        nusc = NuScenes(version=version, dataroot=data_root, verbose=False)
    lidar_token = _get_lidar_top_token(nusc, info['token'])

    if panoptic_root is not None:
        panoptic_path = osp.join(panoptic_root, lidar_token + '_panoptic.npz')
    else:
        try:
            panoptic_filename = nusc.get('panoptic', lidar_token)['filename']
        except Exception:
            panoptic_filename = osp.join(
                'panoptic', version, lidar_token + '_panoptic.npz')
        panoptic_path = osp.join(data_root, panoptic_filename)
    if not osp.exists(panoptic_path):
        raise FileNotFoundError(
            'nuScenes panoptic label not found: {}. Set '
            '`panoptic_lidar_panoptic_root` to the directory containing '
            '`*_panoptic.npz` files.'.format(panoptic_path))

    panoptic = np.load(panoptic_path)['data'].astype(np.int32).reshape(-1)
    if panoptic.shape[0] != points_ego.shape[0]:
        raise ValueError(
            'LiDAR point/panoptic label length mismatch for token {}: '
            '{} points vs {} labels'.format(
                info['token'], points_ego.shape[0], panoptic.shape[0]))

    fine_semantics = panoptic // 1000
    instance_ids = panoptic % 1000
    semantics = map_nuscenes_fine_to_panocc(fine_semantics)
    instances = semantics * 1000 + instance_ids
    instances[semantics == 0] = 0
    return points_ego, semantics, instances


def sample_panoptic_grid_to_lidar(points_ego,
                                  semantics,
                                  instances,
                                  pc_range,
                                  voxel_size,
                                  empty_label=17,
                                  clip_out_of_range=True):
    """Sample voxel panoptic predictions at LiDAR point locations."""
    points_ego = np.asarray(points_ego, dtype=np.float32)
    pc_range = np.asarray(pc_range, dtype=np.float32)
    voxel_size = np.asarray(voxel_size, dtype=np.float32)
    indices = np.floor((points_ego - pc_range[:3]) / voxel_size).astype(np.int64)
    shape = np.asarray(semantics.shape, dtype=np.int64)

    pred_semantics = np.zeros(points_ego.shape[0], dtype=np.int32)
    pred_instances = np.zeros(points_ego.shape[0], dtype=np.int32)

    if clip_out_of_range:
        indices = np.minimum(np.maximum(indices, 0), shape[None, :] - 1)
        valid = np.ones(points_ego.shape[0], dtype=np.bool_)
    else:
        valid = np.all((indices >= 0) & (indices < shape[None, :]), axis=1)

    if np.any(valid):
        valid_indices = indices[valid]
        pred_semantics[valid] = semantics[
            valid_indices[:, 0], valid_indices[:, 1], valid_indices[:, 2]]
        pred_instances[valid] = instances[
            valid_indices[:, 0], valid_indices[:, 1], valid_indices[:, 2]]

    pred_semantics = pred_semantics.astype(np.int32)
    invalid_semantics = (
        (pred_semantics == empty_label) |
        (pred_semantics < 1) |
        (pred_semantics >= len(PANOCC_LIDAR_CLASS_NAMES)))
    pred_semantics[invalid_semantics] = 0
    pred_instances[invalid_semantics] = 0
    return pred_semantics, pred_instances.astype(np.int32)


class Metric_LidarPanopticSeg:
    """PanoOcc/nuScenes-style point-level panoptic segmentation metrics."""

    def __init__(self,
                 num_classes=17,
                 ignore_index=(0,),
                 min_num_points=20,
                 id_offset=100000000):
        self.class_names = PANOCC_LIDAR_CLASS_NAMES
        self.num_classes = num_classes
        self.ignore_index = np.array(ignore_index, dtype=int)
        self.include = np.array(
            [i for i in range(num_classes) if i not in self.ignore_index],
            dtype=int)
        self.min_num_points = min_num_points
        self.id_offset = id_offset
        self.eps = 1e-15
        self.reset()

    def reset(self):
        self.confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64)
        self.pan_tp = np.zeros(self.num_classes, dtype=np.int64)
        self.pan_iou = np.zeros(self.num_classes, dtype=np.float64)
        self.pan_fp = np.zeros(self.num_classes, dtype=np.int64)
        self.pan_fn = np.zeros(self.num_classes, dtype=np.int64)
        self.cnt = 0

    def add_batch(self, semantics_pred, semantics_gt, instances_pred, instances_gt):
        semantics_pred = np.asarray(semantics_pred, dtype=np.int32).reshape(-1)
        semantics_gt = np.asarray(semantics_gt, dtype=np.int32).reshape(-1)
        instances_pred = np.asarray(instances_pred, dtype=np.int64).reshape(-1)
        instances_gt = np.asarray(instances_gt, dtype=np.int64).reshape(-1)
        if semantics_pred.shape != semantics_gt.shape:
            raise ValueError('semantic prediction/GT shapes do not match')
        self.cnt += 1
        self._add_semantic_sample(semantics_pred, semantics_gt)
        self._add_panoptic_sample(
            semantics_pred, semantics_gt, instances_pred, instances_gt)

    def _add_semantic_sample(self, semantics_pred, semantics_gt):
        valid = (
            (semantics_pred >= 0) & (semantics_pred < self.num_classes) &
            (semantics_gt >= 0) & (semantics_gt < self.num_classes))
        indexes = np.stack([semantics_pred[valid], semantics_gt[valid]], axis=0)
        np.add.at(self.confusion_matrix, tuple(indexes), 1)

    def _add_panoptic_sample(self, semantics_pred, semantics_gt,
                             instances_pred, instances_gt):
        instances_pred = instances_pred + 1
        instances_gt = instances_gt + 1

        for cl in self.ignore_index:
            keep = semantics_gt != cl
            semantics_pred = semantics_pred[keep]
            semantics_gt = semantics_gt[keep]
            instances_pred = instances_pred[keep]
            instances_gt = instances_gt[keep]

        for cl in self.include:
            pred_mask = semantics_pred == cl
            gt_mask = semantics_gt == cl
            pred_inst = instances_pred * pred_mask.astype(np.int64)
            gt_inst = instances_gt * gt_mask.astype(np.int64)

            unique_pred, counts_pred = np.unique(
                pred_inst[pred_inst > 0], return_counts=True)
            unique_gt, counts_gt = np.unique(
                gt_inst[gt_inst > 0], return_counts=True)
            id2idx_pred = {inst_id: idx for idx, inst_id in enumerate(unique_pred)}
            id2idx_gt = {inst_id: idx for idx, inst_id in enumerate(unique_gt)}
            matched_pred = np.zeros(unique_pred.shape[0], dtype=np.bool_)
            matched_gt = np.zeros(unique_gt.shape[0], dtype=np.bool_)

            valid_combos = (pred_inst > 0) & (gt_inst > 0)
            id_offset_combo = (
                pred_inst[valid_combos] +
                self.id_offset * gt_inst[valid_combos])
            unique_combo, counts_combo = np.unique(
                id_offset_combo, return_counts=True)

            if unique_combo.shape[0] > 0:
                gt_labels = unique_combo // self.id_offset
                pred_labels = unique_combo % self.id_offset
                gt_areas = np.array([counts_gt[id2idx_gt[i]] for i in gt_labels])
                pred_areas = np.array(
                    [counts_pred[id2idx_pred[i]] for i in pred_labels])
                intersections = counts_combo
                unions = gt_areas + pred_areas - intersections
                ious = intersections.astype(np.float64) / unions.astype(np.float64)

                tp_indexes = ious > 0.5
                self.pan_tp[cl] += np.sum(tp_indexes)
                self.pan_iou[cl] += np.sum(ious[tp_indexes])

                matched_gt[[id2idx_gt[i] for i in gt_labels[tp_indexes]]] = True
                matched_pred[
                    [id2idx_pred[i] for i in pred_labels[tp_indexes]]] = True

            if counts_gt.shape[0] > 0:
                self.pan_fn[cl] += np.sum(
                    (counts_gt >= self.min_num_points) & (~matched_gt))
            if counts_pred.shape[0] > 0:
                self.pan_fp[cl] += np.sum(
                    (counts_pred >= self.min_num_points) & (~matched_pred))

    def _iou(self):
        conf = self.confusion_matrix.copy().astype(np.float64)
        conf[:, self.ignore_index] = 0
        tp = conf.diagonal()
        fp = conf.sum(axis=1) - tp
        fn = conf.sum(axis=0) - tp
        iou = tp / np.maximum(tp + fp + fn, self.eps)
        return iou

    def count_pq(self):
        sq_all = self.pan_iou.astype(np.float64) / np.maximum(
            self.pan_tp.astype(np.float64), self.eps)
        rq_all = self.pan_tp.astype(np.float64) / np.maximum(
            self.pan_tp.astype(np.float64) + 0.5 * self.pan_fp.astype(np.float64)
            + 0.5 * self.pan_fn.astype(np.float64), self.eps)
        pq_all = sq_all * rq_all
        iou_all = self._iou()

        pq = float(np.mean(pq_all[self.include]))
        sq = float(np.mean(sq_all[self.include]))
        rq = float(np.mean(rq_all[self.include]))
        miou = float(np.mean(iou_all[self.include]))

        thing_ids = np.array(PANOCC_THING_CLASS_IDS, dtype=int)
        stuff_ids = np.array(PANOCC_STUFF_CLASS_IDS, dtype=int)
        pq_things = float(np.mean(pq_all[thing_ids]))
        rq_things = float(np.mean(rq_all[thing_ids]))
        sq_things = float(np.mean(sq_all[thing_ids]))
        pq_stuff = float(np.mean(pq_all[stuff_ids]))
        rq_stuff = float(np.mean(rq_all[stuff_ids]))
        sq_stuff = float(np.mean(sq_all[stuff_ids]))
        pq_dagger = float(np.mean(
            [pq_all[i] for i in thing_ids] +
            [iou_all[i] for i in stuff_ids]))

        table = PrettyTable(['Class', 'IoU', 'PQ', 'RQ', 'SQ'])
        table.float_format = '.4'
        table.add_row(['all', miou, pq, rq, sq])
        for class_id in self.include:
            table.add_row([
                self.class_names[class_id],
                iou_all[class_id],
                pq_all[class_id],
                rq_all[class_id],
                sq_all[class_id],
            ])
        print(table)

        return {
            'LidarPQ': pq,
            'LidarPQDagger': pq_dagger,
            'LidarSQ': sq,
            'LidarRQ': rq,
            'LidarMIoU': miou,
            'LidarPQThings': pq_things,
            'LidarRQThings': rq_things,
            'LidarSQThings': sq_things,
            'LidarPQStuff': pq_stuff,
            'LidarRQStuff': rq_stuff,
            'LidarSQStuff': sq_stuff,
        }
