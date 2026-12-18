import numpy as np
import torch


OCC_CLASS_NAMES = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk',
    'terrain', 'manmade', 'vegetation', 'free'
]

DET_CLASS_NAMES = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

THING_CLASS_NAMES = {
    'car', 'truck', 'construction_vehicle', 'bus',
    'trailer', 'motorcycle', 'bicycle', 'pedestrian'
}


def _as_numpy(data):
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def _as_tensor(data, dtype=torch.float32):
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().to(dtype=dtype)
    return torch.as_tensor(data, dtype=dtype)


def _to_3tuple(value):
    if np.isscalar(value):
        scalar = float(value)
        return (scalar, scalar, scalar)
    if len(value) != 3:
        raise ValueError(f'voxel_size must be a scalar or length-3 sequence, got {value}')
    return tuple(float(v) for v in value)


def _unwrap_det_result(det_result):
    if det_result is None:
        return None
    if 'pts_bbox' in det_result:
        return det_result['pts_bbox']
    if 'img_bbox' in det_result:
        return det_result['img_bbox']
    return det_result


def _extract_boxes_scores_labels(det_result):
    det_result = _unwrap_det_result(det_result)
    if det_result is None:
        return None, None, None, None, None
    required_keys = ('boxes_3d', 'scores_3d', 'labels_3d')
    if not all(key in det_result for key in required_keys):
        return None, None, None, None, None

    boxes = det_result['boxes_3d']
    if len(boxes) == 0:
        device = torch.device('cpu')
        return (
            torch.empty((0, 3), dtype=torch.float32, device=device),
            torch.empty((0, 3), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )

    box_tensor = _as_tensor(boxes.tensor if hasattr(boxes, 'tensor') else boxes)
    if hasattr(boxes, 'gravity_center'):
        centers = _as_tensor(boxes.gravity_center)
    else:
        centers = box_tensor[:, :3]

    sizes = box_tensor[:, 3:6].clamp(min=1e-3)
    if box_tensor.shape[1] > 6:
        yaw = box_tensor[:, 6]
    else:
        yaw = box_tensor.new_zeros(box_tensor.shape[0])

    scores = _as_tensor(det_result['scores_3d'])
    labels = _as_tensor(det_result['labels_3d'], dtype=torch.long)
    return centers, sizes, yaw, scores, labels


def _voxel_centers(grid_shape, pc_range, voxel_size):
    if len(grid_shape) != 3:
        raise ValueError(f'Expected 3D occupancy grid, got shape {grid_shape}')
    if len(pc_range) != 6:
        raise ValueError(f'pc_range must have 6 values, got {pc_range}')

    vx, vy, vz = _to_3tuple(voxel_size)
    w, h, d = [int(dim) for dim in grid_shape]
    x_min, y_min, z_min = [float(v) for v in pc_range[:3]]

    xs = torch.arange(w, dtype=torch.float32).view(w, 1, 1).expand(w, h, d)
    ys = torch.arange(h, dtype=torch.float32).view(1, h, 1).expand(w, h, d)
    zs = torch.arange(d, dtype=torch.float32).view(1, 1, d).expand(w, h, d)

    xs = xs * vx + x_min + vx * 0.5
    ys = ys * vy + y_min + vy * 0.5
    zs = zs * vz + z_min + vz * 0.5
    return torch.stack((xs, ys, zs), dim=-1).reshape(-1, 3)


def _bbox_mask_probabilities(centers, sizes, yaw, points, mask_logit_scale):
    if centers.numel() == 0 or points.numel() == 0:
        return centers.new_zeros((centers.shape[0], points.shape[0]))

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
    logits = (margin * float(mask_logit_scale)).clamp(min=-20.0, max=20.0)
    return torch.sigmoid(logits)


def composition_options(evaluation):
    defaults = dict(pc_range=[-40., -40., -1., 40., 40., 5.4], voxel_size=[.4, .4, .4],
                    score_threshold=.6, mask_threshold=.3, overlap_threshold=.8,
                    mask_logit_scale=10., chunk_size=65536, restrict_to_occupied=True,
                    clear_uninstanced_things=True)
    return {key: evaluation.get('panoptic_' + key, value) for key, value in defaults.items()}


def build_pado_panoptic_prediction(sem_pred,
                                   det_result,
                                   pc_range,
                                   voxel_size,
                                   score_threshold=0.6,
                                   mask_threshold=0.3,
                                   overlap_threshold=0.8,
                                   mask_logit_scale=10.0,
                                   chunk_size=65536,
                                   restrict_to_occupied=True,
                                   clear_uninstanced_things=True,
                                   empty_label=17,
                                   det_class_names=None):
    """Merge PaDO semantic occupancy and detection boxes into panoptic grids.

    SparseOcc predicts query masks directly. PaDO already has occupancy
    semantics plus 3D boxes, so this eval-only path builds box-shaped soft masks
    with the same score/overlap merge rule used by SparseOcc panoptic inference.
    """
    sem_pred = _as_numpy(sem_pred).astype(np.int64)
    pano_sem = sem_pred.copy()
    pano_inst = np.zeros_like(sem_pred, dtype=np.int32)

    if clear_uninstanced_things:
        thing_occ_class_ids = [
            class_id for class_id, class_name in enumerate(OCC_CLASS_NAMES)
            if class_name in THING_CLASS_NAMES
        ]
        pano_sem[np.isin(pano_sem, thing_occ_class_ids)] = int(empty_label)

    centers, sizes, yaw, scores, labels = _extract_boxes_scores_labels(det_result)
    if centers is None or centers.numel() == 0:
        return pano_sem, pano_inst

    det_class_names = det_class_names or DET_CLASS_NAMES
    det_to_occ_class = {
        det_id: OCC_CLASS_NAMES.index(class_name)
        for det_id, class_name in enumerate(det_class_names)
        if class_name in OCC_CLASS_NAMES
    }
    thing_det_ids = {
        det_id for det_id, class_name in enumerate(det_class_names)
        if class_name in THING_CLASS_NAMES
    }

    keep = scores > float(score_threshold)
    if len(thing_det_ids) > 0:
        thing_mask = torch.zeros_like(labels, dtype=torch.bool)
        for det_id in thing_det_ids:
            thing_mask |= labels == int(det_id)
        keep &= thing_mask
    else:
        keep &= torch.zeros_like(labels, dtype=torch.bool)

    if keep.sum().item() == 0:
        return pano_sem, pano_inst

    centers = centers[keep]
    sizes = sizes[keep]
    yaw = yaw[keep]
    scores = scores[keep]
    labels = labels[keep]

    points = _voxel_centers(sem_pred.shape, pc_range, voxel_size)
    num_boxes = int(scores.shape[0])
    num_voxels = int(points.shape[0])
    flat_sem = sem_pred.reshape(-1)
    occupied_np = flat_sem != int(empty_label)
    occupied = torch.from_numpy(occupied_np)

    chunk_size = int(chunk_size) if chunk_size is not None else num_voxels
    chunk_size = max(1, chunk_size)

    best_ids = torch.zeros(num_voxels, dtype=torch.long)
    best_probs = torch.zeros(num_voxels, dtype=torch.float32)
    assigned_area = torch.zeros(num_boxes, dtype=torch.long)
    original_area = torch.zeros(num_boxes, dtype=torch.long)

    for start in range(0, num_voxels, chunk_size):
        end = min(start + chunk_size, num_voxels)
        probs = _bbox_mask_probabilities(
            centers, sizes, yaw, points[start:end], mask_logit_scale)
        weighted_probs = probs * scores.view(-1, 1)
        _, chunk_best_ids = weighted_probs.max(dim=0)
        raw_best_probs = probs[
            chunk_best_ids, torch.arange(end - start, dtype=torch.long)]

        best_ids[start:end] = chunk_best_ids
        best_probs[start:end] = raw_best_probs
        if restrict_to_occupied:
            chunk_occupied = occupied[start:end]
            assigned_area += torch.bincount(
                chunk_best_ids[chunk_occupied], minlength=num_boxes)
            original_area += (
                (probs >= float(mask_threshold)) & chunk_occupied.unsqueeze(0)
            ).sum(dim=1).long()
        else:
            assigned_area += torch.bincount(chunk_best_ids, minlength=num_boxes)
            original_area += (probs >= float(mask_threshold)).sum(dim=1).long()

    best_ids_np = best_ids.numpy()
    best_probs_np = best_probs.numpy()
    assigned_area_np = assigned_area.numpy()
    original_area_np = original_area.numpy()
    current_segment_id = 0
    for box_idx in range(num_boxes):
        if original_area_np[box_idx] <= 0 or assigned_area_np[box_idx] <= 0:
            continue
        if assigned_area_np[box_idx] / original_area_np[box_idx] < float(overlap_threshold):
            continue

        mask = (best_ids_np == box_idx) & (best_probs_np >= float(mask_threshold))
        if restrict_to_occupied:
            mask &= occupied_np
        if not mask.any():
            continue

        det_label = int(labels[box_idx].item())
        occ_class_id = det_to_occ_class.get(det_label, None)
        if occ_class_id is None:
            continue

        current_segment_id += 1
        pano_sem.reshape(-1)[mask] = occ_class_id
        pano_inst.reshape(-1)[mask] = current_segment_id

    return pano_sem.astype(np.int64), pano_inst.astype(np.int32)
