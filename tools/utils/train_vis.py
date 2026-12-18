import os
import shutil
import json
import math

import cv2
import numpy as np
from mmcv.runner import HOOKS, Hook, get_dist_info
from torch import nn

EMPTY_RGB = np.array([1.0, 1.0, 1.0], dtype=np.float32)
DEFAULT_RGB = np.array([0.72, 0.72, 0.72], dtype=np.float32)
SURROUNDOCC_NAME_TO_RGB = {
    'noise': np.array([0, 0, 0], dtype=np.float32) / 255.0,
    'barrier': np.array([255, 120, 50], dtype=np.float32) / 255.0,
    'bicycle': np.array([255, 192, 203], dtype=np.float32) / 255.0,
    'bus': np.array([255, 255, 0], dtype=np.float32) / 255.0,
    'car': np.array([0, 150, 245], dtype=np.float32) / 255.0,
    'construction_vehicle': np.array([0, 255, 255], dtype=np.float32) / 255.0,
    'motorcycle': np.array([255, 127, 0], dtype=np.float32) / 255.0,
    'pedestrian': np.array([255, 0, 0], dtype=np.float32) / 255.0,
    'traffic_cone': np.array([255, 240, 150], dtype=np.float32) / 255.0,
    'trailer': np.array([135, 60, 0], dtype=np.float32) / 255.0,
    'truck': np.array([160, 32, 240], dtype=np.float32) / 255.0,
    'driveable_surface': np.array([255, 0, 255], dtype=np.float32) / 255.0,
    'other_flat': np.array([139, 137, 137], dtype=np.float32) / 255.0,
    'sidewalk': np.array([75, 0, 75], dtype=np.float32) / 255.0,
    'terrain': np.array([150, 240, 80], dtype=np.float32) / 255.0,
    'manmade': np.array([230, 230, 250], dtype=np.float32) / 255.0,
    'vegetation': np.array([0, 175, 0], dtype=np.float32) / 255.0,
}

OCC3D_NAME_TO_RGB = {
    'others': np.array([0, 0, 0], dtype=np.float32) / 255.0,
    'barrier': np.array([112, 128, 144], dtype=np.float32) / 255.0,
    'bicycle': np.array([220, 20, 60], dtype=np.float32) / 255.0,
    'bus': np.array([255, 69, 0], dtype=np.float32) / 255.0,
    'car': np.array([255, 158, 0], dtype=np.float32) / 255.0,
    'construction_vehicle': np.array([255, 158, 0], dtype=np.float32) / 255.0,
    'motorcycle': np.array([255, 61, 99], dtype=np.float32) / 255.0,
    'pedestrian': np.array([0, 0, 230], dtype=np.float32) / 255.0,
    'traffic_cone': np.array([47, 79, 79], dtype=np.float32) / 255.0,
    'trailer': np.array([255, 140, 0], dtype=np.float32) / 255.0,
    'truck': np.array([255, 99, 71], dtype=np.float32) / 255.0,
    'driveable_surface': np.array([0, 207, 191], dtype=np.float32) / 255.0,
    'other_flat': np.array([175, 0, 75], dtype=np.float32) / 255.0,
    'sidewalk': np.array([75, 0, 75], dtype=np.float32) / 255.0,
    'terrain': np.array([112, 180, 60], dtype=np.float32) / 255.0,
    'manmade': np.array([222, 184, 135], dtype=np.float32) / 255.0,
    'vegetation': np.array([0, 175, 0], dtype=np.float32) / 255.0,
}

CAMERA_GRID_ORDER = (
    'CAM_FRONT_LEFT',
    'CAM_FRONT',
    'CAM_FRONT_RIGHT',
    'CAM_BACK_LEFT',
    'CAM_BACK',
    'CAM_BACK_RIGHT',
)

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

DET_GT_BOX_COLOR = np.array([0, 220, 80], dtype=np.uint8)
DET_PRED_BOX_COLOR = np.array([230, 70, 70], dtype=np.uint8)
DET_MATCH_COLOR = np.array([255, 210, 0], dtype=np.uint8)
DET_QUERY_DEFAULT_COLOR = np.array([60, 100, 220], dtype=np.uint8)
OCC_COMPARE_CORRECT = np.array([90, 200, 120], dtype=np.uint8)
OCC_COMPARE_GT_ONLY = np.array([80, 140, 255], dtype=np.uint8)
OCC_COMPARE_PRED_ONLY = np.array([255, 110, 90], dtype=np.uint8)
OCC_COMPARE_MISMATCH = np.array([255, 190, 40], dtype=np.uint8)
DET_VIS_CLASS_COLORS = np.array(
    [
        [220, 80, 80],
        [80, 160, 240],
        [255, 180, 30],
        [50, 190, 120],
        [155, 100, 220],
        [240, 100, 180],
        [90, 200, 200],
        [200, 140, 70],
        [120, 120, 120],
        [255, 110, 0],
    ],
    dtype=np.uint8,
)


def _is_parallel(model):
    parallel_type = (
        nn.parallel.DataParallel,
        nn.parallel.DistributedDataParallel,
    )
    return isinstance(model, parallel_type)


def _unwrap_model(model):
    return model.module if _is_parallel(model) else model


def _sanitize_name(text):
    text = str(text)
    safe = []
    for char in text:
        if char.isalnum() or char in ('-', '_'):
            safe.append(char)
        else:
            safe.append('_')
    return ''.join(safe).strip('_')


def _to_numpy(data):
    if hasattr(data, 'detach'):
        data = data.detach().cpu().numpy()
    return np.asarray(data)


def _prepare_image(image):
    image = _to_numpy(image)
    if image.ndim == 3 and image.shape[0] in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    if image.ndim == 3 and image.shape[-1] == 3:
        image = image[..., ::-1]

    image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    return np.clip(image, 0.0, 1.0)


def _canonical_camera_name(source):
    if source is None:
        return None

    text = str(source).replace('\\', '/').upper()
    aliases = (
        ('CAM_FRONT_LEFT', ('CAM_FRONT_LEFT', 'FRONT_LEFT')),
        ('CAM_FRONT_RIGHT', ('CAM_FRONT_RIGHT', 'FRONT_RIGHT')),
        ('CAM_FRONT', ('CAM_FRONT',)),
        ('CAM_BACK_LEFT', ('CAM_BACK_LEFT', 'BACK_LEFT')),
        ('CAM_BACK_RIGHT', ('CAM_BACK_RIGHT', 'BACK_RIGHT')),
        ('CAM_BACK', ('CAM_BACK',)),
    )

    for canonical, patterns in aliases:
        if any(pattern in text for pattern in patterns):
            return canonical
    return None


def _reorder_camera_images(images, image_keys):
    images = list(images[:6])
    image_keys = list(image_keys[:len(images)]) if image_keys is not None else []

    if not image_keys:
        return images

    keyed = []
    unknown = []
    for index, image in enumerate(images):
        key = image_keys[index] if index < len(image_keys) else None
        camera_name = _canonical_camera_name(key)
        if camera_name is None:
            unknown.append(image)
        else:
            keyed.append((camera_name, image))

    if not keyed:
        return images

    camera_to_image = {}
    for camera_name, image in keyed:
        camera_to_image.setdefault(camera_name, image)

    ordered = [camera_to_image[name] for name in CAMERA_GRID_ORDER if name in camera_to_image]
    ordered.extend(unknown)

    for image in images:
        if all(image is not existing for existing in ordered):
            ordered.append(image)

    return ordered[:6]


def _build_camera_mosaic(images, image_keys=None, gap=4):
    images = _reorder_camera_images(images, image_keys)
    images = [_prepare_image(image) for image in images[:6]]
    if not images:
        return np.zeros((32, 32, 3), dtype=np.float32)

    height = max(image.shape[0] for image in images)
    width = max(image.shape[1] for image in images)

    padded = []
    for image in images:
        canvas = np.zeros((height, width, 3), dtype=np.float32)
        canvas[:image.shape[0], :image.shape[1]] = image
        padded.append(canvas)

    while len(padded) < 6:
        padded.append(np.zeros((height, width, 3), dtype=np.float32))

    hgap = np.ones((height, gap, 3), dtype=np.float32)
    vgap = np.ones((gap, width * 3 + gap * 2, 3), dtype=np.float32)

    top = np.concatenate([padded[0], hgap, padded[1], hgap, padded[2]], axis=1)
    bottom = np.concatenate([padded[3], hgap, padded[4], hgap, padded[5]], axis=1)
    return np.concatenate([top, vgap, bottom], axis=0)

def _build_named_palette(occ_names):
    if occ_names is None:
        return None

    first_name = occ_names[0] if occ_names else None
    if first_name == 'noise':
        palette_map = SURROUNDOCC_NAME_TO_RGB
    elif first_name == 'others':
        palette_map = OCC3D_NAME_TO_RGB
    else:
        palette_map = {}

    palette = []
    for name in occ_names:
        palette.append(palette_map.get(name, DEFAULT_RGB))
    return np.asarray(palette, dtype=np.float32)


def _build_fallback_palette(num_classes):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    cmap = plt.get_cmap('tab20')
    palette = [cmap(i % cmap.N)[:3] for i in range(max(1, num_classes))]
    return np.asarray(palette, dtype=np.float32)


def _collapse_occ_to_bev(occ, valid_mask, empty_label, ignore_label):
    occ = _to_numpy(occ).astype(np.int32)
    valid_mask = _to_numpy(valid_mask).astype(bool)

    visible = valid_mask.copy()
    if empty_label is not None:
        visible &= occ != int(empty_label)
    if ignore_label is not None:
        visible &= occ != int(ignore_label)

    bev = np.full(occ.shape[:2], -1, dtype=np.int32)
    for z in range(occ.shape[2] - 1, -1, -1):
        update_mask = visible[:, :, z] & (bev == -1)
        bev[update_mask] = occ[:, :, z][update_mask]

    return np.flipud(bev.T), int(visible.sum())


def _colorize_bev(bev, palette):
    color = np.tile(EMPTY_RGB, (bev.shape[0], bev.shape[1], 1))
    for class_id, rgb in enumerate(palette):
        color[bev == class_id] = rgb
    return color


def _build_box_palette(occ_names, occ_palette):
    if occ_names is None:
        return _build_fallback_palette(len(DET_CLASS_NAMES))

    occ_name_to_color = {
        name: occ_palette[idx]
        for idx, name in enumerate(occ_names)
        if idx < len(occ_palette)
    }
    colors = []
    for det_name in DET_CLASS_NAMES:
        colors.append(occ_name_to_color.get(det_name, DEFAULT_RGB))
    return np.asarray(colors, dtype=np.float32)


def _resolve_occ_palette(occ_names, gt_occ, pred_occ):
    if occ_names is None:
        max_class = int(max(_to_numpy(gt_occ).max(), _to_numpy(pred_occ).max()))
        num_classes = max_class + 1
        palette = _build_fallback_palette(num_classes)
    else:
        num_classes = len(occ_names)
        palette = _build_named_palette(occ_names)
        if palette is None:
            palette = _build_fallback_palette(num_classes)
    return palette


def _rgb_float_to_uint8(image):
    image = _to_numpy(image).astype(np.float32)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.max() <= 1.0:
        image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def _cv_add_title(image, title, height=34):
    image = _rgb_float_to_uint8(image)
    canvas = np.full((image.shape[0] + height, image.shape[1], 3), 255, dtype=np.uint8)
    canvas[height:] = image
    cv2.putText(
        canvas,
        title,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _build_occ_bev_rgb(occ, valid_mask, palette, empty_label, ignore_label):
    bev, _ = _collapse_occ_to_bev(
        occ,
        valid_mask,
        empty_label=empty_label,
        ignore_label=ignore_label,
    )
    return _rgb_float_to_uint8(_colorize_bev(bev, palette))


def _build_occ_compare_rgb(gt_occ, pred_occ, valid_mask, empty_label, ignore_label):
    gt_bev, _ = _collapse_occ_to_bev(
        gt_occ,
        valid_mask,
        empty_label=empty_label,
        ignore_label=ignore_label,
    )
    pred_bev, _ = _collapse_occ_to_bev(
        pred_occ,
        valid_mask,
        empty_label=empty_label,
        ignore_label=ignore_label,
    )

    compare = np.full((gt_bev.shape[0], gt_bev.shape[1], 3), 255, dtype=np.uint8)
    gt_visible = gt_bev >= 0
    pred_visible = pred_bev >= 0
    both = gt_visible & pred_visible
    compare[both & (gt_bev == pred_bev)] = OCC_COMPARE_CORRECT
    compare[both & (gt_bev != pred_bev)] = OCC_COMPARE_MISMATCH
    compare[gt_visible & (~pred_visible)] = OCC_COMPARE_GT_ONLY
    compare[pred_visible & (~gt_visible)] = OCC_COMPARE_PRED_ONLY
    return compare


def _det_class_color(class_id):
    if 0 <= int(class_id) < len(DET_VIS_CLASS_COLORS):
        return DET_VIS_CLASS_COLORS[int(class_id)]
    return DET_QUERY_DEFAULT_COLOR


def _world_to_bev_pixel(point_xy, pc_range, image_shape):
    pc_range = _to_numpy(pc_range).astype(np.float32)
    height, width = image_shape[:2]
    x = float(point_xy[0])
    y = float(point_xy[1])
    u = (x - pc_range[0]) / max(float(pc_range[3] - pc_range[0]), 1e-6) * (width - 1)
    v = (pc_range[4] - y) / max(float(pc_range[4] - pc_range[1]), 1e-6) * (height - 1)
    return int(round(u)), int(round(v))


def _make_det_bev_base(pc_range, size=560, grid_step=10.0):
    canvas = np.full((size, size, 3), 252, dtype=np.uint8)
    pc_range = _to_numpy(pc_range).astype(np.float32)

    x_vals = np.arange(
        math.ceil(float(pc_range[0]) / grid_step) * grid_step,
        float(pc_range[3]) + 0.5 * grid_step,
        grid_step,
        dtype=np.float32,
    )
    y_vals = np.arange(
        math.ceil(float(pc_range[1]) / grid_step) * grid_step,
        float(pc_range[4]) + 0.5 * grid_step,
        grid_step,
        dtype=np.float32,
    )

    for x in x_vals:
        p0 = _world_to_bev_pixel(np.array([x, pc_range[1]], dtype=np.float32), pc_range, canvas.shape[:2])
        p1 = _world_to_bev_pixel(np.array([x, pc_range[4]], dtype=np.float32), pc_range, canvas.shape[:2])
        cv2.line(canvas, p0, p1, (230, 230, 230), 1, cv2.LINE_AA)

    for y in y_vals:
        p0 = _world_to_bev_pixel(np.array([pc_range[0], y], dtype=np.float32), pc_range, canvas.shape[:2])
        p1 = _world_to_bev_pixel(np.array([pc_range[3], y], dtype=np.float32), pc_range, canvas.shape[:2])
        cv2.line(canvas, p0, p1, (230, 230, 230), 1, cv2.LINE_AA)

    origin_x0 = _world_to_bev_pixel(np.array([0.0, pc_range[1]], dtype=np.float32), pc_range, canvas.shape[:2])
    origin_x1 = _world_to_bev_pixel(np.array([0.0, pc_range[4]], dtype=np.float32), pc_range, canvas.shape[:2])
    origin_y0 = _world_to_bev_pixel(np.array([pc_range[0], 0.0], dtype=np.float32), pc_range, canvas.shape[:2])
    origin_y1 = _world_to_bev_pixel(np.array([pc_range[3], 0.0], dtype=np.float32), pc_range, canvas.shape[:2])
    cv2.line(canvas, origin_x0, origin_x1, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(canvas, origin_y0, origin_y1, (180, 180, 180), 1, cv2.LINE_AA)
    return canvas


def _oriented_box_corners_3d(box):
    box = np.asarray(box, dtype=np.float32)
    cx, cy, cz, w, l, h, yaw = box[:7]

    # Match MMDet3D LiDAR box convention directly:
    # box = [cx, cy, cz, x_size, y_size, z_size, yaw]
    # where yaw rotates the local (x, y) box axes in the LiDAR frame.
    x_corners = (w / 2.0) * np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float32)
    y_corners = (l / 2.0) * np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float32)
    z_corners = (h / 2.0) * np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float32)
    corners = np.stack([x_corners, y_corners, z_corners], axis=1)

    cos_yaw = math.cos(float(yaw))
    sin_yaw = math.sin(float(yaw))
    rotation = np.array(
        [[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    corners = corners @ rotation.T
    corners += np.array([cx, cy, cz], dtype=np.float32)
    return corners


def _oriented_box_corners_2d(box):
    corners_3d = _oriented_box_corners_3d(box)
    return corners_3d[[0, 3, 7, 4], :2]


def _draw_world_boxes_bev(image,
                          boxes_world,
                          labels,
                          pc_range,
                          scores=None,
                          line_color=None,
                          annotate=True):
    canvas = image.copy()
    boxes_world = _to_numpy(boxes_world)
    labels = _to_numpy(labels).astype(np.int32, copy=False) if labels is not None else None
    scores = _to_numpy(scores) if scores is not None else None
    if boxes_world.size == 0:
        return canvas

    for idx, box in enumerate(boxes_world):
        corners = _oriented_box_corners_2d(box)
        points = np.array(
            [_world_to_bev_pixel(corner, pc_range, canvas.shape[:2]) for corner in corners],
            dtype=np.int32,
        )
        label = int(labels[idx]) if labels is not None and idx < len(labels) else -1
        color = line_color if line_color is not None else _det_class_color(label)
        cv2.polylines(canvas, [points.reshape(-1, 1, 2)], isClosed=True, color=color.tolist(), thickness=2)

        center_px = _world_to_bev_pixel(box[:2], pc_range, canvas.shape[:2])
        cv2.circle(canvas, center_px, 3, color.tolist(), thickness=-1)
        if annotate:
            label_name = DET_CLASS_NAMES[label] if 0 <= label < len(DET_CLASS_NAMES) else f'cls{label}'
            score_text = f" {scores[idx]:.2f}" if scores is not None and idx < len(scores) else ""
            cv2.putText(
                canvas,
                f"{label_name}{score_text}",
                (center_px[0] + 4, max(14, center_px[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color.tolist(),
                1,
                cv2.LINE_AA,
            )
    return canvas


def _select_det_vis_indices(scores, matched_query_indices, topk=None):
    scores = _to_numpy(scores).reshape(-1)
    matched = sorted({int(idx) for idx in matched_query_indices if 0 <= int(idx) < scores.shape[0]})
    if matched:
        ordered = sorted(matched, key=lambda idx: float(scores[idx]), reverse=True)
        if topk is not None and int(topk) > 0:
            ordered = ordered[:max(1, min(int(topk), len(ordered)))]
        return ordered

    if scores.size == 0:
        return []
    if topk is None or int(topk) <= 0:
        topk = min(20, scores.shape[0])
    topk = max(1, min(int(topk), scores.shape[0]))
    return np.argsort(-scores)[:topk].astype(np.int32).tolist()


def _select_det_vis_indices_with_unmatched(scores,
                                           matched_query_indices,
                                           topk=None,
                                           unmatched_topk=None):
    scores = _to_numpy(scores).reshape(-1)
    if scores.size == 0:
        return []

    matched = _select_det_vis_indices(scores, matched_query_indices, topk=topk)
    matched_set = set(matched)

    if unmatched_topk is None:
        if topk is None or int(topk) <= 0:
            unmatched_topk = min(20, scores.shape[0])
        else:
            unmatched_topk = int(topk)
    unmatched_topk = max(0, min(int(unmatched_topk), scores.shape[0]))

    ranked = np.argsort(-scores).astype(np.int32).tolist()
    selected = list(matched)
    for idx in ranked:
        idx = int(idx)
        if idx in matched_set:
            continue
        selected.append(idx)
        if len(selected) >= len(matched) + unmatched_topk:
            break

    seen = set()
    ordered = []
    for idx in selected:
        if idx in seen:
            continue
        ordered.append(idx)
        seen.add(idx)
    return ordered


def _draw_query_centers_bev(image,
                            centers_world,
                            labels,
                            scores,
                            matched_query_indices,
                            pc_range,
                            max_queries=None,
                            highlight_matched=True):
    canvas = image.copy()
    centers_world = _to_numpy(centers_world)
    labels = _to_numpy(labels).astype(np.int32, copy=False)
    scores = _to_numpy(scores).reshape(-1)
    vis_indices = _select_det_vis_indices(scores, matched_query_indices, topk=max_queries)
    matched_set = set(int(idx) for idx in matched_query_indices)

    for query_index in vis_indices:
        center_px = _world_to_bev_pixel(centers_world[query_index, :2], pc_range, canvas.shape[:2])
        is_matched = query_index in matched_set
        color = DET_MATCH_COLOR if (highlight_matched and is_matched) else _det_class_color(int(labels[query_index]))
        radius = 5 if is_matched else max(2, int(round(2 + float(scores[query_index]) * 3)))
        cv2.circle(canvas, center_px, radius, color.tolist(), thickness=-1)
        cv2.putText(
            canvas,
            f"q{query_index}:{scores[query_index]:.2f}",
            (center_px[0] + 4, center_px[1] + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color.tolist(),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _select_box_loss_vis_indices(scores, topk=None, descending=True):
    scores = _to_numpy(scores).reshape(-1)
    if scores.size == 0:
        return []
    if topk is None or int(topk) <= 0:
        topk = scores.shape[0]
    topk = max(1, min(int(topk), scores.shape[0]))
    order = np.argsort(-scores) if descending else np.argsort(scores)
    return order[:topk].astype(np.int32).tolist()


def _draw_box_loss_primitives_bev(image,
                                  centers_world,
                                  box_labels,
                                  scores,
                                  q_indices,
                                  prim_local_indices,
                                  pc_range,
                                  topk=None,
                                  score_prefix='a',
                                  descending=True):
    canvas = image.copy()
    centers_world = _to_numpy(centers_world)
    box_labels = _to_numpy(box_labels).astype(np.int32, copy=False) if box_labels is not None else None
    scores = _to_numpy(scores).reshape(-1)
    q_indices = _to_numpy(q_indices).astype(np.int32, copy=False) if q_indices is not None else None
    prim_local_indices = _to_numpy(prim_local_indices).astype(np.int32, copy=False) \
        if prim_local_indices is not None else None

    vis_indices = _select_box_loss_vis_indices(scores, topk=topk, descending=descending)
    for primitive_idx in vis_indices:
        center_px = _world_to_bev_pixel(centers_world[primitive_idx, :2], pc_range, canvas.shape[:2])
        label = int(box_labels[primitive_idx]) if box_labels is not None and primitive_idx < len(box_labels) else -1
        color = _det_class_color(label)
        radius = max(3, int(round(2 + min(abs(float(scores[primitive_idx])), 3.0))))
        cv2.circle(canvas, center_px, radius, color.tolist(), thickness=-1)

        q_text = f"q{int(q_indices[primitive_idx])}" if q_indices is not None and primitive_idx < len(q_indices) else 'q?'
        p_text = f"p{int(prim_local_indices[primitive_idx])}" \
            if prim_local_indices is not None and primitive_idx < len(prim_local_indices) else 'p?'
        cv2.putText(
            canvas,
            f"{q_text}.{p_text} {score_prefix}{scores[primitive_idx]:.2f}",
            (center_px[0] + 4, center_px[1] + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color.tolist(),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _metric_stats(matched_pairs, key):
    values = [float(pair[key]) for pair in matched_pairs if key in pair and pair[key] is not None]
    if not values:
        return float('nan'), float('nan'), float('nan')
    return float(np.mean(values)), float(np.min(values)), float(np.max(values))


def _scalar_stats(values):
    values = _to_numpy(values).reshape(-1)
    if values.size == 0:
        return float('nan'), float('nan'), float('nan')
    return float(np.mean(values)), float(np.min(values)), float(np.max(values))


def _build_wandb_object3d(wandb_module, det_summary, topk=80, unmatched_topk=20):
    object3d_cls = getattr(wandb_module, 'Object3D', None)
    if object3d_cls is None or not hasattr(object3d_cls, 'from_point_cloud'):
        return None

    pred_boxes = _to_numpy(det_summary['bbox_preds_world'])
    pred_scores = _to_numpy(det_summary['pred_scores']).reshape(-1)
    pred_labels = _to_numpy(det_summary['pred_labels']).astype(np.int64, copy=False)
    gt_boxes = _to_numpy(det_summary['gt_bboxes_world'])
    gt_labels = _to_numpy(det_summary['gt_labels']).astype(np.int64, copy=False)
    matched_query_indices = det_summary.get('matched_query_indices', [])

    vis_indices = _select_det_vis_indices_with_unmatched(
        pred_scores,
        matched_query_indices,
        topk=topk,
        unmatched_topk=unmatched_topk,
    )
    matched_set = set(int(idx) for idx in matched_query_indices)

    point_rows = []
    boxes = []

    for query_index in vis_indices:
        center = pred_boxes[query_index][:3]
        if not np.isfinite(center).all():
            continue
        is_matched = int(query_index) in matched_set
        color = DET_MATCH_COLOR if is_matched else _det_class_color(int(pred_labels[query_index]))
        rounded_score = round(float(pred_scores[query_index]), 2)
        point_rows.append(
            [
                float(center[0]),
                float(center[1]),
                float(center[2]),
                float(color[0]),
                float(color[1]),
                float(color[2]),
            ]
        )

        corners = _oriented_box_corners_3d(pred_boxes[query_index])
        if np.isfinite(corners).all():
            label_name = DET_CLASS_NAMES[int(pred_labels[query_index])] \
                if 0 <= int(pred_labels[query_index]) < len(DET_CLASS_NAMES) else f'cls{int(pred_labels[query_index])}'
            prefix = 'matched' if is_matched else 'pred'
            boxes.append(
                {
                    'corners': corners.tolist(),
                    'color': color.astype(float).tolist(),
                    'label': f'{prefix} q{query_index} {label_name} {rounded_score:.2f}',
                    'score': rounded_score,
                }
            )

    for gt_idx, gt_box in enumerate(gt_boxes):
        center = gt_box[:3]
        if np.isfinite(center).all():
            point_rows.append(
                [
                    float(center[0]),
                    float(center[1]),
                    float(center[2]),
                    float(DET_GT_BOX_COLOR[0]),
                    float(DET_GT_BOX_COLOR[1]),
                    float(DET_GT_BOX_COLOR[2]),
                ]
            )

        corners = _oriented_box_corners_3d(gt_box)
        if np.isfinite(corners).all():
            label_name = DET_CLASS_NAMES[int(gt_labels[gt_idx])] \
                if 0 <= int(gt_labels[gt_idx]) < len(DET_CLASS_NAMES) else f'cls{int(gt_labels[gt_idx])}'
            boxes.append(
                {
                    'corners': corners.tolist(),
                    'color': DET_GT_BOX_COLOR.astype(float).tolist(),
                    'label': f'gt{gt_idx} {label_name}',
                    'score': 1.0,
                }
            )

    if not point_rows:
        return None

    return object3d_cls.from_point_cloud(
        points=point_rows,
        boxes=boxes,
        point_cloud_type='lidar/beta',
    )


def _build_wandb_occ_object3d(wandb_module,
                              occ_voxels,
                              pc_range,
                              occ_names=None,
                              occupied_max_points=80000,
                              sample_seed=0,
                              empty_label=17):
    object3d_cls = getattr(wandb_module, 'Object3D', None)
    if object3d_cls is None or not hasattr(object3d_cls, 'from_point_cloud'):
        return None

    occ_voxels = _to_numpy(occ_voxels).astype(np.int64, copy=False)
    if occ_voxels.ndim != 3:
        return None

    if occ_names is None:
        num_classes = int(occ_voxels.max()) + 1 if occ_voxels.size else 1
        palette = (_build_fallback_palette(num_classes) * 255.0).astype(np.uint8)
    else:
        palette_float = _build_named_palette(occ_names)
        if palette_float is None:
            palette_float = _build_fallback_palette(len(occ_names))
        palette = (palette_float * 255.0).astype(np.uint8)

    occupied_mask = (occ_voxels >= 0) & (occ_voxels < len(palette))
    occupied_mask &= occ_voxels != int(empty_label)
    if not np.any(occupied_mask):
        return None

    rng = np.random.default_rng(sample_seed)
    occupied_indices = np.argwhere(occupied_mask)
    occupied_labels = occ_voxels[occupied_mask]
    if occupied_max_points is not None and occupied_max_points > 0 and occupied_indices.shape[0] > occupied_max_points:
        keep = np.sort(rng.choice(occupied_indices.shape[0], size=occupied_max_points, replace=False))
        occupied_indices = occupied_indices[keep]
        occupied_labels = occupied_labels[keep]

    if occupied_indices.size == 0:
        return None

    pc_range = _to_numpy(pc_range).astype(np.float32)
    grid_shape = np.asarray(occ_voxels.shape, dtype=np.float32)
    voxel_size = (pc_range[3:] - pc_range[:3]) / grid_shape
    points_xyz = pc_range[:3] + (occupied_indices.astype(np.float32) + 0.5) * voxel_size[None, :]
    point_colors = palette[np.clip(occupied_labels, 0, len(palette) - 1)].astype(np.float32, copy=False)
    point_rows = np.concatenate([points_xyz, point_colors], axis=1).tolist()

    return object3d_cls.from_point_cloud(
        points=point_rows,
        boxes=[],
        point_cloud_type='lidar/beta',
    )


def _build_det_overview_image(payload, palette, topk=80):
    camera_mosaic = _build_camera_mosaic(
        payload.get('images', []),
        image_keys=payload.get('image_keys'),
    )
    camera_strip = _cv_add_title(camera_mosaic, 'Input Cameras')

    det_summary = payload['det_summary']
    pc_range = payload['pc_range']
    gt_occ_panel = _build_occ_bev_rgb(
        payload['gt_occ'],
        payload['mask_camera'],
        palette,
        payload.get('empty_label', 17),
        payload.get('ignore_label', None),
    )
    pred_occ_panel = _build_occ_bev_rgb(
        payload['pred_occ'],
        payload['mask_camera'],
        palette,
        payload.get('empty_label', 17),
        payload.get('ignore_label', None),
    )
    occ_compare_panel = _build_occ_compare_rgb(
        payload['gt_occ'],
        payload['pred_occ'],
        payload['mask_camera'],
        payload.get('empty_label', 17),
        payload.get('ignore_label', None),
    )

    vis_indices = _select_det_vis_indices(
        det_summary['pred_scores'],
        det_summary['matched_query_indices'],
        topk=topk,
    )
    pred_boxes_vis = det_summary['bbox_preds_world'][vis_indices] if vis_indices else np.zeros((0, 9), dtype=np.float32)
    pred_scores_vis = det_summary['pred_scores'][vis_indices] if vis_indices else np.zeros((0,), dtype=np.float32)
    pred_labels_vis = det_summary['pred_labels'][vis_indices] if vis_indices else np.zeros((0,), dtype=np.int64)

    det_base = _make_det_bev_base(pc_range, size=560)
    gt_det_panel = _draw_world_boxes_bev(
        det_base,
        det_summary['gt_bboxes_world'],
        det_summary['gt_labels'],
        pc_range=pc_range,
        line_color=DET_GT_BOX_COLOR,
    )
    pred_det_panel = _draw_world_boxes_bev(
        det_base,
        pred_boxes_vis,
        pred_labels_vis,
        pc_range=pc_range,
        scores=pred_scores_vis,
    )
    compare_det_panel = _draw_world_boxes_bev(
        det_base,
        det_summary['gt_bboxes_world'],
        det_summary['gt_labels'],
        pc_range=pc_range,
        line_color=DET_GT_BOX_COLOR,
        annotate=False,
    )
    compare_det_panel = _draw_world_boxes_bev(
        compare_det_panel,
        pred_boxes_vis,
        pred_labels_vis,
        pc_range=pc_range,
        scores=pred_scores_vis,
    )
    compare_det_panel = _draw_query_centers_bev(
        compare_det_panel,
        det_summary['bbox_preds_world'][:, :3],
        det_summary['pred_labels'],
        det_summary['pred_scores'],
        matched_query_indices=det_summary['matched_query_indices'],
        pc_range=pc_range,
        max_queries=topk,
        highlight_matched=False,
    )

    panel_size = 400
    panels = [
        _cv_add_title(cv2.resize(gt_occ_panel, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST), 'GT Occupancy'),
        _cv_add_title(cv2.resize(pred_occ_panel, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST), 'Pred Occupancy'),
        _cv_add_title(cv2.resize(occ_compare_panel, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST), 'Occ Compare'),
        _cv_add_title(cv2.resize(gt_det_panel, (panel_size, panel_size), interpolation=cv2.INTER_LINEAR), 'GT Detection Boxes'),
        _cv_add_title(cv2.resize(pred_det_panel, (panel_size, panel_size), interpolation=cv2.INTER_LINEAR), 'Pred Detection Boxes'),
        _cv_add_title(cv2.resize(compare_det_panel, (panel_size, panel_size), interpolation=cv2.INTER_LINEAR), 'Det Compare + Query Centers'),
    ]
    row_top = cv2.hconcat(panels[:3])
    row_bottom = cv2.hconcat(panels[3:])
    overview_grid = cv2.vconcat([row_top, row_bottom])

    if camera_strip.shape[1] != overview_grid.shape[1]:
        scale = overview_grid.shape[1] / camera_strip.shape[1]
        new_height = int(round(camera_strip.shape[0] * scale))
        camera_strip = cv2.resize(camera_strip, (overview_grid.shape[1], new_height), interpolation=cv2.INTER_LINEAR)
    return cv2.vconcat([camera_strip, overview_grid])


def _build_det_alignment_image(payload, topk=80):
    det_summary = payload['det_summary']
    pc_range = payload['pc_range']
    loss_metrics = payload.get('loss_metrics', {})

    vis_indices = _select_det_vis_indices(
        det_summary['pred_scores'],
        det_summary['matched_query_indices'],
        topk=topk,
    )
    pred_world_vis = det_summary['bbox_preds_world'][vis_indices] if vis_indices else np.zeros((0, 9), dtype=np.float32)
    pred_scores_vis = det_summary['pred_scores'][vis_indices] if vis_indices else np.zeros((0,), dtype=np.float32)
    pred_labels_vis = det_summary['pred_labels'][vis_indices] if vis_indices else np.zeros((0,), dtype=np.int64)

    world_panel = _make_det_bev_base(pc_range, size=560)
    world_panel = _draw_world_boxes_bev(
        world_panel,
        det_summary['gt_bboxes_world'],
        det_summary['gt_labels'],
        pc_range=pc_range,
        line_color=DET_GT_BOX_COLOR,
        annotate=False,
    )
    world_panel = _draw_world_boxes_bev(
        world_panel,
        pred_world_vis,
        pred_labels_vis,
        pc_range=pc_range,
        scores=pred_scores_vis,
    )

    query_panel = _make_det_bev_base(pc_range, size=560)
    query_panel = _draw_world_boxes_bev(
        query_panel,
        det_summary['gt_bboxes_world'],
        det_summary['gt_labels'],
        pc_range=pc_range,
        line_color=DET_GT_BOX_COLOR,
        annotate=False,
    )
    query_panel = _draw_query_centers_bev(
        query_panel,
        det_summary['bbox_preds_world'][:, :3],
        det_summary['pred_labels'],
        det_summary['pred_scores'],
        matched_query_indices=det_summary['matched_query_indices'],
        pc_range=pc_range,
        max_queries=topk,
        highlight_matched=False,
    )

    info_panel = np.full((560, 560, 3), 255, dtype=np.uint8)
    matched_pairs = det_summary.get('matched_pairs', [])
    lines = [
        f"iter {payload.get('iter', '?')}",
        f"scene: {str(payload.get('scene_token', 'scene'))[:24]}",
        f"sample: {str(payload.get('sample_token', 'sample'))[:24]}",
        f"loss_det_cls: {float(loss_metrics.get('loss_det_cls', float('nan'))):.4f}",
        f"loss_det_bbox: {float(loss_metrics.get('loss_det_bbox', float('nan'))):.4f}",
        f"num_gt: {det_summary.get('num_gt', 0)}",
        f"num_pos: {det_summary.get('num_pos', 0)}",
        f"num_neg: {det_summary.get('num_neg', 0)}",
        f"top_score: {float(det_summary.get('top_score', 0.0)):.3f}",
        "",
        "decoded world metrics",
        f"center_l2 mean/min/max: {_metric_stats(matched_pairs, 'center_l2_decoded_world')[0]:.3f} / {_metric_stats(matched_pairs, 'center_l2_decoded_world')[1]:.3f} / {_metric_stats(matched_pairs, 'center_l2_decoded_world')[2]:.3f}",
        f"size_l1 mean/min/max: {_metric_stats(matched_pairs, 'size_l1_decoded_world')[0]:.3f} / {_metric_stats(matched_pairs, 'size_l1_decoded_world')[1]:.3f} / {_metric_stats(matched_pairs, 'size_l1_decoded_world')[2]:.3f}",
        f"yaw_abs mean/min/max: {_metric_stats(matched_pairs, 'yaw_abs_error')[0]:.3f} / {_metric_stats(matched_pairs, 'yaw_abs_error')[1]:.3f} / {_metric_stats(matched_pairs, 'yaw_abs_error')[2]:.3f}",
        f"velo_l2 mean/min/max: {_metric_stats(matched_pairs, 'velo_l2_decoded_world')[0]:.3f} / {_metric_stats(matched_pairs, 'velo_l2_decoded_world')[1]:.3f} / {_metric_stats(matched_pairs, 'velo_l2_decoded_world')[2]:.3f}",
        "",
        "loss-space metrics",
        f"center_l1 mean/min/max: {_metric_stats(matched_pairs, 'center_l1_loss_space')[0]:.3f} / {_metric_stats(matched_pairs, 'center_l1_loss_space')[1]:.3f} / {_metric_stats(matched_pairs, 'center_l1_loss_space')[2]:.3f}",
        f"size_l1 mean/min/max: {_metric_stats(matched_pairs, 'size_l1_loss_space')[0]:.3f} / {_metric_stats(matched_pairs, 'size_l1_loss_space')[1]:.3f} / {_metric_stats(matched_pairs, 'size_l1_loss_space')[2]:.3f}",
        f"yaw_l1 mean/min/max: {_metric_stats(matched_pairs, 'yaw_l1_loss_space')[0]:.3f} / {_metric_stats(matched_pairs, 'yaw_l1_loss_space')[1]:.3f} / {_metric_stats(matched_pairs, 'yaw_l1_loss_space')[2]:.3f}",
        f"velo_l1 mean/min/max: {_metric_stats(matched_pairs, 'velo_l1_loss_space')[0]:.3f} / {_metric_stats(matched_pairs, 'velo_l1_loss_space')[1]:.3f} / {_metric_stats(matched_pairs, 'velo_l1_loss_space')[2]:.3f}",
    ]
    y = 34
    for line in lines:
        if line == '':
            y += 14
            continue
        font_scale = 0.62 if ':' not in line or line.startswith('iter') else 0.52
        thickness = 2 if line in {'decoded world metrics', 'loss-space metrics'} or line.startswith('iter') else 1
        cv2.putText(
            info_panel,
            line,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (28, 28, 28),
            thickness,
            cv2.LINE_AA,
        )
        y += 24

    panels = [
        _cv_add_title(world_panel, 'Decoded World Compare'),
        _cv_add_title(query_panel, 'World Query Centers'),
        _cv_add_title(info_panel, 'Alignment Summary'),
    ]
    return cv2.hconcat(panels)


def _build_det_summary_dict(payload):
    det_summary = payload['det_summary']
    matched_pairs = det_summary.get('matched_pairs', [])
    summary = {
        'iter': int(payload.get('iter', -1)),
        'scene_token': str(payload.get('scene_token', 'scene')),
        'sample_token': str(payload.get('sample_token', 'sample')),
        'layer_index': int(det_summary.get('layer_index', -1)),
        'num_gt': int(det_summary.get('num_gt', 0)),
        'num_gt_total': int(det_summary.get('num_gt_total', det_summary.get('num_gt', 0))),
        'num_gt_filtered_out': int(det_summary.get('num_gt_filtered_out', 0)),
        'num_pos': int(det_summary.get('num_pos', 0)),
        'num_neg': int(det_summary.get('num_neg', 0)),
        'top_score': round(float(det_summary.get('top_score', 0.0)), 4),
        'loss_metrics': payload.get('loss_metrics', {}),
        'metric_mean': {
            'center_l2_decoded_world': _metric_stats(matched_pairs, 'center_l2_decoded_world')[0],
            'size_l1_decoded_world': _metric_stats(matched_pairs, 'size_l1_decoded_world')[0],
            'yaw_abs_error': _metric_stats(matched_pairs, 'yaw_abs_error')[0],
            'velo_l2_decoded_world': _metric_stats(matched_pairs, 'velo_l2_decoded_world')[0],
            'center_l1_loss_space': _metric_stats(matched_pairs, 'center_l1_loss_space')[0],
            'size_l1_loss_space': _metric_stats(matched_pairs, 'size_l1_loss_space')[0],
            'yaw_l1_loss_space': _metric_stats(matched_pairs, 'yaw_l1_loss_space')[0],
            'velo_l1_loss_space': _metric_stats(matched_pairs, 'velo_l1_loss_space')[0],
        },
        'matched_pairs': matched_pairs,
    }
    return summary


def _det_vis_metrics(det_summary):
    matched_pairs = det_summary.get('matched_pairs', [])
    return {
        'num_gt': float(det_summary.get('num_gt', 0)),
        'num_pos': float(det_summary.get('num_pos', 0)),
        'num_neg': float(det_summary.get('num_neg', 0)),
        'top_score': float(det_summary.get('top_score', 0.0)),
        'center_l2_mean': _metric_stats(matched_pairs, 'center_l2_decoded_world')[0],
        'size_l1_mean': _metric_stats(matched_pairs, 'size_l1_decoded_world')[0],
        'yaw_abs_mean': _metric_stats(matched_pairs, 'yaw_abs_error')[0],
        'velo_l2_mean': _metric_stats(matched_pairs, 'velo_l2_decoded_world')[0],
        'center_l1_loss_space_mean': _metric_stats(matched_pairs, 'center_l1_loss_space')[0],
        'size_l1_loss_space_mean': _metric_stats(matched_pairs, 'size_l1_loss_space')[0],
        'yaw_l1_loss_space_mean': _metric_stats(matched_pairs, 'yaw_l1_loss_space')[0],
        'velo_l1_loss_space_mean': _metric_stats(matched_pairs, 'velo_l1_loss_space')[0],
    }


def _build_box_loss_overview_image(payload, palette, topk=None):
    camera_mosaic = _build_camera_mosaic(
        payload.get('images', []),
        image_keys=payload.get('image_keys'),
    )
    camera_strip = _cv_add_title(camera_mosaic, 'Input Cameras')

    summary = payload['box_loss_summary']
    pc_range = payload['pc_range']
    gt_occ_panel = _build_occ_bev_rgb(
        payload['gt_occ'],
        payload['mask_camera'],
        palette,
        payload.get('empty_label', 17),
        payload.get('ignore_label', None),
    )
    pred_occ_panel = _build_occ_bev_rgb(
        payload['pred_occ'],
        payload['mask_camera'],
        palette,
        payload.get('empty_label', 17),
        payload.get('ignore_label', None),
    )
    occ_compare_panel = _build_occ_compare_rgb(
        payload['gt_occ'],
        payload['pred_occ'],
        payload['mask_camera'],
        payload.get('empty_label', 17),
        payload.get('ignore_label', None),
    )

    base = _make_det_bev_base(pc_range, size=560)
    gt_box_panel = _draw_world_boxes_bev(
        base,
        summary['gt_bboxes_world'],
        summary['gt_labels'],
        pc_range=pc_range,
        line_color=DET_GT_BOX_COLOR,
    )
    distance_panel = _draw_world_boxes_bev(
        base,
        summary['gt_bboxes_world'],
        summary['gt_labels'],
        pc_range=pc_range,
        line_color=DET_GT_BOX_COLOR,
        annotate=False,
    )
    distance_panel = _draw_box_loss_primitives_bev(
        distance_panel,
        summary['assigned_prim_centers_world'],
        summary['assigned_pred_det_labels'],
        summary['assigned_distance'],
        summary['assigned_q_indices'],
        summary['assigned_prim_local_indices'],
        pc_range=pc_range,
        topk=topk,
        score_prefix='d',
        descending=False,
    )

    spill_panel = _draw_world_boxes_bev(
        base,
        summary['gt_bboxes_world'],
        summary['gt_labels'],
        pc_range=pc_range,
        line_color=DET_GT_BOX_COLOR,
        annotate=False,
    )
    spill_panel = _draw_box_loss_primitives_bev(
        spill_panel,
        summary['assigned_prim_centers_world'],
        summary['assigned_pred_det_labels'],
        summary['assigned_spill'],
        summary['assigned_q_indices'],
        summary['assigned_prim_local_indices'],
        pc_range=pc_range,
        topk=topk,
        score_prefix='s',
    )

    panel_size = 400
    panels = [
        _cv_add_title(cv2.resize(gt_occ_panel, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST), 'GT Occupancy'),
        _cv_add_title(cv2.resize(pred_occ_panel, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST), 'Pred Occupancy'),
        _cv_add_title(cv2.resize(occ_compare_panel, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST), 'Occ Compare'),
        _cv_add_title(cv2.resize(gt_box_panel, (panel_size, panel_size), interpolation=cv2.INTER_LINEAR), 'GT Boxes'),
        _cv_add_title(cv2.resize(distance_panel, (panel_size, panel_size), interpolation=cv2.INTER_LINEAR), 'Matched Primitives by Distance'),
        _cv_add_title(cv2.resize(spill_panel, (panel_size, panel_size), interpolation=cv2.INTER_LINEAR), 'Matched Primitives by Spill'),
    ]
    row_top = cv2.hconcat(panels[:3])
    row_bottom = cv2.hconcat(panels[3:])
    overview_grid = cv2.vconcat([row_top, row_bottom])

    if camera_strip.shape[1] != overview_grid.shape[1]:
        scale = overview_grid.shape[1] / camera_strip.shape[1]
        new_height = int(round(camera_strip.shape[0] * scale))
        camera_strip = cv2.resize(camera_strip, (overview_grid.shape[1], new_height), interpolation=cv2.INTER_LINEAR)
    return cv2.vconcat([camera_strip, overview_grid])


def _build_box_loss_alignment_image(payload, topk=None):
    summary = payload['box_loss_summary']
    pc_range = payload['pc_range']
    loss_metrics = payload.get('loss_metrics', {})

    distance_panel = _make_det_bev_base(pc_range, size=560)
    distance_panel = _draw_world_boxes_bev(
        distance_panel,
        summary['gt_bboxes_world'],
        summary['gt_labels'],
        pc_range=pc_range,
        line_color=DET_GT_BOX_COLOR,
        annotate=False,
    )
    distance_panel = _draw_box_loss_primitives_bev(
        distance_panel,
        summary['assigned_prim_centers_world'],
        summary['assigned_pred_det_labels'],
        summary['assigned_distance'],
        summary['assigned_q_indices'],
        summary['assigned_prim_local_indices'],
        pc_range=pc_range,
        topk=topk,
        score_prefix='d',
        descending=False,
    )

    spill_panel = _make_det_bev_base(pc_range, size=560)
    spill_panel = _draw_world_boxes_bev(
        spill_panel,
        summary['gt_bboxes_world'],
        summary['gt_labels'],
        pc_range=pc_range,
        line_color=DET_GT_BOX_COLOR,
        annotate=False,
    )
    spill_panel = _draw_box_loss_primitives_bev(
        spill_panel,
        summary['assigned_prim_centers_world'],
        summary['assigned_pred_det_labels'],
        summary['assigned_spill'],
        summary['assigned_q_indices'],
        summary['assigned_prim_local_indices'],
        pc_range=pc_range,
        topk=topk,
        score_prefix='s',
    )

    distance_stats = _scalar_stats(summary['assigned_distance'])
    inside_stats = _scalar_stats(summary['assigned_inside_ratio'])
    inside_loss_stats = _scalar_stats(summary['assigned_inside_loss'])
    class_stats = _scalar_stats(summary['assigned_class_prob'])
    spill_stats = _scalar_stats(summary['assigned_spill'])
    opacity_stats = _scalar_stats(summary['assigned_opacity'])
    num_valid_gt = int(summary.get('num_valid_gt', 0))
    num_covered_gt = int(summary.get('num_covered_gt', 0))
    coverage_ratio = float(num_covered_gt) / max(1, num_valid_gt)

    info_panel = np.full((560, 560, 3), 255, dtype=np.uint8)
    lines = [
        f"iter {payload.get('iter', '?')}",
        f"scene: {str(payload.get('scene_token', 'scene'))[:24]}",
        f"sample: {str(payload.get('sample_token', 'sample'))[:24]}",
        f"loss_box_occ: {float(loss_metrics.get('loss_box_occ', float('nan'))):.4f}",
        "",
        f"num_gt_total: {len(_to_numpy(summary['gt_bboxes_world']))}",
        f"num_valid_gt: {num_valid_gt}",
        f"num_covered_gt: {num_covered_gt}",
        f"coverage_ratio: {coverage_ratio:.3f}",
        f"num_assigned_prims: {int(summary.get('num_assigned_prims', 0))}",
        "",
        f"distance mean/min/max: {distance_stats[0]:.3f} / {distance_stats[1]:.3f} / {distance_stats[2]:.3f}",
        f"inside mean/min/max: {inside_stats[0]:.3f} / {inside_stats[1]:.3f} / {inside_stats[2]:.3f}",
        f"inside_loss mean/min/max: {inside_loss_stats[0]:.3f} / {inside_loss_stats[1]:.3f} / {inside_loss_stats[2]:.3f}",
        f"class mean/min/max: {class_stats[0]:.3f} / {class_stats[1]:.3f} / {class_stats[2]:.3f}",
        f"spill mean/min/max: {spill_stats[0]:.3f} / {spill_stats[1]:.3f} / {spill_stats[2]:.3f}",
        f"opacity mean/min/max: {opacity_stats[0]:.3f} / {opacity_stats[1]:.3f} / {opacity_stats[2]:.3f}",
    ]

    y = 34
    for line in lines:
        if line == '':
            y += 14
            continue
        font_scale = 0.62 if line.startswith('iter') else 0.52
        thickness = 2 if line.startswith('iter') else 1
        cv2.putText(
            info_panel,
            line,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (28, 28, 28),
            thickness,
            cv2.LINE_AA,
        )
        y += 24

    return cv2.hconcat([
        _cv_add_title(distance_panel, 'Distance Match'),
        _cv_add_title(spill_panel, 'Matched Spill'),
        _cv_add_title(info_panel, 'Box Loss Summary'),
    ])


def _build_box_loss_summary_dict(payload):
    summary = payload['box_loss_summary']
    distance = _to_numpy(summary['assigned_distance']).reshape(-1)
    inside_ratio = _to_numpy(summary['assigned_inside_ratio']).reshape(-1)
    inside_loss = _to_numpy(summary['assigned_inside_loss']).reshape(-1)
    class_prob = _to_numpy(summary['assigned_class_prob']).reshape(-1)
    spill = _to_numpy(summary['assigned_spill']).reshape(-1)
    opacity = _to_numpy(summary['assigned_opacity']).reshape(-1)
    q_indices = _to_numpy(summary['assigned_q_indices']).astype(np.int64, copy=False).reshape(-1)
    prim_local_indices = _to_numpy(summary['assigned_prim_local_indices']).astype(np.int64, copy=False).reshape(-1)
    gt_indices = _to_numpy(summary['assigned_gt_indices']).astype(np.int64, copy=False).reshape(-1)
    gt_labels = _to_numpy(summary['assigned_gt_labels']).astype(np.int64, copy=False).reshape(-1)
    pred_det_labels = _to_numpy(summary['assigned_pred_det_labels']).astype(np.int64, copy=False).reshape(-1)

    top_assignments = []
    if spill.size > 0:
        top_order = np.argsort(-spill)[:min(20, spill.size)].astype(np.int64).tolist()
        for idx in top_order:
            top_assignments.append({
                'q_index': int(q_indices[idx]) if idx < q_indices.size else -1,
                'primitive_index': int(prim_local_indices[idx]) if idx < prim_local_indices.size else -1,
                'gt_index': int(gt_indices[idx]) if idx < gt_indices.size else -1,
                'gt_label': int(gt_labels[idx]) if idx < gt_labels.size else -1,
                'pred_det_label': int(pred_det_labels[idx]) if idx < pred_det_labels.size else -1,
                'distance': float(distance[idx]) if idx < distance.size else float('nan'),
                'inside_ratio': float(inside_ratio[idx]) if idx < inside_ratio.size else float('nan'),
                'inside_loss': float(inside_loss[idx]) if idx < inside_loss.size else float('nan'),
                'class_prob': float(class_prob[idx]) if idx < class_prob.size else float('nan'),
                'spill': float(spill[idx]) if idx < spill.size else float('nan'),
                'opacity': float(opacity[idx]) if idx < opacity.size else float('nan'),
            })

    num_valid_gt = int(summary.get('num_valid_gt', 0))
    num_covered_gt = int(summary.get('num_covered_gt', 0))
    return {
        'iter': int(payload.get('iter', -1)),
        'scene_token': str(payload.get('scene_token', 'scene')),
        'sample_token': str(payload.get('sample_token', 'sample')),
        'num_gt_total': int(len(_to_numpy(summary['gt_bboxes_world']))),
        'num_valid_gt': num_valid_gt,
        'num_covered_gt': num_covered_gt,
        'coverage_ratio': float(num_covered_gt) / max(1, num_valid_gt),
        'num_assigned_prims': int(summary.get('num_assigned_prims', 0)),
        'loss_metrics': payload.get('loss_metrics', {}),
        'metric_mean': {
            'distance': _scalar_stats(distance)[0],
            'inside_ratio': _scalar_stats(inside_ratio)[0],
            'inside_loss': _scalar_stats(inside_loss)[0],
            'class_prob': _scalar_stats(class_prob)[0],
            'spill': _scalar_stats(spill)[0],
            'opacity': _scalar_stats(opacity)[0],
        },
        'top_assignments': top_assignments,
    }


def _box_loss_vis_metrics(summary):
    num_valid_gt = int(summary.get('num_valid_gt', 0))
    num_covered_gt = int(summary.get('num_covered_gt', 0))
    return {
        'num_valid_gt': float(num_valid_gt),
        'num_covered_gt': float(num_covered_gt),
        'coverage_ratio': float(num_covered_gt) / max(1, num_valid_gt),
        'num_assigned_prims': float(summary.get('num_assigned_prims', 0)),
        'distance_mean': _scalar_stats(summary['assigned_distance'])[0],
        'inside_ratio_mean': _scalar_stats(summary['assigned_inside_ratio'])[0],
        'inside_loss_mean': _scalar_stats(summary['assigned_inside_loss'])[0],
        'class_prob_mean': _scalar_stats(summary['assigned_class_prob'])[0],
        'spill_mean': _scalar_stats(summary['assigned_spill'])[0],
        'opacity_mean': _scalar_stats(summary['assigned_opacity'])[0],
    }


def render_train_vis_bundle(payload, out_dir, occ_names=None):
    os.makedirs(out_dir, exist_ok=True)
    iter_id = int(payload.get('iter', -1))
    scene_token = _sanitize_name(payload.get('scene_token', 'scene'))
    if scene_token:
        base_name = f'vis_iter_{iter_id:06d}_{scene_token[:16]}'
    else:
        base_name = f'vis_iter_{iter_id:06d}'

    overview_path = os.path.join(out_dir, f'{base_name}_overview.png')
    bundle = {
        'overview_path': overview_path,
        'alignment_path': None,
        'summary_path': None,
        'npz_path': None,
        'metrics': {},
    }

    if 'box_loss_summary' in payload:
        palette = _resolve_occ_palette(occ_names, payload['gt_occ'], payload['pred_occ'])
        overview_image = _build_box_loss_overview_image(payload, palette)
        cv2.imwrite(overview_path, cv2.cvtColor(overview_image, cv2.COLOR_RGB2BGR))
        summary = payload['box_loss_summary']

        bundle.update(
            metrics=_box_loss_vis_metrics(summary),
        )
        return bundle

    if 'det_summary' not in payload:
        render_train_vis(payload, overview_path, occ_names=occ_names)
        return bundle

    palette = _resolve_occ_palette(occ_names, payload['gt_occ'], payload['pred_occ'])
    overview_image = _build_det_overview_image(payload, palette)
    cv2.imwrite(overview_path, cv2.cvtColor(overview_image, cv2.COLOR_RGB2BGR))

    alignment_path = os.path.join(out_dir, f'{base_name}_alignment.png')
    alignment_image = _build_det_alignment_image(payload)
    cv2.imwrite(alignment_path, cv2.cvtColor(alignment_image, cv2.COLOR_RGB2BGR))

    summary_path = os.path.join(out_dir, f'{base_name}_summary.json')
    summary_dict = _build_det_summary_dict(payload)
    with open(summary_path, 'w', encoding='utf-8') as file:
        json.dump(summary_dict, file, ensure_ascii=False, indent=2)

    npz_path = os.path.join(out_dir, f'{base_name}_outputs.npz')
    det_summary = payload['det_summary']
    np.savez_compressed(
        npz_path,
        det_bbox_world=_to_numpy(det_summary['bbox_preds_world']),
        det_bbox_loss_space=_to_numpy(det_summary['bbox_preds_loss_space']),
        det_scores=_to_numpy(det_summary['pred_scores']),
        det_labels=_to_numpy(det_summary['pred_labels']),
        gt_bboxes_world=_to_numpy(det_summary['gt_bboxes_world']),
        gt_bboxes_loss_space=_to_numpy(det_summary['gt_bboxes_loss_space']),
        gt_labels=_to_numpy(det_summary['gt_labels']),
    )

    bundle.update(
        alignment_path=alignment_path,
        summary_path=summary_path,
        npz_path=npz_path,
        metrics=_det_vis_metrics(det_summary),
    )
    return bundle


def _compute_box_corners_bev(box):
    corners = _oriented_box_corners_2d(box).astype(np.float32, copy=False)
    if corners.shape[0] == 0:
        return corners
    return np.concatenate([corners, corners[:1]], axis=0)


def _get_box_label_name(label):
    if 0 <= label < len(DET_CLASS_NAMES):
        return DET_CLASS_NAMES[label]
    return None


def _get_box_label_anchor(corners):
    corners = np.asarray(corners, dtype=np.float32)
    unique_corners = corners[:-1] if corners.shape[0] > 1 else corners
    anchor_idx = int(np.argmax(unique_corners[:, 0]))
    return unique_corners[anchor_idx]


def _draw_boxes(ax, boxes, box_labels, box_palette):
    if boxes is None:
        return

    boxes = _to_numpy(boxes).astype(np.float32)
    if boxes.size == 0:
        return

    labels = None
    if box_labels is not None:
        labels = _to_numpy(box_labels).astype(np.int32).reshape(-1)

    for box_idx, box in enumerate(boxes):
        if box.shape[0] < 7:
            continue

        if labels is not None and box_idx < labels.shape[0]:
            label = labels[box_idx]
        else:
            label = -1

        if 0 <= label < len(box_palette):
            color = box_palette[label]
        else:
            color = np.array([0.05, 0.05, 0.05], dtype=np.float32)

        corners = _compute_box_corners_bev(box)
        ax.plot(
            corners[:, 0],
            corners[:, 1],
            color=color,
            linewidth=0.55,
            alpha=0.95,
            zorder=3,
        )

        label_name = _get_box_label_name(label)
        if label_name is None:
            continue

        anchor_x, anchor_y = _get_box_label_anchor(corners)
        ax.annotate(
            label_name,
            xy=(anchor_x, anchor_y),
            xytext=(3, 1),
            textcoords='offset points',
            fontsize=5.5,
            color='black',
            ha='left',
            va='bottom',
            bbox=dict(
                boxstyle='round,pad=0.12',
                facecolor='white',
                edgecolor=color,
                linewidth=0.4,
                alpha=0.9,
            ),
            zorder=4,
        )


def _plot_occ(ax, occ, valid_mask, palette, title, empty_label, ignore_label,
              boxes=None, box_labels=None, box_palette=None, pc_range=None):
    bev, num_visible_voxels = _collapse_occ_to_bev(
        occ,
        valid_mask,
        empty_label=empty_label,
        ignore_label=ignore_label,
    )
    color = _colorize_bev(bev, palette)
    extent = None
    if pc_range is not None:
        pc_range = _to_numpy(pc_range).astype(np.float32)
        extent = [pc_range[0], pc_range[3], pc_range[1], pc_range[4]]
    ax.imshow(color, extent=extent)
    if extent is not None:
        ax.set_xlim(pc_range[0], pc_range[3])
        ax.set_ylim(pc_range[1], pc_range[4])
        ax.set_aspect('equal')
    if box_palette is not None:
        _draw_boxes(ax, boxes, box_labels, box_palette)
    ax.set_title(f'{title} ({num_visible_voxels} voxels)')
    ax.axis('off')


def render_train_vis(payload, out_file, occ_names=None):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    camera_mosaic = _build_camera_mosaic(
        payload.get('images', []),
        image_keys=payload.get('image_keys'),
    )
    gt_occ = payload['gt_occ']
    pred_occ = payload['pred_occ']
    mask_camera = payload['mask_camera']
    gt_boxes = payload.get('gt_boxes', None)
    gt_box_labels = payload.get('gt_box_labels', None)
    pc_range = payload.get('pc_range', None)
    empty_label = payload.get('empty_label', 17)
    ignore_label = payload.get('ignore_label', None)

    if occ_names is None:
        max_class = int(max(_to_numpy(gt_occ).max(), _to_numpy(pred_occ).max()))
        num_classes = max_class + 1
        palette = _build_fallback_palette(num_classes)
    else:
        num_classes = len(occ_names)
        palette = _build_named_palette(occ_names)
        if palette is None:
            palette = _build_fallback_palette(num_classes)
    box_palette = _build_box_palette(occ_names, palette)

    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    fig.patch.set_facecolor('white')
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    ax_cam = fig.add_subplot(grid[0, :])
    ax_gt = fig.add_subplot(grid[1, 0])
    ax_pred = fig.add_subplot(grid[1, 1])

    ax_cam.imshow(camera_mosaic)
    ax_cam.set_title('Current Camera Views')
    ax_cam.axis('off')

    _plot_occ(
        ax_gt,
        gt_occ,
        mask_camera,
        palette,
        'GT + Boxes',
        empty_label,
        ignore_label,
        boxes=gt_boxes,
        box_labels=gt_box_labels,
        box_palette=box_palette,
        pc_range=pc_range,
    )
    _plot_occ(
        ax_pred,
        pred_occ,
        mask_camera,
        palette,
        'Pred + Boxes',
        empty_label,
        ignore_label,
        boxes=gt_boxes,
        box_labels=gt_box_labels,
        box_palette=box_palette,
        pc_range=pc_range,
    )

    iter_id = payload.get('iter', '?')
    scene_token = str(payload.get('scene_token', 'unknown'))
    fig.suptitle(f'Iter {iter_id} | Scene {scene_token[:24]}', fontsize=14)
    fig.savefig(out_file, dpi=180, bbox_inches='tight')
    plt.close(fig)


def _maybe_log_wandb_image(image_path, iter_id, scene_token, enabled):
    if not enabled:
        return

    try:
        import wandb
    except ImportError:
        return

    if wandb.run is None:
        return

    caption = f'iter={iter_id}, scene={scene_token}'
    wandb.log(
        {
            'vis/overview': wandb.Image(image_path, caption=caption),
        },
    )


def _build_wandb_vis_log_dict(bundle, payload, iter_id, scene_token, enabled, occ_names=None, prefix='train'):
    """Build WandB log dict without calling wandb.log. Returns {} if not enabled."""
    if not enabled:
        return {}
    try:
        import wandb
    except ImportError:
        return {}
    if wandb.run is None:
        return {}

    caption = f'iter={iter_id}, scene={scene_token}'
    log_dict = {}

    overview_path = bundle.get('overview_path')
    if overview_path is not None and os.path.isfile(overview_path):
        log_dict[f'vis/{prefix}_overview'] = wandb.Image(overview_path, caption=caption)

    alignment_path = bundle.get('alignment_path')
    if alignment_path is not None and os.path.isfile(alignment_path):
        log_dict[f'vis/{prefix}_det_alignment'] = wandb.Image(alignment_path, caption=caption)

    if 'det_summary' in payload:
        det_object3d_matched = _build_wandb_object3d(
            wandb_module=wandb, det_summary=payload['det_summary'], unmatched_topk=0)
        if det_object3d_matched is not None:
            log_dict[f'vis/{prefix}_det_object3d_matched'] = det_object3d_matched
        det_object3d_all = _build_wandb_object3d(
            wandb_module=wandb, det_summary=payload['det_summary'], unmatched_topk=20)
        if det_object3d_all is not None:
            log_dict[f'vis/{prefix}_det_object3d_all'] = det_object3d_all

    if payload.get('pc_range') is not None:
        pred_occ_object3d = _build_wandb_occ_object3d(
            wandb_module=wandb, occ_voxels=payload['pred_occ'],
            pc_range=payload['pc_range'], occ_names=occ_names,
            sample_seed=iter_id, empty_label=payload.get('empty_label', 17))
        if pred_occ_object3d is not None:
            log_dict[f'vis/{prefix}_pred_occ_3d'] = pred_occ_object3d
        if payload.get('gt_occ') is not None:
            gt_occ_object3d = _build_wandb_occ_object3d(
                wandb_module=wandb, occ_voxels=payload['gt_occ'],
                pc_range=payload['pc_range'], occ_names=occ_names,
                sample_seed=iter_id + 17, empty_label=payload.get('empty_label', 17))
            if gt_occ_object3d is not None:
                log_dict[f'vis/{prefix}_gt_occ_3d'] = gt_occ_object3d

    for key, value in bundle.get('metrics', {}).items():
        if value is None:
            continue
        if isinstance(value, float) and not np.isfinite(value):
            continue
        log_dict[f'{prefix}/det_{key}'] = value

    return log_dict


def _maybe_log_wandb_vis(bundle, payload, iter_id, scene_token, enabled, occ_names=None, prefix='train'):
    log_dict = _build_wandb_vis_log_dict(bundle, payload, iter_id, scene_token, enabled, occ_names, prefix)
    if log_dict:
        try:
            import wandb
            wandb.log(log_dict, step=iter_id + 1, commit=False)
        except ImportError:
            pass


@HOOKS.register_module()
class PeriodicTrainVisualizer(Hook):
    def __init__(self,
                 interval=0,
                 out_dir='vis',
                 latest_name='vis.png',
                 occ_names=None,
                 log_to_wandb=False):
        self.interval = int(interval)
        self.out_dir = out_dir
        self.latest_name = latest_name
        self.occ_names = list(occ_names) if occ_names is not None else None
        self.log_to_wandb = bool(log_to_wandb)
        self._resolved_out_dir = None
        self._saved_initial = False

    def before_run(self, runner):
        if os.path.isabs(self.out_dir):
            self._resolved_out_dir = self.out_dir
        else:
            self._resolved_out_dir = os.path.join(runner.work_dir, self.out_dir)
        os.makedirs(self._resolved_out_dir, exist_ok=True)

    def before_train_iter(self, runner):
        model = _unwrap_model(runner.model)
        rank, _ = get_dist_info()
        is_initial = (runner.iter == 0) and (not self._saved_initial)
        is_periodic = self.interval > 0 and (runner.iter + 1) % self.interval == 0
        is_last = (runner.iter + 1 == runner.max_iters)
        should_dump = self.interval > 0 and (is_initial or is_periodic or is_last) and rank == 0
        model.enable_train_vis = should_dump
        if should_dump:
            model.latest_train_vis = None

    def after_train_iter(self, runner):
        model = _unwrap_model(runner.model)
        if not getattr(model, 'enable_train_vis', False):
            return

        model.enable_train_vis = False
        payload = getattr(model, 'latest_train_vis', None)
        model.latest_train_vis = None

        if payload is None:
            runner.logger.warning(
                'PeriodicTrainVisualizer skipped iter %d because no visualization payload was produced.',
                runner.iter + 1)
            return

        iter_id = runner.iter
        payload = payload.copy()
        payload['iter'] = iter_id
        scene_token = _sanitize_name(payload.get('scene_token', 'scene'))
        bundle = render_train_vis_bundle(
            payload,
            self._resolved_out_dir,
            occ_names=self.occ_names,
        )

        overview_path = bundle.get('overview_path')
        if overview_path is not None and os.path.isfile(overview_path):
            shutil.copy2(overview_path, os.path.join(self._resolved_out_dir, self.latest_name))

        alignment_path = bundle.get('alignment_path')
        if alignment_path is not None and os.path.isfile(alignment_path):
            shutil.copy2(alignment_path, os.path.join(self._resolved_out_dir, 'det_alignment.png'))

        summary_path = bundle.get('summary_path')
        if summary_path is not None and os.path.isfile(summary_path):
            shutil.copy2(summary_path, os.path.join(self._resolved_out_dir, 'det_summary.json'))

        _maybe_log_wandb_vis(
            bundle,
            payload,
            iter_id,
            scene_token,
            enabled=self.log_to_wandb,
            occ_names=self.occ_names,
        )
        if iter_id == 0:
            self._saved_initial = True
