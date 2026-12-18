import importlib.util
import os
import sys

import numpy as np
import torch
from mmcv.runner import HOOKS

from projects.mmdet3d_plugin.core.bbox.util import normalize_bbox
from projects.mmdet3d_plugin.core.evaluation.eval_hooks import CustomDistEvalHook


def _load_train_vis_utils():
    module_name = 'pado_tools_train_vis'
    if module_name in sys.modules:
        return sys.modules[module_name]

    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
    module_path = os.path.join(repo_root, 'tools', 'utils', 'train_vis.py')
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@HOOKS.register_module()
class VisDistEvalHook(CustomDistEvalHook):
    def __init__(self, *args, vis_max_samples=2, occ_names=None, log_to_wandb=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.vis_max_samples = vis_max_samples
        self.occ_names = occ_names
        self.log_to_wandb = log_to_wandb
        self._sample_index_map = None

    def is_last_iter(self, runner):
        """Returns True if this is the final evaluation of the training run."""
        return runner.iter + 1 >= runner.max_iters

    def _build_sample_index_map(self):
        if self._sample_index_map is not None:
            return self._sample_index_map

        dataset = self.dataloader.dataset
        token_to_index = {}
        scene_image_to_index = {}
        for index, info in enumerate(dataset.data_infos):
            token = info.get('token', None)
            if token is not None:
                token_to_index[str(token)] = index

            cams = info.get('cams', {})
            first_image = None
            for _, cam_info in cams.items():
                first_image = os.path.relpath(cam_info['data_path'])
                break
            if first_image is not None:
                scene_image_to_index[(str(info.get('scene_token', '')), str(first_image))] = index

        self._sample_index_map = dict(token=token_to_index, scene_image=scene_image_to_index)
        return self._sample_index_map

    def _resolve_dataset_index(self, payload):
        sample_maps = self._build_sample_index_map()

        sample_token = payload.get('sample_token', None)
        if sample_token not in (None, '', 'sample'):
            dataset_index = sample_maps['token'].get(str(sample_token), None)
            if dataset_index is not None:
                return dataset_index

        image_keys = payload.get('image_keys', []) or []
        if image_keys:
            key = (str(payload.get('scene_token', '')), str(image_keys[0]))
            dataset_index = sample_maps['scene_image'].get(key, None)
            if dataset_index is not None:
                return dataset_index
        return None

    def _load_occ_gt(self, dataset_index):
        dataset = self.dataloader.dataset
        info = dataset.data_infos[dataset_index]
        occ_gt_path = os.path.join(
            dataset.data_root,
            'surround_occ',
            'samples',
            info['lidar_path'].split('/')[-1] + '.npy')

        label = np.load(occ_gt_path)
        occ_labels = np.ones((200, 200, 16), dtype=np.int64) * 17
        occ_labels[label[:, 0], label[:, 1], label[:, 2]] = label[:, 3]
        mask_camera = occ_labels != 0
        return occ_labels, mask_camera

    def _boxes3d_to_vis_targets(self, head, boxes_3d):
        if boxes_3d is None:
            return np.zeros((0, head.det_code_size), dtype=np.float32)
        targets = head.bbox3d_to_det_targets(boxes_3d)
        if torch.is_tensor(targets):
            return targets.detach().cpu().numpy()
        return np.asarray(targets, dtype=np.float32)

    def _match_decoded_boxes(self, pred_boxes_world, pred_scores, pred_labels, gt_boxes_world, gt_labels, head):
        if pred_boxes_world.shape[0] == 0 or gt_boxes_world.shape[0] == 0:
            return [], []

        pred_centers = pred_boxes_world[:, :3]
        gt_centers = gt_boxes_world[:, :3]
        dist = np.linalg.norm(pred_centers[:, None, :] - gt_centers[None, :, :], axis=-1)

        matched_pairs = []
        matched_query_indices = []
        used_pred = set()
        used_gt = set()
        det_pc_range = getattr(head, 'det_pc_range', head.pc_range)

        while True:
            min_dist = None
            min_pair = None
            for pred_idx in range(dist.shape[0]):
                if pred_idx in used_pred:
                    continue
                for gt_idx in range(dist.shape[1]):
                    if gt_idx in used_gt:
                        continue
                    cur_dist = float(dist[pred_idx, gt_idx])
                    if min_dist is None or cur_dist < min_dist:
                        min_dist = cur_dist
                        min_pair = (pred_idx, gt_idx)
            if min_pair is None:
                break

            pred_idx, gt_idx = min_pair
            used_pred.add(pred_idx)
            used_gt.add(gt_idx)
            matched_query_indices.append(int(pred_idx))

            pred_world = pred_boxes_world[pred_idx]
            gt_world = gt_boxes_world[gt_idx]

            pred_norm = normalize_bbox(
                torch.as_tensor(pred_world[None, :], dtype=torch.float32),
                det_pc_range).detach().cpu().numpy()[0]
            gt_norm = normalize_bbox(
                torch.as_tensor(gt_world[None, :], dtype=torch.float32),
                det_pc_range).detach().cpu().numpy()[0]

            pair = {
                'query_index': int(pred_idx),
                'gt_index': int(gt_idx),
                'pred_label': int(pred_labels[pred_idx]),
                'gt_label': int(gt_labels[gt_idx]),
                'score': float(pred_scores[pred_idx]),
                'center_l1_loss_space': float(np.abs(pred_norm[0:3] - gt_norm[0:3]).sum()),
                'size_l1_loss_space': float(np.abs(pred_norm[3:6] - gt_norm[3:6]).sum()),
                'yaw_l1_loss_space': float(np.abs(pred_norm[6:8] - gt_norm[6:8]).sum()),
                'center_l2_decoded_world': float(np.linalg.norm(pred_world[0:3] - gt_world[0:3])),
                'size_l1_decoded_world': float(np.abs(pred_world[3:6] - gt_world[3:6]).sum()),
                'yaw_abs_error': float(abs(np.arctan2(np.sin(pred_world[6] - gt_world[6]),
                                                       np.cos(pred_world[6] - gt_world[6])))),
            }
            if pred_world.shape[0] >= 9 and gt_world.shape[0] >= 9:
                pair['velo_l2_decoded_world'] = float(np.linalg.norm(pred_world[7:9] - gt_world[7:9]))
                pair['velo_l1_loss_space'] = float(np.abs(pred_norm[8:10] - gt_norm[8:10]).sum())
            matched_pairs.append(pair)

        return matched_query_indices, matched_pairs

    def _augment_val_payload(self, payload, sample_result, model):
        dataset_index = self._resolve_dataset_index(payload)
        if dataset_index is None:
            return False

        dataset = self.dataloader.dataset
        head = model.pts_bbox_head

        if payload.get('gt_occ', None) is None or payload.get('mask_camera', None) is None:
            gt_occ, mask_camera = self._load_occ_gt(dataset_index)
            payload['gt_occ'] = torch.from_numpy(gt_occ)
            payload['mask_camera'] = torch.from_numpy(mask_camera)

        ann_info = dataset.get_ann_info(dataset_index)
        gt_boxes_world = self._boxes3d_to_vis_targets(head, ann_info['gt_bboxes_3d'])
        gt_labels = ann_info['gt_labels_3d']
        if torch.is_tensor(gt_labels):
            gt_labels = gt_labels.detach().cpu().numpy().astype(np.int64, copy=False)
        else:
            gt_labels = np.asarray(gt_labels, dtype=np.int64)

        payload['gt_boxes'] = gt_boxes_world
        payload['gt_box_labels'] = gt_labels

        pts_bbox = sample_result.get('pts_bbox', None) if isinstance(sample_result, dict) else None
        if pts_bbox is None:
            return True

        pred_boxes_world = self._boxes3d_to_vis_targets(head, pts_bbox['boxes_3d'])
        pred_scores = pts_bbox['scores_3d']
        pred_labels = pts_bbox['labels_3d']
        if torch.is_tensor(pred_scores):
            pred_scores = pred_scores.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            pred_scores = np.asarray(pred_scores, dtype=np.float32)
        if torch.is_tensor(pred_labels):
            pred_labels = pred_labels.detach().cpu().numpy().astype(np.int64, copy=False)
        else:
            pred_labels = np.asarray(pred_labels, dtype=np.int64)

        matched_query_indices, matched_pairs = self._match_decoded_boxes(
            pred_boxes_world,
            pred_scores,
            pred_labels,
            gt_boxes_world,
            gt_labels,
            head,
        )

        payload['pred_boxes'] = pred_boxes_world
        payload['pred_box_labels'] = pred_labels
        payload['pred_box_scores'] = pred_scores
        det_pc_range = getattr(head, 'det_pc_range', head.pc_range)
        payload['det_summary'] = dict(
            pred_scores=pred_scores,
            pred_labels=pred_labels,
            bbox_preds_world=pred_boxes_world,
            bbox_preds_loss_space=normalize_bbox(
                torch.as_tensor(pred_boxes_world, dtype=torch.float32),
                det_pc_range).detach().cpu().numpy() if pred_boxes_world.shape[0] > 0 else np.zeros((0, head.det_code_size), dtype=np.float32),
            gt_bboxes_world=gt_boxes_world,
            gt_bboxes_loss_space=normalize_bbox(
                torch.as_tensor(gt_boxes_world, dtype=torch.float32),
                det_pc_range).detach().cpu().numpy() if gt_boxes_world.shape[0] > 0 else np.zeros((0, head.det_code_size), dtype=np.float32),
            gt_labels=gt_labels,
            matched_query_indices=matched_query_indices,
            matched_pairs=matched_pairs,
            num_pos=len(matched_query_indices),
            num_neg=max(0, int(pred_boxes_world.shape[0]) - len(matched_query_indices)),
            num_gt=int(gt_boxes_world.shape[0]),
            num_gt_total=int(gt_boxes_world.shape[0]),
            num_gt_filtered_out=0,
            top_score=float(pred_scores.max()) if pred_scores.size > 0 else 0.0,
            layer_index=-1,
        )
        return True

    def evaluate(self, runner, results):
        is_last = self.is_last_iter(runner)
        original_metric = self.eval_kwargs.get('metric', None)

        if not is_last:
            for item in results:
                if isinstance(item, dict) and 'pts_bbox' in item:
                    del item['pts_bbox']
                elif isinstance(item, list):
                    for subitem in item:
                        if isinstance(subitem, dict) and 'pts_bbox' in subitem:
                            del subitem['pts_bbox']

            if original_metric is not None:
                if isinstance(original_metric, list):
                    temp_metric = [m for m in original_metric if m != 'bbox']
                    self.eval_kwargs['metric'] = temp_metric if len(temp_metric) > 0 else 'occ'
                elif original_metric == 'bbox':
                    self.eval_kwargs['metric'] = 'occ'

        try:
            return super().evaluate(runner, results)
        except AssertionError as e:
            # NuScenes det evaluator requires full val split.
            # When debug_max_samples is used, gracefully skip det metrics.
            if 'Samples in split' in str(e):
                runner.logger.warning(
                    'VisDistEvalHook: NuScenes det evaluation skipped because '
                    'val samples do not match the full split (likely debug_max_samples is set). '
                    'Error: %s', e)
                return None
            raise
        finally:
            if not is_last:
                if original_metric is not None:
                    self.eval_kwargs['metric'] = original_metric
                elif 'metric' in self.eval_kwargs:
                    del self.eval_kwargs['metric']


    def _do_evaluate(self, runner):
        train_vis_module = _load_train_vis_utils()
        render_train_vis_bundle = train_vis_module.render_train_vis_bundle
        _build_wandb_vis_log_dict = train_vis_module._build_wandb_vis_log_dict

        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        model.enable_val_vis = True
        model.val_vis_count = 0
        model.val_vis_max = self.vis_max_samples
        model.latest_val_vis = None

        original_with_det = getattr(model.pts_bbox_head, 'with_det', False)
        is_last = self.is_last_iter(runner)

        original_simple_test_pts = model.simple_test_pts
        pending_wandb_logs = {}  # accumulate all val vis wandb data here

        def custom_simple_test_pts(*args, **kwargs):
            val_vis_count = getattr(model, 'val_vis_count', 0)
            val_vis_max = getattr(model, 'val_vis_max', 0)

            if val_vis_count >= val_vis_max:
                model.enable_val_vis = False
                if not is_last and original_with_det:
                    model.pts_bbox_head.with_det = False

            res = original_simple_test_pts(*args, **kwargs)

            if getattr(model, 'enable_val_vis', False):
                payload = getattr(model, 'latest_val_vis', None)
                if payload is not None and isinstance(res, list) and len(res) > 0:
                    if self._augment_val_payload(payload, res[0], model):
                        model.val_vis_count += 1
                        # Override iter from model internal counter (may be -1 during val)
                        # to the actual training iter so the filename is correct.
                        payload = dict(payload)
                        payload['iter'] = runner.iter
                        scene_token = payload.get('scene_token', 'val_scene')
                        val_scene_token = f'val_{scene_token}'
                        bundle = render_train_vis_bundle(
                            payload,
                            os.path.join(runner.work_dir, 'vis_val'),
                            occ_names=self.occ_names,
                        )
                        # Collect log dict instead of calling wandb.log directly
                        sample_log = _build_wandb_vis_log_dict(
                            bundle,
                            payload,
                            runner.iter,
                            val_scene_token,
                            enabled=self.log_to_wandb,
                            occ_names=self.occ_names,
                            prefix=f'val_{model.val_vis_count}',
                        )
                        pending_wandb_logs.update(sample_log)
            return res


        model.simple_test_pts = custom_simple_test_pts

        try:
            super()._do_evaluate(runner)
        finally:
            model.simple_test_pts = original_simple_test_pts
            model.enable_val_vis = False
            if hasattr(model.pts_bbox_head, 'with_det'):
                model.pts_bbox_head.with_det = original_with_det

            # Flush all val vis logs in a single wandb.log call.
            # Use step=runner.iter (0-indexed) to avoid conflicting with
            # WandbLoggerHook which uses step=runner.iter+1.
            if pending_wandb_logs and self.log_to_wandb:
                try:
                    import wandb
                    if wandb.run is not None:
                        wandb.log(pending_wandb_logs, step=runner.iter, commit=True)
                except ImportError:
                    pass
