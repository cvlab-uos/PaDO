import mmcv
import os
import os.path as osp
from tqdm import tqdm
from mmdet3d.datasets import NuScenesDataset
from mmdet3d.datasets import DATASETS
import torch
import numpy as np
from nuscenes.eval.common.utils import Quaternion
from nuscenes.utils.geometry_utils import transform_matrix
import math
from projects.mmdet3d_plugin.core.evaluation.occ_metrics import Metric_mIoU, Metric_Panoptic
from projects.mmdet3d_plugin.core.evaluation.lidar_panoptic_metrics import (
    Metric_LidarPanopticSeg,
    load_nuscenes_lidar_panoptic,
    sample_panoptic_grid_to_lidar,
)
from projects.mmdet3d_plugin.core.evaluation.panoptic_postprocess import (
    build_pado_panoptic_prediction, composition_options,
)


@DATASETS.register_module()
class NuScenesDatasetOcc3D(NuScenesDataset):
    r"""NuScenes Dataset.

    This datset only add camera intrinsics and extrinsics to the results.
    """

    def __init__(self, seq_mode=False, seq_split_num=1, adj_list=[], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.data_infos = self.load_annotations(self.ann_file)
        self.adj_list = adj_list

        if seq_mode:
            self.seq_split_num = seq_split_num
            self._set_sequence_group_flag() # Must be called after load_annotations b/c load_annotations does sorting.

    def _set_sequence_group_flag(self):
        """
        Set each sequence to be a different group
        """
        if self.seq_split_num == -1:
            self.flag = np.arange(len(self.data_infos))
            return

        res = []

        curr_sequence = 0
        for idx in range(len(self.data_infos)):
            if idx != 0 and len(self.data_infos[idx]['cam_sweeps']) == 0:
                # Not first frame and # of sweeps is 0 -> new sequence
                curr_sequence += 1
            res.append(curr_sequence)

        self.flag = np.array(res, dtype=np.int64)

        if self.seq_split_num != 1:
            if self.seq_split_num == 'all':
                self.flag = np.array(range(len(self.data_infos)), dtype=np.int64)
            else:
                bin_counts = np.bincount(self.flag)
                new_flags = []
                curr_new_flag = 0
                for curr_flag in range(len(bin_counts)):
                    curr_sequence_length = np.array(
                        list(range(0, 
                                bin_counts[curr_flag], 
                                math.ceil(bin_counts[curr_flag] / self.seq_split_num)))
                        + [bin_counts[curr_flag]])

                    for sub_seq_idx in (curr_sequence_length[1:] - curr_sequence_length[:-1]):
                        for _ in range(sub_seq_idx):
                            new_flags.append(curr_new_flag)
                        curr_new_flag += 1

                assert len(new_flags) == len(self.flag)
                assert len(np.bincount(new_flags)) == len(np.bincount(self.flag)) * self.seq_split_num
                self.flag = np.array(new_flags, dtype=np.int64)

    def collect_cam_sweeps(self, index, into_past=150, into_future=0):
        all_sweeps_prev = []
        curr_index = index
        while len(all_sweeps_prev) < into_past:
            curr_sweeps = self.data_infos[curr_index]['cam_sweeps']
            if len(curr_sweeps) == 0:
                break
            all_sweeps_prev.extend(curr_sweeps)
            all_sweeps_prev.append(self.data_infos[curr_index - 1]['cams'])
            curr_index = curr_index - 1

        all_sweeps_next = []
        curr_index = index + 1
        while len(all_sweeps_next) < into_future:
            if curr_index >= len(self.data_infos):
                break
            curr_sweeps = self.data_infos[curr_index]['cam_sweeps']
            all_sweeps_next.extend(curr_sweeps[::-1])
            all_sweeps_next.append(self.data_infos[curr_index]['cams'])
            curr_index = curr_index + 1

        return all_sweeps_prev, all_sweeps_next

    def prepare_train_data(self, index):
        """Training data preparation.

        Args:
            index (int): Index for accessing the target data.

        Returns:
            dict: Training data dict of the corresponding index.
        """
        input_dict = self.get_data_info(index)
        if input_dict is None:
            return None
        self.pre_pipeline(input_dict)
        example = self.pipeline(input_dict)
        return example

    def prepare_test_data(self, index):
        """Prepare data for testing.

        Args:
            index (int): Index for accessing the target data.

        Returns:
            dict: Testing data dict of the corresponding index.
        """
        input_dict = self.get_data_info(index)
        self.pre_pipeline(input_dict)
        example = self.pipeline(input_dict)
        return example

    def get_data_info(self, index):
        info = self.data_infos[index]

        e2g_rotation = Quaternion(info['ego2global_rotation']).rotation_matrix
        e2g_translation = info['ego2global_translation']
        l2e_rotation = Quaternion(info['lidar2ego_rotation']).rotation_matrix
        l2e_translation = info['lidar2ego_translation']
        ego2global = convert_egopose_to_matrix_numpy(e2g_rotation, e2g_translation)
        lidar2ego = convert_egopose_to_matrix_numpy(l2e_rotation, l2e_translation)
        lidar2global = ego2global @ lidar2ego  # lidar2global

        ego2lidar = invert_matrix_egopose_numpy(lidar2ego)
        global2ego = invert_matrix_egopose_numpy(ego2global)
        global2lidar = invert_matrix_egopose_numpy(lidar2global)
        input_dict = dict(
            sample_idx=info['token'],
            pts_filename=info['lidar_path'],
            scene_name=info['scene_name'],
            scene_token=info['scene_token'],
            timestamp=info['timestamp'] / 1e6,
            ego_pose=ego2global,
            ego_pose_inv=global2ego,
            lidar2global=lidar2global,
            global2lidar=global2lidar,
            ego2lidar=ego2lidar,
        )

        # if self.modality['use_lidar']:
        #     lidar_sweeps_prev, lidar_sweeps_next = self.collect_lidar_sweeps(index)
        #     input_dict.update(dict(
        #         pts_filename=info['lidar_path'],
        #         lidar_sweeps={'prev': lidar_sweeps_prev, 'next': lidar_sweeps_next},
        #     ))

        input_dict['occ_gt_path'] = info['occ_path']

        if self.modality['use_camera']:
            img_paths = []
            img_timestamps = []
            lidar2img_rts = []
            intrinsics = []
            extrinsics = []
            cam_names = []

            for _, cam_info in info['cams'].items():
                cam_names.append(cam_info['type'])
                img_paths.append(os.path.relpath(cam_info['data_path']))
                img_timestamps.append(cam_info['timestamp'] / 1e6)

                cam2lidar_r = cam_info['sensor2lidar_rotation']
                cam2lidar_t = cam_info['sensor2lidar_translation']
                cam2lidar_rt = convert_egopose_to_matrix_numpy(cam2lidar_r, cam2lidar_t)
                lidar2cam_rt = invert_matrix_egopose_numpy(cam2lidar_rt)

                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2img_rt = (viewpad @ lidar2cam_rt)

                intrinsics.append(intrinsic)
                extrinsics.append(lidar2cam_rt)
                lidar2img_rts.append(lidar2img_rt)

            cam_sweeps_prev, cam_sweeps_next = self.collect_cam_sweeps(index)

            input_dict.update(dict(
                cam_names=cam_names,
                img_filename=img_paths,
                img_timestamp=img_timestamps,
                lidar2img=lidar2img_rts,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                cam_sweeps={'prev': cam_sweeps_prev, 'next': cam_sweeps_next},
            ))

        if not self.test_mode:
            annos = self.get_ann_info(index)
            input_dict['ann_info'] = annos

        return input_dict

    def __getitem__(self, idx):
        """Get item from infos according to the given index.
        Returns:
            dict: Data dictionary of the corresponding index.
        """
        if self.test_mode:
            return self.prepare_test_data(idx)
        while True:

            data = self.prepare_train_data(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue
            return data

    def export_panoptic(self, results, output_dir, evaluation):
        from pathlib import Path
        from tempfile import NamedTemporaryFile

        options = composition_options(evaluation)
        if len(results) != len(self.data_infos):
            raise ValueError('Expected one prediction for each sample in dataset order.')
        for info, result in zip(self.data_infos, results):
            semantics, instances = build_pado_panoptic_prediction(
                result['occ_pred'], result['pts_bbox'], **options)
            folder = Path(output_dir) / info['scene_name']
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / (info['token'] + '.npz')
            with NamedTemporaryFile(dir=folder, suffix='.npz', delete=False) as tmp:
                try:
                    np.savez_compressed(tmp, semantics=semantics.astype(np.uint8), instances=instances)
                    tmp.flush()
                    os.replace(tmp.name, dest)
                finally:
                    if os.path.exists(tmp.name):
                        os.unlink(tmp.name)

    def _extract_occ_results(self, results):
        if not results:
            return results
        if isinstance(results[0], dict):
            for key in ('occ_pred', 'occ_results', 'occ'):
                if key in results[0]:
                    return [result[key] for result in results]
            return None
        return results

    def _extract_det_results(self, results, convert_to_lidar=False):
        if not results:
            return results
        if not isinstance(results[0], dict):
            return None

        if 'pts_bbox' in results[0]:
            if not convert_to_lidar:
                return [dict(pts_bbox=result['pts_bbox']) for result in results]
            return [
                dict(pts_bbox=self._ego_det_result_to_lidar(result['pts_bbox'], index))
                for index, result in enumerate(results)
            ]
        if 'img_bbox' in results[0]:
            return [dict(img_bbox=result['img_bbox']) for result in results]
        if all(key in results[0] for key in ('boxes_3d', 'scores_3d', 'labels_3d')):
            if not convert_to_lidar:
                return results
            return [
                self._ego_det_result_to_lidar(result, index)
                for index, result in enumerate(results)
            ]
        return None

    def _ego_det_result_to_lidar(self, det_result, index):
        if det_result is None or 'boxes_3d' not in det_result:
            return det_result
        if det_result.get('_boxes_in_lidar_frame', False):
            return det_result

        boxes = det_result['boxes_3d']
        if len(boxes) == 0:
            return det_result

        info = self.data_infos[index]
        lidar2ego = convert_egopose_to_matrix_numpy(
            Quaternion(info['lidar2ego_rotation']).rotation_matrix,
            info['lidar2ego_translation'])
        ego2lidar = invert_matrix_egopose_numpy(lidar2ego)

        box_tensor = boxes.tensor.clone()
        rotation = box_tensor.new_tensor(ego2lidar[:3, :3])
        translation = box_tensor.new_tensor(ego2lidar[:3, 3])

        centers = boxes.gravity_center.to(box_tensor.device)
        centers = centers @ rotation.T + translation
        box_tensor[:, :2] = centers[:, :2]
        box_tensor[:, 2] = centers[:, 2] - box_tensor[:, 5] * 0.5

        yaw_offset = torch.atan2(rotation[1, 0], rotation[0, 0])
        box_tensor[:, 6] += yaw_offset
        if box_tensor.shape[1] == 9:
            box_tensor[:, 7:9] = box_tensor[:, 7:9] @ rotation.T[:2, :2]

        converted = det_result.copy()
        converted['boxes_3d'] = boxes.new_box(box_tensor)
        converted['_boxes_in_lidar_frame'] = True
        return converted

    def evaluate(self,
                 results,
                 metric=None,
                 logger=None,
                 jsonfile_prefix=None,
                 result_names=['pts_bbox'],
                 show=False,
                 out_dir=None,
                 pipeline=None,
                 runner=None,
                 show_dir=None,
                 **eval_kwargs):
        metrics = metric
        if metrics is None:
            metrics = ['occ']
        elif isinstance(metrics, str):
            metrics = [metrics]

        do_bbox = any(metric_name == 'bbox' for metric_name in metrics)
        do_occ = (metric is None) or any(
            metric_name in ('occ', 'mIoU', 'binary_mIoU', 'RayIoU', 'riou')
            for metric_name in metrics)
        do_panoptic = any(
            metric_name in (
                'panoptic', 'pq', 'PQ', 'RayPQ', 'raypq',
                'lidar_pq', 'LidarPQ', 'lidar_panoptic')
            for metric_name in metrics)

        results_dict = {}

        if do_bbox:
            det_results = self._extract_det_results(results, convert_to_lidar=True)
            if det_results is None:
                raise ValueError('bbox evaluation requested but no detection results were found.')
            results_dict.update(
                super().evaluate(
                    det_results,
                    metric='bbox',
                    logger=logger,
                    jsonfile_prefix=jsonfile_prefix,
                    result_names=result_names,
                    show=show,
                    out_dir=out_dir,
                    pipeline=pipeline))

        if do_occ:
            occ_results = self._extract_occ_results(results)
            if occ_results is None:
                raise ValueError('occ evaluation requested but no occupancy results were found.')
            if show_dir is not None:
                self.format_results(occ_results, submission_prefix=show_dir)
            results_dict.update(
                self.eval_miou(occ_results, runner=runner, show_dir=show_dir, **eval_kwargs))
            results_dict.update(
                self.eval_binary_miou(occ_results, runner=runner, show_dir=show_dir, **eval_kwargs))
            rayiou_requested = any(
                metric_name in ('RayIoU', 'riou') for metric_name in metrics)
            if rayiou_requested or eval_kwargs.get('with_riou', True):
                results_dict.update(
                    self.eval_riou(occ_results, runner=runner, show_dir=show_dir, **eval_kwargs))

        if do_panoptic:
            occ_results = self._extract_occ_results(results)
            if occ_results is None:
                raise ValueError('panoptic evaluation requested but no occupancy results were found.')
            # Occupancy grids and ray origins are in the ego frame. PaDO
            # also predicts boxes in ego coordinates, so rasterize the raw
            # boxes for panoptic evaluation.
            det_results = self._extract_det_results(results)
            if det_results is None:
                print('Panoptic evaluation found no detection results; using semantic occupancy only.')
                det_results = [None] * len(occ_results)
            panoptic_kwargs = eval_kwargs.copy()
            panoptic_kwargs.setdefault('panoptic_with_rayiou', not do_occ)
            results_dict.update(
                self.eval_panoptic(
                    occ_results,
                    det_results,
                    metrics=metrics,
                    runner=runner,
                    show_dir=show_dir,
                    **panoptic_kwargs))

        print(results_dict)
        return results_dict

    def eval_panoptic(self,
                      occ_results,
                      det_results,
                      metrics=None,
                      runner=None,
                      show_dir=None,
                      **eval_kwargs):
        print('\nStarting Panoptic Evaluation...')
        metrics = metrics or ['panoptic']
        do_raypq = any(metric_name in ('panoptic', 'RayPQ', 'raypq') for metric_name in metrics)
        do_voxel_pq = any(metric_name in ('pq', 'PQ') for metric_name in metrics)
        do_lidar_pq = any(
            metric_name in ('lidar_pq', 'LidarPQ', 'lidar_panoptic')
            for metric_name in metrics)
        do_raypq = eval_kwargs.get('panoptic_with_raypq', do_raypq)
        do_voxel_pq = eval_kwargs.get('panoptic_with_voxel_pq', do_voxel_pq)
        do_lidar_pq = eval_kwargs.get('panoptic_with_lidar_pq', do_lidar_pq)
        if not do_raypq and not do_voxel_pq and not do_lidar_pq:
            do_raypq = True
        if do_raypq:
            try:
                from projects.mmdet3d_plugin.core.evaluation.ray_metrics import RayEvaluator
            except RuntimeError as err:
                raise RuntimeError(
                    'RayPQ/RayIoU evaluation requires the DVR CUDA extension. '
                    'Install ninja in the active conda environment first, e.g. '
                    '`conda install -c conda-forge ninja` or `pip install ninja`. '
                    'For voxel-only panoptic evaluation, run `--eval pq`.'
                ) from err

        panoptic_gt_root = eval_kwargs.get(
            'panoptic_gt_root', osp.join(self.data_root, 'occ3d_panoptic'))
        options = composition_options(eval_kwargs)
        pc_range, voxel_size = options['pc_range'], options['voxel_size']

        voxel_metric = Metric_Panoptic(use_image_mask=True) if do_voxel_pq else None
        lidar_metric = Metric_LidarPanopticSeg() if do_lidar_pq else None
        if do_raypq:
            ray = RayEvaluator(rayiou=eval_kwargs.get('panoptic_with_rayiou', True), raypq=True,
                               pc_range=pc_range, voxel_size=voxel_size)
            origins = iter(self._lidar_origins())
        nusc_lidar_panoptic = None
        if do_lidar_pq:
            from nuscenes import NuScenes
            lidar_panoptic_data_root = eval_kwargs.get(
                'panoptic_lidar_data_root', self.data_root)
            lidar_panoptic_version = eval_kwargs.get(
                'panoptic_lidar_version',
                getattr(self, 'version', 'v1.0-trainval'))
            nusc_lidar_panoptic = NuScenes(
                version=lidar_panoptic_version,
                dataroot=lidar_panoptic_data_root,
                verbose=False)

        from tqdm import tqdm
        for i in tqdm(range(len(occ_results))):
            info = self.data_infos[i]
            if voxel_metric is not None or do_raypq:
                panoptic_gt_path = osp.join(
                    panoptic_gt_root, info['scene_name'], info['token'], 'labels.npz')
                panoptic_gt = np.load(panoptic_gt_path, allow_pickle=True)

                gt_semantics = panoptic_gt['semantics']
                gt_instances = panoptic_gt['instances']
                mask_lidar = panoptic_gt['mask_lidar'].astype(np.bool_) \
                    if 'mask_lidar' in panoptic_gt.files else np.ones_like(gt_semantics, dtype=np.bool_)
                mask_camera = panoptic_gt['mask_camera'].astype(np.bool_) \
                    if 'mask_camera' in panoptic_gt.files else np.ones_like(gt_semantics, dtype=np.bool_)

            occ_pred = occ_results[i].detach().cpu().numpy() \
                if isinstance(occ_results[i], torch.Tensor) else np.asarray(occ_results[i])
            det_result = det_results[i] if det_results is not None else None
            pano_sem, pano_inst = build_pado_panoptic_prediction(occ_pred, det_result, **options)

            if voxel_metric is not None:
                voxel_metric.add_batch(
                    pano_sem, gt_semantics, pano_inst, gt_instances, mask_lidar, mask_camera)

            if do_raypq:
                ray.update(pano_sem, gt_semantics, next(origins), pano_inst, gt_instances)

            if lidar_metric is not None:
                points_ego, lidar_gt_sem, lidar_gt_inst = load_nuscenes_lidar_panoptic(
                    info,
                    data_root=eval_kwargs.get(
                        'panoptic_lidar_data_root', self.data_root),
                    nusc=nusc_lidar_panoptic,
                    panoptic_root=eval_kwargs.get(
                        'panoptic_lidar_panoptic_root', None),
                    version=eval_kwargs.get(
                        'panoptic_lidar_version',
                        getattr(self, 'version', 'v1.0-trainval')))
                lidar_pred_sem, lidar_pred_inst = sample_panoptic_grid_to_lidar(
                    points_ego,
                    pano_sem,
                    pano_inst,
                    pc_range=pc_range,
                    voxel_size=voxel_size,
                    empty_label=17,
                    clip_out_of_range=eval_kwargs.get(
                        'panoptic_lidar_clip_out_of_range', True))
                lidar_metric.add_batch(
                    lidar_pred_sem, lidar_gt_sem, lidar_pred_inst, lidar_gt_inst)

        results = {}
        if voxel_metric is not None:
            pq, sq, rq = voxel_metric.count_pq()
            results.update({
                'VoxelPQ': pq,
                'VoxelSQ': sq,
                'VoxelRQ': rq,
            })

        if do_raypq:
            results.update(ray.results())

        if lidar_metric is not None:
            results.update(lidar_metric.count_pq())

        return results

    def _lidar_origins(self):
        from .ego_pose_dataset import EgoPoseDataset
        poses = EgoPoseDataset(self.data_infos)
        for index in range(len(poses)):
            token, origin = poses[index]
            assert token == self.data_infos[index]['token']
            yield origin.unsqueeze(0)

    def eval_miou(self, occ_results, runner=None, show_dir=None, **eval_kwargs):
        print('\nStarting Evaluation...')
        metric = Metric_mIoU(use_image_mask=True)
        with_pr = eval_kwargs.get('with_pr', False)
        if isinstance(with_pr, str):
            with_pr = with_pr.lower() in ('1', 'true', 'yes', 'y')

        from tqdm import tqdm
        for i in tqdm(range(len(occ_results))):
            info = self.data_infos[i]
            occ_file = info['occ_path']
            occ_infos = np.load(occ_file)

            occ_labels = occ_infos['semantics']
            mask_lidar = occ_infos['mask_lidar'].astype(np.bool_)
            mask_camera = occ_infos['mask_camera'].astype(np.bool_)

            occ_pred = occ_results[i].cpu().numpy()

            metric.add_batch(occ_pred, occ_labels, mask_lidar, mask_camera)

        results = {'mIoU': metric.count_miou()}
        results.update(metric.per_class_iou_dict())
        if with_pr:
            results.update(metric.mean_precision_recall_f1_dict())
            results.update(metric.per_class_precision_dict())
            results.update(metric.per_class_recall_dict())
            results.update(metric.per_class_f1_dict())
        return results

    def eval_binary_miou(self, occ_results, runner=None, show_dir=None, **eval_kwargs):
        print('\nStarting Evaluation...')
        metric = Metric_mIoU(use_image_mask=True, num_classes=2)
        with_pr = eval_kwargs.get('with_pr', False)
        if isinstance(with_pr, str):
            with_pr = with_pr.lower() in ('1', 'true', 'yes', 'y')

        from tqdm import tqdm
        for i in tqdm(range(len(occ_results))):
            info = self.data_infos[i]
            occ_file = info['occ_path']
            occ_infos = np.load(occ_file)

            occ_labels = occ_infos['semantics']
            mask_lidar = occ_infos['mask_lidar'].astype(np.bool_)
            mask_camera = occ_infos['mask_camera'].astype(np.bool_)

            occ_pred = occ_results[i].cpu().numpy()

            metric.add_batch(occ_pred, occ_labels, mask_lidar, mask_camera)

        results = {'binary_mIoU': metric.count_miou()}
        if with_pr:
            results.update(metric.mean_precision_recall_f1_dict(prefix='binary'))
            results.update(metric.per_class_precision_dict(prefix='binary_Precision'))
            results.update(metric.per_class_recall_dict(prefix='binary_Recall'))
            results.update(metric.per_class_f1_dict(prefix='binary_F1'))
        return results

    def eval_riou(self, occ_results, runner=None, show_dir=None, **eval_kwargs):
        from projects.mmdet3d_plugin.core.evaluation.ray_metrics import RayEvaluator
        ray = RayEvaluator()
        for i, origin in enumerate(tqdm(self._lidar_origins(), total=len(self.data_infos))):
            with np.load(self.data_infos[i]['occ_path']) as labels:
                ray.update(occ_results[i], labels['semantics'], origin)
        return ray.results()


    def format_results(self, results, submission_prefix=None, jsonfile_prefix=None, **kwargs):
        det_results = self._extract_det_results(results, convert_to_lidar=True)
        if det_results is not None:
            jsonfile_prefix = jsonfile_prefix or submission_prefix
            return super().format_results(det_results, jsonfile_prefix=jsonfile_prefix)

        occ_results = self._extract_occ_results(results)
        if occ_results is None:
            raise ValueError('No occupancy results found for formatting.')

        submission_prefix = submission_prefix or jsonfile_prefix
        if submission_prefix is None:
            raise ValueError('submission_prefix or jsonfile_prefix must be provided for occupancy formatting.')

        if submission_prefix is not None:
            mmcv.mkdir_or_exist(submission_prefix)

        for index, occ_pred in enumerate(tqdm(occ_results)):
            info = self.data_infos[index]
            scene_name = info['scene_name']
            sample_idx = info['token']
            save_path = '{}/{}/{}'.format(submission_prefix, scene_name, sample_idx)
            if not os.path.exists(save_path):
                os.makedirs(save_path, exist_ok=True)
            np.savez_compressed(f'{save_path}/pred_occupancy.npz', occ_pred=occ_pred.detach().cpu().numpy().astype(np.uint8))
        print('\nFinished.')


def invert_matrix_egopose_numpy(egopose):
    """ Compute the inverse transformation of a 4x4 egopose numpy matrix."""
    inverse_matrix = np.zeros((4, 4), dtype=np.float32)
    rotation = egopose[:3, :3]
    translation = egopose[:3, 3]
    inverse_matrix[:3, :3] = rotation.T
    inverse_matrix[:3, 3] = -np.dot(rotation.T, translation)
    inverse_matrix[3, 3] = 1.0
    return inverse_matrix

def convert_egopose_to_matrix_numpy(rotation, translation):
    transformation_matrix = np.zeros((4, 4), dtype=np.float32)
    transformation_matrix[:3, :3] = rotation
    transformation_matrix[:3, 3] = translation
    transformation_matrix[3, 3] = 1.0
    return transformation_matrix
