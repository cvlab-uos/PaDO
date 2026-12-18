import os
import mmcv
import torch
import numpy as np
import os.path as osp
from mmdet3d.datasets.builder import PIPELINES
from numpy.linalg import inv
from mmcv.runner import get_dist_info
from mmdet3d.core.points import BasePoints
from torchvision.transforms.functional import rotate
from mmdet.datasets.pipelines import to_tensor
from mmcv.parallel import DataContainer as DC


def convert_egopose_to_matrix_numpy(rotation, translation):
    transformation_matrix = np.zeros((4, 4), dtype=np.float32)
    transformation_matrix[:3, :3] = rotation
    transformation_matrix[:3, 3] = translation
    transformation_matrix[3, 3] = 1.0
    return transformation_matrix

def invert_matrix_egopose_numpy(egopose):
    """ Compute the inverse transformation of a 4x4 egopose numpy matrix."""
    inverse_matrix = np.zeros((4, 4), dtype=np.float32)
    rotation = egopose[:3, :3]
    translation = egopose[:3, 3]
    inverse_matrix[:3, :3] = rotation.T
    inverse_matrix[:3, 3] = -np.dot(rotation.T, translation)
    inverse_matrix[3, 3] = 1.0
    return inverse_matrix

def compose_ego2img(cur_ego2global, prev_sensor2global_translation, prev_sensor2global_rotation, prev_cam_intrinsic):
    prev_cam2global_r = prev_sensor2global_rotation
    prev_cam2global_t = prev_sensor2global_translation
    prev_cam2global_rt = convert_egopose_to_matrix_numpy(prev_cam2global_r, prev_cam2global_t)
    prev_global2cam_rt = invert_matrix_egopose_numpy(prev_cam2global_rt)

    viewpad = np.eye(4)
    viewpad[:prev_cam_intrinsic.shape[0], :prev_cam_intrinsic.shape[1]] = prev_cam_intrinsic
    prev_global2img_rt = (viewpad @ prev_global2cam_rt)

    ego2img = prev_global2img_rt @ cur_ego2global
    return ego2img


@PIPELINES.register_module()
class LoadMultiViewImageFromMultiSweeps:
    def __init__(self,
                 sweeps_num=5,
                 color_type='color',
                 test_mode=False,
                 online_test=False,
                 train_interval=[4, 8],
                 test_interval=6):
        self.sweeps_num = sweeps_num
        self.color_type = color_type
        self.test_mode = test_mode
        self.online_test = online_test

        self.train_interval = train_interval
        self.test_interval = test_interval

        try:
            mmcv.use_backend('turbojpeg')
        except ImportError:
            mmcv.use_backend('cv2')

    def load_offline(self, results):
        cam_types = [
            'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
        ]

        if len(results['cam_sweeps']['prev']) == 0:
            for _ in range(self.sweeps_num):
                for j in range(len(cam_types)):
                    results['img'].append(results['img'][j])
                    results['img_timestamp'].append(results['img_timestamp'][j])
                    results['filename'].append(results['filename'][j])
                    results['lidar2img'].append(np.copy(results['lidar2img'][j]))
        else:
            if self.test_mode:
                interval = self.test_interval
                choices = [(k + 1) * interval - 1 for k in range(self.sweeps_num)]
            elif len(results['cam_sweeps']['prev']) <= self.sweeps_num:
                pad_len = self.sweeps_num - len(results['cam_sweeps']['prev'])
                choices = list(range(len(results['cam_sweeps']['prev']))) + \
                    [len(results['cam_sweeps']['prev']) - 1] * pad_len
            else:
                max_interval = len(results['cam_sweeps']['prev']) // self.sweeps_num
                max_interval = min(max_interval, self.train_interval[1])
                min_interval = min(max_interval, self.train_interval[0])
                interval = np.random.randint(min_interval, max_interval + 1)
                choices = [(k + 1) * interval - 1 for k in range(self.sweeps_num)]

            for idx in sorted(list(choices)):
                sweep_idx = min(idx, len(results['cam_sweeps']['prev']) - 1)
                sweep = results['cam_sweeps']['prev'][sweep_idx]

                if len(sweep.keys()) < len(cam_types):
                    sweep = results['cam_sweeps']['prev'][sweep_idx - 1]

                for sensor in cam_types:
                    results['img'].append(mmcv.imread(sweep[sensor]['data_path'], self.color_type))
                    results['img_timestamp'].append(sweep[sensor]['timestamp'] / 1e6)
                    results['filename'].append(os.path.relpath(sweep[sensor]['data_path']))
                    results['lidar2img'].append(compose_ego2img(
                        results['lidar2global'],
                        sweep[sensor]['sensor2global_translation'],
                        sweep[sensor]['sensor2global_rotation'],
                        sweep[sensor]['cam_intrinsic'],
                    ))

        # results: dict{
        #     'img': List[(H, W, 3), (H, W, 3), ...]
        #     'img_timestamp': List[float, float, ...]
        #     'filename': List[str, str, ...]
        #     'lidar2img': List[(4, 4), (4, 4), ...]
        # }

        return results

    def load_online(self, results):
        # only used when measuring FPS
        assert self.test_mode
        assert self.test_interval % 6 == 0

        cam_types = [
            'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
        ]

        if len(results['cam_sweeps']['prev']) == 0:
            for _ in range(self.sweeps_num):
                for j in range(len(cam_types)):
                    results['img_timestamp'].append(results['img_timestamp'][j])
                    results['filename'].append(results['filename'][j])
                    results['lidar2img'].append(np.copy(results['lidar2img'][j]))
        else:
            interval = self.test_interval
            choices = [(k + 1) * interval - 1 for k in range(self.sweeps_num)]

            for idx in sorted(list(choices)):
                sweep_idx = min(idx, len(results['cam_sweeps']['prev']) - 1)
                sweep = results['cam_sweeps']['prev'][sweep_idx]

                if len(sweep.keys()) < len(cam_types):
                    sweep = results['cam_sweeps']['prev'][sweep_idx - 1]

                for sensor in cam_types:
                    # skip loading history frames
                    results['img_timestamp'].append(sweep[sensor]['timestamp'] / 1e6)
                    results['filename'].append(os.path.relpath(sweep[sensor]['data_path']))
                    results['lidar2img'].append(compose_ego2img(
                        results['lidar2global'],
                        sweep[sensor]['sensor2global_translation'],
                        sweep[sensor]['sensor2global_rotation'],
                        sweep[sensor]['cam_intrinsic'],
                    ))

        return results

    def __call__(self, results):
        if self.sweeps_num == 0:
            return results

        world_size = get_dist_info()[1]
        if world_size == 1 and self.test_mode and self.online_test:
            return self.load_online(results)
        else:
            return self.load_offline(results)


@PIPELINES.register_module()
class LoadOccGTFromFile(object):
    def __init__(self, num_classes=18):
        self.num_classes = num_classes

    def __call__(self, results):
        occ_labels = np.load(results['occ_gt_path'])
        semantics = torch.from_numpy(occ_labels['semantics'])  # (200, 200, 16)
        mask_camera = torch.from_numpy(occ_labels['mask_camera']).to(torch.bool) # (200, 200, 16)

        if results.get('flip_dx', False):
            semantics = torch.flip(semantics, [0])
            mask_camera = torch.flip(mask_camera, [0])

        if results.get('flip_dy', False):
            semantics = torch.flip(semantics, [1])
            mask_camera = torch.flip(mask_camera, [1])

        results['voxel_semantics'] = semantics  # (200, 200, 16)
        results['mask_camera'] = mask_camera  # (200, 200, 16)

        return results


@PIPELINES.register_module()
class LoadPanopticOccGTFromFile(object):
    """Load SparseOcc-style panoptic occupancy labels.

    The generated panoptic roots use:
        {panoptic_gt_root}/{scene_name}/{sample_token}/labels.npz

    Each file contains the normal occupancy targets plus voxel instance ids and
    per-instance metadata. ``voxel_thing_instances`` keeps only SparseOcc thing
    classes, so barrier / traffic_cone remain semantic-only by default.
    """

    def __init__(self,
                 panoptic_gt_root,
                 thing_class_ids=(2, 3, 4, 5, 6, 7, 9, 10),
                 load_instance_meta=True,
                 strict=True):
        self.panoptic_gt_root = panoptic_gt_root
        self.thing_class_ids = tuple(thing_class_ids)
        self.load_instance_meta = load_instance_meta
        self.strict = strict

    def _resolve_panoptic_path(self, results):
        sample_token = results.get('sample_idx', results.get('token', None))
        scene_name = results.get('scene_name', None)
        if scene_name is not None and sample_token is not None:
            return osp.join(
                self.panoptic_gt_root,
                str(scene_name),
                str(sample_token),
                'labels.npz')

        occ_gt_path = results.get('occ_gt_path', None)
        if occ_gt_path is None:
            raise KeyError(
                'LoadPanopticOccGTFromFile needs scene_name/sample_idx or occ_gt_path.')

        if osp.basename(occ_gt_path) == 'labels.npz':
            sample_token = osp.basename(osp.dirname(occ_gt_path))
            scene_name = osp.basename(osp.dirname(osp.dirname(occ_gt_path)))
            return osp.join(
                self.panoptic_gt_root,
                scene_name,
                sample_token,
                'labels.npz')

        raise KeyError(
            'Cannot infer panoptic label path from occ_gt_path='
            f'{occ_gt_path}. Provide scene_name and sample_idx in results.')

    @staticmethod
    def _build_instance_meta(semantics, instances):
        max_instance_id = int(instances.max()) if instances.size else 0
        instance_gt_indices = np.arange(max_instance_id + 1, dtype=np.int32) - 1
        instance_class_ids = np.full(max_instance_id + 1, 17, dtype=np.int32)
        instance_gt_indices[0] = -1
        for instance_id in range(1, max_instance_id + 1):
            inst_mask = instances == instance_id
            if not inst_mask.any():
                continue
            labels, counts = np.unique(semantics[inst_mask], return_counts=True)
            instance_class_ids[instance_id] = labels[counts.argmax()]
        return instance_gt_indices, instance_class_ids

    def _build_thing_instances(self, instances, instance_class_ids):
        thing_mask = np.isin(instance_class_ids, np.array(self.thing_class_ids, dtype=np.int32))
        valid_instance_ids = np.nonzero(thing_mask)[0].astype(instances.dtype, copy=False)
        return np.where(np.isin(instances, valid_instance_ids), instances, 0)

    def __call__(self, results):
        panoptic_gt_path = self._resolve_panoptic_path(results)
        if self.strict and not osp.exists(panoptic_gt_path):
            raise FileNotFoundError(f'Panoptic occupancy GT not found: {panoptic_gt_path}')

        labels = np.load(panoptic_gt_path, allow_pickle=True)
        semantics_np = labels['semantics']
        mask_camera_np = labels['mask_camera']
        instances_np = labels['instances']

        if 'instance_gt_indices' in labels and 'instance_class_ids' in labels:
            instance_gt_indices_np = labels['instance_gt_indices']
            instance_class_ids_np = labels['instance_class_ids']
        else:
            instance_gt_indices_np, instance_class_ids_np = self._build_instance_meta(
                semantics_np, instances_np)

        thing_instances_np = self._build_thing_instances(
            instances_np, instance_class_ids_np)

        semantics = torch.from_numpy(semantics_np.astype(np.int64, copy=False))
        mask_camera = torch.from_numpy(mask_camera_np).to(torch.bool)
        instances = torch.from_numpy(instances_np.astype(np.int64, copy=False))
        thing_instances = torch.from_numpy(thing_instances_np.astype(np.int64, copy=False))

        if results.get('flip_dx', False):
            semantics = torch.flip(semantics, [0])
            mask_camera = torch.flip(mask_camera, [0])
            instances = torch.flip(instances, [0])
            thing_instances = torch.flip(thing_instances, [0])

        if results.get('flip_dy', False):
            semantics = torch.flip(semantics, [1])
            mask_camera = torch.flip(mask_camera, [1])
            instances = torch.flip(instances, [1])
            thing_instances = torch.flip(thing_instances, [1])

        results['voxel_semantics'] = semantics
        results['mask_camera'] = mask_camera
        results['voxel_instances'] = instances
        results['voxel_thing_instances'] = thing_instances
        results['panoptic_gt_path'] = panoptic_gt_path

        if self.load_instance_meta:
            results['instance_gt_indices'] = torch.from_numpy(
                instance_gt_indices_np.astype(np.int64, copy=False))
            results['instance_class_ids'] = torch.from_numpy(
                instance_class_ids_np.astype(np.int64, copy=False))
            if 'instance_names' in labels:
                results['instance_names'] = labels['instance_names'].tolist()

        return results


@PIPELINES.register_module()
class LoadOccupancySurroundOcc(object):
    def __call__(self, results):
        occ_gt_path = results['occ_gt_path']
        occ_gt_path = os.path.join(occ_gt_path, results['pts_filename'].split('/')[-1]+'.npy')

        label = np.load(occ_gt_path)
        new_label = np.ones((200, 200, 16), dtype=np.int64) * 17
        new_label[label[:, 0], label[:, 1], label[:, 2]] = label[:, 3]

        new_label = torch.from_numpy(new_label)
        mask_camera = new_label != 0

        if results.get('flip_dx', False):
            new_label = torch.flip(new_label, [0])
            mask_camera = torch.flip(mask_camera, [0])

        if results.get('flip_dy', False):
            new_label = torch.flip(new_label, [1])
            mask_camera = torch.flip(mask_camera, [1])

        results['voxel_semantics'] = new_label
        results['mask_camera'] = mask_camera

        return results
