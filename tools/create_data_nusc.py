# Generate info files manually
import os
import mmcv
import tqdm
import argparse
import numpy as np
from nuscenes import NuScenes
from pyquaternion import Quaternion


parser = argparse.ArgumentParser()
parser.add_argument('--data-root', default='data/nuscenes')
parser.add_argument('--version', default='v1.0-trainval')
parser.add_argument('--create-base-infos', action='store_true',
                    help='Generate the base nuScenes annotations before adding camera sweeps.')


def get_cam_info(nusc, sample_data, data_root):
    pose_record = nusc.get('ego_pose', sample_data['ego_pose_token'])
    cs_record = nusc.get('calibrated_sensor', sample_data['calibrated_sensor_token'])

    sensor2ego_translation = cs_record['translation']
    ego2global_translation = pose_record['translation']
    sensor2ego_rotation = Quaternion(cs_record['rotation']).rotation_matrix
    ego2global_rotation = Quaternion(pose_record['rotation']).rotation_matrix
    cam_intrinsic = np.array(cs_record['camera_intrinsic'])

    sensor2global_rotation = ego2global_rotation @ sensor2ego_rotation
    sensor2global_translation = ego2global_rotation @ sensor2ego_translation + ego2global_translation

    return {
        'data_path': os.path.join(data_root, sample_data['filename']),
        'sensor2global_rotation': sensor2global_rotation,
        'sensor2global_translation': sensor2global_translation,
        # 'sensor2ego_rotation': sensor2ego_rotation,
        # 'sensor2ego_translation': sensor2ego_translation,
        # 'ego2global_rotation': ego2global_rotation,
        # 'ego2global_translation': ego2global_translation,
        'cam_intrinsic': cam_intrinsic,
        'timestamp': sample_data['timestamp'],
    }


def add_sweep_info(nusc, sample_infos, data_root):
    for curr_id in tqdm.tqdm(range(len(sample_infos['infos']))):
        sample = nusc.get('sample', sample_infos['infos'][curr_id]['token'])

        # add scene name for occupancy
        scene = nusc.get('scene', sample['scene_token'])
        sample_infos['infos'][curr_id]['scene_name'] = scene['name']

        cam_types = [
            'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT',
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT'
        ]

        curr_cams = dict()
        for cam in cam_types:
            curr_cams[cam] = nusc.get('sample_data', sample['data'][cam])

        for cam in cam_types:
            sample_data = nusc.get('sample_data', sample['data'][cam])
            sweep_cam = get_cam_info(nusc, sample_data, data_root)
            sample_infos['infos'][curr_id]['cams'][cam].update(sweep_cam)

        sweep_infos = []
        if sample['prev'] != '':  # add sweep frame between two key frame
            for _ in range(5):
                sweep_info = dict()
                for cam in cam_types:
                    if curr_cams[cam]['prev'] == '':
                        sweep_info = sweep_infos[-1] if sweep_infos else sample_infos['infos'][curr_id]['cams']
                        break
                    sample_data = nusc.get('sample_data', curr_cams[cam]['prev'])
                    sweep_cam = get_cam_info(nusc, sample_data, data_root)
                    curr_cams[cam] = sample_data
                    sweep_info[cam] = sweep_cam
                sweep_infos.append(sweep_info)

        sample_infos['infos'][curr_id]['lidar_sweeps'] = \
            sample_infos['infos'][curr_id].pop('sweeps')
        sample_infos['infos'][curr_id]['cam_sweeps'] = sweep_infos

        scene = nusc.get('scene', sample['scene_token'])
        sample_infos['infos'][curr_id]['scene_token'] = sample['scene_token']
        sample_infos['infos'][curr_id]['scene_name'] = scene['name']
        sample_infos['infos'][curr_id]['occ_path'] = os.path.join(
            data_root, 'gts', scene['name'], sample['token'], 'labels.npz')

    return sample_infos


if __name__ == '__main__':
    args = parser.parse_args()
    splits = {
        'v1.0-trainval': ('train', 'val'),
        'v1.0-mini': ('train_mini', 'val_mini'),
        'v1.0-test': ('test',),
    }[args.version]
    if args.create_base_infos:
        from data_converter.nuscenes_converter import create_nuscenes_infos
        create_nuscenes_infos(args.data_root, 'nuscenes', version=args.version)

    nusc = NuScenes(args.version, args.data_root)
    for split in splits:
        stem = os.path.join(args.data_root, 'nuscenes_infos_' + split)
        source = stem + '.pkl'
        raw = mmcv.load(source)
        mmcv.dump(add_sweep_info(nusc, raw, args.data_root), stem + '_sweep.pkl')
