# Prepare Occ3D-nuScenes

Download [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) including samples, sweeps, maps and metadata. Place them under `data/nuscenes/`. Add the [Occ3D-nuScenes semantic labels](https://tsinghua-mars-lab.github.io/Occ3D/) under `data/nuscenes/gts/<scene>/<sample_token>/labels.npz`.

From the repository root, build the train/validation annotations and add temporal camera sweeps. This uses the bundled MMDetection3D-format nuScenes converter.

```bash
python tools/create_data_nusc.py --data-root data/nuscenes --version v1.0-trainval --create-base-infos
```

If you already have compatible base annotations (`nuscenes_infos_train.pkl` and `nuscenes_infos_val.pkl` from MMDetection3D 1.0.0rc6), omit `--create-base-infos`. The configs read `nuscenes_infos_train_sweep.pkl` and `nuscenes_infos_val_sweep.pkl`. Keep paths relative to the repository root when sharing metadata files.

## Panoptic evaluation labels

Generate the validation labels before measuring RayPQ. Training uses semantic occupancy and 3D boxes.

```bash
python tools/occ3d/gen_occ3d_panoptic_gt.py \
    --nusc-root data/nuscenes --occ-root data/nuscenes/gts \
    --info-files nuscenes_infos_val_sweep.pkl --workers 4 \
    --output-dir data/nuscenes/occ3d_panoptic
```
