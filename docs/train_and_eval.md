# Training and evaluation

## Evaluate Occ3D-nuScenes

Prepare the [panoptic validation labels](prepare_dataset.md#panoptic-evaluation-labels) and place the PaDO checkpoint in `ckpts/releases/`. Use the matching config and weights from the [Model Zoo](../README.md#model-zoo).

```bash
PYTHONPATH=. python tools/test.py projects/configs/pado/occ3d/pado-m-24e.py \
    ckpts/releases/pado-m-occ3d-24e.pth --eval panoptic \
    --eval-options panoptic_with_rayiou=False

PYTHONPATH=. python tools/test.py projects/configs/pado/occ3d/pado-m.py \
    ckpts/releases/pado-m-occ3d-48e.pth --eval panoptic \
    --eval-options panoptic_with_rayiou=False
```

The paper reports semantic occupancy on the 48-epoch model and detection on the 24-epoch model. Run the corresponding branch evaluation from the repository root.

```bash
PYTHONPATH=. python tools/test.py projects/configs/pado/occ3d/pado-m.py \
    ckpts/releases/pado-m-occ3d-48e.pth --eval occ
PYTHONPATH=. python tools/test.py projects/configs/pado/occ3d/pado-m-24e.py \
    ckpts/releases/pado-m-occ3d-24e.pth --eval bbox
```

## Export panoptic predictions

```bash
PYTHONPATH=. python tools/test.py projects/configs/pado/occ3d/pado-m-24e.py \
    ckpts/releases/pado-m-occ3d-24e.pth --panoptic-dir work_dirs/panoptic
```

Each file at `<scene>/<sample_token>.npz` contains `semantics` and `instances` in the same 200 × 200 × 16 ego-frame grid used for RayPQ. Export only requires the camera inputs and sweep metadata. `--out` saves the intermediate branch predictions.

## Runtime

Run `PYTHONPATH=. python tools/analysis_tools/benchmark.py CONFIG CHECKPOINT` for forward-pass FPS. Add `--with-composition` to include panoptic composition. Both modes exclude data loading and skip the first five frames.

## Train PaDO

Download the ResNet-50 initialization into `ckpts/` and keep the original filename. [Backbone checkpoint](https://huggingface.co/yzzzzc/SuperOcc/resolve/c92c60bc2d9fd151f82213bad336dbc03f317eca/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth)

Run either schedule on four GPUs from the repository root.

```bash
bash tools/dist_train.sh projects/configs/pado/occ3d/pado-m-24e.py 4 \
    --work-dir work_dirs/pado/occ3d/m-24e

bash tools/dist_train.sh projects/configs/pado/occ3d/pado-m.py 4 \
    --work-dir work_dirs/pado/occ3d/m-48e
```

The 24- and 48-epoch schedules run for 84,384 and 168,768 iterations. The checkpoint filenames at the end of training are `iter_84384.pth` and `iter_168768.pth`, respectively.

To resume an interrupted training run, pass `--resume-from work_dirs/pado/occ3d/m-24e/latest.pth` to the same training command. Use a checkpoint saved by the training runner to restore optimizer state and alignment warm-up progress.
