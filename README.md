<div align="center">

# PaDO: Bridging Sparse Detection and Dense Occupancy for 3D Panoptic Driving Scene Understanding

**AAAI 2027**

[Hanyoung An](https://github.com/ANHANYOUNG)<sup>1,∗</sup>, [Sungwoo Park](https://github.com/SungwooPark5)<sup>1,∗</sup>, Suhyeon Lee<sup>2,†</sup>, Hongje Seong<sup>1,†</sup>

<sup>1</sup>University of Seoul &nbsp; <sup>2</sup>Korea Electronics Technology Institute<br>
<sup>∗</sup>Equal contribution &nbsp; <sup>†</sup>Co-corresponding authors

[![arXiv](https://img.shields.io/badge/arXiv-2612.16394-b31b1b.svg)](https://arxiv.org/abs/2612.16394)
[![Project Page](https://img.shields.io/badge/Project-Page-1683d9.svg)](https://cvlab-uos.github.io/PaDO/)
[![Weights](https://img.shields.io/badge/Weights-Download-2ea44f.svg)](https://github.com/cvlab-uos/PaDO/releases/tag/weights-v1)
[![License](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)

<a href="https://cvlab-uos.github.io/PaDO/"><img src="figs/teaser.gif" width="100%" alt="PaDO panoptic occupancy predicted from six surround-view cameras on nuScenes validation scenes"></a>

</div>

## News

- **[2026.12]** Code, [checkpoints](#model-zoo) and the [project page](https://cvlab-uos.github.io/PaDO/) are released.
- **[2026.12]** PaDO is accepted to **AAAI 2027**.

## Overview

PaDO couples sparse 3D detection queries with dense occupancy queries to predict 3D panoptic occupancy from multi-view cameras.

<p align="center">
  <img src="figs/framework.png" width="95%" alt="PaDO framework: occupancy queries, detection queries and interaction tokens exchange information, refine image features and are aligned before panoptic composition">
</p>

1. **Occupancy–detection–token interaction.** Occupancy queries, detection queries and interaction tokens attend to each other jointly.
2. **Token-based image feature update.** The tokens carry occupancy and detection context back into the image features.
3. **Occupancy–detection alignment loss.** Matched occupancy and detection features are aligned at the feature and semantic level during training.
4. **Panoptic composition.** Detected boxes split semantic occupancy into object instances.

## Main Results

3D panoptic occupancy on the Occ3D-nuScenes validation set. All methods except OffsetOcc use a ResNet-50 backbone with 8 × 256 × 704 input.

| Method | Epochs | RayPQ | RayPQ<sub>1m</sub> | RayPQ<sub>2m</sub> | RayPQ<sub>4m</sub> |
|---|---:|---:|---:|---:|---:|
| OffsetOcc (R101, 1 × 900 × 1600) | 22 | 9.4 | 6.1 | 9.4 | 12.7 |
| SparseOcc | 24 | 14.1 | 10.2 | 14.5 | 17.6 |
| InstanceBEV | 24 | 15.3 | – | – | – |
| Panoptic-FlashOcc | 24 | 16.0 | 11.9 | 16.3 | 19.7 |
| HyGE-Occ | – | 17.5 | 13.1 | 17.9 | 21.4 |
| **PaDO (Ours)** | 24 | **21.8** | 15.7 | 22.5 | 27.2 |
| **PaDO (Ours)** | 48 | **23.5** | **17.5** | **24.3** | **28.6** |

PaDO also reaches 37.1 mIoU / 43.3 RayIoU for semantic occupancy (48 epochs) and 42.2 mAP / 50.4 NDS for 3D detection (24 epochs).

## Model Zoo

| Model | Backbone | Epochs | RayPQ | Config | Checkpoint |
|---|---|---:|---:|---|---|
| PaDO | R50 | 24 | 21.8 | [config](projects/configs/pado/occ3d/pado-m-24e.py) | [download](https://github.com/cvlab-uos/PaDO/releases/download/weights-v1/pado-m-occ3d-24e.pth) |
| PaDO | R50 | 48 | 23.5 | [config](projects/configs/pado/occ3d/pado-m.py) | [download](https://github.com/cvlab-uos/PaDO/releases/download/weights-v1/pado-m-occ3d-48e.pth) |

## Getting Started

1. [Installation](docs/install.md)
2. [Dataset preparation](docs/prepare_dataset.md)
3. [Training and evaluation](docs/train_and_eval.md)

## Citation

If you find PaDO useful, please cite:

```bibtex
@inproceedings{an2027pado,
  title     = {{PaDO}: Bridging Sparse Detection and Dense Occupancy for {3D} Panoptic Driving Scene Understanding},
  author    = {An, Hanyoung and Park, Sungwoo and Lee, Suhyeon and Seong, Hongje},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

Our implementation builds on [SuperOcc](https://github.com/Yzichen/SuperOcc). We also thank the authors of [SparseOcc](https://github.com/MCG-NJU/SparseOcc), [Panoptic-FlashOcc](https://github.com/Yzichen/FlashOCC), [OffsetOcc](https://github.com/nicolamarinello/OffsetOcc), [StreamPETR](https://github.com/exiawsh/StreamPETR) and [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) for their open-source work.

## License

This project is released under the [Apache 2.0 license](LICENSE). The tile aggregation CUDA code is under its [own license](projects/mmdet3d_plugin/ops/tile_localagg_prob_sq/LICENSE.md).
