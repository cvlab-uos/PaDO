#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install --upgrade 'pip<25' 'setuptools==59.5.0' 'wheel<0.46'
python -m pip install 'torch==1.13.1+cu117' 'torchvision==0.14.1+cu117' --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
python -m pip install 'mmcv-full==1.7.0' -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
python -m pip install 'mmdet==2.28.2' 'mmsegmentation==0.30.0'
# The published rc6 package pins networkx for legacy tasks. Use the runtime
# dependencies listed above, including the version used for the PaDO runs.
python -m pip install --no-deps --no-build-isolation 'mmdet3d==1.0.0rc6'
(cd projects && python setup.py build_ext --inplace)
PYTHONPATH=. python -c 'from projects.mmdet3d_plugin.ops import MSMV_CUDA; assert MSMV_CUDA'
