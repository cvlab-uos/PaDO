# Installation

PaDO uses Linux, Python 3.9, PyTorch 1.13.1, CUDA 11.7, MMCV 1.7.0 and MMDetection3D 1.0.0rc6. Install the CUDA 11.7 toolkit (including `nvcc`), a compatible NVIDIA driver, and a CUDA-supported C++ compiler. Run the following from the repository root.

```bash
conda create -n pado python=3.9 -y
conda activate pado
bash tools/install.sh
```

Set `CUDA_HOME` if `nvcc` is outside the usual toolkit directory. For builds without a visible GPU, set `TORCH_CUDA_ARCH_LIST` to the target GPU architecture and `FORCE_CUDA=1`. The first ray-metric evaluation compiles the DVR CUDA renderer. Keep the toolkit and Ninja available at evaluation time.
