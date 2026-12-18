# Copyright (c) OpenMMLab. All rights reserved.
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ops = Path('mmdet3d_plugin/ops')
agg = ops / 'tile_localagg_prob_sq'
sampling = ops / 'msmv_sampling/src'
nvcc_flags = ['-D__CUDA_NO_HALF_OPERATORS__', '-D__CUDA_NO_HALF_CONVERSIONS__',
              '-D__CUDA_NO_HALF2_OPERATORS__']

setup(
    name='pado-ops',
    version='0.1.0',
    packages=[],
    ext_modules=[
        CUDAExtension(
            'mmdet3d_plugin.ops.tile_localagg_prob_sq.tile_local_aggregate_prob_sq._C',
            [str(agg / f) for f in ('src/aggregator_impl.cu', 'src/forward.cu',
                                    'src/backward.cu', 'local_aggregate.cu', 'ext.cpp')],
            extra_compile_args={'nvcc': nvcc_flags}),
        CUDAExtension(
            'mmdet3d_plugin.ops.msmv_sampling._msmv_sampling_cuda',
            [str(sampling / f) for f in ('msmv_sampling.cpp', 'msmv_sampling_forward.cu',
                                         'msmv_sampling_backward.cu')],
            extra_compile_args={'nvcc': nvcc_flags}),
    ],
    cmdclass={'build_ext': BuildExtension},
)
