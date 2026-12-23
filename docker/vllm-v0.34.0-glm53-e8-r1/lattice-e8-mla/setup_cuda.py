# SPDX-License-Identifier: Apache-2.0
"""Build script for the Hopper (sm_90a) Lattice-E8-MLA CUDA extension."""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="lattice_e8_mla_cuda",
    ext_modules=[
        CUDAExtension(
            name="lattice_e8_mla._cuda",
            sources=["csrc/lattice_e8_mla.cu"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "--expt-relaxed-constexpr",
                    "-gencode=arch=compute_90a,code=sm_90a",
                    "-Xptxas=-v",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
