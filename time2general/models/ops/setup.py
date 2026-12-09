import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = Path(__file__).resolve().parent
os.chdir(HERE.parents[2])

setup(
    name="time2general-ops",
    ext_modules=[
        CUDAExtension(
            name="time2general.models.ops._C",
            sources=[
                str(HERE / "csrc" / "bindings.cpp"),
                str(HERE / "csrc" / "ms_deform_attn_cuda.cu"),
            ],
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": ["-O3", "-std=c++17"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
