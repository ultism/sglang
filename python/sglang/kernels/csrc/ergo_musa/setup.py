import os

from setuptools import setup
from torch_musa.utils.musa_extension import BuildExtension, MUSAExtension

setup(
    name="sglang_ergo_musa_ops",
    ext_modules=[
        MUSAExtension(
            "sglang_ergo_musa_ops",
            ["ergo_ops.mu"],
            include_dirs=[
                os.environ.get("MATE_DATA", "") + "/include",
                os.environ.get("MATE_DATA", "") + "/mutlass/include",
            ],
            extra_compile_args={"mcc": ["-O2", "-std=c++17"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
