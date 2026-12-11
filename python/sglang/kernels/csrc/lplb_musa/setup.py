import os

from setuptools import setup
from torch_musa.utils.musa_extension import BuildExtension, MUSAExtension

mate_data = os.environ.get(
    "MATE_DATA", "/usr/local/lib/python3.12/dist-packages/mate/data"
)

setup(
    name="sglang_lplb_musa_ops",
    ext_modules=[
        MUSAExtension(
            "sglang_lplb_musa_ops",
            ["lplb_musa.mu"],
            include_dirs=[
                os.path.join(mate_data, "include"),
                os.path.join(mate_data, "mutlass/include"),
            ],
            extra_compile_args={"mcc": ["-O2", "-std=c++17"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)