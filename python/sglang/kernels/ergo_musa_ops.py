"""Torch-native MUSA ops for Ergo.

The shared library is built from ``sglang/kernels/csrc/ergo_musa`` with
torch_musa's MUSAExtension. It registers ``torch.ops.ergo_musa`` through
TORCH_LIBRARY; there is no pybind11 call layer.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

_LOADED = False


def _library_path() -> Path:
    override = os.environ.get("SGLANG_ERGO_MUSA_OPS_LIB")
    if override:
        return Path(override)
    # Keep the extension's full CPython ABI filename. A plain
    # ``ergo_musa_ops.so`` collides with this Python module's import name and
    # is treated as a Python extension module (requiring PyInit_*).
    candidates = sorted(Path(__file__).parent.glob("sglang_ergo_musa_ops*.so"))
    if candidates:
        return candidates[-1]
    return Path(__file__).with_name("ergo_musa_ops.so")


def load_ergo_musa_ops() -> None:
    global _LOADED
    if _LOADED:
        return
    path = _library_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Ergo MUSA op library not found: {path}. Build it with "
            "python/sglang/kernels/csrc/ergo_musa/setup.py"
        )
    torch.ops.load_library(str(path))
    _LOADED = True


load_ergo_musa_ops()

quant_mxfp8 = torch.ops.ergo_musa.quant_mxfp8
quant_mxfp8_dynamic = torch.ops.ergo_musa.quant_mxfp8_dynamic
relu2_mxfp8 = torch.ops.ergo_musa.relu2_mxfp8
relu2_mxfp8_dynamic = torch.ops.ergo_musa.relu2_mxfp8_dynamic
route_layout = torch.ops.ergo_musa.route_layout
build_tasks = torch.ops.ergo_musa.build_tasks
scatter_rows = torch.ops.ergo_musa.scatter_rows
gather_routes = torch.ops.ergo_musa.gather_routes
route_rmsnorm_weighted_sum = torch.ops.ergo_musa.route_rmsnorm_weighted_sum
w4a8_grouped_m16_n64 = torch.ops.ergo_musa.w4a8_grouped_m16_n64

__all__ = [
    "load_ergo_musa_ops",
    "quant_mxfp8",
    "quant_mxfp8_dynamic",
    "relu2_mxfp8",
    "relu2_mxfp8_dynamic",
    "route_layout",
    "build_tasks",
    "scatter_rows",
    "gather_routes",
    "route_rmsnorm_weighted_sum",
    "w4a8_grouped_m16_n64",
]
