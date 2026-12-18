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
quant_mxfp8_dynamic_bf16 = torch.ops.ergo_musa.quant_mxfp8_dynamic_bf16
quant_mxfp8_packed = torch.ops.ergo_musa.quant_mxfp8_packed
quant_mxfp8_packed_bf16 = torch.ops.ergo_musa.quant_mxfp8_packed_bf16
relu2_mxfp8 = torch.ops.ergo_musa.relu2_mxfp8
relu2_mxfp8_dynamic = torch.ops.ergo_musa.relu2_mxfp8_dynamic
relu2_mxfp8_dynamic_noact = torch.ops.ergo_musa.relu2_mxfp8_dynamic_noact
relu2_mxfp8_packed = torch.ops.ergo_musa.relu2_mxfp8_packed
relu2_mxfp8_packed_noact = torch.ops.ergo_musa.relu2_mxfp8_packed_noact
relu2_mxfp8_ksplit_packed = torch.ops.ergo_musa.relu2_mxfp8_ksplit_packed
route_layout = torch.ops.ergo_musa.route_layout
build_tasks = torch.ops.ergo_musa.build_tasks
scatter_rows = torch.ops.ergo_musa.scatter_rows
gather_routes = torch.ops.ergo_musa.gather_routes
gather_packed_compact = torch.ops.ergo_musa.gather_packed_compact
scatter_packed_compact = torch.ops.ergo_musa.scatter_packed_compact
route_rmsnorm_weighted_sum = torch.ops.ergo_musa.route_rmsnorm_weighted_sum
route_rmsnorm_normalize = torch.ops.ergo_musa.route_rmsnorm_normalize
route_rmsnorm_normalize_packed = torch.ops.ergo_musa.route_rmsnorm_normalize_packed
route_rmsnorm_normalize_packed_bf16 = (
    torch.ops.ergo_musa.route_rmsnorm_normalize_packed_bf16
)
route_rmsnorm_normalize_ksplit_packed_bf16 = (
    torch.ops.ergo_musa.route_rmsnorm_normalize_ksplit_packed_bf16
)
w4a8_grouped_m16_n64 = torch.ops.ergo_musa.w4a8_grouped_m16_n64
w4a8_grouped_m16_dual_n64_tme = torch.ops.ergo_musa.w4a8_grouped_m16_dual_n64_tme
w4a8_grouped_m16_dual_n64_tme_w13 = (
    torch.ops.ergo_musa.w4a8_grouped_m16_dual_n64_tme_w13
)
w4a8_grouped_m16_n64_relu2_mxfp8 = (
    torch.ops.ergo_musa.w4a8_grouped_m16_n64_relu2_mxfp8
)
w4a8_grouped_m16_n64_ksplit = torch.ops.ergo_musa.w4a8_grouped_m16_n64_ksplit
w4a8_grouped_m32_n64_ksplit = torch.ops.ergo_musa.w4a8_grouped_m32_n64_ksplit
w4a8_grouped_m16_pair_m = torch.ops.ergo_musa.w4a8_grouped_m16_pair_m
router_gemm_shared = torch.ops.ergo_musa.router_gemm_shared
rms_norm_fp32 = torch.ops.ergo_musa.rms_norm_fp32
residual_blend = torch.ops.ergo_musa.residual_blend
relu2_bf16 = torch.ops.ergo_musa.relu2_bf16

__all__ = [
    "load_ergo_musa_ops",
    "quant_mxfp8",
    "quant_mxfp8_dynamic",
    "quant_mxfp8_dynamic_bf16",
    "quant_mxfp8_packed",
    "quant_mxfp8_packed_bf16",
    "relu2_mxfp8",
    "relu2_mxfp8_dynamic",
    "relu2_mxfp8_dynamic_noact",
    "relu2_mxfp8_packed",
    "relu2_mxfp8_packed_noact",
    "relu2_mxfp8_ksplit_packed",
    "route_layout",
    "build_tasks",
    "scatter_rows",
    "gather_routes",
    "gather_packed_compact",
    "scatter_packed_compact",
    "route_rmsnorm_weighted_sum",
    "route_rmsnorm_normalize",
    "route_rmsnorm_normalize_packed",
    "route_rmsnorm_normalize_packed_bf16",
    "route_rmsnorm_normalize_ksplit_packed_bf16",
    "w4a8_grouped_m16_n64",
    "w4a8_grouped_m16_dual_n64_tme",
    "w4a8_grouped_m16_dual_n64_tme_w13",
    "w4a8_grouped_m16_n64_relu2_mxfp8",
    "w4a8_grouped_m16_n64_ksplit",
    "w4a8_grouped_m32_n64_ksplit",
    "w4a8_grouped_m16_pair_m",
    "router_gemm_shared",
    "rms_norm_fp32",
    "residual_blend",
    "relu2_bf16",
]
