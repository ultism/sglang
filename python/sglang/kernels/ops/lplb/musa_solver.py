"""Native MUSA kernels for SGLang's LPLB solver.

The CUDA LPLB backend is Hopper-only and the TileLang prototype hit MUSA
compiler pathologies on the padded EPLB fan-out shapes.  This backend uses
MUSA C++ kernels (built with the MUTLASS toolchain) exposed through
``TORCH_LIBRARY`` and loaded with ``torch.ops``.  There is no CUDA JIT,
pybind, TileLang, or torch-op fallback on the hot path.
"""

from __future__ import annotations

import glob
import os
import threading

import torch

DEFAULT_NUM_ITERS = 5
DEFAULT_BLOCK_DIM = 256

_ops_loaded = False
_ops_lock = threading.Lock()
_workspace_cache = {}
_workspace_lock = threading.Lock()


def _load_ops() -> None:
    global _ops_loaded
    if _ops_loaded:
        return
    with _ops_lock:
        if _ops_loaded:
            return
        kernels_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        candidates = sorted(
            glob.glob(
                os.path.join(kernels_dir, "sglang_lplb_musa_ops.cpython-*.so")
            )
        )
        if not candidates:
            raise RuntimeError(
                "LPLB MUSA ops are not built. Run "
                "python/sglang/kernels/csrc/lplb_musa/build.sh first."
            )
        torch.ops.load_library(candidates[0])
        _ops_loaded = True


def _workspace(size: int, device: torch.device) -> torch.Tensor:
    key = (str(device), size)
    with _workspace_lock:
        tensor = _workspace_cache.get(key)
        if tensor is None:
            tensor = torch.empty(size, dtype=torch.float32, device=device)
            _workspace_cache[key] = tensor
        return tensor


def prep_lp_inputs(
    A_full: torch.Tensor,
    b: torch.Tensor,
    t1: torch.Tensor,
    global_counts: torch.Tensor,
    log_single: torch.Tensor,
    log_replicated: torch.Tensor,
    B1: torch.Tensor,
    A_base_row_sum: torch.Tensor,
) -> None:
    """Build the LP right-hand side and Big-M column on MUSA."""
    _load_ops()
    torch.ops.lplb_musa.prep_lp_inputs(
        global_counts,
        log_single,
        log_replicated,
        B1,
        A_base_row_sum,
        A_full,
        b,
        t1,
    )


def solve_ipm(
    A: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    num_iters: int = DEFAULT_NUM_ITERS,
    result: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the native MUSA barrier-method IPM."""
    _load_ops()
    out = torch.ops.lplb_musa.solve_ipm(A, b, c, int(num_iters))
    if result is not None:
        result.copy_(out)
        return result
    return out


def extract_log2phy_prob(
    log2phy_prob: torch.Tensor,
    x: torch.Tensor,
    t1: torch.Tensor,
    phy_single: torch.Tensor,
    phy_replicated: torch.Tensor,
    log2phy: torch.Tensor,
) -> None:
    """Scatter IPM and single-copy probabilities into the logical map."""
    _load_ops()
    workspace = _workspace(
        phy_single.shape[0] + phy_replicated.shape[0] + 1, x.device
    )
    torch.ops.lplb_musa.extract_log2phy_prob(
        x,
        t1,
        phy_single,
        phy_replicated,
        log2phy.to(torch.int32),
        workspace,
        log2phy_prob,
    )


def dispatch_probability(
    topk_ids: torch.Tensor,
    log2phy_prob: torch.Tensor,
    log2phy_map: torch.Tensor,
    random_vals: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native MUSA inverse-CDF replica sampler."""
    _load_ops()
    original_shape = topk_ids.shape
    flat_ids = topk_ids.reshape(-1).contiguous().to(torch.int32)
    n = flat_ids.shape[0]
    if random_vals is None:
        random_vals = torch.rand(n, dtype=torch.float32, device=topk_ids.device)
    out = torch.ops.lplb_musa.dispatch_probability(
        flat_ids,
        log2phy_prob,
        log2phy_map.contiguous().to(torch.int32),
        random_vals,
    )
    return out.view(original_shape).to(topk_ids.dtype)


def warmup(
    nc: int,
    nv: int,
    num_iters: int = DEFAULT_NUM_ITERS,
    device: str = "musa",
) -> None:
    """Load the native library and run the IPM kernel once."""
    A = torch.zeros(nc, nv, dtype=torch.float32, device=device)
    b = torch.zeros(nc, dtype=torch.float32, device=device)
    c = torch.zeros(nv, dtype=torch.float32, device=device)
    solve_ipm(A, b, c, num_iters=num_iters)