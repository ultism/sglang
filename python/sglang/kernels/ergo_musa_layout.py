"""Ergo routed-expert layout helpers for the MUSA W4A8 kernels.

Route grouping, offsets, task tables, and route gather/scatter are all built
by torch-native MUSA ops. There is no host synchronization or data-dependent
allocation in this module, so the sequence is graph-capture safe for a fixed
(tokens, top_k, expert count, max_m_tiles) shape.
"""

from __future__ import annotations

import os

import torch

from sglang.kernels.ergo_musa_ops import (
    build_tasks,
    gather_packed_compact,
    gather_routes,
    quant_mxfp8_dynamic,
    quant_mxfp8_dynamic_bf16,
    quant_mxfp8_packed_bf16,
    relu2_mxfp8_dynamic_noact,
    relu2_mxfp8_packed_noact,
    relu2_mxfp8_ksplit_packed,
    route_layout,
    route_rmsnorm_normalize,
    route_rmsnorm_normalize_packed,
    route_rmsnorm_normalize_packed_bf16,
    route_rmsnorm_normalize_ksplit_packed_bf16,
    route_rmsnorm_weighted_sum,
    scatter_packed_compact,
    scatter_rows,
    w4a8_grouped_m16_n64,
    w4a8_grouped_m16_dual_n64_tme,
    w4a8_grouped_m16_dual_n64_tme_w13,
    w4a8_grouped_m16_n64_relu2_mxfp8,
    w4a8_grouped_m16_n64_ksplit,
    w4a8_grouped_m32_n64_ksplit,
    w4a8_grouped_m16_pair_m,
)

TILE_M = 16
TILE_N = 64


def _m32_ksplit(n: int, k: int) -> int:
    """Pick an M32 K-split with an even number of K32 blocks per split.""
    split = 4 if n <= 4096 else 2
    blocks = k // 32
    while split > 1 and (blocks % split != 0 or (blocks // split) % 2 != 0):
        split //= 2
    return split


def _device_layout(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    n_tiles: list[int],
    *,
    pair_m: bool = False,
) -> dict[str, object]:
    tokens, topk = topk_ids.shape
    # top-k ids are distinct within a token, so one expert sees at most
    # `tokens` rows, not `tokens * topk`.  This keeps decode task tables
    # small (and avoids a data-dependent compact kernel).
    max_m_tiles = (tokens + TILE_M - 1) // TILE_M
    counts = torch.empty(num_local_experts, dtype=torch.int32, device=topk_ids.device)
    padded = torch.empty_like(counts)
    input_offsets = torch.empty_like(counts)
    output_offsets = torch.empty_like(counts)
    route_rows = torch.empty_like(topk_ids, dtype=torch.int32)
    total_padded = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    route_counter = torch.empty_like(counts)

    if pair_m:
        # One task covers two adjacent M16 tiles.  route_layout still needs a
        # task buffer for its first n_tile, so give it a scratch table and
        # build the pair tables separately.
        max_m_pairs = (max_m_tiles + 1) // 2
        route_tasks = torch.empty(
            (num_local_experts * max_m_tiles * n_tiles[0], 3),
            dtype=torch.int32,
            device=topk_ids.device,
        )
        tasks = [
            torch.empty(
                (num_local_experts * max_m_pairs * n_tile, 3),
                dtype=torch.int32,
                device=topk_ids.device,
            )
            for n_tile in n_tiles
        ]
        route_layout(
            topk_ids,
            num_local_experts,
            max_m_tiles,
            n_tiles[0],
            counts,
            padded,
            input_offsets,
            output_offsets,
            route_rows,
            route_tasks,
            total_padded,
            route_counter,
        )
        counts_pairs = ((counts + 31) >> 5) << 4
        for n_tile, task in zip(n_tiles, tasks):
            build_tasks(
                counts_pairs, num_local_experts, max_m_pairs, n_tile, task
            )
    else:
        tasks = []
        for n_tile in n_tiles:
            tasks.append(
                torch.empty(
                    (num_local_experts * max_m_tiles * n_tile, 3),
                    dtype=torch.int32,
                    device=topk_ids.device,
                )
            )
        route_layout(
            topk_ids,
            num_local_experts,
            max_m_tiles,
            n_tiles[0],
            counts,
            padded,
            input_offsets,
            output_offsets,
            route_rows,
            tasks[0],
            total_padded,
            route_counter,
        )
        for n_tile, task in zip(n_tiles[1:], tasks[1:]):
            build_tasks(counts, num_local_experts, max_m_tiles, n_tile, task)

    return {
        "tokens": tokens,
        "topk": topk,
        "counts": counts,
        "padded": padded,
        "input_offsets": input_offsets,
        "output_offsets": output_offsets,
        "route_rows": route_rows,
        "tasks": tasks,
        "total_padded": total_padded,
        "max_m_tiles": max_m_tiles,
    }


def build_route_layout(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    n_tiles: int = TILE_N,
) -> dict[str, object]:
    """Debug/test convenience wrapper; reads total_padded back to the host."""
    layout = _device_layout(topk_ids, num_local_experts, [n_tiles])
    layout["total_padded"] = int(layout["total_padded"].item())
    return layout


def _w4a8_expert_forward_chunk(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    up_proj: torch.Tensor,
    up_scale: torch.Tensor,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    *,
    eps: float,
    layout: dict[str, object] | None = None,
    force_ksplit: bool | None = None,
    ksplit_w13: int | None = None,
    ksplit_w2: int | None = None,
    pre_scattered: bool = False,
    force_pair_m: bool | None = None,
    use_fused_w13: bool = False,
    use_m32: bool = False,
) -> torch.Tensor:
    """Routed-expert W4A8 forward for one MoE layer.

    ``topk_ids`` must already be local to this rank; use -1 for routes owned by
    another EP rank. All layout/task metadata is built on device.
    """
    num_local_experts = up_proj.shape[0]
    hidden = hidden_states.shape[-1]
    intermediate = up_proj.shape[1]
    tokens, topk = topk_ids.shape
    # Keep the large DeepEP receive buffer in BF16. Only the bounded
    # per-chunk workspace needs FP32.
    max_padded = tokens * topk + num_local_experts * (TILE_M - 1)
    # TME is the production prefill path.  It is both faster than the
    # legacy M16/pair-M kernels and avoids their cold-expert tail hazards.
    use_tme = (
        tokens > 128
        and intermediate % 128 == 0
        and hidden % 128 == 0
    )
    use_pair_m = (
        not use_tme
        and (
            force_pair_m is True
            or (
                layout is None
                and (tokens >= 128 if force_pair_m is None else force_pair_m)
            )
        )
        and os.environ.get("SGLANG_ERGO_W4A8_PAIR_M", "1") == "1"
    )
    use_m32 = bool(use_m32) and not use_tme and not use_pair_m
    if use_m32 and layout is None:
        raise ValueError("use_m32 requires a precomputed M32 task layout")
    use_ksplit = (
        (tokens <= 16 if force_ksplit is None else force_ksplit)
        and os.environ.get("SGLANG_ERGO_W4A8_KSPLIT", "1") == "1"
    )
    w13_split = (8 if tokens <= 2 else 4) if ksplit_w13 is None else ksplit_w13
    w2_split = 4 if ksplit_w2 is None else ksplit_w2
    if layout is None:
        layout = _device_layout(
            topk_ids,
            num_local_experts,
            [intermediate // TILE_N, hidden // TILE_N],
            pair_m=use_pair_m,
        )
    counts = layout["counts"]
    output_offsets = layout["output_offsets"]
    route_rows = None if pre_scattered else layout["route_rows"]
    total_padded = layout["total_padded"]
    w13_tasks, w2_tasks = layout["tasks"]
    m32_w13_split = _m32_ksplit(intermediate, hidden)
    m32_w2_split = _m32_ksplit(hidden, intermediate)
    if use_tme:
        max_m_tiles = layout["max_m_tiles"]
        w13_tme_tasks = torch.empty(
            (num_local_experts * max_m_tiles * (intermediate // 128), 3),
            dtype=torch.int32,
            device=hidden_states.device,
        )
        w2_tme_tasks = torch.empty(
            (num_local_experts * max_m_tiles * (hidden // 128), 3),
            dtype=torch.int32,
            device=hidden_states.device,
        )
        build_tasks(
            counts, num_local_experts, max_m_tiles, intermediate // 128,
            w13_tme_tasks,
        )
        build_tasks(
            counts, num_local_experts, max_m_tiles, hidden // 128,
            w2_tme_tasks,
        )

    if pre_scattered:
        max_padded = tokens
        # Compact gather already produced BF16; quantize it directly without
        # materializing an FP32 copy of the receive buffer.
        up_padded = hidden_states
    else:
        hidden_states = hidden_states.float()
        up_padded = torch.zeros(
            max_padded, hidden, dtype=torch.float32,
            device=hidden_states.device,
        )
        scatter_rows(
            hidden_states, topk_ids, route_rows, output_offsets, up_padded,
            topk, hidden,
        )

    # W13 input: plain per-K32 MXFP8 quantization.
    q0 = torch.empty(
        max_padded, hidden, dtype=torch.uint8, device=hidden_states.device
    )
    s0 = torch.empty(
        max_padded, hidden // 32, dtype=torch.float32,
        device=hidden_states.device,
    )
    if pre_scattered:
        quant_mxfp8_dynamic_bf16(
            up_padded, q0, s0, total_padded, max_padded, hidden
        )
    else:
        quant_mxfp8_dynamic(
            up_padded, q0, s0, total_padded, max_padded, hidden
        )

    q1 = torch.empty(
        max_padded, intermediate, dtype=torch.uint8,
        device=hidden_states.device,
    )
    s1 = torch.empty(
        max_padded, intermediate // 32, dtype=torch.float32,
        device=hidden_states.device,
    )
    if use_tme:
        if use_fused_w13:
            # The W13 TME kernel consumes the K-major packed weights and writes
            # ReLU^2+MXFP8 directly, with no FP32 W13 round trip through HBM.
            w4a8_grouped_m16_dual_n64_tme_w13(
                q0, s0, up_proj, up_scale, counts, output_offsets,
                output_offsets, w13_tme_tasks, q1, s1, intermediate, hidden,
            )
        else:
            w13_out = torch.zeros(
                max_padded, intermediate, dtype=torch.float32,
                device=hidden_states.device,
            )
            w4a8_grouped_m16_dual_n64_tme(
                q0, s0, up_proj, up_scale, counts, output_offsets,
                output_offsets, w13_tme_tasks, w13_out, intermediate, hidden,
            )
            relu2_mxfp8_dynamic_noact(
                w13_out, q1, s1, total_padded, max_padded, intermediate
            )
    else:
        w13_out = torch.zeros(
            max_padded, intermediate, dtype=torch.float32,
            device=hidden_states.device,
        )
        if use_m32:
            w13_partial = torch.empty(
                m32_w13_split * max_padded * intermediate,
                dtype=torch.float32,
                device=hidden_states.device,
            )
            w4a8_grouped_m32_n64_ksplit(
                q0, s0, up_proj, up_scale, counts, output_offsets,
                output_offsets, w13_tasks, w13_partial, w13_out,
                intermediate, hidden, m32_w13_split, max_padded, False,
            )
        elif use_pair_m:
            w4a8_grouped_m16_pair_m(
                q0, s0, up_proj, up_scale, counts, output_offsets,
                output_offsets, w13_tasks, w13_out, intermediate, hidden,
            )
        elif use_ksplit:
            w13_partial = torch.empty(
                w13_split * max_padded * intermediate,
                dtype=torch.float32,
                device=hidden_states.device,
            )
            w4a8_grouped_m16_n64_ksplit(
                q0, s0, up_proj, up_scale, counts, output_offsets,
                output_offsets, w13_tasks, w13_partial, w13_out,
                intermediate, hidden, w13_split, max_padded, False,
            )
        else:
            w4a8_grouped_m16_n64(
                q0, s0, up_proj, up_scale, counts, output_offsets,
                output_offsets, w13_tasks, w13_out, intermediate, hidden,
            )
        # Between W13 and W2: non-gated ReLU^2 + per-K32 MXFP8 quantization.
        # The activated BF16 values are only needed to build q1/s1, so avoid the
        # diagnostic FP32 write entirely.
        relu2_mxfp8_dynamic_noact(
            w13_out, q1, s1, total_padded, max_padded, intermediate
        )

    w2_out = torch.zeros(
        max_padded, hidden, dtype=torch.float32,
        device=hidden_states.device,
    )
    if use_tme:
        w4a8_grouped_m16_dual_n64_tme(
            q1, s1, down_proj, down_scale, counts, output_offsets,
            output_offsets, w2_tme_tasks, w2_out, hidden, intermediate,
        )
    elif use_m32:
        w2_partial = torch.empty(
            m32_w2_split * max_padded * hidden,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        w4a8_grouped_m32_n64_ksplit(
            q1, s1, down_proj, down_scale, counts, output_offsets,
            output_offsets, w2_tasks, w2_partial, w2_out, hidden,
            intermediate, m32_w2_split, max_padded, False,
        )
    elif use_pair_m:
        w4a8_grouped_m16_pair_m(
            q1, s1, down_proj, down_scale, counts, output_offsets,
            output_offsets, w2_tasks, w2_out, hidden, intermediate,
        )
    elif use_ksplit:
        w2_partial = torch.empty(
            w2_split * max_padded * hidden,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        w4a8_grouped_m16_n64_ksplit(
            q1, s1, down_proj, down_scale, counts, output_offsets,
            output_offsets, w2_tasks, w2_partial, w2_out, hidden,
            intermediate, w2_split, max_padded, False,
        )
    else:
        w4a8_grouped_m16_n64(
            q1, s1, down_proj, down_scale, counts, output_offsets,
            output_offsets, w2_tasks, w2_out, hidden, intermediate,
        )

    if pre_scattered:
        route_output = w2_out.unsqueeze(1)
    else:
        route_output = torch.empty(
            tokens, topk, hidden, dtype=torch.float32,
            device=hidden_states.device,
        )
        gather_routes(
            w2_out, topk_ids, route_rows, output_offsets, route_output,
            topk, hidden,
        )
    scratch = torch.empty_like(route_output)
    output = torch.empty(tokens, hidden, dtype=torch.float32,
                         device=hidden_states.device)
    route_rmsnorm_weighted_sum(
        route_output,
        topk_ids,
        topk_weights,
        expert_norm_scale,
        scratch,
        output,
        topk,
        hidden,
        num_local_experts,
        eps,
    )
    return output

def w4a8_expert_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    up_proj: torch.Tensor,
    up_scale: torch.Tensor,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    *,
    eps: float,
    layout: dict[str, object] | None = None,
    max_tokens_per_chunk: int = 512,
    output_dtype: torch.dtype = torch.float32,
    force_ksplit: bool | None = None,
    ksplit_w13: int | None = None,
    ksplit_w2: int | None = None,
    force_pair_m: bool | None = None,
    use_fused_w13: bool = False,
) -> torch.Tensor:
    """Routed-expert W4A8 forward, chunked to bound prefill workspace.

    Each chunk is independent, so the same code serves decode (one chunk) and
    prefill (many chunks). A fixed chunk size keeps the sequence graph-capture
    safe for a fixed token count.
    """
    tokens = hidden_states.shape[0]
    if tokens == 0:
        return torch.empty(
            0,
            hidden_states.shape[-1],
            dtype=output_dtype,
            device=hidden_states.device,
        )
    if tokens <= max_tokens_per_chunk:
        output = _w4a8_expert_forward_chunk(
            hidden_states, topk_ids, topk_weights, up_proj, up_scale,
            down_proj, down_scale, expert_norm_scale, eps=eps, layout=layout,
            force_ksplit=force_ksplit, ksplit_w13=ksplit_w13,
            ksplit_w2=ksplit_w2, force_pair_m=force_pair_m,
            use_fused_w13=use_fused_w13,
        )
        return output.to(output_dtype)
    if layout is not None:
        raise ValueError("a precomputed full layout cannot be used with chunking")
    output = torch.empty(
        tokens, hidden_states.shape[-1], dtype=output_dtype,
        device=hidden_states.device,
    )
    for start in range(0, tokens, max_tokens_per_chunk):
        end = min(start + max_tokens_per_chunk, tokens)
        output[start:end].copy_(
            _w4a8_expert_forward_chunk(
                hidden_states[start:end],
                topk_ids[start:end],
                topk_weights[start:end],
                up_proj,
                up_scale,
                down_proj,
                down_scale,
                expert_norm_scale,
                eps=eps,
                force_ksplit=force_ksplit,
                ksplit_w13=ksplit_w13,
                ksplit_w2=ksplit_w2,
                force_pair_m=force_pair_m,
                use_fused_w13=use_fused_w13,
            ).to(output_dtype)
        )
    return output

def w4a8_packed_expert_forward_compact(
    packed_hidden: torch.Tensor,
    counts: torch.Tensor,
    up_proj: torch.Tensor,
    up_scale: torch.Tensor,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    *,
    eps: float,
    max_routes: int | None = None,
    force_ksplit: bool | None = None,
    ksplit_w13: int | None = None,
    ksplit_w2: int | None = None,
    force_pair_m: bool | None = None,
    use_fused_w13: bool = False,
) -> torch.Tensor:
    """Evaluate packed expert slots with graph-safe route compaction.

    The low-latency packed layout reserves ``max_rows`` slots per local expert,
    while only ``counts[e]`` rows are valid.  Fixed-shape MUSA gather/scatter
    kernels move the valid rows into a route-major workspace padded to the
    W4A8 M16 tile.  The regular routed-expert kernels then process only the
    valid padded rows, and the result is scattered back to the packed layout
    expected by ``low_latency_combine``.  No host synchronization or
    data-dependent allocation is used, so this is safe inside decode graph
    capture.
    """
    local_experts, max_rows, hidden = packed_hidden.shape
    intermediate = up_proj.shape[1]
    device = packed_hidden.device
    counts = counts.to(torch.int32)
    if max_routes is None:
        max_routes = max_rows * 8

    src_offsets = torch.cumsum(counts, dim=0, dtype=torch.int32) - counts
    padded = ((counts + (TILE_M - 1)) >> 4) << 4
    dst_offsets = torch.cumsum(padded, dim=0, dtype=torch.int32) - padded
    total_padded = (dst_offsets[-1] + padded[-1]).reshape(1)
    capacity = max_routes + local_experts * (TILE_M - 1)
    # ``counts[e]`` is bounded by the packed slot width, not by the global
    # route budget.  Sizing the task grid from ``max_routes`` launches one
    # mostly-empty task grid per expert (e.g. 72 M-tiles for a 9-token verify
    # whose slots hold at most 144 rows), which dominates small verifies.
    max_m_tiles = (max_rows + TILE_M - 1) // TILE_M

    compact_hidden = torch.zeros(
        capacity, hidden, dtype=torch.bfloat16, device=device
    )
    compact_ids = torch.full(
        (capacity, 1), -1, dtype=torch.int32, device=device
    )
    gather_packed_compact(
        packed_hidden,
        counts,
        src_offsets,
        dst_offsets,
        compact_hidden,
        compact_ids,
        max_rows,
        hidden,
    )

    if force_pair_m is None:
        force_pair_m = max_routes > 1024
    use_pair_m = bool(force_pair_m)
    if force_ksplit is None:
        force_ksplit = (
            os.environ.get("SGLANG_ERGO_W4A8_COMPACT_KSPLIT", "0") == "1"
        )
    if ksplit_w13 is None:
        ksplit_w13 = int(
            os.environ.get("SGLANG_ERGO_W4A8_COMPACT_W13_SPLIT", "16")
        )
    if ksplit_w2 is None:
        ksplit_w2 = int(
            os.environ.get("SGLANG_ERGO_W4A8_COMPACT_W2_SPLIT", "8")
        )
    use_m32 = (
        os.environ.get("SGLANG_ERGO_W4A8_M32", "0") == "1"
        and max_rows > 16
        and not use_pair_m
    )
    if use_pair_m or use_m32:
        max_m_pairs = (max_m_tiles + 1) // 2
        counts_pairs = ((counts + 31) >> 5) << 4
        tasks = []
        for n_tile in (intermediate // TILE_N, hidden // TILE_N):
            task = torch.empty(
                (local_experts * max_m_pairs * n_tile, 3),
                dtype=torch.int32,
                device=device,
            )
            build_tasks(counts_pairs, local_experts, max_m_pairs, n_tile, task)
            tasks.append(task)
    else:
        tasks = []
        for n_tile in (intermediate // TILE_N, hidden // TILE_N):
            task = torch.empty(
                (local_experts * max_m_tiles * n_tile, 3),
                dtype=torch.int32,
                device=device,
            )
            build_tasks(counts, local_experts, max_m_tiles, n_tile, task)
            tasks.append(task)
    layout = {
        "counts": counts,
        "output_offsets": dst_offsets,
        "total_padded": total_padded,
        "tasks": tuple(tasks),
        "max_m_tiles": max_m_tiles,
    }
    compact_weights = torch.ones(
        capacity, 1, dtype=torch.float32, device=device
    )
    compact_out = _w4a8_expert_forward_chunk(
        compact_hidden,
        compact_ids,
        compact_weights,
        up_proj,
        up_scale,
        down_proj,
        down_scale,
        expert_norm_scale,
        eps=eps,
        layout=layout,
        pre_scattered=True,
        force_pair_m=use_pair_m,
        force_ksplit=force_ksplit,
        ksplit_w13=ksplit_w13,
        ksplit_w2=ksplit_w2,
        use_fused_w13=use_fused_w13,
        use_m32=use_m32,
    ).to(torch.bfloat16)
    packed_out = torch.zeros_like(packed_hidden)
    scatter_packed_compact(
        compact_out,
        counts,
        dst_offsets,
        src_offsets,
        packed_out,
        max_rows,
        hidden,
    )
    return packed_out


def w4a8_packed_expert_forward(
    packed_hidden: torch.Tensor,
    counts: torch.Tensor,
    up_proj: torch.Tensor,
    up_scale: torch.Tensor,
    down_proj: torch.Tensor,
    down_scale: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    *,
    eps: float,
    force_ksplit: bool | None = None,
    ksplit_w13: int | None = None,
    ksplit_w2: int | None = None,
    use_fused_w13: bool = False,
) -> torch.Tensor:
    """Evaluate packed low-latency DeepEP expert slots.

    ``packed_hidden`` has shape ``[local_experts, max_rows, hidden]`` and
    ``counts[e]`` valid rows at the start of slot ``e``.  The returned tensor
    has the same packed layout and is BF16, ready for low-latency combine.
    """
    local_experts, max_rows, hidden = packed_hidden.shape
    intermediate = up_proj.shape[1]
    rows = local_experts * max_rows
    device = packed_hidden.device
    counts = counts.to(torch.int32)
    offsets = (
        torch.arange(local_experts, dtype=torch.int32, device=device) * max_rows
    )
    max_m_tiles = (max_rows + TILE_M - 1) // TILE_M

    x = packed_hidden.reshape(rows, hidden)
    q0 = torch.empty(rows, hidden, dtype=torch.uint8, device=device)
    s0 = torch.empty(rows, hidden // 32, dtype=torch.float32, device=device)
    quant_mxfp8_packed_bf16(x, q0, s0, counts, max_rows, hidden)

    # Optional load-balancing experiment: make every local expert execute the
    # same number of M tiles so ranks reach low_latency_combine together.
    # Invalid rows are never referenced by combine, but the extra compute can
    # trade a wider GEMM for a shorter barrier wait.
    uniform_tasks = os.environ.get("SGLANG_ERGO_W4A8_UNIFORM_TASKS", "0") == "1"
    task_counts = (
        torch.full_like(counts, max_rows) if uniform_tasks else counts
    )

    if force_ksplit is None:
        force_ksplit = max_rows <= 128
    use_ksplit = (
        bool(force_ksplit)
        and os.environ.get("SGLANG_ERGO_W4A8_KSPLIT", "1") == "1"
    )
    use_m32 = (
        os.environ.get("SGLANG_ERGO_W4A8_M32", "0") == "1"
        and max_rows > 16
        and use_ksplit
    )
    if use_m32:
        max_m_pairs = (max_m_tiles + 1) // 2
        counts_m32 = ((task_counts + 31) >> 5) << 4
        tasks16 = []
        tasks32 = []
        for n_tile in (intermediate // TILE_N, hidden // TILE_N):
            task16 = torch.empty(
                (local_experts * max_m_tiles * n_tile, 3),
                dtype=torch.int32,
                device=device,
            )
            build_tasks(
                task_counts, local_experts, max_m_tiles, n_tile, task16
            )
            tasks16.append(task16)
            task32 = torch.empty(
                (local_experts * max_m_pairs * n_tile, 3),
                dtype=torch.int32,
                device=device,
            )
            build_tasks(
                counts_m32, local_experts, max_m_pairs, n_tile, task32
            )
            tasks32.append(task32)
        w13_tasks16, w2_tasks16 = tasks16
        w13_tasks32, w2_tasks32 = tasks32
        w13_tasks, w2_tasks = w13_tasks16, w2_tasks16
    else:
        tasks = []
        for n_tile in (intermediate // TILE_N, hidden // TILE_N):
            task = torch.empty(
                (local_experts * max_m_tiles * n_tile, 3),
                dtype=torch.int32,
                device=device,
            )
            build_tasks(task_counts, local_experts, max_m_tiles, n_tile, task)
            tasks.append(task)
        w13_tasks, w2_tasks = tasks
    use_tme = (
        not use_ksplit
        and intermediate % 128 == 0
        and hidden % 128 == 0
    )
    if use_tme:
        w13_tme_tasks = torch.empty(
            (local_experts * max_m_tiles * (intermediate // 128), 3),
            dtype=torch.int32,
            device=device,
        )
        w2_tme_tasks = torch.empty(
            (local_experts * max_m_tiles * (hidden // 128), 3),
            dtype=torch.int32,
            device=device,
        )
        build_tasks(
            task_counts, local_experts, max_m_tiles, intermediate // 128,
            w13_tme_tasks,
        )
        build_tasks(
            task_counts, local_experts, max_m_tiles, hidden // 128,
            w2_tme_tasks,
        )
    if ksplit_w13 is None:
        ksplit_w13 = int(
            os.environ.get(
                "SGLANG_ERGO_W4A8_PACKED_W13_SPLIT",
                "8" if max_rows <= 16 else "16",
            )
        )
    if ksplit_w2 is None:
        ksplit_w2 = int(
            os.environ.get(
                "SGLANG_ERGO_W4A8_PACKED_W2_SPLIT",
                "4" if max_rows <= 16 else "8",
            )
        )
    w13_split = ksplit_w13
    w2_split = ksplit_w2
    m32_w13_split = _m32_ksplit(intermediate, hidden)
    m32_w2_split = _m32_ksplit(hidden, intermediate)

    q1 = torch.empty(rows, intermediate, dtype=torch.uint8, device=device)
    s1 = torch.empty(
        rows, intermediate // 32, dtype=torch.float32, device=device
    )
    if use_m32:
        w13_partial = torch.empty(
            m32_w13_split * rows * intermediate,
            dtype=torch.float32,
            device=device,
        )
        w4a8_grouped_m16_n64_ksplit(
            q0, s0, up_proj, up_scale, task_counts, offsets, offsets,
            w13_tasks16, w13_partial, w13_partial, intermediate, hidden,
            m32_w13_split, rows, True, 0, 16,
        )
        w4a8_grouped_m32_n64_ksplit(
            q0, s0, up_proj, up_scale, task_counts, offsets, offsets,
            w13_tasks32, w13_partial, w13_partial, intermediate, hidden,
            m32_w13_split, rows, True, 17, 2147483647,
        )
        relu2_mxfp8_ksplit_packed(
            w13_partial.view(m32_w13_split, rows, intermediate),
            q1, s1, counts, max_rows, intermediate, m32_w13_split,
        )
    elif use_ksplit:
        w13_partial = torch.empty(
            w13_split * rows * intermediate,
            dtype=torch.float32,
            device=device,
        )
        w4a8_grouped_m16_n64_ksplit(
            q0, s0, up_proj, up_scale, task_counts, offsets, offsets,
            w13_tasks, w13_partial, w13_partial, intermediate, hidden,
            w13_split, rows, True,
        )
        relu2_mxfp8_ksplit_packed(
            w13_partial.view(w13_split, rows, intermediate),
            q1, s1, counts, max_rows, intermediate, w13_split,
        )
    elif use_tme:
        if use_fused_w13:
            w4a8_grouped_m16_dual_n64_tme_w13(
                q0, s0, up_proj, up_scale, task_counts, offsets, offsets,
                w13_tme_tasks, q1, s1, intermediate, hidden,
            )
        else:
            w13_out = torch.empty(
                rows, intermediate, dtype=torch.float32, device=device
            )
            w4a8_grouped_m16_dual_n64_tme(
                q0, s0, up_proj, up_scale, task_counts, offsets, offsets,
                w13_tme_tasks, w13_out, intermediate, hidden,
            )
            relu2_mxfp8_packed_noact(
                w13_out, q1, s1, counts, max_rows, intermediate
            )
    else:
        if os.environ.get("SGLANG_ERGO_W4A8_FUSE_RELU2_QUANT", "1") == "1":
            w4a8_grouped_m16_n64_relu2_mxfp8(
                q0, s0, up_proj, up_scale, task_counts, offsets, offsets,
                w13_tasks, q1, s1, intermediate, hidden,
            )
        else:
            w13_out = torch.zeros(
                rows, intermediate, dtype=torch.float32, device=device
            )
            w4a8_grouped_m16_n64(
                q0, s0, up_proj, up_scale, task_counts, offsets, offsets,
                w13_tasks, w13_out, intermediate, hidden,
            )
            relu2_mxfp8_packed_noact(
                w13_out, q1, s1, counts, max_rows, intermediate
            )

    row_experts = torch.arange(
        local_experts, dtype=torch.int32, device=device
    ).repeat_interleave(max_rows)
    normalized = torch.zeros(
        rows, hidden, dtype=torch.bfloat16, device=device
    )
    if use_m32:
        w2_partial = torch.empty(
            m32_w2_split * rows * hidden, dtype=torch.float32, device=device
        )
        w4a8_grouped_m16_n64_ksplit(
            q1, s1, down_proj, down_scale, task_counts, offsets, offsets,
            w2_tasks16, w2_partial, w2_partial, hidden, intermediate,
            m32_w2_split, rows, True, 0, 16,
        )
        w4a8_grouped_m32_n64_ksplit(
            q1, s1, down_proj, down_scale, task_counts, offsets, offsets,
            w2_tasks32, w2_partial, w2_partial, hidden, intermediate,
            m32_w2_split, rows, True, 17, 2147483647,
        )
        route_rmsnorm_normalize_ksplit_packed_bf16(
            w2_partial.view(m32_w2_split, rows, hidden),
            row_experts,
            expert_norm_scale,
            normalized,
            counts,
            max_rows,
            hidden,
            local_experts,
            eps,
            m32_w2_split,
        )
    elif use_ksplit:
        w2_partial = torch.empty(
            w2_split * rows * hidden, dtype=torch.float32, device=device
        )
        w4a8_grouped_m16_n64_ksplit(
            q1, s1, down_proj, down_scale, task_counts, offsets, offsets,
            w2_tasks, w2_partial, w2_partial, hidden, intermediate,
            w2_split, rows, True,
        )
        route_rmsnorm_normalize_ksplit_packed_bf16(
            w2_partial.view(w2_split, rows, hidden),
            row_experts,
            expert_norm_scale,
            normalized,
            counts,
            max_rows,
            hidden,
            local_experts,
            eps,
            w2_split,
        )
    elif use_tme:
        w2_out = torch.empty(rows, hidden, dtype=torch.float32, device=device)
        w4a8_grouped_m16_dual_n64_tme(
            q1, s1, down_proj, down_scale, task_counts, offsets, offsets,
            w2_tme_tasks, w2_out, hidden, intermediate,
        )
        route_rmsnorm_normalize_packed_bf16(
            w2_out,
            row_experts,
            expert_norm_scale,
            normalized,
            counts,
            max_rows,
            hidden,
            local_experts,
            eps,
        )
    else:
        w2_out = torch.zeros(rows, hidden, dtype=torch.float32, device=device)
        w4a8_grouped_m16_n64(
            q1, s1, down_proj, down_scale, task_counts, offsets, offsets,
            w2_tasks, w2_out, hidden, intermediate,
        )
        route_rmsnorm_normalize_packed_bf16(
            w2_out,
            row_experts,
            expert_norm_scale,
            normalized,
            counts,
            max_rows,
            hidden,
            local_experts,
            eps,
        )
    return normalized.reshape(local_experts, max_rows, hidden)
