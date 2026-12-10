"""Ergo routed-expert layout helpers for the MUSA W4A8 kernels.

Route grouping, offsets, task tables, and route gather/scatter are all built
by torch-native MUSA ops. There is no host synchronization or data-dependent
allocation in this module, so the sequence is graph-capture safe for a fixed
(tokens, top_k, expert count, max_m_tiles) shape.
"""

from __future__ import annotations

import torch

from sglang.kernels.ergo_musa_ops import (
    build_tasks,
    gather_routes,
    quant_mxfp8_dynamic,
    relu2_mxfp8_dynamic,
    route_layout,
    route_rmsnorm_weighted_sum,
    scatter_rows,
    w4a8_grouped_m16_n64,
)

TILE_M = 16
TILE_N = 64


def _device_layout(
    topk_ids: torch.Tensor,
    num_local_experts: int,
    n_tiles: list[int],
) -> dict[str, object]:
    tokens, topk = topk_ids.shape
    max_m_tiles = (tokens + TILE_M - 1) // TILE_M
    counts = torch.empty(num_local_experts, dtype=torch.int32, device=topk_ids.device)
    padded = torch.empty_like(counts)
    input_offsets = torch.empty_like(counts)
    output_offsets = torch.empty_like(counts)
    route_rows = torch.empty_like(topk_ids, dtype=torch.int32)
    total_padded = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    route_counter = torch.empty_like(counts)

    tasks = []
    for index, n_tile in enumerate(n_tiles):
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
) -> torch.Tensor:
    """Routed-expert W4A8 forward for one MoE layer.

    ``topk_ids`` must already be local to this rank; use -1 for routes owned by
    another EP rank. All layout/task metadata is built on device.
    """
    num_local_experts = up_proj.shape[0]
    hidden = hidden_states.shape[-1]
    intermediate = up_proj.shape[1]
    tokens, topk = topk_ids.shape
    max_padded = tokens * topk + num_local_experts * (TILE_M - 1)

    if layout is None:
        layout = _device_layout(
            topk_ids,
            num_local_experts,
            [intermediate // TILE_N, hidden // TILE_N],
        )
    counts = layout["counts"]
    output_offsets = layout["output_offsets"]
    route_rows = layout["route_rows"]
    total_padded = layout["total_padded"]
    w13_tasks, w2_tasks = layout["tasks"]

    up_padded = torch.zeros(
        max_padded, hidden, dtype=torch.float32, device=hidden_states.device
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
    quant_mxfp8_dynamic(up_padded, q0, s0, total_padded, max_padded, hidden)

    w13_out = torch.zeros(
        max_padded, intermediate, dtype=torch.float32,
        device=hidden_states.device,
    )
    w4a8_grouped_m16_n64(
        q0, s0, up_proj, up_scale, counts, output_offsets, output_offsets,
        w13_tasks, w13_out, intermediate, hidden,
    )

    # Between W13 and W2: non-gated ReLU^2 + per-K32 MXFP8 quantization.
    activated = torch.empty(
        max_padded, intermediate, dtype=torch.float32,
        device=hidden_states.device,
    )
    q1 = torch.empty(
        max_padded, intermediate, dtype=torch.uint8,
        device=hidden_states.device,
    )
    s1 = torch.empty(
        max_padded, intermediate // 32, dtype=torch.float32,
        device=hidden_states.device,
    )
    relu2_mxfp8_dynamic(
        w13_out, activated, q1, s1, total_padded, max_padded, intermediate
    )

    w2_out = torch.zeros(
        max_padded, hidden, dtype=torch.float32,
        device=hidden_states.device,
    )
    w4a8_grouped_m16_n64(
        q1, s1, down_proj, down_scale, counts, output_offsets, output_offsets,
        w2_tasks, w2_out, hidden, intermediate,
    )

    route_output = torch.empty(
        tokens, topk, hidden, dtype=torch.float32,
        device=hidden_states.device,
    )
    gather_routes(
        w2_out, topk_ids, route_rows, output_offsets, route_output, topk, hidden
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
) -> torch.Tensor:
    """Routed-expert W4A8 forward, chunked to bound prefill workspace.

    Each chunk is independent, so the same code serves decode (one chunk) and
    prefill (many chunks). A fixed chunk size keeps the sequence graph-capture
    safe for a fixed token count.
    """
    tokens = hidden_states.shape[0]
    if tokens <= max_tokens_per_chunk:
        return _w4a8_expert_forward_chunk(
            hidden_states, topk_ids, topk_weights, up_proj, up_scale,
            down_proj, down_scale, expert_norm_scale, eps=eps, layout=layout,
        )
    if layout is not None:
        raise ValueError("a precomputed full layout cannot be used with chunking")
    output = torch.empty(
        tokens, hidden_states.shape[-1], dtype=torch.float32,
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
            )
        )
    return output
