"""Ergo routed-expert layout helpers for the MUSA W4A8 kernels.

This is the functional integration path. It builds expert-grouped rows and
W4A8 task tables with torch ops, so it is intentionally simple and has host
synchronizations. A production implementation must move this work into the
MUSA DeepEP dispatch path and make the shapes graph-capture friendly.
"""

from __future__ import annotations

import torch

from sglang.kernels.ergo_musa_ops import (
    quant_mxfp8,
    relu2_mxfp8,
    route_rmsnorm_weighted_sum,
    w4a8_grouped_m16_n64,
)

TILE_M = 16
TILE_N = 64


def _exclusive_cumsum(values: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [torch.zeros(1, dtype=values.dtype, device=values.device), values.cumsum(0)]
    )


def build_route_layout(
    topk_ids: torch.Tensor,
    num_local_experts: int,
) -> dict[str, torch.Tensor | int]:
    """Group token-major routes by local expert.

    Returns compact/padded offsets, the route order, and W4A8 task tables for
    an arbitrary N tile (64 columns per task).
    """
    tokens, topk = topk_ids.shape
    flat = topk_ids.reshape(-1)
    valid = (flat >= 0) & (flat < num_local_experts)
    keys = torch.where(
        valid,
        flat,
        torch.full_like(flat, num_local_experts),
    )
    order = torch.argsort(keys, stable=True)
    sorted_keys = keys[order]
    valid_count = int(valid.sum().item())
    order = order[:valid_count]
    sorted_experts = sorted_keys[:valid_count].to(torch.int32)
    sorted_tokens = torch.div(order, topk, rounding_mode="floor").to(torch.int32)

    counts = torch.bincount(
        sorted_experts, minlength=num_local_experts
    ).to(torch.int32)
    padded = ((counts + TILE_M - 1) // TILE_M) * TILE_M
    input_offsets = _exclusive_cumsum(counts).to(torch.int32)
    output_offsets = _exclusive_cumsum(padded).to(torch.int32)
    row_in_expert = torch.arange(
        valid_count, device=topk_ids.device, dtype=torch.int32
    ) - torch.repeat_interleave(input_offsets[:-1], counts)

    route_rows = torch.full(
        (tokens * topk,), -1, dtype=torch.int32, device=topk_ids.device
    )
    route_rows[order] = row_in_expert
    route_rows = route_rows.reshape(tokens, topk)

    return {
        "tokens": tokens,
        "topk": topk,
        "order": order,
        "sorted_experts": sorted_experts,
        "sorted_tokens": sorted_tokens,
        "counts": counts,
        "padded": padded,
        "input_offsets": input_offsets,
        "output_offsets": output_offsets,
        "route_rows": route_rows,
        "total_padded": int(output_offsets[-1].item()),
    }


def make_tasks(
    counts: torch.Tensor,
    n: int,
    tile_n: int = TILE_N,
) -> torch.Tensor:
    """Build [expert, m_tile, n_tile] tasks for the grouped W4A8 kernel."""
    m_tiles = (counts + TILE_M - 1) // TILE_M
    n_tiles = n // tile_n
    per_expert = m_tiles * n_tiles
    total = int(per_expert.sum().item())
    if total == 0:
        return torch.empty((0, 3), dtype=torch.int32, device=counts.device)
    expert = torch.repeat_interleave(
        torch.arange(counts.numel(), device=counts.device, dtype=torch.int32),
        per_expert,
    )
    task_offsets = _exclusive_cumsum(per_expert)
    base = torch.repeat_interleave(task_offsets[:-1], per_expert)
    within = torch.arange(total, device=counts.device, dtype=torch.int32) - base
    m_tile = within // n_tiles
    n_tile = within % n_tiles
    return torch.stack((expert, m_tile, n_tile), dim=1).to(torch.int32)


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
) -> torch.Tensor:
    """Functional W4A8 routed-expert path for one MoE layer.

    ``topk_ids`` must already be local to this rank; use -1 for routes owned
    by another EP rank. The implementation is deliberately simple and is not
    yet graph-capture safe.
    """
    num_local_experts = up_proj.shape[0]
    hidden = hidden_states.shape[-1]
    intermediate = up_proj.shape[1]
    tokens, topk = topk_ids.shape

    layout = build_route_layout(topk_ids, num_local_experts)
    total_padded = layout["total_padded"]
    sorted_experts = layout["sorted_experts"]
    sorted_tokens = layout["sorted_tokens"]
    counts = layout["counts"]
    input_offsets = layout["input_offsets"]
    output_offsets = layout["output_offsets"]
    route_rows = layout["route_rows"]

    up_padded = torch.zeros(
        total_padded, hidden, dtype=torch.float32, device=hidden_states.device
    )
    row_in_expert = torch.arange(
        sorted_experts.numel(), device=hidden_states.device, dtype=torch.int32
    ) - torch.repeat_interleave(input_offsets[:-1], counts)
    up_padded[output_offsets[sorted_experts] + row_in_expert] = (
        hidden_states[sorted_tokens].float()
    )

    # W13 input: plain per-K32 MXFP8 quantization of the hidden states.
    q0 = torch.empty(
        total_padded, hidden, dtype=torch.uint8,
        device=hidden_states.device,
    )
    s0 = torch.empty(
        total_padded, hidden // 32, dtype=torch.float32,
        device=hidden_states.device,
    )
    quant_mxfp8(up_padded, q0, s0, total_padded, hidden)

    w13_tasks = make_tasks(counts, intermediate)
    w13_out = torch.zeros(
        total_padded, intermediate, dtype=torch.float32,
        device=hidden_states.device,
    )
    w4a8_grouped_m16_n64(
        q0, s0, up_proj, up_scale, counts, output_offsets, output_offsets,
        w13_tasks, w13_out, intermediate, hidden,
    )

    # Between W13 and W2: non-gated ReLU^2 + per-K32 MXFP8 quantization.
    activated = torch.empty(
        total_padded, intermediate, dtype=torch.float32,
        device=hidden_states.device,
    )
    q1 = torch.empty(
        total_padded, intermediate, dtype=torch.uint8,
        device=hidden_states.device,
    )
    s1 = torch.empty(
        total_padded, intermediate // 32, dtype=torch.float32,
        device=hidden_states.device,
    )
    relu2_mxfp8(w13_out, activated, q1, s1, total_padded, intermediate)

    w2_tasks = make_tasks(counts, hidden)
    w2_out = torch.zeros(
        total_padded, hidden, dtype=torch.float32,
        device=hidden_states.device,
    )
    w4a8_grouped_m16_n64(
        q1, s1, down_proj, down_scale, counts, output_offsets, output_offsets,
        w2_tasks, w2_out, hidden, intermediate,
    )

    route_output = torch.zeros(
        tokens * topk, hidden, dtype=torch.float32,
        device=hidden_states.device,
    )
    valid = route_rows >= 0
    valid_indices = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(1)
    if valid_indices.numel() > 0:
        local_expert = topk_ids.reshape(-1)[valid_indices]
        local_row = route_rows.reshape(-1)[valid_indices]
        source_rows = output_offsets[local_expert] + local_row
        route_output[valid_indices] = w2_out[source_rows]
    route_output = route_output.reshape(tokens, topk, hidden)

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