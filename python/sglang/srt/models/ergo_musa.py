# SPDX-License-Identifier: Apache-2.0
"""Ergo model skeleton with a MUSA-oriented backend split.

The routed-expert compute path is intentionally separated:

* ``reference``: dequantizes MXFP4 experts to BF16 and evaluates them with
  torch ops. Use only for tiny correctness configs.
* ``w4a8``: production MUSA path. Packed MXFP4 weights stay packed and are
  consumed by the Ergo W4A8 kernels (integration point; see
  docs/musa/ergo-integration.md).

Set SGLANG_ERGO_EXPERT_BACKEND=reference for tiny tests. Real checkpoints
default to the w4a8 backend and must not be used with the reference backend.
"""

from __future__ import annotations

import functools
import json
import os
from contextlib import nullcontext
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader



def _profile_region(name: str):
    if os.environ.get("SGLANG_ERGO_BLOCK_PROFILE") == "1":
        return torch.profiler.record_function(name)
    return nullcontext()


def _bf16(value: torch.Tensor) -> torch.Tensor:
    return value.to(torch.bfloat16).float()


def _fuse_elementwise() -> bool:
    return os.environ.get("SGLANG_ERGO_FUSE_ELEMENTWISE", "1") == "1"


def _fuse_rmsnorm() -> bool:
    # The fused reduction order differs from torch.mean by ~1e-6. Keep the
    # exact PyTorch path unless the caller explicitly opts in.
    return os.environ.get("SGLANG_ERGO_FUSE_RMSNORM", "0") == "1"


def _rms_norm_fp32(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    if (
        _fuse_rmsnorm()
        and x.is_musa
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        from sglang.kernels.ergo_musa_ops import rms_norm_fp32

        return rms_norm_fp32(x, weight, eps)
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    return x.float() * torch.rsqrt(variance + eps) * weight


def _residual_blend(
    branch: torch.Tensor,
    residual: torch.Tensor,
    branch_coefficient: torch.Tensor,
    residual_coefficient: torch.Tensor,
) -> torch.Tensor:
    if (
        _fuse_elementwise()
        and branch.is_musa
        and branch.is_contiguous()
        and residual.is_contiguous()
    ):
        from sglang.kernels.ergo_musa_ops import residual_blend

        return residual_blend(
            branch, residual, branch_coefficient, residual_coefficient
        )
    return (
        branch_coefficient * branch.float()
        + residual_coefficient * residual.float()
    )


def _relu2_bf16(x: torch.Tensor) -> torch.Tensor:
    if (
        _fuse_elementwise()
        and x.is_musa
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    ):
        from sglang.kernels.ergo_musa_ops import relu2_bf16

        return relu2_bf16(x)
    return torch.relu(x.float()).pow(2).to(x.dtype)


def _token_sizes(total: int, world_size: int) -> list[int]:
    base, remainder = divmod(int(total), int(world_size))
    return [base + (1 if rank < remainder else 0) for rank in range(world_size)]


def _shard_token_rows(
    value: torch.Tensor, sizes: list[int], rank: int
) -> torch.Tensor:
    start = sum(sizes[:rank])
    return value[start:start + sizes[rank]].contiguous()


def _gather_token_rows(
    value: torch.Tensor, sizes: list[int], group
) -> torch.Tensor:
    """All-gather unequal token shards, trimming collective padding."""
    world_size = len(sizes)
    max_size = max(sizes)
    if max_size == 0:
        return value
    padded = value.new_zeros((max_size,) + value.shape[1:])
    padded[: value.shape[0]].copy_(value)
    gathered = torch.empty(
        (world_size * max_size,) + padded.shape[1:],
        dtype=padded.dtype,
        device=padded.device,
    )
    torch.distributed.all_gather_into_tensor(
        gathered, padded.contiguous(), group=group.device_group
    )
    chunks = gathered.split(max_size, dim=0)
    return torch.cat(
        [chunks[rank][: sizes[rank]] for rank in range(world_size)], dim=0
    )


def _reduce_scatter_token_rows(
    value: torch.Tensor, sizes: list[int], group
) -> torch.Tensor:
    """Sum TP partial rows and keep this rank's unpadded token shard."""
    rank = int(group.rank_in_group)
    if all(size == sizes[0] for size in sizes):
        if value.dtype != torch.float32:
            output32 = torch.empty(
                (sizes[rank],) + value.shape[1:],
                dtype=torch.float32,
                device=value.device,
            )
            torch.distributed.reduce_scatter_tensor(
                output32, value.float().contiguous(), group=group.device_group
            )
            return output32.to(value.dtype)
        output = value.new_empty((sizes[rank],) + value.shape[1:])
        torch.distributed.reduce_scatter_tensor(
            output, value.contiguous(), group=group.device_group
        )
        return output
    # MUSA's variable-size reduce-scatter can hang. All-reduce the full
    # sequence and slice this rank's shard instead.
    reduced = value.float() if value.dtype != torch.float32 else value.clone()
    torch.distributed.all_reduce(reduced, group=group.device_group)
    return _shard_token_rows(reduced.to(value.dtype), sizes, rank)


def _token_sharded_mlp(module, value, sizes, group):
    """Run a TP-sharded MLP on the full sequence, then re-shard tokens."""
    full_value = _gather_token_rows(value, sizes, group)
    full_output = module(full_value, skip_all_reduce=True)
    return _reduce_scatter_token_rows(full_output, sizes, group)


def _attention_token_group():
    """Group that owns one attention-DP replica's token sequence."""
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().attn_tp_group


def _topk_all_rows(hidden_states: torch.Tensor) -> torch.Tensor:
    """Disable TopK's per-rank shard masking for Ergo's full-batch routing.

    Ergo computes router logits for the full DP-local batch on every attn-TP
    rank and only then shards tokens for A2A dispatch.  The generic
    ``num_token_non_padded`` is a per-rank shard width, so using it here would
    mask real rows on every rank except the one owning row zero.
    """
    return torch.tensor(
        hidden_states.shape[0], dtype=torch.int32, device=hidden_states.device
    )


def _global_token_count(forward_batch, local_tokens: int) -> int:
    """Largest token count of any DP replica in this forward.

    DeepEP collective geometry must be identical on every EP rank, including
    ranks whose own DP replica is idle.  The scheduler publishes the per-DP
    counts on the forward batch; fall back to the local count outside DP.
    """
    counts = (
        getattr(forward_batch, "global_num_tokens_cpu", None)
        if forward_batch is not None
        else None
    )
    if counts:
        return max(int(count) for count in counts)
    return int(local_tokens)


def _use_token_sharded_prefill(forward_batch) -> bool:
    if os.environ.get("SGLANG_ERGO_A2A_TOKEN_SHARD") != "1":
        return False
    if os.environ.get("SGLANG_ERGO_EP_BACKEND", "").lower() != "deepep":
        return False
    if forward_batch is None or not forward_batch.forward_mode.is_extend():
        return False
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if (
        forward_batch.forward_mode.is_target_verify()
        and os.environ.get("SGLANG_ERGO_TARGET_VERIFY_DECODE", "0") == "1"
        and forward_batch.input_ids is not None
        and _global_token_count(
            forward_batch, forward_batch.input_ids.shape[0]
        )
        <= 4 * int(getattr(parallel, "moe_ep_size", 1))
    ):
        return False
    # Under DP attention each attn-TP group owns a different sequence.  The
    # token-sharded dataflow must stay inside that group; the full TP group
    # would mix tokens from different DP replicas.
    return (
        int(getattr(parallel, "moe_ep_size", 1)) > 1
        and int(getattr(parallel.attn_tp_group, "world_size", 1)) > 1
    )


_EPLB_MAP_CACHE = None


def _eplb_order_for_layer(layer_id: int):
    global _EPLB_MAP_CACHE
    path = os.environ.get("SGLANG_ERGO_EPLB_MAP")
    if not path:
        return None
    if _EPLB_MAP_CACHE is None or _EPLB_MAP_CACHE[0] != path:
        with open(path) as handle:
            _EPLB_MAP_CACHE = (path, json.load(handle))
    order = _EPLB_MAP_CACHE[1].get("layers", {}).get(str(layer_id))
    if order is None:
        return None
    return [int(expert) for expert in order]


def _sglang_ep_dispatch_algorithm():
    try:
        from sglang.srt.runtime_context import get_exec

        return get_exec().moe.ep_dispatch_algorithm
    except (AttributeError, ValueError):
        return None


def _sglang_expert_order_for_layer(layer_id: int):
    """Physical-to-logical order from SGLang EPLB metadata, if enabled."""
    if _sglang_ep_dispatch_algorithm() is None:
        return None
    from sglang.srt.eplb.expert_location import (
        get_global_expert_location_metadata,
    )

    metadata = get_global_expert_location_metadata()
    if metadata is None:
        raise RuntimeError(
            "SGLang expert dispatch is enabled but expert-location metadata "
            "has not been initialized."
        )
    return [
        int(expert)
        for expert in metadata.physical_to_logical_map[layer_id]
        .detach()
        .cpu()
        .tolist()
    ]


def _ue8m0_to_float(raw: torch.Tensor) -> torch.Tensor:
    return torch.ldexp(
        torch.ones_like(raw, dtype=torch.float32),
        raw.to(torch.int32) - 127,
    )


class ErgoRMSNorm(nn.Module):
    """FP32 RMSNorm with the checkpoint's FP32 scale."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm_fp32(x, self.weight, self.eps)


class ErgoNormScale(nn.Module):
    """Checkpoint norm scale stored as ``.scale`` (expert/shared norms)."""

    def __init__(self, shape: tuple[int, ...], eps: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), self.scale.shape, self.scale, self.eps)


class ErgoResidual(nn.Module):
    """Learned variance-preserving branch/residual blend (FP32)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.register_buffer(
            "branch_coefficient", torch.empty(hidden_size, dtype=torch.float32)
        )
        self.register_buffer(
            "residual_coefficient", torch.empty(hidden_size, dtype=torch.float32)
        )

    def refresh_coefficients(self) -> None:
        scale = self.scale.data
        sigmoid = torch.sigmoid(scale)
        self.branch_coefficient.copy_(sigmoid)
        # Avoid cancellation for large positive scales (matches upstream).
        high = sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale))
        residual = torch.where(
            scale < 1.0, torch.sqrt(1.0 - sigmoid * sigmoid), high
        )
        self.residual_coefficient.copy_(residual)

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return _residual_blend(
            branch,
            residual,
            self.branch_coefficient,
            self.residual_coefficient,
        )


class ErgoAttention(nn.Module):
    def __init__(self, config: ErgoConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.head_dim = config.head_dim
        self.is_local = (
            layer_id + 1
        ) % config.global_attention_every_n_layers != 0
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            prefix=add_prefix("wqkv", prefix),
            parallel_group="attn_tp",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("wo", prefix),
            parallel_group="attn_tp",
            # DP attention must reduce only the local attn-TP group; the
            # generic TP all-reduce would wait on other DP replicas (idle
            # ranks return before entering attention).
            use_dp_attention_reduce=True,
            direct_all_reduce=True,
        )
        self.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                rotary_dim=config.head_dim,
                max_position=config.max_position_embeddings,
                base=config.rope_theta,
                is_neox_style=False,
            )
            if self.is_local
            else None
        )
        scale = config.head_dim**-0.5
        if not self.is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = RadixAttention(
            self.wqkv.num_heads,
            config.head_dim,
            scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=(
                config.local_attention_window - 1 if self.is_local else -1
            ),
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self, hidden_states, positions, forward_batch, token_sharded=False
    ):
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.wqkv(hidden_states)
        q, k, v = qkv.split(
            [
                self.wqkv.q_proj_shard_size,
                self.wqkv.kv_proj_shard_size,
                self.wqkv.kv_proj_shard_size,
            ],
            dim=-1,
        )
        q = self.q_norm(q.contiguous().view(-1, self.head_dim)).view_as(q)
        k = self.k_norm(k.contiguous().view(-1, self.head_dim)).view_as(k)
        q = q.to(hidden_states.dtype)
        k = k.to(hidden_states.dtype)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        attn_out = self.attn(q, k, v, forward_batch)
        if token_sharded:
            partial, _ = self.wo(attn_out, skip_all_reduce=True)
            sizes = _token_sizes(
                positions.shape[0], int(self.wo.tp_group.world_size)
            )
            return _reduce_scatter_token_rows(
                partial, sizes, self.wo.tp_group
            )
        output, _ = self.wo(attn_out)
        return output


class ErgoDense(nn.Module):
    """The leading non-gated ReLU^2 dense block."""

    def __init__(self, config: ErgoConfig, prefix: str) -> None:
        super().__init__()
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            prefix=add_prefix("up", prefix),
            parallel_group="attn_tp",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("down", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
            direct_all_reduce=True,
        )

    def forward(
        self, x: torch.Tensor, skip_all_reduce: bool = False
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        up, _ = self.up(x)
        return self.down(
            _relu2_bf16(up),
            skip_all_reduce=skip_all_reduce,
        )[0]


class ErgoSharedExpert(nn.Module):
    """Shared expert with the same placement policy as SGLang's A2A models.

    By default the weights are replicated and each rank evaluates its local
    token rows directly.  A large shared MLP can instead opt into an explicit
    ``shared_experts_tp`` subgroup, matching K3's ``--shared-experts-tp-size``
    path; token-sharded prefill then uses AG + ReduceScatter so the TP ranks
    reduce partials for the same tokens rather than mixing token shards.
    """

    def __init__(
        self, config: ErgoConfig, prefix: str, *, tp_size: int = 1
    ) -> None:
        super().__init__()
        self.tp_size = int(tp_size)
        if self.tp_size > 1:
            self.up_proj = ColumnParallelLinear(
                config.hidden_size,
                config.shared_intermediate_size,
                bias=False,
                prefix=add_prefix("shared_up_proj", prefix),
                parallel_group="shared_experts_tp",
            )
            self.down_proj = RowParallelLinear(
                config.shared_intermediate_size,
                config.hidden_size,
                bias=False,
                prefix=add_prefix("shared_down_proj", prefix),
                parallel_group="shared_experts_tp",
            )
        else:
            self.up_proj = ReplicatedLinear(
                config.hidden_size,
                config.shared_intermediate_size,
                bias=False,
                prefix=add_prefix("shared_up_proj", prefix),
            )
            self.down_proj = ReplicatedLinear(
                config.shared_intermediate_size,
                config.hidden_size,
                bias=False,
                prefix=add_prefix("shared_down_proj", prefix),
            )

    def forward(
        self, x: torch.Tensor, skip_all_reduce: bool = False
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        up, _ = self.up_proj(x)
        activated = _relu2_bf16(up)
        if self.tp_size > 1:
            down, _ = self.down_proj(
                activated, skip_all_reduce=skip_all_reduce
            )
        else:
            down, _ = self.down_proj(activated)
        return down


def _dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Reference MXFP4 -> BF16 dequantization for tiny test configs only."""
    squeeze = packed.ndim == 2
    if squeeze:
        packed = packed.unsqueeze(0)
        scale = scale.unsqueeze(0)
    table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed.device,
    )
    e, n, packed_k = packed.shape
    k = packed_k * 2
    codes = torch.stack(
        (packed.long() & 0xF, packed.long() >> 4), dim=-1
    ).reshape(e, n, k)
    values = table[codes]
    block_scale = torch.ldexp(
        torch.ones_like(scale, dtype=torch.float32),
        scale.to(torch.int32) - 127,
    ).unsqueeze(-1)
    values = values.reshape(e, n, k // 32, 32) * block_scale
    values = values.reshape(e, n, k).to(torch.bfloat16)
    return values.squeeze(0) if squeeze else values


class ErgoRoutedExperts(nn.Module):
    """MXFP4 routed experts.

    The reference backend keeps packed weights and dequantizes on demand for
    tiny tests. The w4a8 backend is the production MUSA path and must not be
    exercised with the reference implementation.
    """

    def __init__(
        self, config: ErgoConfig, backend: str, layer_id: int = 0
    ) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.backend = backend
        try:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            self.ep_size = int(getattr(parallel, "moe_ep_size", 1))
            self.ep_rank = int(getattr(parallel, "moe_ep_rank", 0))
        except Exception:
            self.ep_size = 1
            self.ep_rank = 0

        order = _sglang_expert_order_for_layer(layer_id)
        self.uses_physical_dispatch = order is not None
        if order is None:
            order = _eplb_order_for_layer(layer_id)
        if order is None:
            order = list(range(config.num_experts))
        if len(order) % self.ep_size != 0:
            raise ValueError(
                f"EPLB map has {len(order)} slots, not divisible by "
                f"EP size {self.ep_size}"
            )
        self.local_count = len(order) // self.ep_size
        self.dispatch_num_experts = len(order)
        self.local_expert_start = self.ep_rank * self.local_count
        local_ids = order[
            self.local_expert_start:self.local_expert_start + self.local_count
        ]
        self.register_buffer(
            "local_expert_ids",
            torch.tensor(local_ids, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "physical_to_logical",
            torch.tensor(order, dtype=torch.long),
            persistent=False,
        )
        global_to_local = torch.full(
            (config.num_experts,), -1, dtype=torch.long
        )
        for local_index, global_expert in enumerate(local_ids):
            if global_to_local[global_expert] < 0:
                global_to_local[global_expert] = local_index
        self.register_buffer(
            "global_to_local", global_to_local, persistent=True
        )
        slots = [[] for _ in range(config.num_experts)]
        for permuted_id, global_expert in enumerate(order):
            slots[global_expert].append(permuted_id)
        max_replicas = max(len(items) for items in slots)
        replica_slots = torch.zeros(
            (config.num_experts, max_replicas), dtype=torch.long
        )
        replica_count = torch.zeros(
            (config.num_experts,), dtype=torch.long
        )
        for global_expert, permuted_ids in enumerate(slots):
            replica_count[global_expert] = len(permuted_ids)
            if permuted_ids:
                replica_slots[global_expert, : len(permuted_ids)] = torch.tensor(
                    permuted_ids, dtype=torch.long
                )
        self.register_buffer(
            "replica_slots", replica_slots, persistent=True
        )
        self.register_buffer(
            "replica_count", replica_count, persistent=True
        )
        self.register_buffer(
            "up_proj", torch.empty(0, dtype=torch.uint8), persistent=True
        )
        self.register_buffer(
            "up_proj_scale", torch.empty(0, dtype=torch.uint8), persistent=True
        )
        self.register_buffer(
            "down_proj", torch.empty(0, dtype=torch.uint8), persistent=True
        )
        self.register_buffer(
            "down_proj_scale", torch.empty(0, dtype=torch.uint8), persistent=True
        )
        self.expert_output_norm = ErgoNormScale(
            (config.num_experts, config.hidden_size), config.rms_norm_eps
        )
        self._reference_weights: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def prepare_experts(self) -> None:
        if self.backend == "w4a8":
            if self.up_proj_scale.dtype == torch.uint8:
                self.up_proj_scale = _ue8m0_to_float(self.up_proj_scale)
            if self.down_proj_scale.dtype == torch.uint8:
                self.down_proj_scale = _ue8m0_to_float(self.down_proj_scale)
            # W4A8 kernels consume [expert, K/32, N] FP32 scales.  Keep the
            # reference backend in the checkpoint's original [expert, N, K/32]
            # layout; only the W4A8 path is transposed here, once at load.
            if self.up_proj_scale.shape[1] == self.up_proj.shape[1]:
                self.up_proj_scale = self.up_proj_scale.transpose(1, 2).contiguous()
            if self.down_proj_scale.shape[1] == self.down_proj.shape[1]:
                self.down_proj_scale = self.down_proj_scale.transpose(1, 2).contiguous()
            return
        if self.backend != "reference":
            return
        self._reference_weights = {}
        for local_expert in range(self.up_proj.shape[0]):
            w13 = _dequant_mxfp4(
                self.up_proj[local_expert],
                self.up_proj_scale[local_expert],
            ).float()
            w2 = _dequant_mxfp4(
                self.down_proj[local_expert],
                self.down_proj_scale[local_expert],
            ).float()
            self._reference_weights[local_expert] = (w13, w2)

    def set_expert_tensors(
        self,
        up_proj: torch.Tensor,
        up_scale: torch.Tensor,
        down_proj: torch.Tensor,
        down_scale: torch.Tensor,
        norm_scale: torch.Tensor,
    ) -> None:
        self.up_proj = up_proj
        self.up_proj_scale = up_scale
        self.down_proj = down_proj
        self.down_proj_scale = down_scale
        self.expert_output_norm.scale = nn.Parameter(norm_scale)
        if self.backend == "w4a8":
            self.prepare_experts()
        elif self.backend == "reference":
            self._reference_weights = {}
            for local_expert in range(up_proj.shape[0]):
                w13 = _dequant_mxfp4(
                    up_proj[local_expert],
                    up_scale[local_expert],
                ).float()
                w2 = _dequant_mxfp4(
                    down_proj[local_expert],
                    down_scale[local_expert],
                ).float()
                self._reference_weights[local_expert] = (w13, w2)

    def dispatch_ids(
        self, topk_ids: torch.Tensor, positions: torch.Tensor | None
    ) -> torch.Tensor:
        """Map logical expert ids to physical EP slot ids."""
        topk_ids = topk_ids.to(torch.long)
        if self.uses_physical_dispatch:
            # SGLang's TopK already produced physical ids (static, dynamic,
            # or LP dispatch), so the custom Ergo map must not remap them.
            return topk_ids
        if (
            self.replica_slots.shape[1] == 1
            or os.environ.get("SGLANG_ERGO_EPLB_PRIMARY_ONLY") == "1"
        ):
            return self.replica_slots[topk_ids, 0]
        if positions is None:
            positions = torch.zeros(
                topk_ids.shape[0], dtype=torch.long, device=topk_ids.device
            )
        positions = positions.reshape(-1, 1).to(torch.long)
        counts = self.replica_count[topk_ids]
        choice = (positions + topk_ids) % counts
        return self.replica_slots[topk_ids, choice]

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.uses_physical_dispatch:
            physical_ids = topk_ids.to(torch.long)
            local_ids = physical_ids - self.local_expert_start
            valid = (local_ids >= 0) & (local_ids < self.local_count)
            local_ids = torch.where(
                valid, local_ids, torch.full_like(local_ids, -1)
            )
        else:
            safe_ids = topk_ids.clamp_min(0).to(torch.long)
            local_ids = self.global_to_local[safe_ids]
            local_ids = torch.where(
                topk_ids >= 0, local_ids, torch.full_like(local_ids, -1)
            )
        return self._forward_local(hidden_states, local_ids, topk_weights)

    def _forward_local(
        self,
        hidden_states: torch.Tensor,
        local_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        output_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Evaluate experts with rank-local ids (-1 marks a remote slot)."""

        if hidden_states.shape[0] == 0:
            # DeepEP can legitimately route no tokens to this rank. Avoid
            # launching zero-sized W4A8 grids; MUSA rejects some of them and
            # the failure otherwise surfaces later as an async error.
            return torch.empty(
                0, hidden_states.shape[-1], dtype=output_dtype,
                device=hidden_states.device,
            )
        local_ids = local_ids.to(torch.int32)
        local_count = self.up_proj.shape[0]
        norm_scale = self.expert_output_norm.scale
        if norm_scale.shape[0] == local_count:
            local_norm_scale = norm_scale
        else:
            local_norm_scale = norm_scale[self.local_expert_ids]
        if self.backend == "w4a8":
            from sglang.kernels.ergo_musa_layout import w4a8_expert_forward

            return w4a8_expert_forward(
                hidden_states,
                local_ids,
                topk_weights.float(),
                self.up_proj,
                self.up_proj_scale,
                self.down_proj,
                self.down_proj_scale,
                local_norm_scale,
                eps=1e-12,
                output_dtype=output_dtype,
            )
        if self.backend != "reference":
            raise ValueError(f"unknown Ergo expert backend: {self.backend}")
        tokens, hidden = hidden_states.shape
        output = torch.zeros(tokens, hidden, dtype=torch.float32,
                             device=hidden_states.device)
        for token in range(tokens):
            for slot in range(local_ids.shape[1]):
                expert = int(local_ids[token, slot])
                if expert < 0 or expert >= local_count:
                    continue
                w13, w2 = self._reference_weights[expert]
                up = torch.relu(hidden_states[token].float() @ w13.t())
                down = (up * up) @ w2.t()
                scale = local_norm_scale[expert].float()
                normed = down * torch.rsqrt(
                    down.pow(2).mean() + 1e-12
                ) * scale
                output[token] += _bf16(normed) * topk_weights[token, slot].float()
        return _bf16(output)

    def forward_packed(
        self,
        packed_hidden: torch.Tensor,
        counts: torch.Tensor,
        max_routes: int | None = None,
        use_fused_w13: bool = False,
    ) -> torch.Tensor:
        """Evaluate DeepEP low-latency packed expert slots."""
        if self.backend != "w4a8":
            raise ValueError("packed DeepEP decode requires the w4a8 backend")
        from sglang.kernels.ergo_musa_layout import (
            w4a8_packed_expert_forward,
            w4a8_packed_expert_forward_compact,
        )

        local_count = self.up_proj.shape[0]
        norm_scale = self.expert_output_norm.scale
        if norm_scale.shape[0] == local_count:
            local_norm_scale = norm_scale
        else:
            local_norm_scale = norm_scale[self.local_expert_ids]
        compact_min_routes = int(
            os.environ.get("SGLANG_ERGO_W4A8_PACKED_COMPACT_MIN_ROUTES", "512")
        )
        use_compact = (
            os.environ.get("SGLANG_ERGO_W4A8_PACKED_COMPACT", "1") == "1"
            and (
                packed_hidden.shape[1] >= 256
                or int(max_routes or 0) >= compact_min_routes
            )
        )
        if use_compact:
            return w4a8_packed_expert_forward_compact(
                packed_hidden,
                counts,
                self.up_proj,
                self.up_proj_scale,
                self.down_proj,
                self.down_proj_scale,
                local_norm_scale,
                eps=1e-12,
                max_routes=max_routes,
                use_fused_w13=use_fused_w13,
            )
        return w4a8_packed_expert_forward(
            packed_hidden,
            counts,
            self.up_proj,
            self.up_proj_scale,
            self.down_proj,
            self.down_proj_scale,
            local_norm_scale,
            eps=1e-12,
            use_fused_w13=use_fused_w13,
        )


class ErgoMoE(nn.Module):
    def __init__(self, config: ErgoConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        self.layer_id = layer_id
        self._load_record_dir = os.environ.get("SGLANG_ERGO_LOAD_RECORD_DIR")
        self._load_record_interval = int(
            os.environ.get("SGLANG_ERGO_LOAD_RECORD_INTERVAL", "1")
        )
        self._load_record_steps = 0
        self._packed_count_record_dir = os.environ.get(
            "SGLANG_ERGO_PACKED_COUNT_RECORD_DIR"
        )
        self._packed_count_record_interval = int(
            os.environ.get("SGLANG_ERGO_PACKED_COUNT_RECORD_INTERVAL", "1")
        )
        self._packed_count_record_steps = 0
        if self._load_record_dir:
            self.register_buffer(
                "_load_counts",
                torch.zeros(config.num_experts, dtype=torch.long),
                persistent=False,
            )
        self.gate_kernel = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_size, dtype=torch.bfloat16)
        )
        self.router_bias = nn.Parameter(
            torch.empty(config.num_experts, dtype=torch.float32)
        )
        self.topk_router = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=True,
            scoring_func="sigmoid",
            correction_bias=self.router_bias,
            routed_scaling_factor=config.moe_routed_scaling_factor,
            apply_routed_scaling_factor_on_output=True,
            output_format=TopKOutputFormat.STANDARD,
        )
        self.experts = ErgoRoutedExperts(
            config,
            os.environ.get("SGLANG_ERGO_EXPERT_BACKEND", "w4a8"),
            layer_id=layer_id,
        )
        self._packed_forward_impl = self.experts.forward_packed
        if self._packed_count_record_dir:
            self._packed_forward_impl = (
                self._forward_packed_with_optional_record
            )
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        self.shared_expert_tp_size = int(
            getattr(parallel, "shared_experts_tp_size", None) or 1
        )
        self.shared_expert_tp_group = (
            parallel.shared_experts_tp_group
            if self.shared_expert_tp_size > 1
            else None
        )
        self.shared_expert = ErgoSharedExpert(
            config,
            add_prefix("shared", prefix),
            tp_size=self.shared_expert_tp_size,
        )
        self.shared_expert_output_norm = ErgoNormScale(
            (config.hidden_size,), config.rms_norm_eps
        )
        self._decode_static_dispatch_info = None
        self._decode_static_dispatch_info_ready = False
        self._decode_replica_dispatch_info = None
        self._decode_replica_dispatch_info_ready = False
        self._decode_replica_candidates = None
        self._decode_replica_num_valid = None

    def _forward_packed_with_optional_record(
        self,
        packed_hidden: torch.Tensor,
        counts: torch.Tensor,
        max_routes: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        self._record_packed_count(counts, max_routes)
        return self.experts.forward_packed(
            packed_hidden,
            counts,
            max_routes=max_routes,
            **kwargs,
        )

    def _record_packed_count(
        self, counts: torch.Tensor, max_routes: int | None
    ) -> None:
        """Record the physical per-local-expert DeepEP packed counts.

        This is debug-only and disabled unless
        SGLANG_ERGO_PACKED_COUNT_RECORD_DIR is set.  These are post-dispatch
        physical slot counts; whether zero-weight dummy routes are counted
        is exactly what this probe is meant to measure.
        """
        if not self._packed_count_record_dir:
            return
        step = self._packed_count_record_steps
        self._packed_count_record_steps += 1
        if step % self._packed_count_record_interval != 0:
            return
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = int(torch.distributed.get_rank())
        else:
            rank = int(os.environ.get("RANK", "0"))
        os.makedirs(self._packed_count_record_dir, exist_ok=True)
        payload = {
            "layer": int(self.layer_id),
            "rank": rank,
            "step": step,
            "max_routes": None if max_routes is None else int(max_routes),
            "packed_count": counts.detach().to("cpu"),
        }
        torch.save(
            payload,
            os.path.join(
                self._packed_count_record_dir,
                f"packed_count_layer{self.layer_id}.rank{rank}"
                f".step{step}.pt",
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch=None,
        token_sharded: bool = False,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        if parallel.attn_dp_size > 1 and forward_batch is not None:
            # MoE collectives span every EP rank, so all DP replicas must
            # choose the same dispatch mode.  The scheduler publishes a
            # DP-wide MoE mode for this purpose; local forward_mode would let
            # one DP rank enter prefill while another enters decode and
            # deadlock the EP collective.
            global_mode = getattr(
                forward_batch, "moe_global_forward_mode", None
            )
            if global_mode is None:
                from sglang.srt.model_executor.forward_mode import ForwardMode

                global_mode = (
                    ForwardMode.EXTEND
                    if getattr(forward_batch, "is_extend_in_batch", False)
                    else ForwardMode.DECODE
                )
            effective_mode = global_mode
        else:
            effective_mode = (
                forward_batch.forward_mode if forward_batch is not None else None
            )
        global_tokens = _global_token_count(
            forward_batch, hidden_states.shape[0]
        )
        idle_dp_rank = hidden_states.shape[0] == 0
        if idle_dp_rank:
            if global_tokens == 0:
                return hidden_states
            # Another DP replica has work.  Stay in the EP collectives with
            # an empty routing result so DeepEP can pad this rank's shard.
            max_decode_tokens = int(
                os.environ.get("SGLANG_ERGO_DEEPEP_DECODE_MAX_TOKENS", "8")
            )
            max_verify_tokens = max(
                int(
                    os.environ.get("SGLANG_ERGO_DEEPEP_VERIFY_MAX_TOKENS", "64")
                ),
                4 * self.experts.ep_size,
            )
            is_verify_decode_lp = (
                effective_mode is not None
                and effective_mode.is_target_verify()
                and os.environ.get("SGLANG_ERGO_TARGET_VERIFY_DECODE", "0")
                == "1"
                and global_tokens <= 4 * self.experts.ep_size
            )
            use_decode_lp_bypass = (
                os.environ.get("SGLANG_ERGO_DECODE_STATIC_LP_BYPASS", "1") == "1"
                and effective_mode is not None
                and (
                    effective_mode.is_decode()
                    or is_verify_decode_lp
                )
                and global_tokens
                <= (
                    max_verify_tokens
                    if is_verify_decode_lp
                    else int(
                        os.environ.get(
                            "SGLANG_ERGO_DECODE_STATIC_LP_BYPASS_TOKENS", "8"
                        )
                    )
                )
            )
            # Match the non-idle TopK path: it enters the LP all-reduce only
            # when it is not using a static/identity dispatch map.  Calling
            # empty_topk_output() unconditionally would add an extra collective
            # on idle ranks during decode.
            if (
                _sglang_ep_dispatch_algorithm() == "lp"
                and not use_decode_lp_bypass
            ):
                from sglang.srt.eplb.lplb_solver import get_global_lplb_solver

                solver = get_global_lplb_solver(self.layer_id)
                if solver is not None:
                    solver.solve(
                        torch.empty(
                            (0, self.topk_router.topk_config.top_k),
                            dtype=torch.int32,
                            device=hidden_states.device,
                        )
                    )
            from sglang.srt.layers.moe.topk import StandardTopKOutput

            topk_width = (
                self.topk_router.topk_config.top_k
                - self.topk_router.topk_config.num_shared_topk_slots
            )
            topk = StandardTopKOutput(
                topk_weights=torch.empty(
                    (0, topk_width),
                    dtype=torch.float32,
                    device=hidden_states.device,
                ),
                topk_ids=torch.full(
                    (0, topk_width),
                    -1,
                    dtype=torch.int32,
                    device=hidden_states.device,
                ),
                router_logits=torch.empty(
                    (0, topk_width),
                    dtype=torch.float32,
                    device=hidden_states.device,
                ),
            )
            replica_spread_mode = "0"
            use_decode_replica_spread = False
        if not idle_dp_rank:
            with _profile_region("ergo_router"):
                use_router_gemm = (
                    os.environ.get("SGLANG_ERGO_ROUTER_GEMM", "1") == "1"
                    and hidden_states.shape[0]
                    <= int(
                        os.environ.get("SGLANG_ERGO_ROUTER_GEMM_MAX_TOKENS", "256")
                    )
                    and hidden_states.dtype == torch.bfloat16
                    and self.gate_kernel.dtype == torch.bfloat16
                )
                if use_router_gemm:
                    from sglang.kernels.ergo_musa_ops import router_gemm_shared

                    logits = torch.empty(
                        hidden_states.shape[0],
                        self.gate_kernel.shape[0],
                        dtype=torch.float32,
                        device=hidden_states.device,
                    )
                    router_gemm_shared(hidden_states, self.gate_kernel, logits)
                else:
                    logits = torch.matmul(
                        hidden_states.float(), self.gate_kernel.float().t()
                    )
                max_decode_tokens = int(
                    os.environ.get("SGLANG_ERGO_DEEPEP_DECODE_MAX_TOKENS", "8")
                )
                max_verify_tokens = max(
                    int(
                        os.environ.get(
                            "SGLANG_ERGO_DEEPEP_VERIFY_MAX_TOKENS", "64"
                        )
                    ),
                    4 * self.experts.ep_size,
                )
                is_verify_decode_lp = (
                    effective_mode is not None
                    and effective_mode.is_target_verify()
                    and os.environ.get("SGLANG_ERGO_TARGET_VERIFY_DECODE", "0")
                    == "1"
                    and global_tokens <= 4 * self.experts.ep_size
                )
                use_decode_lp_bypass = (
                    os.environ.get("SGLANG_ERGO_DECODE_STATIC_LP_BYPASS", "1") == "1"
                    and effective_mode is not None
                    and (
                        effective_mode.is_decode()
                        or is_verify_decode_lp
                    )
                    and _global_token_count(
                        forward_batch, hidden_states.shape[0]
                    )
                    <= (
                        max_verify_tokens
                        if is_verify_decode_lp
                        else int(
                            os.environ.get(
                                "SGLANG_ERGO_DECODE_STATIC_LP_BYPASS_TOKENS", "8"
                            )
                        )
                    )
                )
                # Decode must not run the LP solver (one EP all-reduce plus IPM per
                # layer), but it should still use EPLB's redundant replicas.  Pick
                # a replica deterministically from token position and logical
                # expert id; this is graph-safe and has no collective.
                replica_spread_mode = os.environ.get(
                    "SGLANG_ERGO_DECODE_REPLICA_SPREAD", "0"
                )
                use_decode_replica_spread = (
                    use_decode_lp_bypass
                    and replica_spread_mode in ("1", "2")
                    and os.environ.get("SGLANG_ERGO_EPLB_PRIMARY_ONLY", "0") != "1"
                    and self.experts.uses_physical_dispatch
                )
                if use_decode_replica_spread:
                    # TopK resolves a missing dispatch-info argument to the global
                    # LP config, so pass an explicit identity static map to keep
                    # the ids logical without invoking the LP solver.
                    if not self._decode_replica_dispatch_info_ready:
                        self._decode_replica_dispatch_info_ready = True
                        from dataclasses import replace

                        from sglang.srt.eplb.expert_location_dispatch import (
                            ExpertLocationDispatchInfo,
                        )

                        info = ExpertLocationDispatchInfo.init_new(self.layer_id)
                        if info is not None:
                            logical_count = (
                                info.partial_logical_to_all_physical_map.shape[0]
                            )
                            identity = torch.arange(
                                logical_count,
                                dtype=torch.long,
                                device=hidden_states.device,
                            )
                            self._decode_replica_dispatch_info = replace(
                                info,
                                ep_dispatch_algorithm="static",
                                partial_logical_to_rank_dispatch_physical_map=identity,
                            )
                            # This map is already collapsed per rank to local /
                            # same-node replicas when available.  Spreading inside
                            # it preserves locality instead of spraying tokens to
                            # every global replica.
                            self._decode_replica_candidates = (
                                info.partial_logical_to_all_physical_map
                            )
                            self._decode_replica_num_valid = (
                                info.partial_logical_to_all_physical_map_num_valid
                            )
                    if self._decode_replica_dispatch_info is not None:
                        topk = self.topk_router(
                            hidden_states,
                            logits,
                            num_token_non_padded=_topk_all_rows(hidden_states),
                            expert_location_dispatch_info=(
                                self._decode_replica_dispatch_info
                            ),
                        )
                    else:
                        topk = self.topk_router(
                            hidden_states,
                            logits,
                            num_token_non_padded=_topk_all_rows(hidden_states),
                        )
                elif use_decode_lp_bypass and self.experts.uses_physical_dispatch:
                    if not self._decode_static_dispatch_info_ready:
                        self._decode_static_dispatch_info_ready = True
                        from dataclasses import replace

                        from sglang.srt.eplb.expert_location_dispatch import (
                            ExpertLocationDispatchInfo,
                        )

                        info = ExpertLocationDispatchInfo.init_new(self.layer_id)
                        if info is not None:
                            primary = info.partial_logical_to_all_physical_map[:, 0]
                            self._decode_static_dispatch_info = replace(
                                info,
                                ep_dispatch_algorithm="static",
                                partial_logical_to_rank_dispatch_physical_map=(
                                    primary.contiguous()
                                ),
                            )
                    if self._decode_static_dispatch_info is not None:
                        topk = self.topk_router(
                            hidden_states,
                            logits,
                            num_token_non_padded=_topk_all_rows(hidden_states),
                            expert_location_dispatch_info=(
                                self._decode_static_dispatch_info
                            ),
                        )
                    else:
                        topk = self.topk_router(
                            hidden_states,
                            logits,
                            num_token_non_padded=_topk_all_rows(hidden_states),
                        )
                else:
                    topk = self.topk_router(
                        hidden_states,
                        logits,
                        num_token_non_padded=_topk_all_rows(hidden_states),
                    )
        if token_sharded:
            token_group = _attention_token_group()
            sizes = _token_sizes(
                positions.shape[0], int(token_group.world_size)
            )
            route_positions = _shard_token_rows(
                positions, sizes, int(token_group.rank_in_group)
            )
        else:
            route_positions = positions
        if use_decode_replica_spread:
            logical_ids = topk.topk_ids.long()
            candidates = self._decode_replica_candidates[logical_ids]
            num_valid = self._decode_replica_num_valid[logical_ids]
            if replica_spread_mode == "2":
                # Per-expert round-robin: the n-th token routed to a logical
                # expert uses replica n % num_replicas.  This balances each
                # hot expert across its physical copies instead of relying on
                # global token positions, which can alias badly for a subset
                # of experts.
                flat_ids = logical_ids.reshape(-1)
                valid = flat_ids >= 0
                safe_ids = flat_ids.clamp_min(0)
                one_hot = torch.nn.functional.one_hot(
                    safe_ids, num_classes=self.experts.num_experts
                ).to(torch.int32)
                one_hot = one_hot * valid.unsqueeze(-1).to(torch.int32)
                occurrence = (
                    (one_hot.cumsum(dim=0) - 1).clamp_min(0) * one_hot
                ).sum(dim=-1)
                replica_choice = (
                    occurrence.reshape_as(logical_ids) % num_valid
                )
            else:
                if route_positions is None:
                    token_positions = torch.zeros(
                        logical_ids.shape[0],
                        dtype=torch.long,
                        device=logical_ids.device,
                    )
                else:
                    token_positions = route_positions.reshape(-1).long()
                replica_choice = (
                    token_positions.reshape(-1, 1) + logical_ids
                ) % num_valid
            dispatch_ids = candidates.gather(
                -1, replica_choice.unsqueeze(-1)
            ).squeeze(-1)
            dispatch_ids = torch.where(
                logical_ids >= 0,
                dispatch_ids,
                torch.full_like(dispatch_ids, -1),
            )
        else:
            dispatch_ids = self.experts.dispatch_ids(
                topk.topk_ids, route_positions
            )
        record_load = (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
            or (
                os.environ.get("SGLANG_ERGO_LOAD_RECORD_PREFILL", "0") == "1"
                and forward_batch.forward_mode.is_prefill()
            )
        )
        if self._load_record_dir and record_load:
            load_ids = topk.topk_ids
            if self.experts.uses_physical_dispatch:
                load_ids = self.experts.physical_to_logical[
                    load_ids.clamp_min(0)
                ]
            load_ids = load_ids[topk.topk_ids >= 0]
            self._load_counts += torch.bincount(
                load_ids.reshape(-1), minlength=self.experts.num_experts
            ).to(self._load_counts.dtype)
            self._load_record_steps += 1
            if self._load_record_steps % self._load_record_interval == 0:
                counts = self._load_counts.to(torch.int32)
                os.makedirs(self._load_record_dir, exist_ok=True)
                torch.save(
                    counts.cpu(),
                    os.path.join(
                        self._load_record_dir,
                        f"layer{self.layer_id}.rank"
                        f"{torch.distributed.get_rank()}.pt",
                    ),
                )
        backend = os.environ.get("SGLANG_ERGO_EP_BACKEND", "allreduce").lower()
        use_verify_decode = (
            effective_mode is not None
            and effective_mode.is_target_verify()
            and os.environ.get("SGLANG_ERGO_TARGET_VERIFY_DECODE", "0") == "1"
            # Verify batch sizes use their actual per-rank low-latency
            # capacity.  MUSA DeepEP hangs when a buffer switches down to a
            # smaller capacity between calls, so the graph runner prepares it
            # outside capture/replay.
            and global_tokens <= 4 * self.experts.ep_size
        )
        use_deepep_prefill = (
            backend == "deepep"
            and self.experts.ep_size > 1
            and effective_mode is not None
            and not effective_mode.is_decode()
            and not use_verify_decode
        )
        use_deepep_decode = (
            backend == "deepep"
            and self.experts.ep_size > 1
            and effective_mode is not None
            and (
                effective_mode.is_decode()
                or use_verify_decode
            )
            and os.environ.get("SGLANG_ERGO_DEEPEP_DECODE", "0") == "1"
            and _global_token_count(forward_batch, hidden_states.shape[0])
            <= (max_verify_tokens if use_verify_decode else max_decode_tokens)
        )
        if token_sharded and not use_deepep_prefill:
            raise RuntimeError(
                "token-sharded Ergo prefill requires the DeepEP prefill path"
            )
        if use_deepep_prefill:
            if os.environ.get("SGLANG_ERGO_DEEPEP_DECODE", "0") == "1":
                from sglang.srt.models.ergo_deepep import (
                    _prefill_max_tokens,
                    deepep_low_latency_prefill_forward,
                )

                from sglang.srt.runtime_context import get_parallel

                parallel = get_parallel()
                prefill_token_group = None
                prefill_tokens_are_sharded = token_sharded
                prefill_gather_output = False
                if parallel.attn_dp_size > 1:
                    # All EP ranks must iterate the same number of prefill
                    # chunks even when their DP replica owns a different
                    # number of tokens (including zero).
                    prefill_token_group = parallel.attn_tp_group
                    token_world = int(parallel.attn_tp_size)
                    max_tokens_per_rank = max(
                        1,
                        (
                            _global_token_count(
                                forward_batch, hidden_states.shape[0]
                            )
                            + token_world
                            - 1
                        )
                        // token_world,
                    )
                    # A decode/idle DP rank joins the global prefill path
                    # with its full local batch.  Shard it inside the
                    # dispatcher and restore it after combine; prefill ranks
                    # already hold an attn-TP token shard and keep it.
                    prefill_tokens_are_sharded = bool(token_sharded)
                    prefill_gather_output = not token_sharded
                elif token_sharded:
                    max_tokens_per_rank = max(sizes)
                else:
                    max_tokens_per_rank = hidden_states.shape[0]
                prefill_step = _prefill_max_tokens()
                step_cap = int(
                    os.environ.get("SGLANG_ERGO_DEEPEP_PREFILL_STEP_CAP", "0")
                )
                if step_cap > 0:
                    # One dispatch/combine per layer is enough when the
                    # token-sharded prefill window fits the cap; the fixed
                    # 128-token default otherwise issues several collectives
                    # per layer and pads short tails.
                    prefill_step = max(
                        1,
                        min(
                            int(max_tokens_per_rank or hidden_states.shape[0]),
                            step_cap,
                        ),
                    )
                if (
                    effective_mode is not None
                    and effective_mode.is_target_verify()
                    and not token_sharded
                ):
                    # A single-request verify window is 9 tokens, not a prefill
                    # chunk. Padding it to 128 tokens per EP rank wastes 14x
                    # dispatch/combine and local-expert work.  Keep the
                    # token-sharded multi-request path on the prefill chunk
                    # size until its small-step graph capture is validated.
                    prefill_step = max(
                        8, min(prefill_step, int(max_tokens_per_rank))
                    )
                fused_w13_min_tokens = int(
                    os.environ.get(
                        "SGLANG_ERGO_W4A8_FUSED_W13_MIN_TOKENS", "128"
                    )
                )
                use_fused_prefill_w13 = (
                    os.environ.get(
                        "SGLANG_ERGO_W4A8_FUSED_W13_PREFILL", "0"
                    )
                    == "1"
                    and hidden_states.shape[0] > fused_w13_min_tokens
                )
                with _profile_region("ergo_deepep_dispatch_combine"):
                    routed = deepep_low_latency_prefill_forward(
                        hidden_states,
                        dispatch_ids,
                        topk.topk_weights,
                        self.experts.dispatch_num_experts,
                        functools.partial(
                            self._packed_forward_impl,
                            use_fused_w13=use_fused_prefill_w13,
                        ),
                        prefill_step,
                        max_tokens_per_rank=max_tokens_per_rank,
                        token_group=prefill_token_group,
                        tokens_are_sharded=prefill_tokens_are_sharded,
                        gather_output=prefill_gather_output,
                    )
            else:
                from sglang.srt.models.ergo_deepep import deepep_normal_forward

                with _profile_region("ergo_deepep_dispatch_combine"):
                    routed = deepep_normal_forward(
                        hidden_states,
                        dispatch_ids,
                        topk.topk_weights,
                        self.experts.dispatch_num_experts,
                        self.experts._forward_local,
                        layer_id=self.layer_id,
                        tokens_are_sharded=token_sharded,
                    )
        elif use_deepep_decode:
            from sglang.srt.models.ergo_deepep import (
                deepep_low_latency_forward,
                verify_low_latency_capacity,
            )

            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            if parallel.attn_dp_size > 1:
                token_group = parallel.attn_tp_group
                token_world = int(parallel.attn_tp_size)
                global_tokens = _global_token_count(
                    forward_batch, hidden_states.shape[0]
                )
                if use_verify_decode:
                    min_capacity = verify_low_latency_capacity(
                        global_tokens, token_world
                    )
                else:
                    min_capacity = max(
                        1, (global_tokens + token_world - 1) // token_world
                    )
            else:
                token_group = None
                min_capacity = (
                    verify_low_latency_capacity(
                        positions.shape[0], self.experts.ep_size
                    )
                    if use_verify_decode
                    else 1
                )
            with _profile_region("ergo_deepep_dispatch_combine"):
                routed = deepep_low_latency_forward(
                    hidden_states,
                    dispatch_ids,
                    topk.topk_weights,
                    self.experts.dispatch_num_experts,
                    self._packed_forward_impl,
                    max_verify_tokens if use_verify_decode else max_decode_tokens,
                    # The graph runner cleans the shared low-latency buffer
                    # outside capture/replay when the batch shape changes, so
                    # verify can use its actual per-rank token count instead
                    # of the old fixed capacity-4 floor.
                    min_capacity=min_capacity,
                    token_group=token_group,
                    real_tokens=getattr(
                        forward_batch, "_original_num_tokens", None
                    ),
                )
        else:
            with _profile_region("ergo_routed_experts"):
                routed = self.experts(
                    hidden_states,
                    dispatch_ids if use_decode_replica_spread else topk.topk_ids,
                    topk.topk_weights,
                )
            if self.experts.ep_size > 1:
                # Fallback decode path: every rank evaluates its local experts
                # for all tokens, then sums the partial outputs.  It is only
                # valid when every EP rank holds the same token batch.
                from sglang.srt.runtime_context import get_parallel

                if get_parallel().attn_dp_size > 1:
                    raise RuntimeError(
                        "Ergo DP attention requires the DeepEP A2A path; "
                        "the all-reduce EP fallback would mix DP tokens."
                    )
                with _profile_region("ergo_ep_allreduce"):
                    if (
                        os.environ.get("SGLANG_ERGO_EP_ALLREDUCE_DTYPE", "fp32")
                        == "bf16"
                        and routed.dtype == torch.float32
                    ):
                        routed = get_parallel().moe_ep_group.all_reduce(
                            routed.to(torch.bfloat16)
                        ).float()
                    else:
                        routed = get_parallel().moe_ep_group.all_reduce(routed)
        from sglang.srt.runtime_context import get_parallel

        with _profile_region("ergo_shared_expert"):
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            if token_sharded:
                # Prefill already holds one token shard per attn-TP rank.
                if self.shared_expert_tp_size > 1:
                    # The shared-TP group owns a contiguous slice of the
                    # attn-TP token shards. Gather only those rows so every
                    # TP rank reduces partials for the same tokens, then
                    # scatter back to the local token shard.
                    tp_ranks = list(token_group.ranks)
                    shared_sizes = [
                        sizes[tp_ranks.index(rank)]
                        for rank in self.shared_expert_tp_group.ranks
                    ]
                    shared = _token_sharded_mlp(
                        self.shared_expert,
                        hidden_states,
                        shared_sizes,
                        self.shared_expert_tp_group,
                    )
                else:
                    # Replicated shared expert + token shard = pure SP.
                    shared = self.shared_expert(hidden_states)
            elif (
                parallel.attn_dp_size > 1
                and os.environ.get("SGLANG_ERGO_DECODE_SHARED_SP", "1") == "1"
            ):
                # Decode/verify-decode holds a full DP-local batch on every
                # attn-TP rank.  Shard it before the shared expert so each
                # rank only computes its local tokens, then restore the full
                # DP-local batch for the residual path.  This is the shared-
                # expert SP path; attention is untouched.
                token_group = parallel.attn_tp_group
                sizes = _token_sizes(
                    hidden_states.shape[0], int(token_group.world_size)
                )
                local_hidden = _shard_token_rows(
                    hidden_states, sizes, int(token_group.rank_in_group)
                )
                if self.shared_expert_tp_size > 1:
                    tp_ranks = list(token_group.ranks)
                    shared_sizes = [
                        sizes[tp_ranks.index(rank)]
                        for rank in self.shared_expert_tp_group.ranks
                    ]
                    shared_local = _token_sharded_mlp(
                        self.shared_expert,
                        local_hidden,
                        shared_sizes,
                        self.shared_expert_tp_group,
                    )
                else:
                    shared_local = self.shared_expert(local_hidden)
                shared = _gather_token_rows(
                    shared_local, sizes, token_group
                )
            else:
                # No DP, or shared SP explicitly disabled for A/B.
                shared = self.shared_expert(hidden_states)
            shared = self.shared_expert_output_norm(shared)
        return _bf16(shared + routed)


class ErgoBlock(nn.Module):
    def __init__(self, config: ErgoConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        self.attention_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = ErgoAttention(
            config, layer_id, add_prefix("attention", prefix)
        )
        self.post_attention_norm = ErgoRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_residual = ErgoResidual(config.hidden_size)
        self.ffn_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        if layer_id < config.num_dense_blocks:
            self.feed_forward = ErgoDense(config, add_prefix("feed_forward", prefix))
        else:
            self.feed_forward = ErgoMoE(config, layer_id, add_prefix("feed_forward", prefix))
        self.post_ffn_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_ffn_residual = ErgoResidual(config.hidden_size)

    def forward(
        self,
        residual,
        attention_input,
        positions,
        forward_batch,
        next_norm,
        token_sharded=False,
    ):
        if token_sharded:
            token_group = _attention_token_group()
            sizes = _token_sizes(
                positions.shape[0], int(token_group.world_size)
            )
            attention_input = _gather_token_rows(
                attention_input, sizes, token_group
            )
        with _profile_region("ergo_attention"):
            attention_output = self.attention(
                attention_input,
                positions,
                forward_batch,
                token_sharded=token_sharded,
            )
        with _profile_region("ergo_attention_residual"):
            attention_branch = self.post_attention_norm(attention_output)
            residual = self.post_attention_residual(attention_branch, residual)
        with _profile_region("ergo_ffn"):
            ffn_input = self.ffn_norm(residual).to(attention_input.dtype)
            if isinstance(self.feed_forward, ErgoMoE):
                ffn_output = self.feed_forward(
                    ffn_input,
                    forward_batch=forward_batch,
                    token_sharded=token_sharded,
                    positions=positions,
                )
            elif token_sharded:
                ffn_output = _token_sharded_mlp(
                    self.feed_forward, ffn_input, sizes, token_group
                )
            else:
                ffn_output = self.feed_forward(ffn_input)
            ffn_branch = self.post_ffn_norm(ffn_output)
            residual = self.post_ffn_residual(ffn_branch, residual)
        return residual, next_norm(residual).to(attention_input.dtype)


class ErgoModel(nn.Module):
    def __init__(self, config: ErgoConfig, prefix: str = "") -> None:
        super().__init__()
        self.compute_dtype = torch.get_default_dtype()
        from sglang.srt.runtime_context import get_parallel

        self.tok_embeddings = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=add_prefix("tok_embeddings", prefix),
            use_attn_tp_group=get_parallel().attn_dp_enabled,
            direct_all_reduce=True,
        )
        self.layers = nn.ModuleList(
            ErgoBlock(config, layer_id, add_prefix(f"layers.{layer_id}", prefix))
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.layers_to_capture: list[int] = []

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        residual = (
            self.tok_embeddings(input_ids)
            if input_embeds is None
            else input_embeds
        ).float()
        total_tokens = residual.shape[0]
        token_sharded = _use_token_sharded_prefill(forward_batch)
        token_group = None
        sizes = None
        if token_sharded:
            token_group = _attention_token_group()
            global_tokens = _global_token_count(forward_batch, total_tokens)
            if global_tokens < int(token_group.world_size):
                token_sharded = False
        if token_sharded:
            sizes = _token_sizes(total_tokens, int(token_group.world_size))
            residual = _shard_token_rows(
                residual, sizes, int(token_group.rank_in_group)
            )
        hidden = self.layers[0].attention_norm(residual).to(self.compute_dtype)
        aux_hidden_states = AuxHiddenStateList()
        for index, layer in enumerate(self.layers):
            next_norm = (
                self.layers[index + 1].attention_norm
                if index + 1 < len(self.layers)
                else self.norm
            )
            with _profile_region(f"ergo_layer_{index}"):
                residual, hidden = layer(
                    residual,
                    hidden,
                    positions,
                    forward_batch,
                    next_norm,
                    token_sharded=token_sharded,
                )
            if index in self.layers_to_capture:
                # DSpark consumes the residual stream after the selected
                # layers (HF-style hidden states), not the next layer's
                # normalized input. The draft fc is BF16.
                captured = residual
                if token_sharded:
                    captured = _gather_token_rows(captured, sizes, token_group)
                aux_hidden_states.capture(captured.to(self.compute_dtype))
        if token_sharded:
            hidden = _gather_token_rows(hidden, sizes, token_group)
        if self.layers_to_capture:
            return hidden, aux_hidden_states
        return hidden


class ErgoForCausalLM(nn.Module):
    def __init__(self, config: ErgoConfig, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.config = config
        self.model = ErgoModel(config, add_prefix("model", prefix))
        from sglang.srt.runtime_context import get_parallel

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False

    def set_dspark_layers_to_capture(self, layer_ids: list[int]) -> None:
        if layer_ids is None:
            raise ValueError("DSPARK requires explicit target layer ids.")
        ids = sorted({int(layer_id) for layer_id in layer_ids})
        if not ids:
            raise ValueError("DSPARK requires at least one target layer id.")
        if ids[0] < 0 or ids[-1] >= self.config.num_hidden_layers:
            raise ValueError(
                f"DSPARK target layer ids {ids} are outside "
                f"[0, {self.config.num_hidden_layers})."
            )
        self.model.layers_to_capture = ids
        self.capture_aux_hidden_states = True

    def prepare_for_graph_replay(self, forward_batch: ForwardBatch) -> None:
        """Prepare the shared DeepEP low-latency capacity outside graphs."""
        if forward_batch is None:
            return
        mode = (
            getattr(forward_batch, "moe_global_forward_mode", None)
            or forward_batch.forward_mode
        )
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        if parallel.attn_dp_size > 1:
            token_world = int(parallel.attn_tp_size)
        else:
            token_world = int(parallel.moe_ep_size)
        local_tokens = (
            forward_batch.input_ids.shape[0]
            if forward_batch.input_ids is not None
            else forward_batch.positions.shape[0]
        )
        global_tokens = _global_token_count(forward_batch, local_tokens)
        if mode.is_target_verify():
            if os.environ.get("SGLANG_ERGO_TARGET_VERIFY_DECODE", "0") != "1":
                capacity = int(
                    os.environ.get("SGLANG_ERGO_DEEPEP_PREFILL_MAX_TOKENS", "128")
                )
            else:
                from sglang.srt.models.ergo_deepep import (
                    verify_low_latency_capacity,
                )

                capacity = verify_low_latency_capacity(
                    global_tokens, token_world
                )
        elif mode.is_decode():
            capacity = (
                max(1, (global_tokens + token_world - 1) // token_world)
                if parallel.attn_dp_size > 1
                else 1
            )
        else:
            return
        if not hasattr(self, "_dispatch_num_experts"):
            self._dispatch_num_experts = None
            for module in self.model.modules():
                if isinstance(module, ErgoMoE):
                    self._dispatch_num_experts = (
                        module.experts.dispatch_num_experts
                    )
                    break
        if self._dispatch_num_experts is None:
            return
        from sglang.srt.models.ergo_deepep import ensure_low_latency_capacity

        ensure_low_latency_capacity(
            capacity, self.config.hidden_size, self._dispatch_num_experts
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = self.model(input_ids, positions, forward_batch, input_embeds)
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden, aux_hidden_states = hidden
        return self.logits_processor(
            input_ids,
            hidden,
            self.lm_head,
            forward_batch,
            aux_hidden_states=aux_hidden_states,
        )

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation

        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=None,
        )

    def get_input_embeddings(self) -> nn.Module:
        return self.model.tok_embeddings

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.tok_embeddings.weight, self.lm_head.weight

    def get_attention_sliding_window_size(self) -> int:
        return self.config.local_attention_window - 1

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        for name, tensor in weights:
            name = name.removeprefix("model.")
            if name.startswith("layers.") and ".feed_forward." in name:
                self._load_moe_weight(name, tensor)
                continue
            target_name = {
                "tok_embeddings.weight": "model.tok_embeddings.weight",
                "norm.weight": "model.norm.weight",
                "output.weight": "lm_head.weight",
            }.get(name, "model." + name)
            if target_name.endswith(".wqkv.weight"):
                module = self.get_submodule(target_name[: -len(".weight")])
                self._load_qkv_weight(module, tensor)
                continue
            self._load_module_or_param(target_name, tensor)
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
            elif isinstance(module, ErgoRoutedExperts):
                module.prepare_experts()
        if os.environ.get("SGLANG_ERGO_EP_BACKEND", "").lower() == "deepep":
            from sglang.srt.runtime_context import get_parallel

            if int(getattr(get_parallel(), "moe_ep_size", 1)) > 1:
                from sglang.srt.models.ergo_deepep import prebuild_normal_buffer

                num_experts = next(
                    module.experts.dispatch_num_experts
                    for module in self.modules()
                    if isinstance(module, ErgoMoE)
                )
                prebuild_normal_buffer(
                    self.config.hidden_size,
                    num_experts=num_experts,
                    max_tokens=int(
                        os.environ.get(
                            "SGLANG_ERGO_DEEPEP_DECODE_MAX_TOKENS", "8"
                        )
                    ),
                )

    @staticmethod
    def _load_qkv_weight(module: nn.Module, tensor: torch.Tensor) -> None:
        head_dim = module.head_size
        q_size = module.total_num_heads * head_dim
        kv_size = module.total_num_kv_heads * head_dim
        for shard_id, shard in zip(
            ("q", "k", "v"), tensor.split([q_size, kv_size, kv_size], dim=0)
        ):
            module.weight_loader(module.weight, shard, shard_id)

    def _load_module_or_param(self, target_name: str, tensor: torch.Tensor) -> None:
        if target_name.endswith(".weight"):
            module = self.get_submodule(target_name[: -len(".weight")])
            loader = getattr(module, "weight_loader", None)
            if loader is not None:
                loader(module.weight, tensor)
            else:
                default_weight_loader(module.weight, tensor)
            return
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        target = params.get(target_name)
        if target is None:
            target = buffers.get(target_name)
        if target is None:
            raise KeyError(f"unmapped Ergo weight: {target_name}")
        if target.shape != tensor.shape:
            raise ValueError(
                f"Ergo {target_name}: {tuple(tensor.shape)} != {tuple(target.shape)}"
            )
        target.data.copy_(tensor)

    def _load_moe_weight(self, name: str, tensor: torch.Tensor) -> None:
        # names: layers.N.feed_forward.<leaf> (official, no `model.` prefix)
        parts = name.split(".")
        layer_id = int(parts[1])
        leaf = ".".join(parts[3:])
        block = self.model.layers[layer_id]
        if isinstance(block.feed_forward, ErgoDense):
            self._load_module_or_param(
                f"model.layers.{layer_id}.feed_forward.{leaf}", tensor
            )
            return
        moe = block.feed_forward
        if leaf in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"):
            local_ids = moe.experts.local_expert_ids.detach().cpu()
            if tensor.shape[0] == moe.experts.num_experts:
                tensor = tensor[local_ids]
            elif tensor.shape[0] != local_ids.numel():
                raise ValueError(
                    f"unexpected expert tensor width {tensor.shape[0]} for "
                    f"{name}; local slots={local_ids.numel()}"
                )
            buffer = getattr(moe.experts, leaf)
            if buffer.numel() == 0:
                buffer = torch.empty_like(tensor, device=moe.gate_kernel.device)
                setattr(moe.experts, leaf, buffer)
            buffer.copy_(tensor)
            return
        if leaf == "expert_output_norm.scale":
            # Replicated on every EP rank; local experts are selected at use.
            moe.experts.expert_output_norm.scale.data.copy_(tensor)
            return
        if leaf == "gate_kernel":
            moe.gate_kernel.data.copy_(tensor.t().to(torch.bfloat16))
            return
        if leaf == "router_bias":
            moe.router_bias.data.copy_(tensor)
            return
        if leaf in ("shared_up_proj", "shared_down_proj"):
            short = leaf[len("shared_"):]
            module = getattr(moe.shared_expert, short)
            module.weight_loader(module.weight, tensor.t())
            return
        if leaf == "shared_expert_output_norm.scale":
            moe.shared_expert_output_norm.scale.data.copy_(tensor)
            return
        raise KeyError(f"unmapped MoE weight: {name}")


EntryClass = ErgoForCausalLM