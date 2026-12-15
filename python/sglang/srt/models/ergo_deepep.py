# SPDX-License-Identifier: Apache-2.0
"""DeepEP transport for the Ergo MUSA expert-parallel path.

Prefill uses token-sharded dispatch/combine and decode uses the low-latency
kernels.  Both share one low-latency DeepEP buffer: the MUSA runtime cannot
run the normal internode dispatch path on a ``low_latency_mode=True`` buffer,
and a process cannot initialize two independent NVSHMEM buffer instances.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Callable

import torch

logger = logging.getLogger(__name__)

_BUFFER = None
_BUFFER_LOCK = threading.Lock()
_LL_CAPACITY = None


def _set_default_env() -> None:
    # These are the settings used by the MUSA DeepEP runtime. Keep explicit
    # user values when they are already present.
    os.environ.setdefault("NVSHMEM_IB_DISABLE_DMABUF", "1")
    os.environ.setdefault("NVSHMEM_IB_ENABLE_IBGDA", "1")
    os.environ.setdefault(
        "NVSHMEM_IB_GID_INDEX", os.environ.get("MCCL_IB_GID_INDEX", "3")
    )
    os.environ.setdefault("NVSHMEM_IBGDA_NIC_HANDLER", "gpu")
    os.environ.setdefault("NVSHMEM_DISABLE_P2P", "1")
    os.environ.setdefault("NVSHMEM_DISABLE_MCCL", "1")
    os.environ.setdefault("NVSHMEM_ENABLE_NIC_PE_MAPPING", "1")
    os.environ.setdefault(
        "NVSHMEM_HCA_LIST",
        os.environ.get(
            "MCCL_IB_HCA",
            "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9",
        ),
    )
    os.environ.setdefault("NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE", "gpumem")
    os.environ.setdefault(
        "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME",
        os.environ.get("MCCL_SOCKET_IFNAME", "bond0"),
    )
    os.environ.setdefault("NVSHMEM_REMOTE_TRANSPORT", "ibrc")
    os.environ.setdefault("NVSHMEM_MTML_PATH", "/opt/host-driver")
    os.environ.setdefault("NVSHMEM_PREFIX", "/usr/local/mtshmem")

    if os.environ.get("SGLANG_ERGO_PER_RANK_HCA", "0") == "1":
        # One HCA per local rank spreads DeepEP RDMA over all eight rails.
        # A single global NVSHMEM_HCA_LIST pins every rank to one 400G port.
        hca_by_local_rank = (
            "mlx5_3:1",
            "mlx5_2:1",
            "mlx5_1:1",
            "mlx5_0:1",
            "mlx5_5:1",
            "mlx5_4:1",
            "mlx5_9:1",
            "mlx5_8:1",
        )
        try:
            from sglang.srt.runtime_context import get_parallel

            local_rank = int(get_parallel().tp_rank) % len(hca_by_local_rank)
        except Exception:
            local_rank = int(os.environ.get("LOCAL_RANK", "0")) % len(
                hca_by_local_rank
            )
        os.environ["NVSHMEM_HCA_LIST"] = hca_by_local_rank[local_rank]


def _decode_low_latency_enabled() -> bool:
    return os.environ.get("SGLANG_ERGO_DEEPEP_DECODE", "0") == "1"


def _prefill_max_tokens() -> int:
    return int(os.environ.get("SGLANG_ERGO_DEEPEP_PREFILL_MAX_TOKENS", "128"))


def verify_low_latency_capacity(total_tokens: int, world: int) -> int:
    """Return the low-latency dispatch capacity for one verify batch.

    The default follows the actual per-rank token shard. The old fixed
    capacity-4 floor remains available for A/B diagnosis; single-token decode
    keeps its historical capacity of one in either mode.
    """
    total_tokens = int(total_tokens)
    world = int(world)
    per_rank = max(1, (total_tokens + world - 1) // world)
    fixed = int(os.environ.get("SGLANG_ERGO_VERIFY_FIXED_CAPACITY", "0"))
    if fixed > 0 and total_tokens > world:
        return max(per_rank, fixed)
    return per_rank


def ensure_low_latency_capacity(
    capacity: int,
    hidden_size: int,
    num_experts: int,
) -> None:
    """Switch the shared low-latency buffer to ``capacity`` if needed.

    MUSA DeepEP hangs when a low-latency buffer is switched down to a smaller
    dispatch capacity between calls. The clean must run outside graph
    capture/replay; graph runners call this from their pre-replay load path,
    while eager forwards call it lazily. During capture the capacity has
    already been prepared by the runner's load path.
    """
    global _LL_CAPACITY
    capacity = int(capacity)
    if _LL_CAPACITY == capacity:
        return
    if torch.get_device_module().is_current_stream_capturing():
        return
    buffer = get_normal_buffer(
        hidden_size,
        num_experts=num_experts,
        max_tokens=max(int(capacity), _prefill_max_tokens()),
    )
    buffer.clean_low_latency_buffer(capacity, hidden_size, num_experts)
    _LL_CAPACITY = capacity


def get_normal_buffer(
    hidden_size: int,
    num_experts: int | None = None,
    max_tokens: int = 8,
):
    """Return the process-wide DeepEP buffer.

    Buffer construction is collective over the EP group, so it must be reached
    by every EP rank. The model prebuilds it at the end of weight loading.
    Low-latency mode uses one shared buffer for token-sharded prefill and
    decode; normal mode keeps the legacy normal-dispatch buffer.
    """
    global _BUFFER
    if _BUFFER is not None:
        return _BUFFER
    with _BUFFER_LOCK:
        if _BUFFER is not None:
            return _BUFFER
        _set_default_env()
        from deep_ep import Buffer

        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        group = parallel.moe_ep_group.device_group
        world = int(parallel.moe_ep_size)
        hidden_bytes = int(hidden_size) * 2
        use_low_latency = _decode_low_latency_enabled() and num_experts is not None

        if use_low_latency:
            # Low-latency dispatch is RDMA-only; the NVL IPC allocation is
            # unused. Size the shared buffer for the larger prefill chunk so
            # decode can reuse it as well.
            buffer_tokens = max(int(max_tokens), _prefill_max_tokens())
            num_nvl_bytes = 0
            num_rdma_bytes = max(
                512 << 20,
                int(
                    Buffer.get_low_latency_rdma_size_hint(
                        buffer_tokens, hidden_size, world, num_experts
                    )
                ),
            )
            num_qps_per_rank = num_experts // world
        else:
            num_nvl_bytes = 0
            num_rdma_bytes = 0
            for config in (
                Buffer.get_dispatch_config(world),
                Buffer.get_combine_config(world),
            ):
                num_nvl_bytes = max(
                    num_nvl_bytes,
                    int(config.get_nvl_buffer_size_hint(hidden_bytes, world)),
                )
                num_rdma_bytes = max(
                    num_rdma_bytes,
                    int(config.get_rdma_buffer_size_hint(hidden_bytes, world)),
                )
            num_nvl_bytes = max(num_nvl_bytes, 512 << 20)
            num_rdma_bytes = max(num_rdma_bytes, 512 << 20)
            num_qps_per_rank = 20

        logger.info(
            "Initializing Ergo DeepEP buffer: world=%d hidden=%d "
            "nvl=%d rdma=%d low_latency=%s",
            world,
            hidden_size,
            num_nvl_bytes,
            num_rdma_bytes,
            use_low_latency,
        )
        _BUFFER = Buffer(
            group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=use_low_latency,
            num_qps_per_rank=num_qps_per_rank,
            # S5000 nodes have full MTLink connectivity. Let low-latency
            # dispatch use NVLink/P2P for intra-node peers and RDMA only for
            # inter-node peers.
            allow_nvlink_for_low_latency_mode=use_low_latency,
            use_ace=False,
        )
        if use_low_latency:
            global _LL_CAPACITY
            _LL_CAPACITY = buffer_tokens
        return _BUFFER


def prebuild_normal_buffer(
    hidden_size: int,
    num_experts: int | None = None,
    max_tokens: int = 8,
) -> None:
    # The low-latency buffer is allocated once, so size it for the largest
    # prefill dispatch step we may use later; clean_low_latency_buffer cannot
    # grow an existing allocation.
    step_cap = int(os.environ.get("SGLANG_ERGO_DEEPEP_PREFILL_STEP_CAP", "0"))
    if step_cap > 0:
        max_tokens = max(int(max_tokens), step_cap)
    get_normal_buffer(hidden_size, num_experts=num_experts, max_tokens=max_tokens)


def deepep_normal_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    local_forward: Callable[..., torch.Tensor],
    layer_id: int | None = None,
    tokens_are_sharded: bool = False,
) -> torch.Tensor:
    """Dispatch, evaluate local experts, and combine for one MoE layer."""
    from deep_ep import Buffer

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    world = int(parallel.moe_ep_size)
    buffer = get_normal_buffer(
        hidden_states.shape[-1],
        num_experts=num_experts,
        max_tokens=int(
            os.environ.get("SGLANG_ERGO_DEEPEP_DECODE_MAX_TOKENS", "8")
        ),
    )
    dispatch_config = Buffer.get_dispatch_config(world)
    combine_config = Buffer.get_combine_config(world)

    # In the token-sharded SP path the caller has already reduce-scattered the
    # row-parallel output, so this rank owns exactly the tokens it must source.
    # Otherwise TP replicates the full sequence and we shard it here.
    ep_rank = int(parallel.moe_ep_rank)
    total_tokens = hidden_states.shape[0]
    if tokens_are_sharded:
        dispatch_hidden = hidden_states
        dispatch_ids = topk_ids
        dispatch_weights = topk_weights
    else:
        shard_tokens = (total_tokens + world - 1) // world
        padded_tokens = shard_tokens * world
        if padded_tokens != total_tokens:
            pad = padded_tokens - total_tokens
            hidden_states = torch.cat(
                [
                    hidden_states,
                    hidden_states.new_zeros(pad, hidden_states.shape[-1]),
                ],
                dim=0,
            )
            topk_ids = torch.cat(
                [topk_ids, topk_ids.new_zeros(pad, topk_ids.shape[-1])], dim=0
            )
            topk_weights = torch.cat(
                [topk_weights, topk_weights.new_zeros(pad, topk_weights.shape[-1])],
                dim=0,
            )
        token_start = ep_rank * shard_tokens
        token_end = token_start + shard_tokens
        dispatch_hidden = hidden_states[token_start:token_end]
        dispatch_ids = topk_ids[token_start:token_end]
        dispatch_weights = topk_weights[token_start:token_end]

    topk_ids64 = dispatch_ids.to(torch.int64)
    topk_weights32 = dispatch_weights.to(torch.float32)
    previous_event = Buffer.capture()
    (
        num_tokens_per_rank,
        num_tokens_per_rdma_rank,
        num_tokens_per_expert,
        is_token_in_rank,
        layout_event,
    ) = buffer.get_dispatch_layout(
        topk_ids64,
        num_experts,
        previous_event=previous_event,
        async_finish=True,
        allocate_on_comm_stream=True,
    )

    recv_x, recv_ids, recv_weights, _, handle, dispatch_event = buffer.dispatch(
        dispatch_hidden.to(torch.bfloat16),
        topk_idx=topk_ids64,
        topk_weights=topk_weights32,
        num_tokens_per_rank=num_tokens_per_rank,
        num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
        is_token_in_rank=is_token_in_rank,
        num_tokens_per_expert=num_tokens_per_expert,
        config=dispatch_config,
        previous_event=layout_event,
        async_finish=True,
        allocate_on_comm_stream=True,
    )
    # SGLang runs model code on its own current stream. DeepEP's async
    # completion event must be waited on that stream before W4A8 consumes the
    # received buffers.
    dispatch_event.current_stream_wait()
    local_out = local_forward(
        recv_x,
        recv_ids.to(torch.int32),
        recv_weights.float(),
        output_dtype=torch.bfloat16,
    )
    combine_previous_event = Buffer.capture()
    combined, _, combine_event = buffer.combine(
        local_out.to(torch.bfloat16),
        handle,
        config=combine_config,
        previous_event=combine_previous_event,
        async_finish=True,
        allocate_on_comm_stream=True,
    )
    combine_event.current_stream_wait()
    if tokens_are_sharded:
        # The caller keeps the sequence sharded across the SP/EP ranks.
        routed = combined
    else:
        # Each rank now owns the combined result for its token shard. Restore
        # the replicated TP hidden state with an all-gather.
        gathered = torch.empty(
            (world * combined.shape[0],) + combined.shape[1:],
            dtype=combined.dtype,
            device=combined.device,
        )
        torch.distributed.all_gather_into_tensor(
            gathered, combined.contiguous(), group=parallel.moe_ep_group.device_group
        )
        routed = gathered[:total_tokens]
    return routed.float()


def deepep_low_latency_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    local_packed_forward,
    max_tokens: int,
    min_capacity: int = 1,
    token_group=None,
    real_tokens: int | None = None,
) -> torch.Tensor:
    """Dispatch/combine one decode step with DeepEP low-latency kernels.

    Tokens are sharded across ``token_group`` (the full EP group without DP
    attention, or the local attention-TP group with it), dispatched to the
    experts over the EP group, combined back to their source rank, and
    all-gathered inside ``token_group``. Under DP attention this keeps each
    replica's tokens local instead of mixing the four DP sequences.
    """
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    world = int(parallel.moe_ep_size)
    if token_group is None:
        token_group = parallel.moe_ep_group
    token_world = int(token_group.world_size)
    token_rank = int(token_group.rank_in_group)
    buffer = get_normal_buffer(
        hidden_states.shape[-1],
        num_experts=num_experts,
        max_tokens=max_tokens,
    )
    total_tokens = int(hidden_states.shape[0])
    if total_tokens == 0 and (
        int(min_capacity) <= 0 or token_world == world
    ):
        # Without DP every rank sees the same (empty) batch, so there is no
        # peer waiting on this rank. A DP rank may instead be the only idle
        # replica and must still join the EP collectives.
        return hidden_states.float()
    per_rank = max(1, (total_tokens + token_world - 1) // token_world)
    # MUSA DeepEP cannot safely switch a low-latency buffer down to a smaller
    # dispatch capacity between calls (the next dispatch hangs). The caller
    # supplies a capacity that is uniform across the whole EP group.
    capacity = max(per_rank, int(min_capacity), 1)
    ensure_low_latency_capacity(
        capacity, hidden_states.shape[-1], num_experts
    )
    padded_tokens = capacity * token_world
    if padded_tokens != total_tokens:
        pad = padded_tokens - total_tokens
        hidden_states = torch.cat(
            [
                hidden_states,
                hidden_states.new_zeros(pad, hidden_states.shape[-1]),
            ],
            dim=0,
        )
        topk_ids = torch.cat(
            [
                topk_ids,
                topk_ids.new_full((pad, topk_ids.shape[-1]), -1),
            ],
            dim=0,
        )
        topk_weights = torch.cat(
            [
                topk_weights,
                topk_weights.new_zeros(pad, topk_weights.shape[-1]),
            ],
            dim=0,
        )
    start = token_rank * capacity
    end = start + capacity
    local_hidden = hidden_states[start:end].to(torch.bfloat16)
    local_ids = topk_ids[start:end].to(torch.int64)
    local_weights = topk_weights[start:end].float()
    # Rows beyond the real DP-local batch are scheduler padding. They must
    # not reach DeepEP as an all -1 route set: MUSA combine waits on flags
    # that such a route never updates. Give each padding row one zero-weight
    # real route and zero its hidden state so it cannot perturb expert output.
    if real_tokens is None:
        real_tokens = total_tokens
    local_real = max(0, min(capacity, int(real_tokens) - start))
    if local_real < capacity:
        local_hidden[local_real:] = 0
        local_ids[local_real:] = -1
        local_weights[local_real:] = 0
        local_ids[local_real, 0] = 0
    # A token-group rank can also own an entirely empty slice when the
    # DP-local batch is smaller than the token group.
    if token_rank * capacity >= total_tokens:
        local_ids[0, 0] = 0
    packed, packed_count, handle, _, _ = buffer.low_latency_dispatch(
        local_hidden,
        local_ids,
        capacity,
        num_experts,
        use_fp8=False,
        async_finish=False,
        return_recv_hook=False,
    )
    local_out = local_packed_forward(
        packed,
        packed_count,
        max_routes=capacity * local_ids.shape[1] * world,
    )
    combined, _, _ = buffer.low_latency_combine(
        local_out,
        local_ids,
        local_weights,
        handle,
        async_finish=False,
        return_recv_hook=False,
    )
    gathered = torch.empty(
        (token_world * combined.shape[0],) + combined.shape[1:],
        dtype=combined.dtype,
        device=combined.device,
    )
    torch.distributed.all_gather_into_tensor(
        gathered, combined.contiguous(), group=token_group.device_group
    )
    return gathered[:total_tokens].float()


def deepep_low_latency_prefill_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    local_packed_forward,
    max_tokens: int,
    max_tokens_per_rank: int | None = None,
    token_group=None,
    tokens_are_sharded: bool = False,
    gather_output: bool = False,
) -> torch.Tensor:
    """Token-sharded prefill through the low-latency DeepEP buffer.

    The MUSA runtime cannot execute normal internode dispatch on a
    ``low_latency_mode=True`` buffer, so prefill uses the same low-latency
    dispatch/combine kernels as decode. A prefill chunk is split into
    fixed-capacity pieces; all EP ranks must pass the same
    ``max_tokens_per_rank`` so they execute the same number of collectives.

    Under DP attention, ``token_group`` is the local attn-TP group. Ranks
    that already own a token shard pass ``tokens_are_sharded=True`` and keep
    the sharded output. A decode/idle DP rank joining a global prefill still
    holds its full local batch, so it is sharded here and restored with one
    group all-gather when ``gather_output=True``.
    """
    from sglang.srt.runtime_context import get_parallel

    world = int(get_parallel().moe_ep_size)
    buffer = get_normal_buffer(
        hidden_states.shape[-1],
        num_experts=num_experts,
        max_tokens=max_tokens,
    )
    local_tokens = int(hidden_states.shape[0])
    token_world = int(token_group.world_size) if token_group is not None else 1
    token_rank = (
        int(token_group.rank_in_group) if token_group is not None else 0
    )
    if token_group is not None and not tokens_are_sharded:
        base, remainder = divmod(local_tokens, token_world)
        shard_sizes = [
            base + (1 if rank < remainder else 0)
            for rank in range(token_world)
        ]
        local_shard_tokens = shard_sizes[token_rank]
        shard_start = sum(shard_sizes[:token_rank])
        dispatch_hidden = hidden_states[
            shard_start : shard_start + local_shard_tokens
        ]
        dispatch_ids = topk_ids[
            shard_start : shard_start + local_shard_tokens
        ]
        dispatch_weights = topk_weights[
            shard_start : shard_start + local_shard_tokens
        ]
    else:
        shard_sizes = None
        local_shard_tokens = local_tokens
        dispatch_hidden = hidden_states
        dispatch_ids = topk_ids
        dispatch_weights = topk_weights

    if token_group is None:
        shard_capacity = max(
            local_tokens,
            int(max_tokens_per_rank or 0),
            int(max_tokens),
        )
    else:
        # max_tokens_per_rank is derived from the DP-wide maximum, so every
        # EP rank executes the same number of dispatch/combine pairs.
        shard_capacity = max(
            int(max_tokens_per_rank or 0),
            int(max_tokens),
        )
    ensure_low_latency_capacity(
        int(max_tokens), hidden_states.shape[-1], num_experts
    )
    outputs = []
    for start in range(0, shard_capacity, max_tokens):
        end = min(start + max_tokens, shard_capacity)
        valid = max(0, min(end, local_shard_tokens) - start)
        chunk_hidden = dispatch_hidden[start : min(end, local_shard_tokens)]
        chunk_ids = dispatch_ids[start : min(end, local_shard_tokens)].to(
            torch.int64
        )
        chunk_weights = dispatch_weights[
            start : min(end, local_shard_tokens)
        ].float()
        if valid < max_tokens:
            pad = max_tokens - valid
            chunk_hidden = torch.cat(
                [
                    chunk_hidden,
                    chunk_hidden.new_zeros(pad, chunk_hidden.shape[-1]),
                ],
                dim=0,
            )
            chunk_ids = torch.cat(
                [
                    chunk_ids,
                    chunk_ids.new_full((pad, chunk_ids.shape[-1]), -1),
                ],
                dim=0,
            )
            chunk_weights = torch.cat(
                [
                    chunk_weights,
                    chunk_weights.new_zeros(pad, chunk_weights.shape[-1]),
                ],
                dim=0,
            )
            if valid == 0:
                # An all -1 route set leaves DeepEP's combine flags
                # untouched on MUSA. Give an empty shard one zero-weight
                # real route so dispatch/combine still rendezvous.
                chunk_ids[0, 0] = 0
        packed, packed_count, handle, _, _ = buffer.low_latency_dispatch(
            chunk_hidden.to(torch.bfloat16),
            chunk_ids,
            max_tokens,
            num_experts,
            use_fp8=False,
            async_finish=False,
            return_recv_hook=False,
        )
        local_out = local_packed_forward(
            packed,
            packed_count,
            max_routes=max_tokens * chunk_ids.shape[1] * world,
        )
        combined, _, _ = buffer.low_latency_combine(
            local_out,
            chunk_ids,
            chunk_weights,
            handle,
            async_finish=False,
            return_recv_hook=False,
        )
        if valid:
            outputs.append(combined[:valid])
    if outputs:
        local_output = torch.cat(outputs, dim=0).float()
    else:
        local_output = torch.empty(
            (0, hidden_states.shape[-1]),
            dtype=torch.float32,
            device=hidden_states.device,
        )
    if token_group is not None and not tokens_are_sharded and gather_output:
        # The LL loop above must use the DP-wide prefill capacity, but the
        # output gather only carries this DP replica's real tokens. Using
        # shard_capacity here would all-gather the whole prefill window (many
        # GiB for long contexts) on decode/idle ranks.
        gather_capacity = max(shard_sizes)
        if gather_capacity == 0:
            return local_output
        padded = local_output.new_zeros(
            (gather_capacity,) + local_output.shape[1:]
        )
        padded[: local_output.shape[0]].copy_(local_output)
        gathered = torch.empty(
            (token_world * gather_capacity,) + padded.shape[1:],
            dtype=padded.dtype,
            device=padded.device,
        )
        torch.distributed.all_gather_into_tensor(
            gathered, padded.contiguous(), group=token_group.device_group
        )
        chunks = gathered.split(gather_capacity, dim=0)
        return torch.cat(
            [
                chunks[rank][: shard_sizes[rank]]
                for rank in range(token_world)
            ],
            dim=0,
        ).float()
    return local_output
