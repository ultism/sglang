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
import time
from typing import Callable

import torch

logger = logging.getLogger(__name__)

_BUFFER = None
_BUFFER_LOCK = threading.Lock()
_CALL_COUNT = 0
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


def _decode_low_latency_enabled() -> bool:
    return os.environ.get("SGLANG_ERGO_DEEPEP_DECODE", "0") == "1"


def _decode_max_tokens() -> int:
    return int(os.environ.get("SGLANG_ERGO_DEEPEP_DECODE_MAX_TOKENS", "8"))


def _prefill_max_tokens() -> int:
    return int(os.environ.get("SGLANG_ERGO_DEEPEP_PREFILL_MAX_TOKENS", "128"))


def verify_low_latency_capacity(total_tokens: int, world: int) -> int:
    """Return the low-latency dispatch capacity for one verify batch.

    The default follows the actual per-rank token shard.  The old fixed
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
    dispatch capacity between calls.  The clean must run outside graph
    capture/replay; graph runners call this from their pre-replay load path,
    while eager forwards call it lazily.  During capture the capacity has
    already been prepared by the runner's load path.
    """
    global _LL_CAPACITY
    capacity = int(capacity)
    if _LL_CAPACITY == capacity:
        return
    if torch.get_device_module().is_current_stream_capturing():
        # The graph runner prepares capacity before entering capture.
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
            # unused.  Size the shared buffer for the larger prefill chunk
            # so decode (normally 8 tokens) can reuse it as well.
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
            # The normal path uses num_sms QPs per rank. Keep a little headroom
            # over the hint so the same buffer also covers the largest prefill
            # chunk used by the server.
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
            # S5000 nodes have full MTLink connectivity.  Let low-latency
            # dispatch use NVLink/P2P for intra-node peers and RDMA only for
            # inter-node peers; forcing every rank through RDMA adds ~0.55 ms
            # per MoE layer on the 16-rank decode path.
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

    global _CALL_COUNT
    _CALL_COUNT += 1
    call_id = _CALL_COUNT
    debug = os.environ.get("SGLANG_ERGO_DEBUG_DEEPEP") == "1"
    if debug:
        print(
            "ERGO_DEEPEP_BEGIN",
            f"rank={int(os.environ.get('RANK', -1))} call={call_id} "
            f"tokens={hidden_states.shape[0]} topk={topk_ids.shape[1]} "
            f"t={time.time():.3f}",
            flush=True,
        )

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
    # Join the communication stream to the current (possibly capturing)
    # stream before any async DeepEP work.  Without this, graph capture sees
    # unjoined work on DeepEP's private communication stream.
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
    if debug:
        print(
            "ERGO_DEEPEP_LAYOUT",
            f"rank={int(os.environ.get('RANK', -1))} call={call_id} "
            f"per_rank={num_tokens_per_rank.cpu().tolist()} "
            f"per_rdma={num_tokens_per_rdma_rank.cpu().tolist()} "
            f"t={time.time():.3f}",
            flush=True,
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
    if debug:
        print(
            "ERGO_DEEPEP_DISPATCHED",
            f"rank={int(os.environ.get('RANK', -1))} call={call_id} "
            f"recv={tuple(recv_x.shape)} t={time.time():.3f}",
            flush=True,
        )
    if os.environ.get("SGLANG_ERGO_DEBUG_DEEPEP") == "1":
        print(
            "ERGO_DEEPEP_SHAPE",
            f"rank={parallel.moe_ep_rank} hidden_states={tuple(hidden_states.shape)} "
            f"topk_ids={tuple(topk_ids.shape)} recv_x={tuple(recv_x.shape)} "
            f"recv_ids={tuple(recv_ids.shape)} recv_weights={tuple(recv_weights.shape)} "
            f"recv_device={recv_x.device} current={torch.musa.current_device()}",
            flush=True,
        )
    dump_dir = os.environ.get("SGLANG_ERGO_DUMP_MOE_DIR")
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        rank = int(parallel.moe_ep_rank)
        payload = {
            "layer_id": layer_id,
            "rank": rank,
            "topk_ids": topk_ids.detach().cpu(),
            "topk_weights": topk_weights.detach().cpu(),
            "num_tokens_per_rank": num_tokens_per_rank.detach().cpu(),
            "num_tokens_per_expert": num_tokens_per_expert.detach().cpu(),
            "recv_x": recv_x.detach().cpu(),
            "recv_ids": recv_ids.detach().cpu(),
            "recv_weights": recv_weights.detach().cpu(),
        }
        hidden_rank = int(os.environ.get("SGLANG_ERGO_DUMP_MOE_HIDDEN_RANK", "0"))
        if rank == hidden_rank:
            payload["hidden_states"] = hidden_states.detach().cpu()
        torch.save(
            payload,
            os.path.join(dump_dir, f"layer{layer_id}_rank{rank}.pt"),
        )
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
        routed = parallel.moe_ep_group.all_gather(combined, dim=0)[:total_tokens]
    if debug:
        print(
            "ERGO_DEEPEP_COMBINED",
            f"rank={int(os.environ.get('RANK', -1))} call={call_id} "
            f"t={time.time():.3f}",
            flush=True,
        )
    return routed.float()


def deepep_low_latency_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    local_packed_forward,
    max_tokens: int,
    min_capacity: int = 1,
) -> torch.Tensor:
    """Dispatch/combine one decode step with DeepEP low-latency kernels.

    Decode tokens are sharded across EP ranks instead of being replicated to
    every rank.  Each rank sources at most ``ceil(tokens / world)`` tokens,
    which removes the 16x duplicate expert evaluation of the replicated
    formulation.  The combined token shards are all-gathered so every TP rank
    still returns the full batch hidden state.
    """
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    world = int(parallel.moe_ep_size)
    rank = int(parallel.moe_ep_rank)
    buffer = get_normal_buffer(
        hidden_states.shape[-1],
        num_experts=num_experts,
        max_tokens=max_tokens,
    )
    total_tokens = int(hidden_states.shape[0])
    if total_tokens == 0:
        return hidden_states.float()
    per_rank = max(1, (total_tokens + world - 1) // world)
    # MUSA DeepEP cannot safely switch a low-latency buffer down to a smaller
    # dispatch capacity between calls (the next dispatch hangs).  Callers that
    # change batch sizes pass a fixed floor so all verify graphs share one
    # capacity; normal decode keeps its historical capacity of 1.
    capacity = max(per_rank, int(min_capacity))
    ensure_low_latency_capacity(
        capacity, hidden_states.shape[-1], num_experts
    )
    padded_tokens = per_rank * world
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
    start = rank * per_rank
    end = start + per_rank
    local_hidden = hidden_states[start:end].to(torch.bfloat16)
    local_ids = topk_ids[start:end].to(torch.int64)
    local_weights = topk_weights[start:end].float()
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
        max_routes=per_rank * local_ids.shape[1] * world,
    )
    combined, _, _ = buffer.low_latency_combine(
        local_out,
        local_ids,
        local_weights,
        handle,
        async_finish=False,
        return_recv_hook=False,
    )
    gathered = parallel.moe_ep_group.all_gather(combined, dim=0)
    return gathered[:total_tokens].float()


def deepep_low_latency_prefill_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    local_packed_forward,
    max_tokens: int,
    max_tokens_per_rank: int | None = None,
) -> torch.Tensor:
    """Token-sharded prefill through the low-latency DeepEP buffer.

    The MUSA runtime cannot execute normal internode dispatch on a
    ``low_latency_mode=True`` buffer, so prefill uses the same low-latency
    dispatch/combine kernels as decode.  A prefill chunk is split into
    fixed-capacity pieces; all EP ranks must pass the same
    ``max_tokens_per_rank`` so they execute the same number of collectives.
    """
    from sglang.srt.runtime_context import get_parallel

    world = int(get_parallel().moe_ep_size)
    buffer = get_normal_buffer(
        hidden_states.shape[-1],
        num_experts=num_experts,
        max_tokens=max_tokens,
    )
    local_tokens = int(hidden_states.shape[0])
    shard_capacity = max(
        local_tokens,
        int(max_tokens_per_rank or 0),
        int(max_tokens),
    )
    ensure_low_latency_capacity(
        int(max_tokens), hidden_states.shape[-1], num_experts
    )
    outputs = []
    for start in range(0, shard_capacity, max_tokens):
        end = min(start + max_tokens, shard_capacity)
        valid = max(0, min(end, local_tokens) - start)
        chunk_hidden = hidden_states[start:min(end, local_tokens)]
        chunk_ids = topk_ids[start:min(end, local_tokens)].to(torch.int64)
        chunk_weights = topk_weights[start:min(end, local_tokens)].float()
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
    if not outputs:
        return hidden_states.float()
    return torch.cat(outputs, dim=0).float()
