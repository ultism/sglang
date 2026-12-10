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

import os
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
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


def _bf16(value: torch.Tensor) -> torch.Tensor:
    return value.to(torch.bfloat16).float()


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
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        return x.float() * torch.rsqrt(variance + self.eps) * self.weight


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
        sigmoid = torch.sigmoid(self.scale.data)
        self.branch_coefficient.copy_(sigmoid)
        self.residual_coefficient.copy_(torch.sqrt(1.0 - sigmoid * sigmoid))

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return (
            self.branch_coefficient * branch.float()
            + self.residual_coefficient * residual.float()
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

    def forward(self, hidden_states, positions, forward_batch):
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
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.up(x)
        return self.down(torch.relu(up.float()).pow(2).to(up.dtype))[0]


class ErgoSharedExpert(nn.Module):
    def __init__(self, config: ErgoConfig, prefix: str) -> None:
        super().__init__()
        self.up_proj = ColumnParallelLinear(
            config.hidden_size,
            config.shared_intermediate_size,
            bias=False,
            prefix=add_prefix("shared_up_proj", prefix),
            parallel_group="attn_tp",
        )
        self.down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("shared_down_proj", prefix),
            parallel_group="attn_tp",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _ = self.up_proj(x)
        down, _ = self.down_proj(torch.relu(up.float()).pow(2).to(up.dtype))
        return down


def _dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Reference MXFP4 -> BF16 dequantization for tiny test configs only."""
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
    return values.reshape(e, n, k).to(torch.bfloat16)


class ErgoRoutedExperts(nn.Module):
    """MXFP4 routed experts.

    The reference backend keeps packed weights and dequantizes on demand for
    tiny tests. The w4a8 backend is the production MUSA path and must not be
    exercised with the reference implementation.
    """

    def __init__(self, config: ErgoConfig, backend: str) -> None:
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
        self.local_expert_start = self.ep_rank * (
            config.num_experts // max(1, self.ep_size)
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
        self.register_buffer(
            "expert_norm_scale",
            torch.empty(config.num_experts, config.hidden_size, dtype=torch.float32),
            persistent=True,
        )
        self._reference_weights: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def prepare_experts(self) -> None:
        if self.backend == "w4a8":
            if self.up_proj_scale.dtype == torch.uint8:
                self.up_proj_scale = _ue8m0_to_float(self.up_proj_scale)
            if self.down_proj_scale.dtype == torch.uint8:
                self.down_proj_scale = _ue8m0_to_float(self.down_proj_scale)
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
        self.expert_norm_scale = norm_scale
        if self.backend == "reference":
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        local_ids = topk_ids - self.local_expert_start
        valid = (local_ids >= 0) & (local_ids < self.up_proj.shape[0])
        local_ids = torch.where(
            valid, local_ids, torch.full_like(local_ids, -1)
        )
        if self.backend == "w4a8":
            from sglang.kernels.ergo_musa_layout import w4a8_expert_forward

            return w4a8_expert_forward(
                hidden_states,
                local_ids.to(torch.int32),
                topk_weights.float(),
                self.up_proj,
                self.up_proj_scale,
                self.down_proj,
                self.down_proj_scale,
                self.expert_norm_scale,
                eps=1e-12,
            )
        if self.backend != "reference":
            raise ValueError(f"unknown Ergo expert backend: {self.backend}")
        tokens, hidden = hidden_states.shape
        output = torch.zeros(tokens, hidden, dtype=torch.float32,
                             device=hidden_states.device)
        for token in range(tokens):
            for slot in range(topk_ids.shape[1]):
                expert = int(topk_ids[token, slot])
                if expert < 0 or expert >= self.up_proj.shape[0]:
                    continue
                w13, w2 = self._reference_weights[expert]
                up = torch.relu(hidden_states[token].float() @ w13.t())
                down = (up * up) @ w2.t()
                scale = self.expert_norm_scale[expert].float()
                normed = down * torch.rsqrt(
                    down.pow(2).mean() + 1e-12
                ) * scale
                output[token] += _bf16(normed) * topk_weights[token, slot].float()
        return _bf16(output)


class ErgoMoE(nn.Module):
    def __init__(self, config: ErgoConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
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
            config, os.environ.get("SGLANG_ERGO_EXPERT_BACKEND", "w4a8")
        )
        self.shared_expert = ErgoSharedExpert(config, add_prefix("shared", prefix))
        self.shared_expert_output_norm = ErgoRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = torch.matmul(
            hidden_states.float(), self.gate_kernel.float().t()
        )
        topk = self.topk_router(hidden_states, logits)
        routed = self.experts(hidden_states, topk.topk_ids, topk.topk_weights)
        shared = self.shared_expert_output_norm(self.shared_expert(hidden_states))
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

    def forward(self, residual, attention_input, positions, forward_batch, next_norm):
        attention_output = self.attention(attention_input, positions, forward_batch)
        residual = self.post_attention_residual(attention_output, residual)
        ffn_input = self.ffn_norm(residual).to(attention_input.dtype)
        ffn_output = self.feed_forward(ffn_input)
        residual = self.post_ffn_residual(ffn_output, residual)
        return residual, next_norm(residual).to(attention_input.dtype)


class ErgoModel(nn.Module):
    def __init__(self, config: ErgoConfig, prefix: str = "") -> None:
        super().__init__()
        self.compute_dtype = torch.get_default_dtype()
        self.tok_embeddings = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=add_prefix("tok_embeddings", prefix),
        )
        self.layers = nn.ModuleList(
            ErgoBlock(config, layer_id, add_prefix(f"layers.{layer_id}", prefix))
            for layer_id in range(config.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        residual = (
            self.tok_embeddings(input_ids)
            if input_embeds is None
            else input_embeds
        ).float()
        hidden = self.layers[0].attention_norm(residual).to(self.compute_dtype)
        for index, layer in enumerate(self.layers):
            next_norm = (
                self.layers[index + 1].attention_norm
                if index + 1 < len(self.layers)
                else self.norm
            )
            residual, hidden = layer(
                residual, hidden, positions, forward_batch, next_norm
            )
        return hidden


class ErgoForCausalLM(nn.Module):
    def __init__(self, config: ErgoConfig, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.config = config
        self.model = ErgoModel(config, add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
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
            target = params.get(target_name)
            if target is None:
                target = buffers.get(target_name)
            if target is None:
                raise KeyError(f"unmapped Ergo weight: {name} -> {target_name}")
            loader = getattr(target, "weight_loader", default_weight_loader)
            loader(target, tensor)
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
            elif isinstance(module, ErgoRoutedExperts):
                module.prepare_experts()

    def _load_moe_weight(self, name: str, tensor: torch.Tensor) -> None:
        # names: layers.N.feed_forward.<leaf> (official, no `model.` prefix)
        parts = name.split(".")
        layer_id = int(parts[1])
        leaf = ".".join(parts[3:])
        block = self.model.layers[layer_id]
        if isinstance(block.feed_forward, ErgoDense):
            target_name = f"model.layers.{layer_id}.feed_forward.{leaf}"
            params = dict(self.named_parameters())
            target = params[target_name]
            loader = getattr(target, "weight_loader", default_weight_loader)
            loader(target, tensor)
            return
        moe = block.feed_forward
        routed = {
            "up_proj": "up_proj",
            "up_proj_scale": "up_proj_scale",
            "down_proj": "down_proj",
            "down_proj_scale": "down_proj_scale",
            "expert_output_norm.scale": "expert_norm_scale",
        }
        if leaf in routed:
            if leaf in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale",
                        "expert_output_norm.scale"):
                experts_per_rank = moe.experts.up_proj.shape[0] if moe.experts.up_proj.numel() else (
                    tensor.shape[0] // max(1, moe.experts.ep_size)
                )
                start = moe.experts.ep_rank * experts_per_rank
                tensor = tensor[start:start + experts_per_rank]
            buffer = getattr(moe.experts, routed[leaf])
            if buffer.numel() == 0:
                setattr(moe.experts, routed[leaf], tensor)
            else:
                buffer.copy_(tensor)
            return
        if leaf == "gate_kernel":
            moe.gate_kernel.data.copy_(tensor)
            return
        if leaf == "router_bias":
            moe.router_bias.data.copy_(tensor)
            return
        if leaf in ("shared_up_proj", "shared_down_proj"):
            short = leaf[len("shared_"):]
            target_name = (
                f"model.layers.{layer_id}.feed_forward.shared_expert.{short}"
            )
            params = dict(self.named_parameters())
            target = params[target_name]
            loader = getattr(target, "weight_loader", default_weight_loader)
            loader(target, tensor)
            return
        if leaf == "shared_expert_output_norm.scale":
            moe.shared_expert_output_norm.weight.data.copy_(tensor)
            return
        raise KeyError(f"unmapped MoE weight: {name}")


EntryClass = ErgoForCausalLM