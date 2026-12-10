# SPDX-License-Identifier: Apache-2.0
"""Ergo model configuration (Amazon-FMR/Ergo).

The defaults mirror the upstream Day-0 config. Real checkpoints override them
through config.json; the non-gated ReLU^2 MoE and hybrid local/global attention
are what distinguish Ergo from a standard GQA MoE.
"""

from transformers import PretrainedConfig

_K = (
    "vocab_size hidden_size num_hidden_layers num_attention_heads "
    "num_key_value_heads head_dim max_position_embeddings rope_theta "
    "rms_norm_eps global_attention_every_n_layers local_attention_window "
    "global_attention_scale intermediate_size num_experts num_experts_per_tok "
    "num_dense_blocks first_dense_intermediate_size moe_intermediate_size "
    "shared_intermediate_size moe_routed_scaling_factor"
).split()
_V = (
    262144,
    8192,
    64,
    64,
    8,
    128,
    1048576,
    1e6,
    1e-12,
    4,
    512,
    None,
    4096,
    256,
    8,
    1,
    32768,
    4096,
    8192,
    2.8284271247461903,
)


class ErgoConfig(PretrainedConfig):
    model_type = "ergo"

    def __init__(self, **kwargs):
        for key, value in zip(_K, _V):
            setattr(self, key, kwargs.pop(key, value))
        super().__init__(**kwargs)