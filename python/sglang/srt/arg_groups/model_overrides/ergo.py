# SPDX-License-Identifier: Apache-2.0
"""Config-time declarations for Amazon Ergo."""

from sglang.srt.arg_groups.model_override_base import (
    register_dspark_dp_a2a_backends,
)

# The MUSA integration drives DeepEP through its own token-sharded A2A path.
# DSpark's dense draft follows the target's attention-TP layout under DP.
register_dspark_dp_a2a_backends(
    "ErgoForCausalLM", ("none", "deepep", "megamoe")
)