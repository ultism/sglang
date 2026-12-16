#!/usr/bin/env python3
"""Repack Amazon Ergo MXFP4 routed-expert weights for the MUSA W4A8 kernel.

The official checkpoint already stores routed experts as MXFP4:

* ``up_proj`` / ``down_proj``: uint8 ``[E, N, K/2]``, element 2j in the low
  nibble and 2j+1 in the high nibble.
* ``*_scale``: uint8 ``[E, N, K/32]`` UE8M0, value = 2**(byte - 127).

No re-quantization is performed. FP4 code bytes are copied unchanged; only the
UE8M0 scale is converted losslessly to the FP32 multiplier used by the MUSA
W4A8 kernels. Shared experts, attention and dense layers stay BF16 and are not
part of this conversion.

The output is laid out per layer:

    <output>/layer_<L>/up_proj.bin          uint8 [Esel, 4096, 4096]
    <output>/layer_<L>/up_proj_scale.f32    float32 [Esel, 256, 4096]
    <output>/layer_<L>/down_proj.bin        uint8 [Esel, 8192, 2048]
    <output>/layer_<L>/down_proj_scale.f32  float32 [Esel, 128, 8192]
    <output>/layer_<L>/experts.json         selected expert ids

Run this on the machine that mounts the checkpoint (136/137). A default
invocation converts only experts 0-3 as a safe sample; pass --experts all for
the full model.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

LAYER_RE = re.compile(r"^layers\.(\d+)\.feed_forward\.")
ROUTED = {
    "up_proj": (4096, 4096),
    "up_proj_scale": (4096, 256),
    "down_proj": (8192, 2048),
    "down_proj_scale": (8192, 128),
}


def parse_experts(text: str, num_experts: int) -> list[int]:
    if text == "all":
        return list(range(num_experts))
    if re.fullmatch(r"\d+-\d+", text):
        start, end = (int(part) for part in text.split("-"))
        if start > end or end >= num_experts:
            raise ValueError(f"invalid expert range {text} for E={num_experts}")
        return list(range(start, end + 1))
    experts = sorted({int(part) for part in text.split(",") if part})
    if not experts or experts[0] < 0 or experts[-1] >= num_experts:
        raise ValueError(f"invalid expert list {text} for E={num_experts}")
    return experts


def ue8m0_to_float32(raw: np.ndarray) -> np.ndarray:
    """Exact UE8M0 -> FP32 multiplier; 0xff is the upstream NaN encoding."""
    exponent = raw.astype(np.int32) - 127
    values = np.ldexp(np.ones_like(raw, dtype=np.float32), exponent)
    values[raw == 0xFF] = np.nan
    return values.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--experts",
        default="0-3",
        help="all, an inclusive range (0-3), or a comma list (default: 0-3)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the index and print the plan without reading/writing tensors",
    )
    args = parser.parse_args()

    index_path = args.model_dir / "model.safetensors.index.json"
    with index_path.open() as handle:
        index = json.load(handle)
    weight_map = index["weight_map"]
    config = json.loads((args.model_dir / "config.json").read_text())
    num_experts = int(config["num_experts"])
    experts = parse_experts(args.experts, num_experts)

    layers = sorted(
        {
            int(match.group(1))
            for name in weight_map
            if (match := LAYER_RE.match(name))
            and name.rsplit(".", 1)[-1] in ROUTED
        }
    )
    if not layers:
        raise SystemExit("no routed-expert tensors found")

    print(
        f"model={args.model_dir} experts={len(experts)}/{num_experts} "
        f"layers={len(layers)} output={args.output}"
    )
    if args.dry_run:
        for layer in layers:
            for leaf, shape in ROUTED.items():
                name = f"layers.{layer}.feed_forward.{leaf}"
                shard = weight_map.get(name)
                print(f"  {name}: shard={shard} expected_slice={shape}")
        fp4_bytes = len(experts) * len(layers) * (
            4096 * 4096 + 8192 * 2048
        )
        scale_bytes = len(experts) * len(layers) * (
            4096 * 256 + 8192 * 128
        ) * 4
        print(
            f"estimated output: {(fp4_bytes + scale_bytes) / 2**30:.2f} GiB "
            f"(FP4 {fp4_bytes / 2**30:.2f} + FP32 scales {scale_bytes / 2**30:.2f})"
        )
        return

    from safetensors import safe_open

    args.output.mkdir(parents=True, exist_ok=True)
    for layer in layers:
        layer_dir = args.output / f"layer_{layer}"
        layer_dir.mkdir(exist_ok=True)
        (layer_dir / "experts.json").write_text(json.dumps(experts))
        for leaf, (rows, cols) in ROUTED.items():
            name = f"layers.{layer}.feed_forward.{leaf}"
            shard = weight_map[name]
            with safe_open(
                str(args.model_dir / shard), framework="np", device="cpu"
            ) as handle:
                tensor = handle.get_slice(name)
                pieces = [tensor[expert] for expert in experts]
            array = np.stack(pieces)
            if leaf.endswith("_scale"):
                if array.dtype != np.uint8 or array.shape[1:] != (rows, cols):
                    raise ValueError(f"unexpected {name} shape/dtype: {array.shape} {array.dtype}")
                array = ue8m0_to_float32(array)
                # W4A8 kernels consume K-major scales [E, K/32, N].
                array = array.transpose(0, 2, 1)
                out_name = leaf.replace("_scale", "_scale.f32")
            else:
                if array.dtype != np.uint8 or array.shape[1:] != (rows, cols):
                    raise ValueError(f"unexpected {name} shape/dtype: {array.shape} {array.dtype}")
                out_name = f"{leaf}.bin"
            with (layer_dir / out_name).open("wb") as handle:
                handle.write(np.ascontiguousarray(array).tobytes())
        print(f"  layer {layer}: wrote {len(experts)} experts")
    print("REPACK_STATUS=PASS")


if __name__ == "__main__":
    main()