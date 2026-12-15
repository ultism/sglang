#!/usr/bin/env python3
"""Build an EP32 physical-to-logical map from recorded Ergo route counts.

The input summaries are the JSON files emitted by the remote MoE dump
profiler.  They contain ``num_tokens_per_expert`` for each MoE layer; multiple
files (for example one per node) are summed.  The output can be passed to
``--init-expert-location``.

Example (inside the serving container):
    python3 tools/ergo/build_eplb_map.py \
        --load-summary /work/moe_dump_summary_138.json \
                      /work/moe_dump_summary_139.json \
        --num-ranks 32 --slots-per-rank 9 \
        --output /work/eplb_map288_ep32.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from sglang.srt.eplb import eplb_algorithms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-summary", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-ranks", type=int, required=True)
    parser.add_argument("--slots-per-rank", type=int, required=True)
    parser.add_argument("--num-layers", type=int, default=63)
    parser.add_argument("--first-layer", type=int, default=1)
    parser.add_argument(
        "--algorithm",
        default="deepseek",
        choices=[item.name for item in eplb_algorithms.EplbAlgorithm],
    )
    args = parser.parse_args()

    counts = defaultdict(lambda: [0] * 256)
    for path in args.load_summary:
        for row in json.loads(Path(path).read_text()):
            layer = int(row["layer"])
            for expert, value in enumerate(row["num_tokens_per_expert"]):
                counts[layer][expert] += int(value)

    layers = list(
        range(args.first_layer, args.first_layer + args.num_layers)
    )
    missing = [layer for layer in layers if layer not in counts]
    if missing:
        raise ValueError(f"missing route counts for layers: {missing}")

    logical_count = torch.tensor(
        [counts[layer] for layer in layers], dtype=torch.float32
    ).unsqueeze(0)
    physical = args.num_ranks * args.slots_per_rank
    phy2log, _, expert_count = eplb_algorithms.rebalance_experts(
        tokens_per_expert=logical_count,
        num_physical_experts=physical,
        num_local_physical_experts=args.slots_per_rank,
        num_groups=None,
        num_nodes=1,
        algorithm=eplb_algorithms.EplbAlgorithm[args.algorithm],
    )
    phy2log = phy2log.cpu()
    expert_count = expert_count.cpu()

    raw_ratios = []
    padded_ratios = []
    for index, layer in enumerate(layers):
        loads = logical_count[0, index]
        rank_raw = []
        rank_padded = []
        for rank in range(args.num_ranks):
            raw = 0.0
            padded = 0
            start = rank * args.slots_per_rank
            for logical in phy2log[
                index, start : start + args.slots_per_rank
            ].tolist():
                share = float(loads[logical]) / int(expert_count[index, logical])
                raw += share
                padded += ((int(share) + 15) // 16) * 16
            rank_raw.append(raw)
            rank_padded.append(padded)
        raw_ratios.append(max(rank_raw) / (sum(rank_raw) / args.num_ranks))
        padded_ratios.append(
            max(rank_padded) / (sum(rank_padded) / args.num_ranks)
        )
        print(
            f"layer {layer:2d} raw_max/mean={raw_ratios[-1]:.3f} "
            f"padded_max/mean={padded_ratios[-1]:.3f}"
        )

    # Layer 0 is the leading dense block, but EPLB metadata is indexed by
    # model layer.  Keep a valid placeholder row so MoE layer N reads row N.
    dense_row = list(range(256)) + [0] * (physical - 256)
    physical_rows = [dense_row] + [
        phy2log[index].tolist() for index in range(args.num_layers)
    ]
    layer_rows = {"0": dense_row}
    layer_rows.update(
        {
            str(layer): phy2log[index].tolist()
            for index, layer in enumerate(layers)
        }
    )
    # ``init_expert_location`` passes every top-level key as a keyword to
    # ExpertLocationMetadata.init_by_mapping, so keep only the map itself.
    result = {"physical_to_logical_map": physical_rows}
    Path(args.output).write_text(json.dumps(result))
    print(
        f"wrote {args.output}: physical={physical} "
        f"mean_raw_max/mean={sum(raw_ratios) / len(raw_ratios):.3f} "
        f"mean_padded_max/mean={sum(padded_ratios) / len(padded_ratios):.3f}"
    )


if __name__ == "__main__":
    main()