#!/usr/bin/env python3
"""Build a load-balanced EPLB physical-to-logical map for Ergo.

The input load files are produced by setting
``SGLANG_ERGO_LOAD_RECORD_DIR`` on the server.  Each ``layer<N>.pt`` holds a
``[num_logical_experts]`` tensor of token counts collected from decode and
TARGET_VERIFY forwards.

Example (inside the serving container):
    python3 tools/ergo/rebalance_eplb.py \
        --old-map /overlay/eplb_map17_sglang.json \
        --load-dir /tmp/ergo_load \
        --output /tmp/eplb_map17_balanced.json \
        --metric tiles
"""

import argparse
import heapq
import json
from pathlib import Path

import torch

NUM_RANKS = 16
SLOTS_PER_RANK = 17


def balance(logical_load, old_order, num_ranks, slots_per_rank):
    """Greedily assign physical slots to the least-loaded ranks.

    The multiset of logical experts (including redundant copies) is preserved.
    Copies of one logical expert are placed on distinct ranks when possible.
    """
    replica_counts = {}
    for expert in old_order:
        replica_counts[expert] = replica_counts.get(expert, 0) + 1

    loads = [0.0] * num_ranks
    slots = [[] for _ in range(num_ranks)]
    used_by_expert = {expert: set() for expert in replica_counts}
    heap = [(0.0, rank) for rank in range(num_ranks)]
    heapq.heapify(heap)

    for expert in sorted(replica_counts, key=lambda e: (-logical_load[e], e)):
        for _ in range(replica_counts[expert]):
            skipped = []
            chosen = None
            while heap:
                load, rank = heapq.heappop(heap)
                if len(slots[rank]) >= slots_per_rank:
                    continue
                if rank in used_by_expert[expert]:
                    skipped.append((load, rank))
                    continue
                chosen = (load, rank)
                break
            if chosen is None:
                if not skipped:
                    raise RuntimeError("no physical slot available")
                chosen = skipped.pop()
            for item in skipped:
                heapq.heappush(heap, item)
            load, rank = chosen
            slots[rank].append(expert)
            used_by_expert[expert].add(rank)
            loads[rank] += float(logical_load[expert])
            heapq.heappush(heap, (loads[rank], rank))

    return [expert for rank_slots in slots for expert in rank_slots], loads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-map", required=True)
    parser.add_argument("--load-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--metric",
        choices=("count", "tiles"),
        default="tiles",
        help="Balance raw token counts or padded M16 tile counts.",
    )
    parser.add_argument("--num-ranks", type=int, default=NUM_RANKS)
    parser.add_argument("--slots-per-rank", type=int, default=SLOTS_PER_RANK)
    args = parser.parse_args()

    old_map = json.loads(Path(args.old_map).read_text())[
        "physical_to_logical_map"
    ]
    load_dir = Path(args.load_dir)
    new_map = []
    for layer_id, old_order in enumerate(old_map):
        load_path = load_dir / f"layer{layer_id}.pt"
        if not load_path.exists():
            new_map.append(old_order)
            continue
        counts = torch.load(load_path, map_location="cpu").tolist()
        if args.metric == "tiles":
            load = [(count + 15) // 16 for count in counts]
        else:
            load = counts

        old_loads = [0.0] * args.num_ranks
        for rank in range(args.num_ranks):
            for expert in old_order[
                rank * args.slots_per_rank : (rank + 1) * args.slots_per_rank
            ]:
                old_loads[rank] += load[expert]
        order, new_loads = balance(
            load, old_order, args.num_ranks, args.slots_per_rank
        )
        old_max = max(old_loads)
        new_max = max(new_loads)
        old_mean = sum(old_loads) / args.num_ranks
        new_mean = sum(new_loads) / args.num_ranks
        print(
            f"layer {layer_id:2d} "
            f"old_max/mean={old_max / old_mean:.3f} "
            f"new_max/mean={new_max / new_mean:.3f} "
            f"old_max={old_max:.0f} new_max={new_max:.0f}"
        )
        new_map.append(order)

    Path(args.output).write_text(
        json.dumps({"physical_to_logical_map": new_map})
    )
    print("wrote", args.output)


if __name__ == "__main__":
    main()