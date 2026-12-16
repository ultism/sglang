#!/usr/bin/env python3
"""Micro-benchmark Ergo W4A8 for DSpark verify route distributions.

The DeepEP packed slot count is fixed, but the valid rows per local expert
(``counts[e]``) depend on how the draft tokens route.  This benchmark sweeps
both the packed/compact paths and the K-split factors for representative
bs=1..4 route distributions.  It uses synthetic weights with the production
shapes; only timing and cross-variant numerical agreement are meaningful.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import torch

from sglang.kernels.ergo_musa_layout import (
    w4a8_packed_expert_forward,
    w4a8_packed_expert_forward_compact,
)

LOCAL_EXPERTS = 17
HIDDEN = 8192
INTERMEDIATE = 4096
TOPK = 8
EP_WORLD = 16


def make_weights(device):
    return {
        "up_proj": torch.randint(
            0, 256, (LOCAL_EXPERTS, INTERMEDIATE, HIDDEN // 2),
            dtype=torch.uint8, device=device,
        ),
        "up_scale": (
            torch.rand(
                LOCAL_EXPERTS, INTERMEDIATE, HIDDEN // 32,
                dtype=torch.float32, device=device,
            ) * 0.01 + 0.001
        ).transpose(1, 2).contiguous(),
        "down_proj": torch.randint(
            0, 256, (LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 2),
            dtype=torch.uint8, device=device,
        ),
        "down_scale": (
            torch.rand(
                LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 32,
                dtype=torch.float32, device=device,
            ) * 0.01 + 0.001
        ).transpose(1, 2).contiguous(),
        "expert_norm_scale": torch.rand(
            LOCAL_EXPERTS, HIDDEN, dtype=torch.float32, device=device
        ) * 0.1 + 0.95,
    }


def balanced_counts(total, experts=LOCAL_EXPERTS):
    base, rem = divmod(int(total), experts)
    return [base + (1 if i < rem else 0) for i in range(experts)]


def route_counts(bs, pattern, seed=0):
    """Return one EP rank's local expert counts for a verify batch."""
    rng = random.Random(seed)
    tokens = bs * 9
    local_mean = tokens * TOPK * LOCAL_EXPERTS / 256
    local_total = int(round(local_mean))
    if pattern == "empty":
        return [0] * LOCAL_EXPERTS
    if pattern == "uniform":
        return balanced_counts(local_total)
    if pattern == "one_each":
        counts = [0] * LOCAL_EXPERTS
        for idx in rng.sample(range(LOCAL_EXPERTS), min(local_total, LOCAL_EXPERTS)):
            counts[idx] = 1
        return counts
    if pattern == "dense_one":
        counts = [0] * LOCAL_EXPERTS
        counts[rng.randrange(LOCAL_EXPERTS)] = local_total
        return counts
    if pattern == "hot":
        counts = [0] * LOCAL_EXPERTS
        hot = set(rng.sample(range(LOCAL_EXPERTS), 4))
        for _ in range(tokens):
            chosen = set(rng.sample(sorted(hot), 4))
            while len(chosen) < TOPK:
                chosen.add(rng.randrange(256))
            for expert in chosen:
                if expert < LOCAL_EXPERTS:
                    counts[expert] += 1
        return counts
    if pattern == "single_hot":
        counts = [0] * LOCAL_EXPERTS
        hot = rng.randrange(LOCAL_EXPERTS)
        for _ in range(tokens):
            chosen = {hot}
            while len(chosen) < TOPK:
                chosen.add(rng.randrange(256))
            for expert in chosen:
                if expert < LOCAL_EXPERTS:
                    counts[expert] += 1
        return counts
    if pattern == "random":
        counts = [0] * LOCAL_EXPERTS
        for _ in range(tokens):
            for expert in rng.sample(range(256), TOPK):
                if expert < LOCAL_EXPERTS:
                    counts[expert] += 1
        return counts
    raise ValueError(pattern)


def measure(fn, warmup, iters):
    for _ in range(warmup):
        out = fn()
    torch.musa.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return out, samples


def summarize(samples):
    ordered = sorted(samples)
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "p90_ms": ordered[min(len(ordered) - 1, math.ceil(0.9 * len(ordered)) - 1)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--bs", default="1,2,3,4")
    parser.add_argument(
        "--patterns",
        default="empty,uniform,one_each,random,hot,single_hot,dense_one",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument(
        "--splits",
        default="2,4,8,16",
        help="W13 K-split candidates",
    )
    parser.add_argument(
        "--w2-splits",
        default=None,
        help="W2 K-split candidates (default: same as --splits)",
    )
    parser.add_argument(
        "--paths",
        default="packed,compact",
        help="Comma-separated paths to benchmark",
    )
    args = parser.parse_args()

    device = torch.device("musa", 0)
    torch.manual_seed(args.seed)
    weights = make_weights(device)
    splits = [int(x) for x in args.splits.split(",") if x]
    w2_splits = (
        splits
        if args.w2_splits is None
        else [int(x) for x in args.w2_splits.split(",") if x]
    )
    patterns = [x for x in args.patterns.split(",") if x]
    paths = [x for x in args.paths.split(",") if x]
    bs_values = [int(x) for x in args.bs.split(",") if x]

    results = []
    for bs in bs_values:
        per_rank = max(1, (bs * 9 + EP_WORLD - 1) // EP_WORLD)
        max_routes = per_rank * TOPK * EP_WORLD
        max_rows = (1 if bs == 1 else 4) * EP_WORLD
        packed_hidden = (
            torch.randn(
                LOCAL_EXPERTS, max_rows, HIDDEN,
                dtype=torch.bfloat16, device=device,
            ) * 0.1
        )
        for pattern in patterns:
            counts_list = route_counts(bs, pattern, seed=args.seed + bs)
            counts = torch.tensor(counts_list, dtype=torch.int32, device=device)
            common = dict(
                packed_hidden=packed_hidden,
                counts=counts,
                up_proj=weights["up_proj"],
                up_scale=weights["up_scale"],
                down_proj=weights["down_proj"],
                down_scale=weights["down_scale"],
                expert_norm_scale=weights["expert_norm_scale"],
                eps=1e-12,
            )
            variants = []
            if "packed" in paths:
                variants.append(("packed", None, None, False))
            if "compact" in paths:
                variants.append(("compact", None, None, False))
            if bs == 1 and "packed" in paths:
                variants.append(("packed", 8, 4, True))
            for w13 in splits:
                for w2 in w2_splits:
                    if "packed" in paths:
                        variants.append(("packed", w13, w2, True))
                    if "compact" in paths:
                        variants.append(("compact", w13, w2, True))
            baseline = None
            for path, w13, w2, use_ksplit in variants:
                if path == "packed":
                    fn = lambda: w4a8_packed_expert_forward(
                        **common,
                        force_ksplit=use_ksplit,
                        ksplit_w13=w13,
                        ksplit_w2=w2,
                    )
                else:
                    fn = lambda: w4a8_packed_expert_forward_compact(
                        **common,
                        max_routes=max_routes,
                        force_ksplit=use_ksplit,
                        ksplit_w13=w13,
                        ksplit_w2=w2,
                    )
                out, samples = measure(fn, args.warmup, args.iters)
                if baseline is None:
                    baseline = out.detach().float().clone()
                diff = (out.detach().float() - baseline).abs()
                record = {
                    "bs": bs,
                    "pattern": pattern,
                    "counts": counts_list,
                    "local_routes": int(sum(counts_list)),
                    "max_count": int(max(counts_list)),
                    "path": path,
                    "ksplit": use_ksplit,
                    "w13_split": w13,
                    "w2_split": w2,
                    "max_abs_vs_first": float(diff.max().item()),
                    "mean_abs_vs_first": float(diff.mean().item()),
                    **summarize(samples),
                }
                results.append(record)
                print(
                    json.dumps(
                        {
                            k: record[k]
                            for k in (
                                "bs", "pattern", "local_routes", "max_count",
                                "path", "ksplit", "w13_split", "w2_split",
                                "median_ms", "min_ms", "max_abs_vs_first",
                            )
                        }
                    ),
                    flush=True,
                )
            del counts
        del packed_hidden

    with open(args.output, "w") as f:
        json.dump(
            {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "local_experts": LOCAL_EXPERTS,
                "hidden": HIDDEN,
                "intermediate": INTERMEDIATE,
                "topk": TOPK,
                "ep_world": EP_WORLD,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"BENCH_OK {args.output}", flush=True)


if __name__ == "__main__":
    main()