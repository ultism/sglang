#!/usr/bin/env python3
"""Measure DSpark concurrency with cold/warm and acceptance-aware reporting.

Identical prompts can still diverge under batched verify because near-tied
BF16 logits may pick different tokens.  A low-acceptance request then needs
more verify rounds and can hold back the whole batch.  This script keeps
cold and warm rounds separate and prints per-request acceptance so aggregate
throughput is not mistaken for a pure kernel/communication measurement.
"""

import argparse
import concurrent.futures
import json
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:30000"
PROMPTS = {
    "real48": (
        "The capital of France is Paris. It is known for its history, culture, "
        "art, architecture, and cuisine. The Seine River flows through the city. "
        "Many travelers visit its museums, gardens, and historic neighborhoods. "
    )
    * 48,
    "count": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,",
    "repeat": "The quick brown fox jumps over the lazy dog. " * 8,
}


def post(path, payload, timeout=900):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer profilekey",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw.decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="/tmp/opencode/dspark_concurrency_matrix_result.json",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--decode-tokens", type=int, default=64)
    args = parser.parse_args()

    ids_by_name = {
        name: post(
            "/tokenize",
            {"model": "ergo-dspark", "prompt": text},
        )["tokens"]
        for name, text in PROMPTS.items()
    }
    all_results = []
    for name, ids in ids_by_name.items():
        post("/flush_cache", {})
        for concurrency in (2, 4):
            for round_idx in range(args.rounds):
                barrier = threading.Barrier(concurrency)

                def one(idx):
                    barrier.wait(timeout=180)
                    t0 = time.time()
                    out = post(
                        "/generate",
                        {
                            "input_ids": ids,
                            "sampling_params": {
                                "max_new_tokens": args.decode_tokens,
                                "temperature": 0,
                                "ignore_eos": True,
                            },
                        },
                    )
                    meta = out["meta_info"]
                    return {
                        "idx": idx,
                        "wall_s": time.time() - t0,
                        "completion_tokens": meta.get("completion_tokens"),
                        "accept_length": meta.get("spec_accept_length"),
                        "accept_rate": meta.get("spec_accept_rate"),
                        "text_prefix": out.get("text", "")[:60],
                    }

                t0 = time.time()
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=concurrency
                ) as pool:
                    results = list(pool.map(one, range(concurrency)))
                wall = time.time() - t0
                total = sum(r["completion_tokens"] or 0 for r in results)
                record = {
                    "prompt": name,
                    "prompt_tokens": len(ids),
                    "concurrency": concurrency,
                    "round": round_idx,
                    "wall_s": round(wall, 4),
                    "aggregate_tok_s": round(total / wall, 4),
                    "accept_lengths": [r["accept_length"] for r in results],
                    "accept_rates": [r["accept_rate"] for r in results],
                    "prefixes": [r["text_prefix"] for r in results],
                }
                all_results.append(record)
                print(json.dumps(record, ensure_ascii=False), flush=True)
    with open(args.output, "w") as f:
        json.dump({"rounds": all_results}, f, indent=2)
    print(f"MATRIX_OK {args.output}", flush=True)


if __name__ == "__main__":
    main()