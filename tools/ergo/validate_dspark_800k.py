#!/usr/bin/env python3
"""800K DSpark acceptance checks: logprob parity, long context, capacity switches.

Run on the rank-0 host (the HTTP endpoint).  The script is intentionally
stdlib-only so it can run against the development containers without extra
packages.  Large prompt token IDs are generated deterministically and are not
written to the result files.
"""

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("ERGO_BASE_URL", "http://127.0.0.1:30000")
MODEL = os.environ.get("ERGO_MODEL", "ergo-dspark")
ADMIN_KEY = os.environ.get("ERGO_ADMIN_KEY", "profilekey")

SHORT_TEXT = "The capital of France is"
REAL_TEXT = (
    "The capital of France is Paris. It is known for its history, culture, "
    "art, architecture, and cuisine. The Seine River flows through the city. "
    "Many travelers visit its museums, gardens, and historic neighborhoods. "
) * 48


def post(path, payload, timeout=900):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {ADMIN_KEY}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw.decode(errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {path}: {body}") from exc


def tokenize(text, add_special_tokens=True):
    out = post(
        "/tokenize",
        {
            "model": MODEL,
            "prompt": text,
            "add_special_tokens": add_special_tokens,
        },
        timeout=120,
    )
    return out["tokens"]


def generate(input_ids, max_new_tokens, top_logprobs=0, timeout=900, rid=None):
    sampling = {
        "max_new_tokens": max_new_tokens,
        "temperature": 0,
        "ignore_eos": True,
    }
    payload = {"input_ids": input_ids, "sampling_params": sampling}
    if top_logprobs:
        payload["return_logprob"] = True
        payload["top_logprobs_num"] = top_logprobs
    if rid:
        payload["rid"] = rid
    t0 = time.time()
    out = post("/generate", payload, timeout=timeout)
    out["wall_s"] = time.time() - t0
    return out


def prompt_ids():
    return {
        "short": tokenize(SHORT_TEXT),
        "real-2065": tokenize(REAL_TEXT),
    }


def compact_logprobs(meta):
    """Keep only numeric logprob/token-id data needed for comparisons."""
    token_rows = meta.get("output_token_logprobs") or []
    top_rows = meta.get("output_top_logprobs") or []
    return {
        "token": [[row[0], int(row[1])] for row in token_rows],
        "top": [
            None
            if row is None
            else [[item[0], int(item[1])] for item in row]
            for row in top_rows
        ],
    }


def capture_case(name, ids, max_new_tokens, top_logprobs):
    out = generate(ids, max_new_tokens, top_logprobs=top_logprobs, timeout=7200)
    meta = out["meta_info"]
    result = {
        "name": name,
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "wall_s": round(out["wall_s"], 4),
        "e2e_latency_s": meta.get("e2e_latency"),
        "accept_rate": meta.get("spec_accept_rate"),
        "accept_length": meta.get("spec_accept_length"),
        "verify_count": meta.get("spec_verify_ct"),
        "finish_reason": meta.get("finish_reason"),
        "output_ids": out.get("output_ids"),
        "text": out.get("text"),
        "logprobs": compact_logprobs(meta),
    }
    print(
        json.dumps(
            {
                "case": name,
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "wall_s": result["wall_s"],
                "accept_rate": result["accept_rate"],
                "accept_length": result["accept_length"],
                "text_prefix": (result["text"] or "")[:100],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return result


def cmd_capture(args):
    post("/flush_cache", {}, timeout=120)
    ids_by_name = prompt_ids()
    cases = [
        capture_case("short", ids_by_name["short"], args.decode_tokens, 5),
        capture_case("real-2065", ids_by_name["real-2065"], args.decode_tokens, 5),
        capture_case(
            "random-1024",
            [(i * 7919 + 101) % 262000 + 1 for i in range(1024)],
            args.decode_tokens,
            5,
        ),
    ]
    extra_prompts = {
        "count": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,",
        "repeat": "The quick brown fox jumps over the lazy dog. " * 8,
        "code": (
            "def fibonacci(n):\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fibonacci(n - 1) + fibonacci(n - 2)\n\n"
            'print('
        ),
    }
    for name, text in extra_prompts.items():
        cases.append(
            capture_case(name, tokenize(text), args.decode_tokens, 5)
        )
    result = {
        "mode": args.mode,
        "context_length": 800000,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cases": cases,
    }
    with open(args.output, "w") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"CAPTURE_OK {args.output}", flush=True)


def cmd_compare(args):
    with open(args.baseline) as f:
        baseline = json.load(f)
    with open(args.dspark) as f:
        dspark = json.load(f)
    base_cases = {case["name"]: case for case in baseline["cases"]}
    summaries = []
    for ds in dspark["cases"]:
        name = ds["name"]
        base = base_cases[name]
        base_ids = base["output_ids"]
        ds_ids = ds["output_ids"]
        common = 0
        for left, right in zip(base_ids, ds_ids):
            if left != right:
                break
            common += 1
        token_deltas = []
        top_overlaps = []
        top1_matches = []
        for pos in range(common):
            b_row = base["logprobs"]["token"][pos]
            d_row = ds["logprobs"]["token"][pos]
            if b_row[1] != d_row[1]:
                raise AssertionError(
                    f"{name} position {pos}: token id mismatch in common prefix"
                )
            token_deltas.append(abs(b_row[0] - d_row[0]))
            b_top = base["logprobs"]["top"][pos] or []
            d_top = ds["logprobs"]["top"][pos] or []
            b_ids = [int(item[1]) for item in b_top]
            d_ids = [int(item[1]) for item in d_top]
            if b_ids and d_ids:
                top1_matches.append(b_ids[0] == d_ids[0])
                top_overlaps.append(len(set(b_ids) & set(d_ids)) / len(set(b_ids)))
        summary = {
            "case": name,
            "baseline_tokens": len(base_ids),
            "dspark_tokens": len(ds_ids),
            "common_prefix_tokens": common,
            "same_length": len(base_ids) == len(ds_ids),
            "token_exact_match": base_ids == ds_ids,
            "first_token_logprob_abs_delta": token_deltas[0]
            if token_deltas
            else None,
            "common_token_logprob_mean_abs_delta": statistics.fmean(token_deltas)
            if token_deltas
            else None,
            "common_token_logprob_max_abs_delta": max(token_deltas)
            if token_deltas
            else None,
            "top5_mean_overlap": statistics.fmean(top_overlaps)
            if top_overlaps
            else None,
            "top1_agreement": (
                sum(top1_matches) / len(top1_matches) if top1_matches else None
            ),
            "baseline_accept_length": base.get("accept_length"),
            "dspark_accept_length": ds.get("accept_length"),
            "baseline_wall_s": base.get("wall_s"),
            "dspark_wall_s": ds.get("wall_s"),
        }
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    with open(args.output, "w") as f:
        json.dump({"comparisons": summaries}, f, indent=2)
    print(f"COMPARE_OK {args.output}", flush=True)


def cmd_long(args):
    body = tokenize(REAL_TEXT, add_special_tokens=False)
    repeats = (args.tokens + len(body) - 1) // len(body)
    ids = (body * repeats)[: args.tokens]
    post("/flush_cache", {}, timeout=120)
    t0 = time.time()
    result = capture_case(
        f"long-{args.tokens}",
        ids,
        args.decode_tokens,
        0,
    )
    result["total_wall_s"] = time.time() - t0
    result["tokens_per_s_end_to_end"] = args.decode_tokens / (time.time() - t0)
    with open(args.output, "w") as f:
        json.dump(result, f, ensure_ascii=False)
    print(
        json.dumps(
            {
                "case": result["name"],
                "total_wall_s": round(result["total_wall_s"], 3),
                "end_to_end_tok_s": round(result["tokens_per_s_end_to_end"], 5),
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "accept_rate": result["accept_rate"],
                "accept_length": result["accept_length"],
                "finish_reason": result["finish_reason"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    assert result["prompt_tokens"] == args.tokens
    assert result["completion_tokens"] == args.decode_tokens
    print(f"LONG_OK {args.output}", flush=True)


# Keep concurrent requests from sharing any prefix.  Radix cache matches from
# the beginning, so a unique first token is enough to make each request cold.
_BARRIER = None
_SWITCH_COUNTER = 0
_SWITCH_LOCK = threading.Lock()


def switch_one(idx, body_ids, tokens, round_idx):
    global _SWITCH_COUNTER
    with _SWITCH_LOCK:
        _SWITCH_COUNTER += 1
        nonce = _SWITCH_COUNTER
    ids = [nonce * 131 + round_idx * 17 + 3] + body_ids[1:]
    _BARRIER.wait(timeout=180)
    t0 = time.time()
    out = generate(
        ids,
        tokens,
        top_logprobs=0,
        timeout=900,
        rid=f"capacity-switch-{round_idx}-{idx}-{time.time_ns()}",
    )
    meta = out["meta_info"]
    return {
        "idx": idx,
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "wall_s": round(time.time() - t0, 3),
        "accept_length": meta.get("spec_accept_length"),
        "text": (out.get("text") or "")[:40],
    }


def cmd_switch(args):
    global _BARRIER
    body = tokenize(REAL_TEXT, add_special_tokens=False)
    body = body[: args.prompt_tokens]
    schedule = [int(item) for item in args.schedule.split(",") if item]
    all_rounds = []
    for round_idx in range(args.rounds):
        for concurrency in schedule:
            _BARRIER = threading.Barrier(concurrency)
            t0 = time.time()
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=concurrency
            ) as pool:
                results = list(
                    pool.map(
                        lambda i: switch_one(
                            i, body, args.decode_tokens, round_idx
                        ),
                        range(concurrency),
                    )
                )
            wall = time.time() - t0
            total_tokens = sum(r["completion_tokens"] or 0 for r in results)
            record = {
                "round": round_idx,
                "concurrency": concurrency,
                "wall_s": round(wall, 3),
                "aggregate_tok_s": round(total_tokens / wall, 3),
                "accept_lengths": [r["accept_length"] for r in results],
                "all_completed": all(
                    r["completion_tokens"] == args.decode_tokens for r in results
                ),
            }
            all_rounds.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            assert record["all_completed"]
    with open(args.output, "w") as f:
        json.dump({"rounds": all_rounds}, f, indent=2)
    print(f"SWITCH_OK {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    capture = sub.add_parser("capture")
    capture.add_argument("--mode", choices=["baseline", "dspark"], required=True)
    capture.add_argument("--output", required=True)
    capture.add_argument("--decode-tokens", type=int, default=64)
    capture.set_defaults(func=cmd_capture)

    compare = sub.add_parser("compare")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--dspark", required=True)
    compare.add_argument("--output", required=True)
    compare.set_defaults(func=cmd_compare)

    long = sub.add_parser("long")
    long.add_argument("--tokens", type=int, default=720000)
    long.add_argument("--decode-tokens", type=int, default=16)
    long.add_argument("--output", required=True)
    long.set_defaults(func=cmd_long)

    switch = sub.add_parser("switch")
    switch.add_argument("--rounds", type=int, default=2)
    switch.add_argument("--schedule", default="1,2,4,2,1,4")
    switch.add_argument("--prompt-tokens", type=int, default=1024)
    switch.add_argument("--decode-tokens", type=int, default=16)
    switch.add_argument("--output", required=True)
    switch.set_defaults(func=cmd_switch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()