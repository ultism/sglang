#!/usr/bin/env python3
import concurrent.futures
import json
import os
import threading
import time
import urllib.request

BASE = os.environ.get("ERGO_BASE_URL", "http://127.0.0.1:30000")
MODEL = os.environ.get("ERGO_MODEL", "ergo")


def post(path, payload, timeout=900):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


# Eight simultaneous requests cover the captured bs=8 decode graph.
barrier = threading.Barrier(8)


def concurrent_case(i):
    barrier.wait()
    t0 = time.time()
    out = post("/v1/completions", {
        "model": MODEL,
        "prompt": f"Request {i}: count from one to five.",
        "max_tokens": 24,
        "temperature": 0,
    })
    choice = out["choices"][0]
    text = choice["text"]
    print(json.dumps({
        "case": f"concurrent-{i}",
        "elapsed_s": round(time.time() - t0, 3),
        "completion_tokens": out["usage"]["completion_tokens"],
        "text": text,
    }, ensure_ascii=False), flush=True)
    assert text
    return text


with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(concurrent_case, range(8)))

# Near-context-limit prefill, then decode through the same service.
for n in (4096, 8000):
    ids = [(i * 7919 + 101) % 262000 + 1 for i in range(n)]
    t0 = time.time()
    out = post("/generate", {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": 8, "temperature": 0},
    })
    elapsed = time.time() - t0
    meta = out["meta_info"]
    print(json.dumps({
        "case": f"long-{n}",
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": meta["prompt_tokens"],
        "completion_tokens": meta["completion_tokens"],
        "finish_reason": meta["finish_reason"],
        "text": out["text"],
    }, ensure_ascii=False), flush=True)
    assert out["text"]
    assert meta["prompt_tokens"] == n
    assert meta["completion_tokens"] >= 1
    assert meta["finish_reason"]["type"] in ("length", "stop")

print("FULL_STRESS_OK", flush=True)