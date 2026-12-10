#!/usr/bin/env python3
import concurrent.futures
import json
import time
import urllib.request

import os

BASE = os.environ.get("ERGO_BASE_URL", "http://127.0.0.1:30000")


def post(path, payload, timeout=120):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def generate(name, prompt=None, input_ids=None, max_tokens=16):
    t0 = time.time()
    if prompt is not None:
        out = post("/v1/completions", {
            "model": os.environ.get("ERGO_MODEL", "ergo-tiny"), "prompt": prompt,
            "max_tokens": max_tokens, "temperature": 0,
        })
        choice = out["choices"][0]
        text = choice["text"]
        usage = out["usage"]
        finish_reason = choice["finish_reason"]
    else:
        out = post("/generate", {
            "input_ids": input_ids,
            "sampling_params": {
                "max_new_tokens": max_tokens, "temperature": 0,
            },
        })
        text = out["text"]
        usage = out["meta_info"]
        finish_reason = usage["finish_reason"]["type"]
    elapsed = time.time() - t0
    print(json.dumps({
        "case": name,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "finish_reason": finish_reason,
        "elapsed_s": round(elapsed, 3),
        "text": text,
    }, ensure_ascii=False), flush=True)
    assert usage["completion_tokens"] == max_tokens, (name, usage)
    assert text, name
    return text


# Short prompt, chat template, and two prompt lengths.
a = generate("short-1", prompt="hello world", max_tokens=8)
b = generate("short-2", prompt="hello world", max_tokens=8)
assert a == b, (a, b)

chat = post("/v1/chat/completions", {
    "model": os.environ.get("ERGO_MODEL", "ergo-tiny"),
    "messages": [{"role": "user", "content": "hello world"}],
    "max_tokens": 8,
    "temperature": 0,
})
chat_text = chat["choices"][0]["message"]["content"]
print(json.dumps({"case": "chat", "text": chat_text,
                  "completion_tokens": chat["usage"]["completion_tokens"]},
                 ensure_ascii=False), flush=True)
assert chat_text

for n in (16, 128, 1024, 1900):
    ids = [(i * 37 + 11) % 1000 + 1 for i in range(n)]
    generate(f"ids-{n}", input_ids=ids, max_tokens=16)

# Four concurrent requests exercise decode graph batch sizes 1/2/4.
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    futs = [pool.submit(generate, f"concurrent-{i}", f"request {i} hello", 24)
            for i in range(4)]
    for fut in futs:
        fut.result()

print("TINY_E2E_OK", flush=True)