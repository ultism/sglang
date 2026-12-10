#!/usr/bin/env python3
import json
import os
import time
import urllib.request

BASE = os.environ.get("ERGO_BASE_URL", "http://127.0.0.1:30000")
MODEL = os.environ.get("ERGO_MODEL", "ergo")


def post(path, payload, timeout=600):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def show(name, out):
    choice = out["choices"][0]
    if "message" in choice:
        text = choice["message"]["content"]
    else:
        text = choice["text"]
    print(json.dumps({
        "case": name,
        "text": text,
        "usage": out.get("usage"),
        "finish_reason": choice.get("finish_reason"),
    }, ensure_ascii=False), flush=True)
    assert text, name


t0 = time.time()
completion = post("/v1/completions", {
    "model": MODEL,
    "prompt": "The capital of France is",
    "max_tokens": 16,
    "temperature": 0,
})
show("completion", completion)
print("completion_elapsed_s", round(time.time() - t0, 3), flush=True)

t0 = time.time()
chat = post("/v1/chat/completions", {
    "model": MODEL,
    "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
    "max_tokens": 16,
    "temperature": 0,
})
show("chat", chat)
print("chat_elapsed_s", round(time.time() - t0, 3), flush=True)
print("FULL_E2E_OK", flush=True)