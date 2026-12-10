#!/usr/bin/env python3
import json
import os
import threading
import time
import urllib.request

BASE = os.environ.get("ERGO_BASE_URL", "http://127.0.0.1:30000")
MODEL = os.environ.get("ERGO_MODEL", "ergo")
first_token = threading.Event()
decode_result = {}


def request(path, payload, timeout=900):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def long_decode():
    payload = {
        "model": MODEL,
        "prompt": "Write a detailed story about a traveler crossing the mountains.",
        "max_tokens": 256,
        "temperature": 0,
        "stream": True,
    }
    text = ""
    with request("/v1/completions", payload) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            obj = json.loads(line[5:].strip())
            piece = obj["choices"][0].get("text", "")
            if piece:
                text += piece
                first_token.set()
    decode_result["text"] = text
    decode_result["tokens"] = len(text)
    print(json.dumps({"case": "background-decode", "chars": len(text),
                      "text_tail": text[-120:]}, ensure_ascii=False), flush=True)


t = threading.Thread(target=long_decode)
t.start()
assert first_token.wait(180), "decode did not produce its first token"

# The background request is now actively decoding. Inject long prefill and
# two short requests into the same running service.
ids = [(i * 7919 + 101) % 262000 + 1 for i in range(8000)]
t0 = time.time()
with request("/generate", {
    "input_ids": ids,
    "sampling_params": {"max_new_tokens": 8, "temperature": 0},
}) as resp:
    long_out = json.load(resp)
print(json.dumps({"case": "mixed-long-prefill",
                  "elapsed_s": round(time.time() - t0, 3),
                  "completion_tokens": long_out["meta_info"]["completion_tokens"],
                  "finish_reason": long_out["meta_info"]["finish_reason"],
                  "text": long_out["text"]}, ensure_ascii=False), flush=True)
assert long_out["text"]

for i in range(2):
    with request("/v1/completions", {
        "model": MODEL,
        "prompt": f"Mixed short request {i}: say hello.",
        "max_tokens": 16,
        "temperature": 0,
    }) as resp:
        out = json.load(resp)
    text = out["choices"][0]["text"]
    print(json.dumps({"case": f"mixed-short-{i}", "text": text},
                     ensure_ascii=False), flush=True)
    assert text

t.join(timeout=300)
assert not t.is_alive(), "background decode did not finish"
assert decode_result.get("text"), "background decode produced no text"
print("MIXED_WORKLOAD_OK", flush=True)