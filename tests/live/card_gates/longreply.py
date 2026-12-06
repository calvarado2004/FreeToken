"""Long replies: N replies of up to 16K tokens at high effort. Decode speed in the last quarter of
the reply against the first quarter shows whether decode degrades as the context grows from the
reply itself; the reply must stop on its own or at the cap without degenerate repetition or
foreign script. usage: longreply.py [n]"""
import collections
import json
import re
import sys
import time
import urllib.request

from common import CTX, URL, _headers, model

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
P = ["Write a complete, detailed technical book chapter (as long as you need) on implementing a B+-tree storage engine: "
     "page layout, splits and merges, concurrency with latch crabbing, WAL recovery, with code in Python.",
     "Write an exhaustive tutorial on compilers: lexing, parsing, ASTs, type checking, SSA, register allocation, "
     "with a full worked example for a small language, including code."]
FOREIGN = re.compile(r"[Ѐ-ӿ؀-ۿ぀-ヿ㐀-鿿가-힯]+")
bad = 0
for i in range(N):
    body = {"model": model(), "messages": [{"role": "user", "content": P[i % 2]}], "max_tokens": 16384, "temperature": 0.6,
            "top_p": 0.95, "reasoning_effort": "high", "stream": True, "stream_options": {"include_usage": True}}
    stamps, text, usage, finish = [], [], {}, None
    with urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), _headers()),
                                timeout=7200, context=CTX) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("choices"):
                dl = d["choices"][0].get("delta") or {}
                piece = (dl.get("content") or "") + (dl.get("reasoning_content") or dl.get("reasoning") or "")
                if piece:
                    stamps.append(time.time())
                    text.append(piece)
                finish = d["choices"][0].get("finish_reason") or finish
            if d.get("usage"):
                usage = d["usage"]
    n = len(stamps)
    q = max(n // 4, 2)
    first = (q - 1) / (stamps[q - 1] - stamps[0])
    last = (q - 1) / (stamps[-1] - stamps[-q])
    words = "".join(text).split()
    grams = collections.Counter(" ".join(words[j:j + 12]) for j in range(max(0, len(words) - 11)))
    rep = max(grams.values()) if grams else 0
    foreign = len(FOREIGN.findall("".join(text)))
    ok = rep <= 3 and foreign == 0 and last >= 0.7 * first
    bad += not ok
    print(f"reply {i}: {usage.get('completion_tokens')} tok finish={finish} decode first-quarter {first:.1f} chunk/s, "
          f"last-quarter {last:.1f} chunk/s ({100 * (last / first - 1):+.0f}%) max12gram={rep} foreign={foreign} "
          f"-> {'ok' if ok else 'CHECK'}", flush=True)
print("PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
