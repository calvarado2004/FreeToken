"""Sampled-decoding corruption probe: T=1.0, top_p=1.0 until at least MIN_TOKENS (default 20000) are
generated; any run of foreign script (CJK, Hangul, Cyrillic, Arabic, Hebrew, Thai) in an English
answer counts as a corruption. Gate: 0.
usage: script_probe.py [min_tokens]"""
import json
import re
import sys
import time

from common import chat, content, reasoning

MIN_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
P = ("Explain the difference between RSUs and stock options, how vesting works with a 4-year schedule, "
     "1-year cliff and quarterly vesting after that. Include a vesting table, a comparison table, "
     "a worked example with numbers, and how to evaluate them in a compensation package.")
FOREIGN = re.compile(r"[Ѐ-ӿ֐-׿؀-ۿ฀-๿぀-ヿ㐀-鿿가-힯]+")
runs = tokens = i = 0
while tokens < MIN_TOKENS:
    t = time.time()
    r = chat([{"role": "user", "content": P}], max_tokens=5000, temperature=1.0, top_p=1.0, think="low")
    hits = FOREIGN.findall(reasoning(r) + "\n" + content(r))
    n = r["usage"]["completion_tokens"]
    runs += len(hits)
    tokens += n
    print(json.dumps({"i": i, "tokens": n, "foreign_runs": len(hits), "samples": hits[:8], "s": round(time.time() - t, 1)},
                     ensure_ascii=False), flush=True)
    i += 1
print(f"SUMMARY: {runs} foreign runs in {tokens} tokens ({1000 * runs / max(tokens, 1):.2f} per 1K) -> {'PASS' if runs == 0 else 'FAIL'}")
sys.exit(0 if runs == 0 else 1)
