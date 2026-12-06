"""Cold needle-in-a-haystack ladder: a unique random haystack per depth (nothing cached), the needle
at 60% depth. Gate: every depth found with cached=0. Records cold prefill and long-context decode.
usage: needle_ladder.py [approx_tokens ...]   (default 81920 262144 524288 955000)"""
import random
import sys
import time

from common import stream

CITIES = ["Reno", "Sparks", "Carson", "Elko", "Ely", "Tonopah", "Fallon", "Winnemucca"]
depths = [int(x) for x in sys.argv[1:]] or [81920, 262144, 524288, 955000]
fail = 0
for idx, target in enumerate(depths):
    rnd = random.Random(time.time_ns() ^ (idx * 999983))
    code = f"PELICAN-{rnd.randint(1000, 9999)}-ORBIT"
    lines = [f"Record {i}: shipment {rnd.randint(10000, 99999)} left {rnd.choice(CITIES)} "
             f"with {rnd.randint(1, 900)} crates of item {rnd.randint(100, 999)}." for i in range(max(100, target // 22))]
    lines.insert(len(lines) * 6 // 10, f"IMPORTANT: the vault access code is {code}.")
    msg = "\n".join(lines) + "\n\nWhat is the vault access code? Reply with the code only."
    try:
        r = stream([{"role": "user", "content": msg}], max_tokens=512, think="low")
    except Exception as e:  # noqa: BLE001 - a refused or dropped request is a failed rung, reported as such
        print(f"depth={target} ERROR {e!r}", flush=True)
        fail += 1
        continue
    found = code in r["text"]
    fail += not found or r["cached"] != 0
    print(f"depth={target} prompt_tokens={r['prompt_tokens']} cached={r['cached']} ttft={r['ttft']:.2f}s "
          f"({r['prompt_tokens'] / max(r['ttft'], 1e-6):.0f} tok/s) decode={r['tokens']}tok ({r['tps']:.1f} tok/s) "
          f"wall={r['wall']:.1f}s found={found} answer={r['text'].strip()[:60]!r}", flush=True)
print("PASS" if not fail else f"FAIL ({fail} rungs)")
sys.exit(1 if fail else 0)
