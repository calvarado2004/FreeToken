"""Cold needle-in-a-haystack ladder: a unique random haystack per depth (nothing cached), the needle
at 60% depth. Gate: every depth found with cached=0. Records cold prefill and long-context decode.
usage: needle_ladder.py [approx_tokens ...]   (default 81920 262144 524288 955000)"""
import json
import random
import sys
import time

from common import model, post_status, stream

CITIES = ["Reno", "Sparks", "Carson", "Elko", "Ely", "Tonopah", "Fallon", "Winnemucca"]
depths = [int(x) for x in sys.argv[1:]] or [81920, 262144, 524288, 955000]


def line(rnd, i):
    return (f"Record {i}: shipment {rnd.randint(10000, 99999)} left {rnd.choice(CITIES)} "
            f"with {rnd.randint(1, 900)} crates of item {rnd.randint(100, 999)}.")


def tokens_per_line() -> float:
    """This tokenizer's tokens per haystack line, counted by the server on 2000 lines (22 if it cannot count):
    the depths are prompt tokens, whatever the tokenizer."""
    rnd = random.Random(1)
    sample = "\n".join(line(rnd, i) for i in range(2000))
    code, text = post_status("/v1/messages/count_tokens", {"model": model(), "messages": [{"role": "user", "content": sample}]})
    if code != 200:
        return 22.0
    return json.loads(text)["input_tokens"] / 2000


TPL = tokens_per_line()
print(f"haystack: {TPL:.2f} tokens per line", flush=True)
fail = 0
for idx, target in enumerate(depths):
    rnd = random.Random(time.time_ns() ^ (idx * 999983))
    code = f"PELICAN-{rnd.randint(1000, 9999)}-ORBIT"
    lines = [line(rnd, i) for i in range(max(100, int(target / TPL)))]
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
