"""Rig-health probe: count 1..100 at temperature 0, 3 reps; the output must be exact.

With MTP on, also reports the draft acceptance FreeToken's /v1/stats counts over each rep."""
import sys
import time

from common import chat, content, stats

P = "Count from 1 to 100. Output only the numbers, one per line, nothing else."
bad = 0
for rep in range(3):
    s0 = stats().get("speculative") or {}
    t = time.time()
    r = chat([{"role": "user", "content": P}], max_tokens=600, think=False)
    s1 = stats().get("speculative") or {}
    ok = [x.strip() for x in content(r).split("\n") if x.strip()] == [str(i) for i in range(1, 101)]
    bad += not ok
    acc = ""
    if s1:
        a = (s1.get("accepted_tokens") or 0) - (s0.get("accepted_tokens") or 0)
        d = (s1.get("drafted_tokens") or 0) - (s0.get("drafted_tokens") or 0)
        acc = f" accept {a / max(d, 1):.3f} ({a}/{d})"
    print(f"count100 rep{rep}: {r['usage']['completion_tokens']} tok in {time.time() - t:.1f}s{acc} output_exact={ok}", flush=True)
print("PASS" if not bad else f"FAIL ({bad} inexact)")
sys.exit(1 if bad else 0)
