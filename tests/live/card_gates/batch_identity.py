"""Batch-vs-solo greedy identity: each prompt alone, then N at once for ROUNDS rounds; every batched
answer must equal its solo answer byte for byte. usage: batch_identity.py N ROUNDS"""
import sys
import threading

from common import chat, content

PROMPTS = [
    "Write a detailed explanation of how a B-tree insertion splits nodes, with a worked example of order 4.",
    "Write a Python function that parses ISO 8601 durations like P3DT4H5M6S, with tests, and explain each step.",
    "Describe the history of the printing press in Europe from 1440 to 1600, city by city.",
    "Explain how TCP congestion control works: slow start, congestion avoidance, fast retransmit, fast recovery.",
]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def ask(p):
    return content(chat([{"role": "user", "content": p}], max_tokens=400, think=False))


alone = [ask(p) for p in PROMPTS[:N]]
print("alone:", [len(a) for a in alone], "chars", flush=True)
# the baseline: is greedy decoding even repeatable with nothing else running? If solo runs already
# differ, the batched differences below are not a batching effect.
again = [ask(p) for p in PROMPTS[:N]]
solo_same = sum(a == b for a, b in zip(alone, again))
print(f"solo vs solo: {solo_same}/{N} identical", flush=True)
bad = 0
for rnd in range(ROUNDS):
    out = [None] * N

    def run(i):
        out[i] = ask(PROMPTS[i])

    ts = [threading.Thread(target=run, args=(i,)) for i in range(N)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for i in range(N):
        if out[i] == alone[i]:
            print(f"round {rnd} prompt {i}: same", flush=True)
        else:
            bad += 1
            k = next((j for j, (a, b) in enumerate(zip(out[i], alone[i])) if a != b), min(len(out[i]), len(alone[i])))
            print(f"round {rnd} prompt {i}: DIFFERS at char {k} of {len(alone[i])}", flush=True)
print("RESULT", "PASS" if bad == 0 else f"FAIL ({bad} of {N * ROUNDS} differ; solo repeat {solo_same}/{N} identical)", flush=True)
sys.exit(0 if bad == 0 else 1)
