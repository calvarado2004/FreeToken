"""Cold prefill ladder: a unique random document per size (cached=0); engine prefill tok/s (to the
first token) and end-to-end wall tok/s. usage: prefill_ladder.py WORDS [WORDS ...]"""
import random
import sys
import time

from common import stream

VOCAB = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()
for words in map(int, sys.argv[1:]):
    rnd = random.Random(time.time_ns())
    doc = "\n".join(f"line {i}: " + " ".join(rnd.choice(VOCAB) for _ in range(10)) + f" {rnd.randrange(10 ** 6)}"
                    for i in range(words // 12))
    r = stream([{"role": "user", "content": doc + "\nHow many lines are there? Answer briefly."}], max_tokens=8, think=False)
    pt = r["prompt_tokens"]
    print(f"OK   words={words} prompt_tokens={pt} cached={r['cached']} ttft={r['ttft']:.2f}s "
          f"({pt / r['ttft']:.0f} tok/s) wall={r['wall']:.2f}s ({pt / r['wall']:.0f} tok/s)", flush=True)
