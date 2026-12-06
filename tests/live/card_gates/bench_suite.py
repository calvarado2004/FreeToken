"""Decode benchmarks, streaming, after the first token.
  c1 N         single user: N chat prompts (effort low) and N code prompts (thinking off); medians
  distinct N   N users at once, each a different prompt: aggregate and per-user median
  copies N     N users at once on the same prompt
  conc 1 2 4   aggregate tok/s at each concurrency (prose, thinking off)
  history      the Spark history numbers: count / code / prose / prose_es medians of 3, C2 prose
               aggregate, and one salted ~22K-token cold prefill
usage: bench_suite.py MODE [N ...]"""
import concurrent.futures
import random
import statistics
import sys
import time

from common import stream

CHAT = [
    "Write a 350-word essay on the history of the printing press in Europe.",
    "Explain how TCP congestion control works: slow start, congestion avoidance, fast retransmit, fast recovery.",
    "Compare B-trees, LSM-trees, and hash indexes for write-heavy databases with concrete tradeoffs.",
    "Explain how HTTPS TLS 1.3 handshakes achieve 1-RTT forward secrecy step by step.",
    "Describe the differences between epoll, kqueue, and io_uring in modern Linux/BSD servers.",
    "Explain how garbage collectors handle generational hypotheses, write barriers, and stop-the-world pauses.",
    "Summarize the causes and consequences of the 1973 oil crisis in 350 words.",
    "Explain the CAP theorem and how Raft achieves consensus under network partitions.",
    "Describe how modern out-of-order CPUs use reorder buffers, register renaming, and branch prediction.",
]
CODE = [
    "Write a Python LRU cache class with get and put in O(1), with type hints and unit tests. Code only.",
    "Write a Python implementation of a Red-Black tree with insert and search, with type hints. Code only.",
    "Write a Rust lock-free ring buffer (SPSC) with push and pop methods and tests. Code only.",
    "Write a Python async HTTP/1.1 connection pool with max connections and idle timeout. Code only.",
    "Write a C++20 thread pool with futures, work stealing queue, and graceful shutdown. Code only.",
    "Write a Python SQL-like expression parser and evaluator using recursive descent. Code only.",
    "Write a Python implementation of Dijkstra and A* shortest path on weighted grids. Code only.",
    "Write a Python JSON streaming parser that yields top-level objects incrementally. Code only.",
    "Write a Python implementation of consistent hashing with virtual nodes and rebalancing. Code only.",
]


def one(p, max_tokens=400, think=False):
    return stream([{"role": "user", "content": p}], max_tokens=max_tokens, think=think)


def together(prompts, max_tokens=300):
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        res = list(ex.map(lambda p: one(p, max_tokens), prompts))
    wall = time.time() - t0
    return sum(r["tokens"] for r in res) / wall, statistics.median(r["tps"] for r in res), sum(r["tokens"] for r in res), wall


mode = sys.argv[1] if len(sys.argv) > 1 else "c1"
args = [int(x) for x in sys.argv[2:]]
one("Say hi.", 16)  # warm
if mode == "c1":
    n = args[0] if args else 9
    chat_r = [one(CHAT[i % 9], think="low") for i in range(n)]
    code_r = [one(CODE[i % 9]) for i in range(n)]
    for k, rs in (("chat", chat_r), ("code", code_r)):
        for i, r in enumerate(rs):
            print(f"c1 {k}[{i}]: {r['tps']:.1f} tok/s ({r['tokens']} tok, ttft={r['ttft']:.3f}s)", flush=True)
    print(f"SUMMARY c1 n={n}: chat_median={statistics.median(r['tps'] for r in chat_r):.1f} tok/s | "
          f"code_median={statistics.median(r['tps'] for r in code_r):.1f} tok/s | "
          f"ttft_median={statistics.median(r['ttft'] for r in chat_r + code_r):.3f}s")
elif mode in ("distinct", "copies"):
    n = args[0] if args else 16
    prompts = [f"[req {i}] " + CHAT[i % 9] for i in range(n)] if mode == "distinct" else [CHAT[0]] * n
    agg, per_user, tot, wall = together(prompts)
    print(f"SUMMARY {mode} C={n}: agg={agg:.1f} tok/s | per_user_median={per_user:.1f} tok/s | total={tot} tok in {wall:.2f}s")
elif mode == "conc":
    for c in args or [1, 2, 4]:
        agg, per_user, tot, wall = together([f"[c{c} u{i}] " + CHAT[i % 9] for i in range(c)], 400)
        print(f"SUMMARY conc C={c}: agg={agg:.1f} tok/s | per_user_median={per_user:.1f} tok/s", flush=True)
elif mode == "history":
    P = {"count": "Count from 1 to 100, separated by commas. Output only the numbers.",
         "code": "Write a Python LRU cache class with get and put in O(1), with type hints. Code only.",
         "prose": "Write a 350-word essay on the history of the printing press.",
         "prose_es": "Escribe un ensayo de 350 palabras sobre la historia de la imprenta."}
    for k, p in P.items():
        rates = [one(p, think="low")["tps"] for _ in range(3)]
        print(f"C1 {k:8s} decode tok/s: median {statistics.median(rates):6.1f}  runs {[round(x, 1) for x in rates]}", flush=True)
    agg, per_user, tot, wall = together([P["prose"]] * 2, 400)
    print(f"C2 prose aggregate: {agg:.1f} tok/s (wall, incl. TTFT); per-stream median {per_user:.1f}")
    rnd = random.Random(time.time_ns())
    doc = f"Session {rnd.randint(1, 10 ** 9)}. " + " ".join(
        f"Line {i}: value {rnd.randint(1, 99999)} recorded at station {i % 37}." for i in range(1400))
    r = one(doc + "\nHow many lines are there? Answer briefly.", 32)
    print(f"cold prefill: {r['prompt_tokens']} prompt tokens, TTFT {r['ttft']:.2f}s = {r['prompt_tokens'] / r['ttft']:.0f} tok/s")
else:
    sys.exit(f"unknown mode {mode}")
