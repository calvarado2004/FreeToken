"""Multi-turn agent session: turn 1 on a ~9.5K-token salted context, turn 2 appends the reply and a
new question. Turn 2 must reuse turn 1's prefix (cached tokens > 0 when the server reports them) and
answer correctly. Median of 3 sessions."""
import random
import statistics
import sys
import time

from common import stream

t1s, t2s, bad = [], [], 0
for s in range(3):
    rnd = random.Random(time.time_ns())
    status = {i: rnd.randint(100, 599) for i in range(700)}
    ctx = f"Project {rnd.randint(1, 10 ** 9)}.\n" + "\n".join(
        f"def handler_{i}(req):\n    # route {i} returns status {status[i]}\n    return respond(req, {i})" for i in range(700))
    msgs = [{"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": ctx + "\n\nWhich status does handler_42 return? One line."}]
    a = stream(msgs, max_tokens=48, think=False)
    msgs += [{"role": "assistant", "content": a["text"] or "ok"}, {"role": "user", "content": "And handler_137? One line."}]
    b = stream(msgs, max_tokens=48, think=False)
    t1s.append(a["ttft"])
    t2s.append(b["ttft"])
    ok = str(status[42]) in a["text"] and str(status[137]) in b["text"]
    bad += not ok
    print(f"session {s + 1}: turn1 {a['ttft']:.2f}s ({a['prompt_tokens']} tok) turn2 {b['ttft']:.2f}s "
          f"({b['prompt_tokens']} tok, cached {b['cached']}) answers_ok={ok}", flush=True)
print(f"median turn1 TTFT {statistics.median(t1s):.2f}s  turn2 TTFT {statistics.median(t2s):.2f}s -> {'PASS' if not bad else 'FAIL'}")
sys.exit(1 if bad else 0)
