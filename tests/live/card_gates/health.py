"""Service health: /health 200, /v1/models and /v1/stats answer, every rank's GPU busy with the model,
host MemAvailable, and (with FT_PERF_URL) the web UI gauges move while a streamed request runs:
running goes up and generation tokens grow tick by tick.
Env: FT_UNIT (systemd unit to check, optional), FT_PERF_URL (the switcher's /api/perf, optional)."""
import json
import os
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.request

from common import get, stats, stream

fail = 0


def check(name, ok, detail=""):
    global fail
    fail += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


code, body = get("/health")
check("/health 200", code == 200, body.decode()[:160])
code, body = get("/v1/models")
check("/v1/models", code == 200, body.decode()[:200])
s = stats()
kv = s.get("kv") or {}  # null while the engine has not published its pools yet
check("/v1/stats", "model" in s, f"modalities={s['model'].get('input_modalities')} ctx={s['model'].get('ctx')} "
      f"kv_pages={kv.get('total_pages')}x{kv.get('page_size')}")
unit = os.environ.get("FT_UNIT")
if unit:
    st = subprocess.run(["systemctl", "show", unit, "-p", "ActiveState", "-p", "NRestarts"], capture_output=True, text=True).stdout
    check(f"unit {unit}", "ActiveState=active" in st, st.replace("\n", " "))
if os.path.exists("/proc/meminfo"):
    avail = next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemAvailable")) / 1048576
    check("host MemAvailable", avail > 32, f"{avail:.1f} GiB")
if shutil.which("nvidia-smi"):
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    print("     GPU memory (MiB): " + " | ".join(out))

perf = os.environ.get("FT_PERF_URL")
if perf:
    ctx = ssl._create_unverified_context()

    def sample():
        return json.load(urllib.request.urlopen(perf, timeout=10, context=ctx))

    ticks = []
    t = threading.Thread(target=lambda: stream([{"role": "user", "content": "Write a 300-word story about a lighthouse."}],
                                               max_tokens=500, think=False))
    t.start()
    while t.is_alive():
        try:
            p = sample()
        except Exception as e:  # noqa: BLE001
            p = {"ok": False, "error": repr(e)}
        ticks.append(p)
        time.sleep(1)
    t.join()
    oks = [p for p in ticks if p.get("ok")]
    gen = [((p.get("totals") or {}).get("generation_tokens")) for p in oks]
    running = [((p.get("instant") or {}).get("running")) for p in oks]
    tps = [((p.get("throughput") or {}).get("generation_tps")) for p in oks]
    check("web UI gauges: samples ok", len(oks) == len(ticks) and oks,
          f"{len(oks)}/{len(ticks)} ok" + ("" if oks else f", e.g. {ticks[0].get('error')!r}" if ticks else ""))
    if oks:
        check("web UI gauges: running ticks up", any((r or 0) >= 1 for r in running), f"running={running}")
        check("web UI gauges: generation tokens grow", len({g for g in gen if g is not None}) > 2, f"generation_tokens={gen}")
        print(f"     generation_tps per tick: {[round(x or 0, 1) for x in tps]}")
print("PASS" if not fail else f"FAIL ({fail})")
sys.exit(1 if fail else 0)
