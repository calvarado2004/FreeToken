"""Run the HumanEval programs tasks.py wrote, each in a sandbox with no network (bubblewrap: read-only
system, private /tmp, --unshare-net), 15 s each; exit 0 is a pass. Writes DIR/humaneval.json.
usage: he_score.py DIR"""
import glob
import json
import os
import shutil
import subprocess
import sys

d = sys.argv[1]
bwrap = shutil.which("bwrap")
if bwrap is None and os.environ.get("HE_UNSANDBOXED") != "1":
    sys.exit("needs bubblewrap (bwrap) to run model-written code without network; HE_UNSANDBOXED=1 skips the sandbox")
res = {}
for f in sorted(glob.glob(f"{d}/he/*.py")):
    cmd = [sys.executable, "-I", f]
    if bwrap:
        cmd = [bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
               "--ro-bind", f, "/tmp/prog.py", "--unshare-net", "--unshare-pid", "--die-with-parent",
               "--chdir", "/tmp", sys.executable, "-I", "/tmp/prog.py"]
    try:
        ok = subprocess.run(cmd, capture_output=True, timeout=15).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    res[os.path.basename(f)[:-3]] = ok
json.dump(res, open(f"{d}/humaneval.json", "w"))
print(f"HumanEval pass@1: {sum(res.values())}/{len(res)} = {100 * sum(res.values()) / len(res):.1f}%")
