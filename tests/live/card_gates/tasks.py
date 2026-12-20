"""GSM8K (first N) and HumanEval 164, thinking off, temperature 0, at most 4 requests at a time, with
the prompts and scoring of the Spark A/B suite so the numbers compare. Writes per-item results.
HumanEval programs are written to OUT/he/ and run by he_score.py inside a no-network sandbox.
Data: FT_DATA (default ~/.cache/freetoken/card-gates) holds gsm8k_test.jsonl and HumanEval.jsonl;
missing files are fetched from OpenAI's releases on GitHub.
usage: tasks.py OUTDIR [gsm_n]"""
import concurrent.futures as cf
import gzip
import json
import os
import re
import subprocess
import sys

from common import chat, content

DATA = os.environ.get("FT_DATA", os.path.expanduser("~/.cache/freetoken/card-gates"))
SOURCES = {
    "gsm8k_test.jsonl": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "HumanEval.jsonl": "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz",
}
OUT = sys.argv[1]
GSM_N = int(sys.argv[2]) if len(sys.argv) > 2 else 500
os.makedirs(f"{OUT}/he", exist_ok=True)
os.makedirs(DATA, exist_ok=True)


def fetch(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        url = SOURCES[name]
        raw = subprocess.run(["curl", "-4", "-sSfL", url], check=True, capture_output=True).stdout
        open(path, "wb").write(gzip.decompress(raw) if url.endswith(".gz") else raw)
    return [json.loads(line) for line in open(path)]


def ask(prompt):
    return content(chat([{"role": "user", "content": prompt}], max_tokens=1024, think=False, seed=1234))


def num(s):
    try:
        return float(s.replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def do_gsm(q):
    txt = ask("Solve the problem. Show brief working, then give the final answer on the last line as '#### <number>'.\n\n" + q["question"])
    m = re.findall(r"####\s*([-\d.,$]+)", txt) or re.findall(r"(-?[\d,]*\.?\d+)", txt)
    got, gold = (num(m[-1]) if m else None), num(q["answer"].split("####")[-1])
    return {"ok": got is not None and gold is not None and abs(got - gold) < 1e-6, "got": got, "gold": gold, "text": txt}


PRELUDE = "from typing import *\nimport math, re, string, collections, itertools, functools, heapq, bisect\n"


def do_he(p):
    txt = ask("Complete the following Python function. Reply with the whole function in one ```python code block and nothing else.\n\n" + p["prompt"])
    m = re.findall(r"```(?:python)?\n(.*?)```", txt, re.S)
    code = m[0] if m else txt
    if f"def {p['entry_point']}" not in code:
        code = p["prompt"] + code
    open(f"{OUT}/he/{p['task_id'].replace('/', '_')}.py", "w").write(
        PRELUDE + code + "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n")


gsm = fetch("gsm8k_test.jsonl")[:GSM_N]
with cf.ThreadPoolExecutor(4) as ex:
    res = list(ex.map(do_gsm, gsm))
json.dump(res, open(f"{OUT}/gsm8k.json", "w"))
right = sum(r["ok"] for r in res)
print(f"GSM8K first {len(gsm)}: {right}/{len(res)} = {100 * right / len(res):.1f}%", flush=True)
he = fetch("HumanEval.jsonl")
with cf.ThreadPoolExecutor(4) as ex:
    list(ex.map(do_he, he))
print(f"HumanEval: {len(he)} programs written to {OUT}/he", flush=True)
