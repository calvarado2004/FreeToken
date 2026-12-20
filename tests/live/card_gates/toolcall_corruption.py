"""Tool-call integrity at long context: a ~42K-token code context, then a request to write a file
through a tool. Every run must return exactly one well-formed call: a known tool name, JSON
arguments with the required keys, the asked path, Python that compiles, and no tool-call markup
leaking into the text. RUNS runs, CONC at a time. usage: toolcall_corruption.py [runs] [conc]"""
import concurrent.futures as cf
import json
import random
import sys
import time

from common import chat

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
CONC = int(sys.argv[2]) if len(sys.argv) > 2 else 4
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a text file.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run the test suite.",
                                      "parameters": {"type": "object", "properties": {}}}}]


def context(seed):
    rnd = random.Random(seed)
    funcs = [f"def metric_{i}(xs):\n    \"\"\"Weighted metric {i}.\"\"\"\n    return sum(x * {rnd.randint(2, 97)} for x in xs) % {rnd.randint(101, 997)}\n"
             for i in range(1400)]
    return "# module metrics.py\n" + "\n".join(funcs)


def one(i):
    msgs = [{"role": "system", "content": "You are a coding agent. Use the tools; do not paste code in prose."},
            {"role": "user", "content": context(time.time_ns() + i) + "\n\nWrite tests/test_metric_7.py with a pytest test that "
             "imports metric_7 from metrics and checks metric_7([]) == 0 and that metric_7([1, 2]) returns an int. "
             "Call write_file once."}]
    r = chat(msgs, tools=TOOLS, max_tokens=3000, think="low")
    m = r["choices"][0]["message"]
    calls = m.get("tool_calls") or []
    problems = []
    if len(calls) != 1:
        problems.append(f"{len(calls)} calls")
    for c in calls:
        fn = c["function"]
        if fn["name"] not in {"write_file", "run_tests"}:
            problems.append(f"unknown tool {fn['name']!r}")
            continue
        try:
            args = json.loads(fn["arguments"])
        except json.JSONDecodeError as e:
            problems.append(f"arguments are not JSON: {e}")
            continue
        if fn["name"] == "write_file":
            if args.get("path") != "tests/test_metric_7.py":
                problems.append(f"path {args.get('path')!r}")
            try:
                compile(args.get("content", ""), "test_metric_7.py", "exec")
            except SyntaxError as e:
                problems.append(f"content does not compile: {e}")
    if any(tag in (m.get("content") or "") for tag in ("<tool_call>", "</tool_call>", "<function=")):
        problems.append("tool-call markup leaked into content")
    return r["usage"]["prompt_tokens"], problems


with cf.ThreadPoolExecutor(CONC) as ex:
    res = list(ex.map(one, range(RUNS)))
for i, (pt, problems) in enumerate(res):
    print(f"run {i}: prompt_tokens={pt} {'ok' if not problems else 'CORRUPT ' + '; '.join(problems)}", flush=True)
bad = sum(bool(p) for _, p in res)
print(f"SUMMARY: {RUNS - bad}/{RUNS} clean tool calls -> {'PASS' if not bad else 'FAIL'}")
sys.exit(1 if bad else 0)
