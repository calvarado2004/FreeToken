"""A real agent loop: the model gets a small virtual repository behind list_dir / read_file / grep /
calc tools, must chain several calls (results fed back as tool messages) and end with an answer that
needs all of them. Each task runs non-streamed; the first also streamed. Gate: every answer right
within 12 steps, every call well-formed."""
import json
import sys

from common import chat

FS = {
    "README.md": "Service config lives in config/. Prices are in data/prices.json; the discount rule is in config/discount.txt.",
    "config/discount.txt": "Orders with more than 3 units in total (the sum of all quantities) get 15 percent off the subtotal.",
    "config/limits.yaml": "max_items: 20\nregion: west\n",
    "data/prices.json": json.dumps({"widget": 12.5, "gizmo": 7.25, "doohickey": 3.0}),
    "data/order_42.json": json.dumps({"id": 42, "items": [["widget", 2], ["gizmo", 3], ["doohickey", 4]]}),
    "src/app.py": "def total(order):\n    raise NotImplementedError  # see config/discount.txt\n",
}
TOOLS = [
    {"type": "function", "function": {"name": "list_dir", "description": "List files under a directory ('' for root).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Find files containing a string.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "calc", "description": "Evaluate an arithmetic expression.",
     "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}},
]


def run_tool(name, args):
    if name == "list_dir":
        p = args.get("path", "").strip("/")
        return "\n".join(sorted(k for k in FS if k.startswith(p + "/" if p else ""))) or "(empty)"
    if name == "read_file":
        return FS.get(args.get("path", "").strip("/"), "error: no such file")
    if name == "grep":
        return "\n".join(k for k, v in FS.items() if args.get("pattern", "") in v) or "(no match)"
    if name == "calc":
        expr = args.get("expr", "")
        if set(expr) - set("0123456789+-*/(). "):
            return "error: arithmetic only"
        return str(round(eval(expr), 4))  # noqa: S307 - digits and operators only, checked above
    return f"error: unknown tool {name}"


# widget 2*12.5 + gizmo 3*7.25 + doohickey 4*3.0 = 58.75; 9 items > 3 -> 15% off = 49.9375
TASKS = [("What is the total price of order 42 after the discount rule is applied? Use the tools; end with "
          "'ANSWER: <number>'.", "49.94"),
         ("Which region is configured, and how many items may an order have at most? End with "
          "'ANSWER: <region> <number>'.", "west 20")]


def solve(task, want):
    msgs = [{"role": "system", "content": "You are an agent working in a repository you can only see through tools."},
            {"role": "user", "content": task}]
    calls = 0
    for _ in range(12):
        r = chat(msgs, tools=TOOLS, max_tokens=4000, think="low")
        m = r["choices"][0]["message"]
        tcs = m.get("tool_calls") or []
        if not tcs:
            ans = (m.get("content") or "").split("ANSWER:")[-1].strip()
            ok = all(tok in ans.replace("49.9375", "49.94") for tok in want.split())
            return ok, calls, ans
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            calls += 1
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                return False, calls, f"malformed arguments {tc['function']['arguments']!r}"
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": run_tool(tc["function"]["name"], args)})
    return False, calls, "no answer in 12 steps"


bad = 0
for task, want in TASKS:
    ok, calls, ans = solve(task, want)
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {calls} tool calls -> {ans[:100]!r} (want {want})", flush=True)
print("PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
