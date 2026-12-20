"""Tool-call delivery: one listed tool (read_file) and one deferred tool that is NOT in request.tools
(read_mcp_resource), as Qwen Code sends them. Both calls must reach the client, non-stream and stream."""
import sys

from common import chat, stream

tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file from disk.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
msgs = [{"role": "system", "content": "Deferred tools are callable by name even when not listed: "
         "read_mcp_resource(server: string, uri: string) reads an MCP resource."},
        {"role": "user", "content": "In one turn, call BOTH tools in parallel: read_mcp_resource with server "
         "'docs' and uri 'file:///INSTRUCTIONS.md', and read_file with path 'README.md'. Do not answer in text."}]
r = chat(msgs, tools=tools, max_tokens=4000, think="low")
ch = r["choices"][0]
ns = [(c["function"]["name"], c["function"]["arguments"]) for c in ch["message"].get("tool_calls") or []]
print("non-stream calls:", ns, ch["finish_reason"])
s = stream(msgs, tools=tools, max_tokens=4000, think="low")
print("stream calls:", s["tool_names"], s["finish"])
want = {"read_mcp_resource", "read_file"}
ok = want <= {n for n, _ in ns} and want <= set(s["tool_names"].values())
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
