"""Shared client for the live card gates: one OpenAI-compatible endpoint, standard library only.

Env:
  FT_URL       endpoint base (default https://127.0.0.1:8081)
  FT_MODEL     served model name (default: the first id /v1/models lists)
  FT_API_KEY   bearer key, if the server requires one
  FT_VERIFY=1  verify the TLS certificate (default off: the gates usually run on the host itself,
               against 127.0.0.1, where a certificate for the public name cannot match)
"""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request

URL = os.environ.get("FT_URL", "https://127.0.0.1:8081").rstrip("/")
KEY = os.environ.get("FT_API_KEY", "")
CTX = None if os.environ.get("FT_VERIFY") == "1" else ssl._create_unverified_context()

# thinking off in every spelling a template reads; effort "none" quantizes to "off" in FreeToken
THINK_OFF = {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}


def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    return h


def get(path: str, timeout: float = 30) -> tuple[int, bytes]:
    req = urllib.request.Request(URL + path, headers=_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def model() -> str:
    name = os.environ.get("FT_MODEL")
    if name:
        return name
    return json.loads(get("/v1/models")[1])["data"][0]["id"]


def post(path: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), _headers())
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return json.load(r)


def post_status(path: str, body: dict, timeout: float = 600) -> tuple[int, str]:
    """(HTTP status, body text) without raising: for the requests a gate expects to be refused."""
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), _headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


def chat(messages, *, max_tokens=512, temperature=0.0, think=None, **extra) -> dict:
    """Non-streaming chat; think=None keeps the model default, False turns thinking off, a string sets the effort."""
    body = {"model": model(), "messages": messages, "max_tokens": max_tokens, "temperature": temperature, **extra}
    if think is False:
        body.update(THINK_OFF)
    elif isinstance(think, str):
        body["reasoning_effort"] = think
    return post("/v1/chat/completions", body)


def content(resp: dict) -> str:
    return resp["choices"][0]["message"].get("content") or ""


def reasoning(resp: dict) -> str:
    m = resp["choices"][0]["message"]
    return m.get("reasoning_content") or m.get("reasoning") or ""


def stream(messages, *, max_tokens=400, temperature=0.0, think=None, timeout=3600, **extra) -> dict:
    """Streaming chat with timing. Returns ttft, decode tok/s after the first token, wall, usage and text."""
    body = {"model": model(), "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "stream": True, "stream_options": {"include_usage": True}, **extra}
    if think is False:
        body.update(THINK_OFF)
    elif isinstance(think, str):
        body["reasoning_effort"] = think
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), _headers())
    t0 = time.time()
    tf = None
    text, reason, usage, finish, tool_names = [], [], {}, None, {}
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("choices"):
                ch = d["choices"][0]
                dl = ch.get("delta") or {}
                c = dl.get("content") or ""
                rc = dl.get("reasoning_content") or dl.get("reasoning") or ""
                if (c or rc or dl.get("tool_calls")) and tf is None:
                    tf = time.time()
                if c:
                    text.append(c)
                if rc:
                    reason.append(rc)
                for tc in dl.get("tool_calls") or []:
                    if (tc.get("function") or {}).get("name"):
                        tool_names[tc.get("index", 0)] = tc["function"]["name"]
                finish = ch.get("finish_reason") or finish
            if d.get("usage"):
                usage = d["usage"]
    te = time.time()
    ct = usage.get("completion_tokens") or 0
    ttft = (tf - t0) if tf else te - t0
    decode_s = te - (tf or te)
    return {
        "ttft": ttft, "wall": te - t0, "tokens": ct, "prompt_tokens": usage.get("prompt_tokens") or 0,
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "tps": (ct - 1) / decode_s if ct > 1 and decode_s > 0 else 0.0,
        "text": "".join(text), "reasoning": "".join(reason), "finish": finish, "tool_names": tool_names,
    }


def stats() -> dict:
    """FreeToken's /v1/stats (its counters; it serves no Prometheus /metrics)."""
    return json.loads(get("/v1/stats")[1])
