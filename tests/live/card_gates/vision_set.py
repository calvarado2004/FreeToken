"""The frozen vision set (vision/answers.json, made by vision/make_vision_set.py): 44 images with
exact answers (counting, reading a code, colour by position, bar chart, above/below, two images in
one prompt) and 8 video clips. Thinking off, temperature 0, two requests at a time.
A server that serves images only must refuse each clip cleanly (HTTP 4xx), never crash or answer.
usage: vision_set.py OUT.json"""
import base64
import concurrent.futures as cf
import json
import os
import re
import sys

from common import THINK_OFF, model, post_status

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision")
OPTIONS = {"video-dir": ["left-to-right", "right-to-left", "top-to-bottom", "bottom-to-top"], "video-half": ["first", "second"]}


def part(name):
    b64 = base64.b64encode(open(os.path.join(D, name), "rb").read()).decode()
    if name.endswith(".mp4"):
        return {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64}"}}
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def norm(s):
    s = (s or "").strip().lower().replace(" ", "-").strip(".-`*\"'")
    return re.sub(r"^(the-)?", "", s)


def grade(item, got):
    if norm(got) == norm(item["a"]):
        return True
    opts = OPTIONS.get("video-dir" if "direction" in item["q"] else "video-half" if "half" in item["q"] else "")
    if not opts:
        return False
    text = re.sub(r"[\s_]+", "-", (got or "").lower())
    return [o for o in opts if re.search(rf"(^|[^a-z]){o}([^a-z]|$)", text)] == [norm(item["a"])]


def ask(item):
    body = {"model": model(), "max_tokens": 600, "temperature": 0, "seed": 1234, **THINK_OFF,
            "messages": [{"role": "system", "content": "Answer with only the requested word, code or number. No explanation."},
                         {"role": "user", "content": [part(f) for f in item["files"]] + [{"type": "text", "text": item["q"]}]}]}
    code, text = post_status("/v1/chat/completions", body)
    video = any(f.endswith(".mp4") for f in item["files"])
    if code != 200:
        return {"id": item["id"], "kind": item["kind"], "video": video, "want": item["a"], "got": f"HTTP {code}: {text[:160]}",
                "status": code, "ok": False}
    got = json.loads(text)["choices"][0]["message"].get("content") or ""
    return {"id": item["id"], "kind": item["kind"], "video": video, "want": item["a"], "got": got.strip(), "status": code,
            "ok": grade(item, got)}


items = json.load(open(os.path.join(D, "answers.json")))
with cf.ThreadPoolExecutor(2) as ex:
    res = list(ex.map(ask, items))
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "vision.json", "w"), indent=1)
images = [r for r in res if not r["video"]]
clips = [r for r in res if r["video"]]
for r in images:
    if not r["ok"]:
        print(f"  wrong {r['id']:12} want {r['want']!r} got {r['got'][:120]!r}")
for kind in dict.fromkeys(r["kind"] for r in images):
    k = [r for r in images if r["kind"] == kind]
    print(f"{kind:8} {sum(r['ok'] for r in k):2d}/{len(k)}")
print(f"images: {sum(r['ok'] for r in images)}/{len(images)} correct")
answered = sum(r["status"] == 200 for r in clips)
refused = sum(400 <= r["status"] < 500 for r in clips)
print(f"video: {sum(r['ok'] for r in clips)}/{len(clips)} correct, {answered} answered, {refused} refused with 4xx, "
      f"{len(clips) - answered - refused} other")
