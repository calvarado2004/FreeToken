"""Vision smoke: 1, 2 and MAX images in one prompt (each must be described correctly), a broken
image refused with a 4xx while the server keeps serving, a text follow-up in the same conversation,
and the prefix / encoder cache reused when the same image prompt comes back.
usage: vision_smoke.py [max_images]   (default 8)"""
import base64
import io
import sys
import time

from common import THINK_OFF, chat, content, get, model, post_status, stream

try:
    from PIL import Image, ImageDraw
except ImportError:
    sys.exit("needs Pillow")

COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "black", "pink", "brown", "gray", "cyan", "white"]
RGB = {"red": (220, 30, 30), "blue": (30, 60, 220), "green": (30, 160, 60), "yellow": (240, 220, 30),
       "purple": (130, 40, 170), "orange": (250, 140, 20), "black": (0, 0, 0), "pink": (250, 150, 200),
       "brown": (120, 70, 30), "gray": (128, 128, 128), "cyan": (40, 220, 230), "white": (255, 255, 255)}


def square(color, size=448):
    img = Image.new("RGB", (size, size), (255, 255, 255) if color != "white" else (40, 40, 40))
    ImageDraw.Draw(img).rectangle([size // 6, size // 6, size * 5 // 6, size * 5 // 6], fill=RGB[color])
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}


fail = 0


def check(name, ok, detail=""):
    global fail
    fail += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


MAX = int(sys.argv[1]) if len(sys.argv) > 1 else 8
for n in (1, 2, MAX):
    colors = COLORS[:n]
    msg = [{"role": "user", "content": [square(c) for c in colors] + [{"type": "text", "text":
            f"There are {n} images. For each image in order, name the colour of the big square, one lowercase word per "
            "image, comma separated, nothing else."}]}]
    t = time.time()
    r = chat(msg, max_tokens=200, think=False)
    got = [w.strip(" .") for w in content(r).lower().split(",")]
    check(f"{n}-image prompt", got == colors, f"got={got} prompt_tokens={r['usage']['prompt_tokens']} {time.time() - t:.1f}s")

code, text = post_status("/v1/chat/completions", {"model": model(), "max_tokens": 20, **THINK_OFF, "messages": [{"role": "user", "content": [
    # "not an image" with a PNG label: the decoder must refuse it, not crash a rank
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,bm90IGFuIGltYWdl"}},
    {"type": "text", "text": "What is this?"}]}]})
check("broken image refused with 4xx", 400 <= code < 500, f"status={code} body={text[:120]!r}")
check("server still healthy after the broken image", get("/health")[0] == 200)

img = square("green")
conv = [{"role": "user", "content": [img, {"type": "text", "text": "What colour is the square? One word."}]}]
a = chat(conv, max_tokens=20, think=False)
conv += [{"role": "assistant", "content": content(a)},
         {"role": "user", "content": "Name a fruit that usually has that colour. One word."}]
b = chat(conv, max_tokens=20, think=False)
check("text follow-up after an image", "green" in content(a).lower() and len(content(b).strip()) > 0,
      f"turn1={content(a)!r} turn2={content(b)!r}")

# the same image prompt twice: the second must reuse the cached prefix (and with it the encoder output)
salt = f"Request {time.time_ns()}."
msg = [{"role": "user", "content": [square("purple", 896), {"type": "text", "text": salt + " What colour is the square? One word."}]}]
first = stream(msg, max_tokens=8, think=False)
second = stream(msg, max_tokens=8, think=False)
check("prefix / encoder cache reused on a repeated image prompt",
      second["cached"] > 0 and "purple" in second["text"].lower(),
      f"first ttft {first['ttft']:.2f}s cached {first['cached']} | second ttft {second['ttft']:.2f}s cached {second['cached']} "
      f"of {second['prompt_tokens']}")
print("PASS" if not fail else f"FAIL ({fail})")
sys.exit(1 if fail else 0)
