# Build the frozen vision set in vision/: 44 images and 8 clips with exact
# answers, from one seed. Run once on the Mac (PIL, ffmpeg, Arial); the output
# is committed, so every arm sees the same pixels and the head needs neither.
# usage: python3 make_vision_set.py
import json, os, random, shutil, subprocess, tempfile
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision")
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
R = random.Random(20261016)
COLORS = {"red": (220, 30, 30), "green": (30, 160, 60), "blue": (30, 60, 220), "yellow": (240, 200, 0),
          "black": (20, 20, 20), "orange": (245, 130, 20), "purple": (130, 40, 170)}
items = []

def canvas(w=448, h=448):
    im = Image.new("RGB", (w, h), (250, 250, 250)); return im, ImageDraw.Draw(im)

def save(im, name):
    im.save(os.path.join(OUT, name)); return name

def add(kind, files, q, a):
    items.append({"id": f"{kind}-{sum(i['kind'] == kind for i in items)}", "kind": kind,
                  "files": files, "q": q, "a": a})

def free_spots(n, r, w=448, h=448):
    spots = []
    while len(spots) < n:
        x, y = R.randint(r + 8, w - r - 8), R.randint(r + 8, h - r - 8)
        if all((x - a) ** 2 + (y - b) ** 2 > (2 * r + 14) ** 2 for a, b in spots):
            spots.append((x, y))
    return spots

def main():
    shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
    for k in [2, 3, 4, 5, 6, 7, 8, 9, 5, 7]:                      # counting
        im, d = canvas()
        for x, y in free_spots(k, 26):
            d.ellipse([x - 26, y - 26, x + 26, y + 26], fill=COLORS["blue"])
        add("count", [save(im, f"count-{len(items)}.png")],
            "How many circles are in this image? Reply with only the number.", str(k))
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"                 # no 0/O, 1/I
    for i in range(10):                                           # reading text
        code = "".join(R.choice(alphabet) for _ in range(6))
        im, d = canvas(560, 200)
        d.text((40, 50), code, font=ImageFont.truetype(FONT, 88), fill=COLORS["black"])
        add("ocr", [save(im, f"ocr-{i}.png")],
            "What code is written in this image? Reply with only the code.", code)
    for i in range(8):                                            # colour by position
        names = R.sample(sorted(COLORS), 3)
        im, d = canvas(600, 220)
        for j, n in enumerate(names):
            d.rectangle([40 + j * 190, 50, 40 + j * 190 + 140, 190], fill=COLORS[n])
        pos = R.choice(["left", "middle", "right"])
        add("color", [save(im, f"color-{i}.png")],
            f"There are three squares in a row. What color is the {pos} square? Reply with one word.",
            names[["left", "middle", "right"].index(pos)])
    for i in range(6):                                            # bar chart
        vals = R.sample(range(10, 95), 5)
        im, d = canvas(560, 400); f = ImageFont.truetype(FONT, 28)
        d.line([40, 350, 540, 350], fill=COLORS["black"], width=3)
        for j, v in enumerate(vals):
            x = 70 + j * 95
            d.rectangle([x, 350 - v * 3.2, x + 60, 350], fill=COLORS["green"])
            d.text((x + 18, 358), "ABCDE"[j], font=f, fill=COLORS["black"])
        add("chart", [save(im, f"chart-{i}.png")],
            "Which bar in this chart is the tallest? Reply with only its letter.", "ABCDE"[vals.index(max(vals))])
    for i in range(6):                                            # spatial relation
        im, d = canvas()
        above = i % 2 == 0
        xr, xb = R.randint(60, 380), R.randint(60, 380)
        yr, yb = (R.randint(40, 150), R.randint(290, 390)) if above else (R.randint(290, 390), R.randint(40, 150))
        d.ellipse([xr - 30, yr - 30, xr + 30, yr + 30], fill=COLORS["red"])
        d.rectangle([xb - 30, yb - 30, xb + 30, yb + 30], fill=COLORS["blue"])
        add("spatial", [save(im, f"spatial-{i}.png")],
            "Is the red circle above or below the blue square? Reply with one word: above or below.",
            "above" if above else "below")
    for i in range(4):                                            # two images in one prompt
        nums = [R.randint(11, 59), R.randint(11, 59)]; files = []
        for j, n in enumerate(nums):
            im, d = canvas(320, 220)
            d.text((80, 40), str(n), font=ImageFont.truetype(FONT, 110), fill=COLORS["purple"])
            files.append(save(im, f"pair-{i}-{j}.png"))
        add("multi", files, "Each of the two images shows one number. What is the sum of the two numbers? "
            "Reply with only the number.", str(sum(nums)))
    clips()
    json.dump(items, open(os.path.join(OUT, "answers.json"), "w"), indent=1)
    print(len([i for i in items if i["kind"] != "video"]), "images,", len([i for i in items if i["kind"] == "video"]), "clips")

def clip(name, frames):
    with tempfile.TemporaryDirectory() as t:
        for k, im in enumerate(frames):
            im.save(f"{t}/f{k:03d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", f"{t}/f%03d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        os.path.join(OUT, name)], check=True)
    return name

def clips():
    N = 16
    q_dir = ("In which direction does the red square move during the video? Reply with one of: "
             "left-to-right, right-to-left, top-to-bottom, bottom-to-top.")
    for way in ["left-to-right", "right-to-left", "top-to-bottom", "bottom-to-top"]:
        frames = []
        for k in range(N):
            im, d = canvas(256, 256); s = 10 + int(196 * k / (N - 1))
            p = {"left-to-right": (s, 108), "right-to-left": (206 - s + 10, 108),
                 "top-to-bottom": (108, s), "bottom-to-top": (108, 206 - s + 10)}[way]
            d.rectangle([p[0], p[1], p[0] + 40, p[1] + 40], fill=COLORS["red"]); frames.append(im)
        add("video", [clip(f"video-{way}.mp4", frames)], q_dir, way)
    for half in ["first", "second"]:
        frames = []
        for k in range(N):
            im, d = canvas(256, 256)
            d.rectangle([20, 20, 60, 60], fill=COLORS["black"])  # constant reference mark
            if (k < N // 2) == (half == "first"):
                d.ellipse([100, 100, 160, 160], fill=COLORS["blue"])
            frames.append(im)
        add("video", [clip(f"video-circle-{half}.mp4", frames)],
            "Is the blue circle visible in the first half or the second half of the video? Reply with one word: first or second.", half)
    for n in [2, 3]:
        frames = []
        on = {k for f in range(n) for k in range(1 + f * 6, 4 + f * 6)}    # 3 frames on, 3 off
        for k in range(N if n == 2 else 20):
            im, d = canvas(256, 256)
            if k in on:
                d.rectangle([90, 90, 166, 166], fill=COLORS["green"])
            frames.append(im)
        add("video", [clip(f"video-flash-{n}.mp4", frames)],
            "A green square appears and disappears during the video. How many separate times does it appear? "
            "Reply with only the number.", str(n))

if __name__ == "__main__":
    main()
