"""Flashback montage of every scored picture with its boxes (answer dashed green, kept box orange when right, red when
wrong): fast flips, then layered groups drifting out of the centre, then all pictures settling into one mosaic.
usage: python flashback_video.py EXACT_OUTPUTS.json OUT.mp4   (EXACT_OUTPUTS.json from exact_outputs.py; needs ffmpeg)"""
import json, math, os, random, subprocess, sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter

EXACT, OUT = sys.argv[1], sys.argv[2]
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
W, H, FPS = 1920, 1080, 30
FONT, FONT_B = "C:/Windows/Fonts/LeelawUI.ttf", "C:/Windows/Fonts/leelawdb.ttf"
f = lambda s, b=False: ImageFont.truetype(FONT_B if b else FONT, s)
GREEN, ORANGE, RED, BG = (46, 214, 140), (255, 159, 67), (255, 82, 82), (8, 10, 14)
SETS = {"train": "siitec_round1_train", "rot": "siitec_round1_rot", "var": "siitec_round1_var"}
rnd = random.Random(7)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def dashed_rect(d, b, col, w, dash=14):
    x1, y1, x2, y2 = b
    for (ax, ay, bx, by) in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        L = math.hypot(bx - ax, by - ay); n = max(1, int(L // dash))
        for k in range(0, n, 2):
            t0, t1 = k / n, min(1, (k + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=col, width=w)


outs = json.load(open(EXACT))
pics = []
for key, kept in outs.items():
    name, file = key.split("/", 1)
    if name not in SETS:
        continue
    pics.append((name, file, kept))
labels = {n: {r["file"]: r for r in json.load(open(f"{WORK}/{s}/labels.json"))["images"]} for n, s in SETS.items()}
rnd.shuffle(pics)
print(len(pics), "pictures", flush=True)

TH = 420


def boxed(name, file, kept, side, text=True):
    r = labels[name][file]
    im = Image.open(f"{WORK}/{SETS[name]}/images/{file}").convert("RGB")
    k = side / max(im.size); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    d = ImageDraw.Draw(im); lw = max(3, round(side / 105)); fs = max(15, round(side / 28))
    gt = r["boxes"]
    for g in gt:
        dashed_rect(d, [v * k for v in g["box"]], GREEN, lw, dash=max(14, lw * 4))
    good = True
    for lab, score, box in kept:
        hit = any(g["label"] == lab and iou(box, g["box"]) >= 0.3 for g in gt)
        good &= hit
        d.rectangle([v * k for v in box], outline=ORANGE if hit else RED, width=lw + 1)
        text and d.text((box[0] * k + 4, max(0, box[1] * k - fs - 4)), f"{lab.split('_', 1)[1]} {score:.2f}", font=f(fs, True),
               fill=ORANGE if hit else RED, stroke_width=2, stroke_fill=(0, 0, 0))
    for g in gt:
        good &= any(lab == g["label"] and iou(box, g["box"]) >= 0.3 for lab, _, box in kept)
    return im.convert("RGBA"), good, r["category"]


thumbs, minis, ok_flags, cats = [], [], [], []
for name, file, kept in pics:
    im, good, cat = boxed(name, file, kept, TH)
    thumbs.append(im); ok_flags.append(good); cats.append(cat); minis.append(im.convert("RGB").resize((60, 60), Image.BILINEAR))
big = {}
n_ok = sum(ok_flags); N = len(thumbs)
print(f"{n_ok} right, {N - n_ok} with an error", flush=True)


def ease(t):
    t = max(0.0, min(1.0, t)); return 0.5 - 0.5 * math.cos(math.pi * t)


def paste(canvas, im, cx, cy, scale, alpha, rot=0.0):
    w, h = max(1, int(im.width * scale)), max(1, int(im.height * scale))
    tile = im.resize((w, h), Image.BILINEAR)
    if rot:
        tile = tile.rotate(rot, expand=True, resample=Image.BILINEAR)
    if alpha < 1:
        a = tile.getchannel("A").point(lambda v: int(v * alpha)); tile.putalpha(a)
    canvas.alpha_composite(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)))


A_END, B_END, C_END = 210, 450, 660                  # frame where each phase ends
TOTAL = C_END
# phase A: flip times, from 6 frames per picture down to 1
flips, t, i = [], 0, 0
while t < A_END:
    dur = max(1, round(6 - 5 * (t / A_END) ** 0.8)); flips.append((t, dur, i % N)); t += dur; i += 1
# phase B: drifting particles
parts = []
for fr in range(A_END - 20, B_END):
    if fr % 2 == 0:
        a = rnd.uniform(0, 2 * math.pi); parts.append({"t0": fr, "i": rnd.randrange(N), "a": a, "v": rnd.uniform(9, 16),
                                                        "s0": rnd.uniform(0.25, 0.4), "rot": rnd.uniform(-8, 8), "life": rnd.randint(50, 75)})
    if (fr - A_END) % 45 == 0 and fr >= A_END:       # a group of one part bursts out in a ring
        cat = ["bottle", "hazelnut", "metal_nut"][((fr - A_END) // 45) % 3]
        idx = [k for k in range(N) if cats[k] == cat]; rnd.shuffle(idx)
        for j, k in enumerate(idx[:10]):
            a = 2 * math.pi * j / 10 + rnd.uniform(-0.1, 0.1)
            parts.append({"t0": fr, "i": k, "a": a, "v": 13, "s0": 0.3, "rot": 0, "life": 70, "group": cat})
# phase C: mosaic grid
COLS = 36; ROWS = math.ceil(N / COLS); CELL = min((W - 80) / COLS, (H - 250 - 60) / ROWS)
gx0 = (W - CELL * COLS) / 2; gy0 = 50
order = list(range(N)); rnd.shuffle(order)
GROUP_NAME = {"bottle": "ขวด", "hazelnut": "เฮเซลนัท", "metal_nut": "น็อต"}

proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
vign = Image.radial_gradient("L").resize((W, H)).point(lambda v: int(min(255, v * 1.15)))
for fr in range(TOTAL):
    c = Image.new("RGBA", (W, H), BG + (255,))
    if fr < A_END + 30:                                # flips (fade out at the start of phase B)
        cur = next(((t0, dur, k) for t0, dur, k in flips if t0 <= fr < t0 + dur), flips[-1])
        t0, dur, k = cur
        prog = (fr - t0) / dur
        fade = 1.0 if fr < A_END else 1 - (fr - A_END) / 30
        if k not in big:
            big.clear(); big[k] = boxed(*pics[k], 1000)[0]
        paste(c, big[k], W / 2, H / 2, 0.97 + 0.034 * prog, fade)
        if fr < A_END and dur <= 2 and (fr // dur) % 7 == 0:   # flash frames as it speeds up
            c.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, 70)))
    for p in parts:
        age = fr - p["t0"]
        if 0 <= age < p["life"]:
            u = age / p["life"]
            dist = p["v"] * age * (1 + 0.6 * u)
            x, y = W / 2 + math.cos(p["a"]) * dist, H / 2 + math.sin(p["a"]) * dist * 0.75
            alpha = min(1, age / 8) * (1 - ease((u - 0.6) / 0.4))
            paste(c, thumbs[p["i"]], x, y, p["s0"] + 0.5 * u, alpha * (0.75 if B_END - fr < 30 else 1), p["rot"])
    group = next((p["group"] for p in parts if p.get("group") and 0 <= fr - p["t0"] < 40), None)
    if group:
        d = ImageDraw.Draw(c); d.text((W / 2, H - 90), GROUP_NAME[group], font=f(64, True), fill=(255, 255, 255, 230), anchor="mm",
                                      stroke_width=3, stroke_fill=(0, 0, 0))
    if fr >= B_END - 40:                              # mosaic assembles
        d = ImageDraw.Draw(c)
        for rank, k in enumerate(order):
            start = B_END - 40 + rank * 0.18
            u = ease((fr - start) / 45)
            if u <= 0:
                continue
            gx = gx0 + (rank % COLS) * CELL + CELL / 2; gy = gy0 + (rank // COLS) * CELL + CELL / 2
            x, y = W / 2 + (gx - W / 2) * u, H / 2 + (gy - H / 2) * u
            size = CELL - 4
            tile = minis[k].resize((int(size), int(size)), Image.BILINEAR)
            c.paste(tile, (int(x - size / 2), int(y - size / 2)))
            if u > 0.95:
                d.rectangle([x - size / 2 - 1, y - size / 2 - 1, x + size / 2, y + size / 2], outline=GREEN if ok_flags[k] else RED, width=2)
        if fr > B_END + 60:
            a = int(255 * ease((fr - B_END - 60) / 30))
            d.rectangle([0, H - 200, W, H], fill=(8, 10, 14, min(235, a)))
            d.text((W / 2, H - 150), "DINO-VIII v3", font=f(58, True), fill=(255, 255, 255, a), anchor="mm")
            d.text((W / 2, H - 82), f"ตรวจ {N} ภาพ (ชุดฝึก · ชุดหมุน · ชุดทดสอบเพิ่ม) · ถูกทั้งภาพ {n_ok} · มีผิดหรือพลาด {N - n_ok} · ทุกกรอบจาก OWLv2",
                   font=f(32), fill=(220, 226, 232, a), anchor="mm")
    frame = Image.composite(c, Image.new("RGBA", (W, H), (0, 0, 0, 255)), vign.point(lambda v: 255 - v // 3)).convert("RGB")
    proc.stdin.write(frame.tobytes())
    if fr % 60 == 0:
        print("frame", fr, flush=True)
proc.stdin.close(); proc.wait()
print(f"wrote {OUT}: {TOTAL} frames, {TOTAL / FPS:.1f} s")
