"""Opening clip: the flipping picture pulls back into the centre of a 3x3 wall while eight more flipping panels (each its
own group: bottles, hazelnuts, nuts, pictures with an error, ...) fly in and lock around it, then all speed up and freeze
on the DINO-VIII v3 title. Pictures carry their boxes (answer dashed green, kept box orange when right, red when wrong).
usage: python flash_wall.py EXACT_OUTPUTS.json OUT.mp4"""
import importlib.util, json, math, os, random, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw

EXACT, OUT = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("fb", Path(__file__).with_name("flashback_video.py"))
src = Path(spec.origin).read_text(encoding="utf-8")
ns = {"__name__": "fb_lib"}
exec(compile(src.split("\nthumbs, minis, ok_flags, cats = [], [], [], []")[0].replace("EXACT, OUT = sys.argv[1], sys.argv[2]",
     f"EXACT, OUT = {EXACT!r}, {OUT!r}"), "flashback_video", "exec"), ns)       # reuse its loading and box drawing
pics, labels, boxed, f = ns["pics"], ns["labels"], ns["boxed"], ns["f"]


def ease(t):
    t = max(0.0, min(1.0, t)); return 0.5 - 0.5 * math.cos(math.pi * t)


def paste(canvas, im, cx, cy, scale, alpha, rot=0.0):
    w, h = max(1, int(im.width * scale)), max(1, int(im.height * scale))
    tile = im.resize((w, h), Image.BILINEAR)
    if rot:
        tile = tile.rotate(rot, expand=True, resample=Image.BILINEAR)
    if alpha < 1:
        tile.putalpha(tile.getchannel("A").point(lambda v: int(v * alpha)))
    canvas.alpha_composite(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)))
W, H, FPS, BG = 1920, 1080, 30, (8, 10, 14)
rnd = random.Random(11)

info = []
for name, file, kept in pics:
    r = labels[name][file]
    info.append({"set": name, "cat": r["category"]})
GROUPS = [("ทุกภาพ", lambda i: True), ("ขวด", lambda i: info[i]["cat"] == "bottle"), ("เฮเซลนัท", lambda i: info[i]["cat"] == "hazelnut"),
          ("น็อต", lambda i: info[i]["cat"] == "metal_nut"), ("ชุดฝึก", lambda i: info[i]["set"] == "train"),
          ("ชุดหมุน/กลับด้าน", lambda i: info[i]["set"] == "rot"), ("ชุดทดสอบเพิ่ม", lambda i: info[i]["set"] == "var"),
          ("ภาพปกติ", lambda i: not labels[pics[i][0]][pics[i][1]]["boxes"]), ("ภาพที่มีตำหนิ", lambda i: bool(labels[pics[i][0]][pics[i][1]]["boxes"]))]
COLS, ROWS = 7, 3                                    # landscape wall, wider than the screen: the outer columns run off the edges
TILE, GAP = 318, 10
CENTER = (ROWS // 2) * COLS + COLS // 2               # slot of the panel that starts full screen
cell = lambda s: (W / 2 + (s % COLS - COLS // 2) * (TILE + GAP), H / 2 + (s // COLS - ROWS // 2) * (TILE + GAP))
# landing order: the middle row from the centre outwards, then the top and bottom rows from the centre outwards
mid = [(ROWS // 2) * COLS + COLS // 2 + d for k in range(1, COLS // 2 + 1) for d in (-k, k)]
outer = [r * COLS + COLS // 2 + d for k in range(0, COLS // 2 + 1) for d in ((0,) if k == 0 else (-k, k)) for r in (0, ROWS - 1)]
slots = mid + outer
seqs = []
for n in range(len(slots) + 1):                         # 21 panels from 9 groups: each repeat gets its own shuffle
    gname, pred = GROUPS[n % len(GROUPS)]
    idx = [i for i in range(len(pics)) if pred(i)]; rnd.shuffle(idx); seqs.append((gname, idx))

thumb_cache = {}
def thumb(i, side):
    key = (i, side)
    if key not in thumb_cache:
        if len(thumb_cache) > 400:
            thumb_cache.clear()
        thumb_cache[key] = boxed(*pics[i], side, text=False)[0]
    return thumb_cache[key]


def flip_index(fr, start, speed0, speed1, t_full):
    """Picture shown by a panel at frame fr: one picture every `dur` frames, dur easing from speed0 to speed1."""
    t, k = start, 0
    while True:
        dur = max(1, round(speed0 + (speed1 - speed0) * min(1, (t - start) / t_full)))
        if t + dur > fr:
            return k
        t += dur; k += 1

def slam(t):
    """Scale while a panel slams into its slot: from 2.8x toward the viewer, accelerating down, overshoot to 0.93, settle."""
    if t < 0:
        return None
    if t < 9:
        u = t / 9
        return 2.8 - 1.87 * u * u                      # ease-in: speeds up until it hits
    if t < 15:
        u = (t - 9) / 6
        return 0.93 + 0.07 * (1 - (1 - u) ** 2)
    return 1.0


TOTAL, FREEZE, TITLE = 330, 252, 268
LAND0 = 66
starts = [LAND0 + 7 * n if n < len(mid) else LAND0 + 7 * len(mid) + 4 * (n - len(mid)) for n in range(len(slots))]
hits = [t + 9 for t in starts] + [60]              # middle row one every 7 frames, the outer rows one every 4
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
srnd = random.Random(3)
for fr in range(TOTAL):
    c = Image.new("RGBA", (W, H), BG + (255,))
    ff = min(fr, FREEZE)
    push = 1 + 0.10 * ease((fr - 175) / 70)          # the wall slowly pushes toward the viewer while it flips fastest
    since = min([fr - h for h in hits if fr >= h] or [99])
    amp = 26 * max(0, 1 - since / 7)                  # screen shake right after each hit
    sx_, sy_ = srnd.uniform(-amp, amp), srnd.uniform(-amp, amp)
    place = lambda x, y: (W / 2 + (x - W / 2) * push + sx_, H / 2 + (y - H / 2) * push + sy_)
    # the first panel: full screen, then drops into the centre tile and lands at frame 60
    gname, idx = seqs[0]
    k = idx[flip_index(ff, 0, 6, 1, 190) % len(idx)]
    back = ease((fr - 24) / 36)
    im = thumb(k, 1000 if back < 0.6 else 340)
    full, small = (H - 40) / im.height, TILE / im.height
    tx, ty = cell(CENTER)
    x, y = place(W / 2 + (tx - W / 2) * back, H / 2 + (ty - H / 2) * back)
    paste(c, im, x, y, (full + (small - full) * back) * push, 1)
    # incoming panels slam down one after another
    for n, slot in enumerate(slots):
        gname, idx = seqs[n + 1]
        t0 = starts[n]
        sc = slam(fr - t0)
        if sc is None:
            continue
        tx, ty = place(*cell(slot))
        k = idx[flip_index(ff, t0, 5, 1, 120) % len(idx)]
        im = thumb(k, 340)
        alpha = min(1.0, (fr - t0 + 1) / 4)
        paste(c, im, tx, ty, TILE / im.height * sc * push, alpha)
    d = ImageDraw.Draw(c)
    for n, slot in enumerate(slots + [CENTER]):        # white edge flash on the tile that just landed
        h = hits[n]
        if 0 <= fr - h < 6:
            tx, ty = place(*cell(slot)); half = TILE / 2 * push
            d.rectangle([tx - half, ty - half, tx + half, ty + half], outline=(255, 255, 255, int(255 * (1 - (fr - h) / 6))), width=6)
    if 0 <= since < 3:
        c.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, 60 - 20 * since)))
    if 165 <= fr < FREEZE and (fr // 2) % 8 == 0:      # strobe while everything flips fastest
        c.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, 40)))
    if fr >= FREEZE:
        if fr == FREEZE:
            c.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, 140)))
        a = ease((fr - FREEZE) / 22)
        c.alpha_composite(Image.new("RGBA", (W, H), BG + (int(205 * a),)))
        if fr >= TITLE:
            b = int(255 * ease((fr - TITLE) / 20)); d = ImageDraw.Draw(c)
            d.text((W / 2, H / 2), "DINO-VIII v3", font=f(140, True), fill=(255, 255, 255, b), anchor="mm")
    proc.stdin.write(c.convert("RGB").tobytes())
proc.stdin.close(); proc.wait()
print(f"wrote {OUT}: {TOTAL} frames, {TOTAL / FPS:.1f} s")
