"""Calm opening clip: the camera starts on one flipping picture and slowly pulls back while a 7x3 wall of flipping
pictures fades in out of the dark. Every kept box starts orange-yellow; as the camera pulls back the tiles turn green,
until almost all are green and a few still flicker between yellow and green. Ends on the DINO-VIII v3 title.
Tiles cycle through the original picture and four of the filter's image transforms: RGB -> HSV, high-pass
(picture - blurred picture), local roughness energy (box blur of high-pass squared) and black-hat (thin dark lines).
usage: python flash_fade.py EXACT_OUTPUTS.json OUT.mp4"""
import json, math, os, random, subprocess, sys
import cv2, numpy as np
# Thai needs a shaping engine for the tone marks (the ่ in ขี่): Pillow's Raqm with a FriBiDi DLL (as talk_overlay.py)
for _dll in (os.environ.get("TALK_FRIBIDI_DIR"), "C:/Program Files/Webots/msys64/mingw64/bin"):
    if _dll and os.path.exists(os.path.join(_dll, "libfribidi-0.dll")):
        os.add_dll_directory(_dll); os.environ["PATH"] = _dll + os.pathsep + os.environ["PATH"]
        break
from PIL import Image, ImageDraw, ImageFont, features
LAYOUT = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC

EXACT, OUT = sys.argv[1], sys.argv[2]
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
W, H, FPS, BG = 1920, 1080, 30, (8, 10, 14)
YELLOW, GREEN = (255, 184, 48), (46, 214, 140)
FONT_B = "C:/Windows/Fonts/leelawdb.ttf"
SETS = {"train": "siitec_round1_train", "rot": "siitec_round1_rot", "var": "siitec_round1_var"}
rnd = random.Random(5)

outs = json.load(open(EXACT))
pics = [(k.split("/", 1)[0], k.split("/", 1)[1], v) for k, v in outs.items() if k.split("/", 1)[0] in SETS]
rnd.shuffle(pics)
cache = {}


MODES = ["rgb", "hsv", "highpass", "energy", "blackhat"]


def view(rgb, mode):
    """One transform of an RGB uint8 picture, as RGB uint8 for display."""
    if mode == "rgb":
        return rgb
    if mode == "hsv":                                  # H, S, V shown directly as R, G, B (false colour)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    s = max(rgb.shape[:2]) / 512
    if mode in ("highpass", "energy"):
        hp = g - cv2.GaussianBlur(g, (0, 0), 3 * s)
        m = np.abs(hp) if mode == "highpass" else np.sqrt(cv2.blur(hp * hp, (max(3, int(15 * s)) | 1,) * 2))
        cmap = cv2.COLORMAP_MAGMA if mode == "energy" else cv2.COLORMAP_INFERNO
    else:                                              # black-hat: closing minus picture = thin lines darker than around them
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(15 * s)) | 1,) * 2)
        m = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k); cmap = cv2.COLORMAP_TWILIGHT_SHIFTED
    m = np.clip(m / (np.percentile(m, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(m, cmap), cv2.COLOR_BGR2RGB)


def tile(i, side, col, mode="rgb"):
    """Picture i at `side` px in one view, with its kept boxes drawn in one colour (no labels)."""
    key = (i, side, col, mode)
    if key not in cache:
        if len(cache) > 500:
            cache.clear()
        name, file, kept = pics[i]
        im = Image.open(f"{WORK}/{SETS[name]}/images/{file}").convert("RGB")
        k = side / max(im.size); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        im = Image.fromarray(view(np.asarray(im), mode))
        d = ImageDraw.Draw(im); lw = max(3, round(side / 95))
        for _, _, box in kept:
            d.rectangle([v * k for v in box], outline=col, width=lw)
        cache[key] = im
    return cache[key]


def ease(t):
    t = max(0.0, min(1.0, t)); return 0.5 - 0.5 * math.cos(math.pi * t)


COLS, ROWS, TILE, GAP = 7, 3, 318, 10
cells = [(c, r) for r in range(ROWS) for c in range(COLS)]
CENTER = (ROWS // 2) * COLS + COLS // 2
dist = [math.hypot(c - COLS // 2, (r - ROWS // 2) * 1.15) for c, r in cells]
seqs = [rnd.sample(range(len(pics)), len(pics)) for _ in cells]
# when each tile turns green: centre first, spreading outwards, with some randomness; ~18% keep flickering afterwards
green_at = [70 + 34 * dist[n] + rnd.uniform(-12, 22) for n in range(len(cells))]
flicker = {n for n in range(len(cells)) if n != CENTER and rnd.random() < 0.2}

TITLE = 268                                            # DINO-VIII v3 appears
SWAP = TITLE + 60                                      # after 2 s the title is replaced by the team name, in place
TOTAL = SWAP + 90
Z0 = (H - 60) / TILE                                   # start: the centre tile fills the screen


def zoom(fr):
    return Z0 + (0.92 - Z0) * ease(fr / 230)            # slow pull back over the first ~7.5 s


TRANSFORM_SHARE = 0.3                                 # share of flips shown as a transform; the rest are the plain photo
views = [["rgb" if k == 0 or rnd.random() >= TRANSFORM_SHARE else rnd.choice(MODES[1:]) for k in range(400)] for _ in cells]


def flip(fr, n):
    """(picture, view) tile n shows: one change every 7 frames at first (10 for the centre tile), every 2 by the end."""
    t, k = 0, 0
    slow = 10 if n == CENTER else 7
    while True:
        dur = max(2, round(slow - (slow - 2) * min(1, t / 220)))
        if t + dur > fr:
            return seqs[n][k % len(pics)], views[n][k % len(views[n])]
        t += dur; k += 1


grnd = random.Random(9)
TITLE_FONT = ImageFont.truetype(FONT_B, 140, layout_engine=LAYOUT)


# Glitch: waves that sweep the wall from left to right as a band tilted 30 degrees, covering every row. Blocks are
# locked to the tiles (each tile = SUB x SUB blocks, gaps never touched). Inside a band each block is glitched at
# random, densest at the leading edge and thinning out behind it. The title is drawn on top afterwards.
SUB = 8
GW, GH = COLS * SUB, ROWS * SUB
SLANT = math.tan(math.radians(30))                     # the band leans 30 degrees from vertical
gy_, gx_ = np.mgrid[:GH, :GW]
U = gx_ + (GH - 1 - gy_) * SLANT                       # position along the sweep direction, constant along a slanted line
U_MAX = float(U.max())
WAVE_EVERY, WAVE_SPEED, BAND = 46, 1.6, 22.0            # frames between waves, blocks per frame, band length in blocks
cell_kind = np.random.default_rng(4).integers(0, 2, (GH, GW))
wrng = np.random.default_rng(21)


def wave_mask(t):
    """Blocks glitched t frames after the title appears: union over the waves currently crossing the wall."""
    m = np.zeros((GH, GW), bool)
    for w0 in (0,):                                     # one sweep only
        front = (t - w0) * WAVE_SPEED - BAND * 0.2
        if front - BAND > U_MAX:
            continue
        behind = front - U                                  # 0 at the front, grows towards the back of the band
        p = np.where((behind >= 0) & (behind < BAND), 0.92 - 0.8 * behind / BAND, 0.0)
        m |= wrng.random((GH, GW)) < p
    return m


def glitch_life(c, g, z):
    """Recolour every live block inside its own tile at the current zoom z."""
    arr = np.asarray(c).copy()
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    swap = arr[..., [2, 0, 1]]
    size, step = TILE * z, (TILE + GAP) * z
    for gy, gx in zip(*np.nonzero(g)):
        tc, tr = gx // SUB, gy // SUB
        left = W / 2 + (tc - COLS // 2) * step - size / 2
        top = H / 2 + (tr - ROWS // 2) * step - size / 2
        x0, x1 = int(left + (gx % SUB) * size / SUB), int(left + (gx % SUB + 1) * size / SUB)
        y0, y1 = int(top + (gy % SUB) * size / SUB), int(top + (gy % SUB + 1) * size / SUB)
        x0, x1, y0, y1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
        if x1 > x0 and y1 > y0:
            src = hsv if cell_kind[gy, gx] else swap
            arr[y0:y1, x0:x1] = src[y0:y1, x0:x1]
    return Image.fromarray(arr)


TEAM = "144-คนกาฬสินธุ์ขี่ไดโนเสาร์"
TEAM_FONT = ImageFont.truetype(FONT_B, 96, layout_engine=LAYOUT)


def title_text(c, t):
    """Clean white title on the dimmed wall: DINO-VIII v3 for 2 s, then the team name in its place."""
    d = ImageDraw.Draw(c, "RGBA")
    if t < SWAP - TITLE:
        a = int(255 * ease(t / 12))
        d.text((W / 2, H / 2), "DINO-VIII v3", font=TITLE_FONT, fill=(255, 255, 255, a), anchor="mm")
        d.text((W / 2, H / 2 + 105), "attempt : 20", font=ImageFont.truetype(FONT_B, 44, layout_engine=LAYOUT), fill=(220, 226, 232, a), anchor="mm")
    else:
        d.text((W / 2, H / 2), TEAM, font=TEAM_FONT, fill=(255, 255, 255, 255), anchor="mm")
    return c


proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for fr in range(TOTAL):
    c = Image.new("RGB", (W, H), BG)
    z = zoom(fr)
    for n, (col_, row_) in enumerate(cells):
        cx = W / 2 + (col_ - COLS // 2) * (TILE + GAP) * z
        cy = H / 2 + (row_ - ROWS // 2) * (TILE + GAP) * z
        size = TILE * z
        if cx + size / 2 < 0 or cx - size / 2 > W or cy + size / 2 < 0 or cy - size / 2 > H:
            continue
        alpha = 1.0 if n == CENTER else ease((fr - (30 + 30 * dist[n])) / 40)   # fade in from the dark, nearest first
        if alpha <= 0:
            continue
        green = fr >= green_at[n]
        if green and n in flicker and fr < TOTAL - 8:
            green = (fr // 4 + n) % 3 != 0 if fr < TITLE else (fr // 5 + n) % 2 == 0
        pic, mode = flip(min(fr, TITLE), n)
        im = tile(pic, 1000 if size > 600 else 360, GREEN if green else YELLOW, mode)
        w = h = max(1, int(size))
        t_im = im.resize((w, h), Image.BILINEAR)
        if alpha < 1:
            t_im = Image.blend(Image.new("RGB", (w, h), BG), t_im, alpha)
        c.paste(t_im, (int(cx - w / 2), int(cy - h / 2)))
    if fr >= TITLE - 20:                                # dim the wall, then the title fades in
        a = ease((fr - TITLE + 20) / 30)
        c = Image.blend(c, Image.new("RGB", (W, H), BG), 0.72 * a)
        if fr >= TITLE:
            c = title_text(glitch_life(c, wave_mask(fr - TITLE), z), fr - TITLE)
    proc.stdin.write(c.tobytes())
proc.stdin.close(); proc.wait()
print(f"wrote {OUT}: {TOTAL} frames, {TOTAL / FPS:.1f} s; {len(flicker)} of {len(cells)} tiles keep flickering; 30-degree glitch waves every {WAVE_EVERY} frames")
