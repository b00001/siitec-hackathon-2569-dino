"""The whole 3-minute presentation video, scene by scene (plan: docs/video_plan_3min.md). Every number is read from the
project's files or computed by the submitted script, none typed in.
  0:00 opening (flash_fade)  0:14 the data  0:28 four ideas  0:52 the F1 journey  1:10 hazelnut (drilled hole)
  1:50 metal nut (scratch pair, rotated set, float16)  2:30 next uses  2:50 close
From the data to the results the content sits at 80 % on the left, with a slot for the speaker's camera top right.
Scenes change with the opening's 30-degree glitch wave. No sound: the narration draft is written next to the video as .srt.
usage: python story_video.py OUT.mp4
needs: export/flash_fade_tf.mp4, export/story/s5a_bottle.mp4 and s5b_hazelnut.mp4 (explain_clip.py with EXPLAIN_SHORT=1
EXPLAIN_DARK=1), export/history_csv/f1_by_version.csv, SIITEC_WORK/analysis/v3_exact.json"""
import csv, functools, json, math, os, random, subprocess, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = sys.argv[1]
ROOT = Path(__file__).resolve().parents[2]
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
EXP = ROOT / "export"
W, H, FPS = 1920, 1080, 30
BG, CARD, INK, MUTED, WHITE = (8, 10, 14), (232, 235, 240), (24, 30, 38), (150, 160, 172), (255, 255, 255)
YELLOW, GREEN, RED, BLUE, ORANGE = (255, 184, 48), (46, 214, 140), (255, 82, 82), (84, 160, 255), (255, 159, 67)
fnt = functools.lru_cache(None)(lambda s, b=False: ImageFont.truetype("C:/Windows/Fonts/leelawdb.ttf" if b else "C:/Windows/Fonts/LeelawUI.ttf", s))
TH = {"broken_large": "ปากแตกใหญ่", "broken_small": "ปากบิ่นเล็ก", "contamination": "ปนเปื้อน", "crack": "รอยแตก", "cut": "รอยตัด",
      "hole": "รูเจาะ", "print": "ตัวพิมพ์", "bent": "ขางอ", "color": "สีเปื้อน", "flip": "วางคว่ำ", "scratch": "รอยขีด"}
PART = {"bottle": "ขวด", "hazelnut": "เฮเซลนัท", "metal_nut": "น็อต"}
CLASSES = {"bottle": ["broken_large", "broken_small", "contamination"], "hazelnut": ["crack", "cut", "hole", "print"],
           "metal_nut": ["bent", "color", "flip", "scratch"]}


def ease_s(t):
    t = max(0.0, min(1.0, t)); return 0.5 - 0.5 * math.cos(math.pi * t)


def ease(t):
    """Things on screen appear at their final state (the pitch is fast); ease_s is kept for camera moves and the end fade."""
    return 1.0 if t > 0 else 0.0


def back(t):                                              # pop-ins appear at once too
    return ease(t)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def dashed(d, b, col, wd=3, dash=12):
    x1, y1, x2, y2 = b
    for ax, ay, bx, by in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        L = math.hypot(bx - ax, by - ay); n = max(1, int(L // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=col, width=wd)


def draw_box_partial(d, b, col, wd, u):
    """Rectangle drawn round its edge up to u (0..1)."""
    x1, y1, x2, y2 = b
    segs = [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]
    for k, (ax, ay, bx, by) in enumerate(segs):
        v = max(0.0, min(1.0, u * 4 - k))
        if v > 0:
            d.line([(ax, ay), (ax + (bx - ax) * v, ay + (by - ay) * v)], fill=col, width=wd)


def wrap(text, font, width, d):
    lines, cur = [], ""
    for wd in text.split(" "):
        t = (cur + " " + wd).strip()
        if d.textlength(t, font=font) <= width:
            cur = t; continue
        if cur:
            lines.append(cur); cur = ""
        for ch in wd:
            mk = 0x0E31 == ord(ch) or 0x0E34 <= ord(ch) <= 0x0E3A or 0x0E47 <= ord(ch) <= 0x0E4E
            if d.textlength(cur + ch, font=font) > width and cur and not mk:
                lines.append(cur); cur = ""
            cur += ch
    return lines + [cur]


OVERFLOW = []


def text_fit(d, xy, text, font, fill, max_w, anchor="la", scene=""):
    """Draw one line; record it if it is wider than max_w (a check that no text runs off its place)."""
    if d.textlength(text, font=font) > max_w:
        OVERFLOW.append((scene, text[:40]))
    d.text(xy, text, font=font, fill=fill, anchor=anchor)


def headline(d, sf, label, title, sub=None):
    """Scene title: one big line, and one plain line under it when needed."""
    u = ease(sf / 8)
    text_fit(d, (80, 60), title, fnt(66, True), WHITE + (int(255 * u),), W - 160, scene=label)
    if sub:
        text_fit(d, (80, 150), sub, fnt(36), MUTED + (int(255 * ease((sf - 6) / 8)),), W - 160, scene=label)


# ---- data -----------------------------------------------------------------------------------------------------------
labels = {r["file"]: r for r in json.load(open(f"{WORK}/siitec_round1_train/labels.json"))["images"]}
cands = json.load(open(f"{WORK}/analysis/cands_d927dfea3d.json"))["siitec_round1_train"]
exact = json.load(open(f"{WORK}/analysis/v3_exact.json"))
rows = [r for r in csv.DictReader(open(EXP / "history_csv" / "f1_by_version.csv", encoding="utf-8-sig")) if "cleanup" not in r["version"]]
final = rows[-1]
FILES = sorted(labels)


def correct(file, kept):
    gt = labels[file]["boxes"]
    ok = all(any(g["label"] == lab and iou(box, g["box"]) >= 0.3 for g in gt) for lab, _, box in kept)
    return ok and all(any(lab == g["label"] and iou(box, g["box"]) >= 0.3 for lab, _, box in kept) for g in gt)


right = {f: correct(f, exact[f"train/{f}"]) for f in FILES}
ns = {"np": np, "cv2": cv2}
exec(compile(open(ROOT / "round1" / "dino_viii" / "script.py", encoding="utf-8").read(), "<script>", "exec"), ns)
ns["_STORE"] = {}


@functools.lru_cache(None)
def photo(file):
    return Image.open(f"{WORK}/siitec_round1_train/images/{file}").convert("RGB")


@functools.lru_cache(None)
def thumb(file, side, border=None):
    im = photo(file).resize((side, side), Image.BILINEAR if side < 200 else Image.LANCZOS)
    if border:
        ImageDraw.Draw(im).rectangle([0, 0, side - 1, side - 1], outline=border, width=max(2, side // 22))
    return im


# ---- glitch transition (the opening's 30-degree wave, locked to blocks) -----------------------------------------------
GB = 30
GW, GH = W // GB, H // GB + 1
gy_, gx_ = np.mgrid[:GH, :GW]
U = gx_ + (GH - 1 - gy_) * math.tan(math.radians(30))
UMAX, BAND = float(U.max()), 16.0
grng = np.random.default_rng(3)
TRANS = 18


def transition(prev, nxt, j):
    """Frame j of TRANS: the next scene sweeps in left to right behind a band of glitched blocks."""
    front = (j + 1) / TRANS * (UMAX + BAND)
    behind = front - U
    show_next = behind >= BAND
    band = (behind >= 0) & (behind < BAND)
    glitch = band & (grng.random((GH, GW)) < 0.75)
    pick = band & (grng.random((GH, GW)) < behind / BAND)
    up = lambda m: np.repeat(np.repeat(m, GB, 0), GB, 1)[:H, :W, None]
    a, b = np.asarray(prev), np.asarray(nxt)
    out = np.where(up(show_next | pick), b, a)
    sw = np.where(up(grng.random((GH, GW)) < 0.5), out[..., [2, 0, 1]], cv2.cvtColor(out, cv2.COLOR_RGB2HSV))
    return Image.fromarray(np.where(up(glitch), sw, out).astype(np.uint8))


class Video:
    """Frames of an existing clip, read in order; the last frame repeats once the clip ends."""
    def __init__(self, path):
        self.p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{H}", "-"], stdout=subprocess.PIPE)
        self.last = Image.new("RGB", (W, H), BG)

    def __call__(self, j):
        raw = self.p.stdout.read(W * H * 3)
        if len(raw) == W * H * 3:
            self.last = Image.frombytes("RGB", (W, H), raw)
        return self.last.copy()


# ---- scene 3: the data ------------------------------------------------------------------------------------------------
def example_for(part, cls):
    lab = f"{part}_{cls}"
    best = None
    for f in FILES:
        r = labels[f]
        if r["category"] == part and r["boxes"] and all(b["label"] == lab for b in r["boxes"]):
            area = sum((b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) for b in r["boxes"]) / (r["width"] * r["height"])
            if best is None or abs(area - 0.06) < best[0]:
                best = (abs(area - 0.06), f)
    return best[1]


EXAMPLES = {p: [(c, example_for(p, c)) for c in cs] for p, cs in CLASSES.items()}
N_NORMAL = sum(1 for f in FILES if not labels[f]["boxes"])
SMALL = min(((b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) / (labels[f]["width"] * labels[f]["height"]), f, b["box"])
            for f in FILES for b in labels[f]["boxes"])
N_PART = {p: sum(1 for f in FILES if labels[f]["category"] == p) for p in CLASSES}
TS, TG = 206, 34


def scene_data(j):
    c = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(c, "RGBA")
    headline(d, j, "ข้อมูล", f"ตำหนิ {sum(map(len, CLASSES.values()))} แบบ บนชิ้นงาน {len(CLASSES)} แบบ",
             f"ชุดฝึก {len(FILES)} ภาพ ในนั้น {N_NORMAL} ภาพเป็นของดีที่ต้องไม่มีกรอบเลย")
    x_lab = 90
    for r_, (p, items) in enumerate(EXAMPLES.items()):
        y0 = 232 + r_ * (TS + 64)
        ru = 1.0
        if ru <= 0:
            continue
        d.text((x_lab - 30 * (1 - ru), y0 + TS / 2 - 30), PART[p], font=fnt(52, True), fill=WHITE + (int(255 * ru),))
        d.text((x_lab - 30 * (1 - ru), y0 + TS / 2 + 34), f"{len(items)} แบบ", font=fnt(28), fill=MUTED + (int(255 * ru),))
        for k, (cls, f) in enumerate(items):
            u = 1.0
            if u <= 0:
                continue
            x0 = 400 + k * (TS + TG) + int(120 * (1 - u))
            im = thumb(f, TS)
            c.paste(Image.blend(Image.new("RGB", im.size, BG), im, u), (x0, y0))
            d = ImageDraw.Draw(c, "RGBA")
            sk = TS / labels[f]["width"]
            for b in labels[f]["boxes"]:
                draw_box_partial(d, [x0 + b["box"][0] * sk, y0 + b["box"][1] * sk, x0 + b["box"][2] * sk, y0 + b["box"][3] * sk],
                                 GREEN, 4, 1.0)
            text_fit(d, (x0 + TS / 2, y0 + TS + 10), TH[cls], fnt(28, True), WHITE + (int(255 * u),), TS + TG, "ma", "data")
    if j > 350:                                           # the smallest defect: the one a person misses
        c = Image.blend(c, Image.new("RGB", (W, H), BG), 0.45 * ease((j - 350) / 20)); d = ImageDraw.Draw(c, "RGBA")
        f = SMALL[1]
        x0, y0 = 400 + 1 * (TS + TG), 232
        u = ease((j - 350) / 20)
        big = 560
        crop = photo(f)
        b = SMALL[2]; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; half = max(b[2] - b[0], b[3] - b[1]) * 1.3
        half = min(half, cx, cy, crop.width - cx, crop.height - cy)        # stay inside the picture
        z = crop.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((big, big), Image.LANCZOS)
        zx, zy = W - big - 90, 300
        fr = Image.new("RGB", (big + 12, big + 12), YELLOW); fr.paste(z, (6, 6))
        c.paste(Image.blend(Image.new("RGB", fr.size, BG), fr, u), (zx, zy))
        d = ImageDraw.Draw(c, "RGBA")
        d.line([(x0 + TS, y0), (zx, zy)], fill=YELLOW + (int(200 * u),), width=3)
        d.line([(x0 + TS, y0 + TS), (zx, zy + big)], fill=YELLOW + (int(200 * u),), width=3)
        d.text((zx + big / 2, zy + big + 30), f"ตำหนิที่เล็กที่สุด {SMALL[0] * 100:.2f}% ของภาพ", font=fnt(38, True), fill=YELLOW + (int(255 * u),), anchor="ma")
    return c


# ---- scene 4: the F1 journey ------------------------------------------------------------------------------------------
vals = [float(r["train"]) for r in rows]
names = [r["version"].replace("ตั้งต้น (ร่างของผู้จัด)", "ร่างตั้งต้น") for r in rows]
changes = [r["key_change"].split(" · ")[0] for r in rows]
order = FILES[:]; random.Random(4).shuffle(order)
good_final = [f for f in order if right[f]]
BCOL, BS = 14, 52
GX0, GY0 = 70, 250
PLOT = (1060, 270, 1850, 840)
V0, V1 = 50, 600                                          # frames where the versions start and end


def ver_at(j):
    return max(0.0, min(len(vals) - 1.0, (j - V0) / (V1 - V0) * (len(vals) - 1)))


def scene_f1(j):
    c = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(c, "RGBA")
    headline(d, j, "f1", f"F1 บนชุดฝึก จาก {vals[0]:.3f} ถึง {vals[-1]:.3f}")
    v = ver_at(j); i0 = int(v); fr_ = v - i0
    f_now = vals[i0] + (vals[min(i0 + 1, len(vals) - 1)] - vals[i0]) * fr_
    n_green = int(round(len(good_final) * f_now / vals[-1]))
    green = set(good_final[:n_green])
    for n, f in enumerate(order):                         # the board: every training picture, green when fully right
        x, y = GX0 + (n % BCOL) * (BS + 3), GY0 + (n // BCOL) * (BS + 3)
        c.paste(thumb(f, BS, GREEN if f in green else RED), (x, y))
    d = ImageDraw.Draw(c, "RGBA")
    d.text((GX0, GY0 + (len(order) // BCOL + 1) * (BS + 3) + 10), "ภาพในชุดฝึก · เขียว = ถูกทั้งภาพ (ปลายทางคือผลจริงของ DINO-VIII v3)",
           font=fnt(22), fill=MUTED)
    x0, y0, x1, y1 = PLOT
    for g in range(0, 6):                                 # axes 0..1
        yy = y1 - (y1 - y0) * g / 5
        d.line([(x0, yy), (x1, yy)], fill=(40, 48, 58), width=2)
        d.text((x0 - 16, yy), f"{g / 5:.1f}", font=fnt(22), fill=MUTED, anchor="rm")
    px = lambda i: x0 + (x1 - x0) * i / (len(vals) - 1)
    py = lambda val: y1 - (y1 - y0) * val
    pts = [(px(i), py(vals[i])) for i in range(i0 + 1)]
    if i0 + 1 < len(vals):
        pts.append((px(i0 + fr_), py(f_now)))
    if len(pts) > 1:
        d.line(pts, fill=ORANGE, width=6, joint="curve")
    for i in range(i0 + 1):
        d.ellipse([px(i) - 6, py(vals[i]) - 6, px(i) + 6, py(vals[i]) + 6], fill=ORANGE)
    hx, hy = pts[-1]
    d.ellipse([hx - 12, hy - 12, hx + 12, hy + 12], fill=WHITE)
    big = fnt(120 if j < V1 else int(120 + 40 * ease((j - V1) / 15)), True)
    d.text((x1, y0 - 40), f"{f_now:.3f}", font=big, fill=GREEN if j >= V1 else WHITE, anchor="rb")
    cur = min(len(vals) - 1, int(round(v)))
    card = [x0, y1 + 40, x1, y1 + 205]
    d.rounded_rectangle(card, 18, fill=(28, 33, 42))
    text_fit(d, (x0 + 28, y1 + 54), names[cur], fnt(34, True), YELLOW, x1 - x0 - 56, scene="f1")
    for k, ln in enumerate(wrap(changes[cur], fnt(28), x1 - x0 - 56, d)[:2]):
        d.text((x0 + 28, y1 + 104 + 40 * k), ln, font=fnt(28), fill=WHITE)
    return c


# ---- pictures used by the ideas and next-uses scenes ---------------------------------------------------------------------
N_FLIP, N_GOOD = "train_0009.jpg", "train_0005.jpg"       # a nut placed upside down, and a normal nut


def hp_views(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bl = cv2.GaussianBlur(g, (0, 0), 3 * rgb.shape[1] / 600)
    hp = np.abs(g - bl)
    hp = np.clip(hp / (np.percentile(hp, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
    to = lambda a: Image.fromarray(np.dstack([a.astype(np.uint8)] * 3))
    return to(g), to(bl), Image.fromarray(cv2.cvtColor(cv2.applyColorMap(hp, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))


# ---- scene 3b: the ideas behind the filter ----------------------------------------------------------------------------
N_ROT = len(json.load(open(f"{WORK}/siitec_round1_rot/labels.json"))["images"])
N_VAR = len(json.load(open(f"{WORK}/siitec_round1_var/labels.json"))["images"])


def heat(m, side):
    m = cv2.resize(np.asarray(m, np.float32), (side, side))
    m = np.clip(m / (np.percentile(m, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(cv2.applyColorMap(m, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB))


IP = 470                                                  # panel side for the ideas
# idea 1: compare the part with itself (a nut with a stain)
I1_FILE = EXAMPLES["metal_nut"][1][1]
i1 = np.asarray(photo(I1_FILE))
I1 = [photo(I1_FILE).resize((IP, IP), Image.LANCZOS), Image.fromarray(np.rot90(i1).copy()).resize((IP, IP), Image.LANCZOS),
      heat(ns["_anomaly256"](i1, "metal_nut", ns["ANOM_MASK_R"]["metal_nut"]), IP)]
# idea 2: each defect has its own signature
SIG = []
f_ = EXAMPLES["hazelnut"][3][1]; im_ = np.asarray(photo(f_))
hsv = cv2.cvtColor(im_, cv2.COLOR_RGB2HSV); shell = ns["cached"](ns["shell_mask"], im_) > 0
SIG.append(("ตัวพิมพ์", "พิกเซลสีขาวบนเปลือก", f_, (hsv[..., 1] < 60) & (hsv[..., 2] > 170) & shell, (255, 255, 255)))
f_ = "train_0089.jpg"; im_ = np.asarray(photo(f_)); m_ = np.zeros(im_.shape[:2], np.uint8)
for sp in ns["hole_spots"](im_, ns["HOLE_SPOT_DELTA"]):
    cv2.circle(m_, (int(sp[0]), int(sp[1])), int(max(8, sp[2] * 1.4)), 1, max(4, im_.shape[1] // 120))
SIG.append(("รูเจาะ", "จุดมืดทรงกลม", f_, m_ > 0, (255, 90, 90)))
f_ = EXAMPLES["hazelnut"][0][1]; im_ = np.asarray(photo(f_))
SIG.append(("รอยแตก", "เนื้อในสีมืดที่เผยออก", f_, cv2.resize(ns["dark_map"](im_, ns["DARK_DELTA"]), im_.shape[1::-1]) > 0, (90, 200, 255)))
SIG.append(("น็อตคว่ำ", "ผิวเรียบกว่าด้านหน้า", N_FLIP, None, None))
SP_ = 380
SIG_IM = []
for lab_, cap_, f_, m_, col_ in SIG:
    base_ = photo(f_).resize((SP_, SP_), Image.LANCZOS)
    if m_ is None:
        over_ = hp_views(np.asarray(photo(f_)))[2].resize((SP_, SP_), Image.LANCZOS)
    else:
        mm = cv2.resize(m_.astype(np.uint8) * 255, (SP_, SP_), interpolation=cv2.INTER_NEAREST)
        mm = cv2.dilate(mm, np.ones((3, 3), np.uint8))
        dim_ = Image.blend(base_, Image.new("RGB", base_.size, (0, 0, 0)), 0.55)
        over_ = Image.composite(Image.new("RGB", base_.size, col_), dim_, Image.fromarray(mm))
    SIG_IM.append((base_, over_))
# idea 3: two-tier threshold, on the bottle from the examples
TT_C = "bottle_broken_small"
TT_LO, TT_AN = ns["TWO_TIER"][TT_C]
TT_T = ns["THRESHOLD"][TT_C]
b_img = np.asarray(photo("train_0082.jpg")); b_ds = cands["train_0082.jpg"]
b_ev = ns["_rule_evidence"](b_img, b_ds, "bottle")
TT_BOX = max((d for d in b_ds if d["label"] == TT_C), key=lambda d: d["score"])
TT_ANOM = ns["box_anomaly"](b_ev["anomaly"], TT_BOX["box"], b_img.shape[1], b_img.shape[0])
# idea 4: the work loop, with a real sweep of one setting of the final script (export/story/sweep_dark.json,
# made by offline_sim.py on round1/dino_viii: train F1 for each DARK_DELTA)
SWEEP = json.load(open(EXP / "story" / "sweep_dark.json", encoding="utf-8"))
N_SWEEPS = sum(1 for _ in csv.DictReader(open(EXP / "history_csv" / "all_sweeps.csv", encoding="utf-8-sig")))
MONO = "C:/Windows/Fonts/consola.ttf"
LOOP = ["เขียน def ใหม่", "กวาดค่า", "เลือกค่าที่ดีที่สุด", "ตรวจภาพหมุนและ fp16"]
IDEAS = [("ideas", "1  เทียบชิ้นงานกับตัวเอง", "หมุนน็อต 90° แล้วลบกัน ส่วนที่ต่างคือจุดเสีย ไม่ต้องเทรนโมเดล"),
         ("ideas", "2  ตำหนิแต่ละแบบมีหลักฐานที่วัดได้", "OpenCV วัดหลักฐานของแต่ละแบบ แทนการเชื่อคะแนนอย่างเดียว"),
         ("ideas", "3  เกณฑ์สองชั้น", "กรอบที่คะแนนก้ำกึ่งจะเก็บไว้ เมื่อภาพตรงนั้นผิดปกติชัด"),
         ("ideas", "4  วงจรทำงาน", "เขียน def ใหม่ กวาดค่า แล้วเลือกค่าที่ดีที่สุด")]
IDEA_LEN = 225


def arrow(d, x0, y, x1, col, u=1.0):
    xe = x0 + (x1 - x0) * u
    d.line([(x0, y), (xe, y)], fill=col, width=6)
    if u > 0.9:
        d.polygon([(xe, y - 16), (xe, y + 16), (xe + 24, y)], fill=col)


def scene_ideas(j):
    c = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(c, "RGBA")
    k = min(3, j // IDEA_LEN); q = j - k * IDEA_LEN
    lab, title, sub = IDEAS[k]
    headline(d, q, lab, title, sub)
    if k == 0:
        caps = ["ภาพ", "ตัวเองที่หมุน 90°", "ส่วนที่ไม่เหมือนกัน = ผิดปกติ"]
        x0 = (W - (3 * IP + 2 * 120)) / 2
        for n, (im, cap) in enumerate(zip(I1, caps)):
            u = 1.0
            if u <= 0:
                continue
            x = x0 + n * (IP + 120); y = 300
            c.paste(Image.blend(Image.new("RGB", im.size, BG), im, u), (int(x), y))
            d = ImageDraw.Draw(c, "RGBA")
            d.text((x + IP / 2, y + IP + 24), cap, font=fnt(36, True), fill=WHITE + (int(255 * u),), anchor="ma")
            if n:
                arrow(d, x - 100, y + IP / 2, x - 30, YELLOW, 1.0)
        if q > 120:
            d.text((W / 2, 900), "ขวดใช้หลักเดียวกัน โดยเทียบแต่ละวงของขวดกับตัวเองรอบวง", font=fnt(34), fill=YELLOW + (int(255 * ease((q - 120) / 15)),), anchor="ma")
    elif k == 1:
        x0 = (W - (4 * SP_ + 3 * 50)) / 2
        for n, ((lab_, cap_, *_), (base_, over_)) in enumerate(zip(SIG, SIG_IM)):
            u = 1.0
            if u <= 0:
                continue
            x = x0 + n * (SP_ + 50); y = 320
            wipe = int(SP_ * ease((q - 40 - n * 18) / 20))
            fr_ = base_.copy()
            if wipe > 0:
                fr_.paste(over_.crop((0, 0, wipe, SP_)), (0, 0))
            c.paste(Image.blend(Image.new("RGB", fr_.size, BG), fr_, u), (int(x), y))
            d = ImageDraw.Draw(c, "RGBA")
            d.text((x + SP_ / 2, y + SP_ + 24), lab_, font=fnt(40, True), fill=YELLOW + (int(255 * u),), anchor="ma")
            text_fit(d, (x + SP_ / 2, y + SP_ + 82), cap_, fnt(30), WHITE + (int(255 * u),), SP_ + 40, "ma", "ideas")
    elif k == 2:
        ax0, ax1, ay, vmax = 160, 1760, 560, 0.25
        px = lambda v: ax0 + (ax1 - ax0) * v / vmax
        zones = [(0, TT_LO, RED, "ตัดทิ้ง"), (TT_LO, TT_T, YELLOW, "ก้ำกึ่ง"), (TT_T, vmax, GREEN, "เก็บ")]
        for n, (a_, b_, col_, txt_) in enumerate(zones):
            u = 1.0
            if u <= 0:
                continue
            d.rectangle([px(a_), ay - 40, px(a_) + (px(b_) - px(a_)) * u, ay + 40], fill=col_ + (90,))
            d.text(((px(a_) + px(b_)) / 2, ay - 100), txt_, font=fnt(36, True), fill=col_ + (int(255 * u),), anchor="ma")
            if col_ == YELLOW:
                d.text(((px(a_) + px(b_)) / 2, ay - 150), f"ต้องผิดปกติ ≥ {TT_AN:g}", font=fnt(28), fill=col_ + (int(255 * u),), anchor="ma")
        for v in (TT_LO, TT_T):
            d.line([(px(v), ay - 60), (px(v), ay + 60)], fill=WHITE, width=4)
            d.text((px(v), ay + 70), f"{v:.3f}", font=fnt(30, True), fill=WHITE, anchor="ma")
        d.text((ax0, ay + 70), f"คะแนนของ {TH['broken_small']} (ขวด)", font=fnt(28), fill=MUTED)
        if q > 70:                                        # the box from the bottle example drops onto the line
            u = back((q - 70) / 16)
            mx, my = px(TT_BOX["score"]), ay - 220 + 220 * min(1, u)
            d.ellipse([mx - 22, my - 22, mx + 22, my + 22], fill=WHITE, outline=YELLOW, width=5)
            if u >= 1:
                d.text((mx, ay + 120), f"กรอบปากบิ่น {TT_BOX['score']:.3f}", font=fnt(32, True), fill=WHITE, anchor="ma")
        if q > 110:
            u = ease((q - 110) / 20)
            gx, gy, gw = 360, 800, 1200
            d.text((gx, gy), "ความผิดปกติในกรอบ (เทียบกับวงของขวดเอง)", font=fnt(32, True), fill=WHITE)
            d.rounded_rectangle([gx, gy + 60, gx + gw, gy + 90], 15, fill=(40, 46, 56))
            vm = max(TT_ANOM, TT_AN) * 1.3
            d.rounded_rectangle([gx, gy + 60, gx + max(30, gw * TT_ANOM / vm * u), gy + 90], 15, fill=GREEN if TT_ANOM >= TT_AN else RED)
            tx = gx + gw * TT_AN / vm
            d.line([(tx, gy + 44), (tx, gy + 106)], fill=WHITE, width=5)
            d.text((gx + gw + 30, gy + 75), f"{TT_ANOM * u:.1f}", font=fnt(48, True), fill=GREEN if TT_ANOM >= TT_AN else RED, anchor="lm")
            if q > 150:
                d.text((W / 2, gy + 140), f"{TT_ANOM:.1f} ≥ {TT_AN:g} จึงเก็บกรอบนี้", font=fnt(40, True),
                       fill=GREEN + (int(255 * ease((q - 150) / 14)),), anchor="ma")
    else:                                                 # the loop on the left, the sweep it runs on the right
        # q runs 0..299 here (this idea is given 10 s): write the def, sweep, pick the best, check
        step = 0 if q < 55 else 1 if q < 165 else 2 if q < 225 else 3
        cx, cy, RXl, RYl = 470, 560, 300, 190
        for n, lab_ in enumerate(LOOP):
            ang = math.radians(-90 + n * 90)
            x, y = cx + RXl * math.cos(ang), cy + RYl * math.sin(ang)
            on = n == step
            col_ = YELLOW if on else (GREEN if n < step else MUTED)
            d.rectangle([x - 150, y - 38, x + 150, y + 38], fill=BG, outline=col_, width=5 if on else 3)
            text_fit(d, (x, y), lab_, fnt(26, on), WHITE if on else col_, 280, "mm", "loop")
        for n in range(4):                                # arrows round the loop, drawn between the boxes
            a0, a1 = math.radians(-90 + n * 90 + 24), math.radians(-90 + (n + 1) * 90 - 24)
            pts = [(cx + RXl * math.cos(a0 + (a1 - a0) * t / 12), cy + RYl * math.sin(a0 + (a1 - a0) * t / 12)) for t in range(13)]
            d.line(pts, fill=(70, 78, 90), width=4)
            ex, ey = pts[-1]; dx, dy = ex - pts[-2][0], ey - pts[-2][1]; L = math.hypot(dx, dy) or 1
            ux, uy = dx / L, dy / L
            d.polygon([(ex + ux * 16, ey + uy * 16), (ex - uy * 10, ey + ux * 10), (ex + uy * 10, ey - ux * 10)], fill=(70, 78, 90))
        d.text((cx, cy - 16), f"{N_SWEEPS} ครั้ง", font=fnt(40, True), fill=WHITE, anchor="mm")
        d.text((cx, cy + 26), "ที่กวาดค่าทั้งโปรเจกต์", font=fnt(22), fill=MUTED, anchor="mm")
        # right: the real sweep, labelled as an experiment
        gx0, gy0, gx1, gy1 = 1020, 400, 1820, 740
        d.text((gx0 - 60, 240), "def dark_map(image, delta)", font=ImageFont.truetype(MONO, 34), fill=YELLOW if step == 0 else MUTED)
        vals_ = [r_["value"] for r_ in SWEEP["rows"]]; f1s = [r_["train"] for r_ in SWEEP["rows"]]
        lo_, hi_ = min(f1s) - 0.01, max(f1s) + 0.005
        px = lambda i: gx0 + 40 + (gx1 - gx0 - 80) * i / (len(vals_) - 1)
        py = lambda f: gy1 - (gy1 - gy0) * (f - lo_) / (hi_ - lo_)

        def tag(x, y, name, col_, text, u):
            d.text((x, y), name, font=fnt(30, True), fill=col_ + (int(255 * u),))
            d.text((x + d.textlength(name, font=fnt(30, True)) + 20, y + 2), text, font=fnt(28), fill=WHITE + (int(255 * u),))
        if step >= 1:
            tag(gx0 - 60, 310, "ตัวแปรตาม", ORANGE, "F1 บนชุดฝึก (ค่าที่วัด)", ease((q - 70) / 12))
            tag(gx0 - 60, gy1 + 64, "ตัวแปรต้น", YELLOW, "DARK_DELTA (ค่าที่เปลี่ยน ทีละ 5)", ease((q - 58) / 12))
            u_ = ease((q - 82) / 12)
            d.rectangle([80, 880, 1840, 960], outline=BLUE + (int(255 * u_),), width=3)
            tag(110, 900, "ตัวแปรควบคุม", BLUE, f"ภาพชุดฝึก {len(FILES)} ภาพชุดเดิม · กรอบ OWLv2 ชุดเดิม · ค่าอื่นในสคริปต์เท่าเดิมทุกค่า", u_)
        d.line([(gx0, gy1), (gx1, gy1)], fill=(60, 68, 80), width=2)
        d.line([(gx0, gy0), (gx0, gy1)], fill=(60, 68, 80), width=2)
        for g in (lo_ + 0.01, (lo_ + hi_) / 2, hi_ - 0.005):
            d.text((gx0 - 12, py(g)), f"{g:.3f}", font=fnt(22), fill=MUTED, anchor="rm")
        shown = len(vals_) if step >= 2 else max(0, min(len(vals_), int((q - 95) / 10) + 1)) if step == 1 and q >= 95 else 0
        for i in range(shown):
            x, y = px(i), py(f1s[i])
            d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=ORANGE)
            d.text((x, gy1 + 14), f"{vals_[i]:g}", font=fnt(26), fill=YELLOW, anchor="ma")
            if i:
                d.line([(px(i - 1), py(f1s[i - 1])), (x, y)], fill=ORANGE, width=4)
        if step >= 2:
            bi = max(range(len(f1s)), key=lambda i: (f1s[i], -abs(vals_[i] - SWEEP["current"])))
            x, y = px(bi), py(f1s[bi]); r_ = 26 + 4 * math.sin(q / 4)
            d.ellipse([x - r_, y - r_, x + r_, y + r_], outline=GREEN, width=5)
            d.text((x, y - 40), f"เลือก {vals_[bi]:g} · F1 {f1s[bi]:.3f}", font=fnt(32, True), fill=GREEN, anchor="mb")
        if step >= 3:
            d.text((W / 2, 1000), f"แล้วตรวจว่าค่าที่เลือกไม่ทำให้ชุดหมุน ({SWEEP['rot_at_best']:.3f}) และ fp16 ตก จึงรับเข้าเวอร์ชันใหม่",
                   font=fnt(32, True), fill=WHITE + (int(255 * ease((q - 225) / 12)),), anchor="ma")
    return c


# ---- scene 6b: what this can be used for next ---------------------------------------------------------------------------
CPU = "Intel Core i5-10300H"
MS_MEDIAN, MS_P90 = 107, 298                          # my_filter on the 178 training pictures, measured on this CPU
NEXT_LEN = 200


def box_flow(d, x, y, labels_, u, hi=None):
    """A row of plain boxes joined by drawn arrows (the UI font has no arrow glyph)."""
    bw, gap = 300, 90
    for n, lab_ in enumerate(labels_):
        v = ease((u - n * 0.15) / 0.3)
        if v <= 0:
            continue
        bx = x + n * (bw + gap)
        col_ = YELLOW if n == hi else WHITE
        d.rectangle([bx, y, bx + bw, y + 130], outline=col_ + (int(255 * v),), width=4)
        d.text((bx + bw / 2, y + 65), lab_, font=fnt(40, True), fill=col_ + (int(255 * v),), anchor="mm")
        if n:
            arrow(d, bx - gap + 10, y + 65, bx - 30, MUTED, v)


def scene_next(j):
    c = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(c, "RGBA")
    k = min(2, j // NEXT_LEN); q = j - k * NEXT_LEN
    if k == 0:
        headline(d, q, "next", "ใช้งานต่อ 1  ต่อท้ายกล้องบนสายการผลิต", "my_filter ไม่ใช้ GPU และไม่ต้องเทรน")
        box_flow(d, 150, 380, ["กล้อง", "OWLv2", "my_filter", "ผ่าน / คัดออก"], 2.0, hi=2)
        if True:
            u = 1.0
            d.text((150, 640), f"{MS_MEDIAN} ms", font=fnt(130, True), fill=YELLOW + (int(255 * u),))
            d.text((150, 800), f"ต่อภาพ (ค่ากลาง) บน CPU โน้ตบุ๊ก {CPU} · 90% ของภาพเสร็จภายใน {MS_P90} ms",
                   font=fnt(34), fill=WHITE + (int(255 * u),))
    elif k == 1:
        headline(d, q, "next", "ใช้งานต่อ 2  ชิ้นงานใหม่ไม่ต้องเทรนโมเดล", "เขียนหลักฐานของชิ้นงานนั้นด้วย OpenCV แล้วปรับเกณฑ์บนภาพตัวอย่าง")
        ts_ = 300
        for n, p_ in enumerate(["bottle", "hazelnut", "metal_nut"]):
            u = 1.0
            if u <= 0:
                continue
            f_ = next(f for f in FILES if labels[f]["category"] == p_ and not labels[f]["boxes"])
            x = 150 + n * (ts_ + 60)
            c.paste(Image.blend(Image.new("RGB", (ts_, ts_), BG), thumb(f_, ts_), u), (x, 330))
            d = ImageDraw.Draw(c, "RGBA")
            d.text((x + ts_ / 2, 330 + ts_ + 20), f"{PART[p_]} {N_PART[p_]} ภาพ", font=fnt(34, True), fill=WHITE + (int(255 * u),), anchor="ma")
        if True:
            u = 1.0
            x = 150 + 3 * (ts_ + 60)
            dashed(d, [x, 330, x + ts_, 330 + ts_], YELLOW + (int(255 * u),), 4, 18)
            d.text((x + ts_ / 2, 330 + ts_ / 2), "ชิ้นงานใหม่", font=fnt(40, True), fill=YELLOW + (int(255 * u),), anchor="mm")
            d.text((x + ts_ / 2, 330 + ts_ + 20), "ภาพตัวอย่างหลักสิบ", font=fnt(34, True), fill=YELLOW + (int(255 * u),), anchor="ma")
        d.text((150, 820), "ชุดฝึกของเราใช้ 49 ถึง 74 ภาพต่อชิ้นงาน", font=fnt(38), fill=WHITE)
    else:
        headline(d, q, "next", "ใช้งานต่อ 3  ทุกกรอบบอกเหตุผลได้", "คนคุมสายการผลิตเห็นว่าทำไมเก็บ ทำไมตัด")
        bx = photo("train_0082.jpg").resize((560, 560), Image.LANCZOS)
        c.paste(bx, (150, 300)); d = ImageDraw.Draw(c, "RGBA")
        sk = 560 / photo("train_0082.jpg").width
        bb = TT_BOX["box"]
        d.rectangle([150 + bb[0] * sk, 300 + bb[1] * sk, 150 + bb[2] * sk, 300 + bb[3] * sk], outline=GREEN, width=6)
        lines = [(f"ปากบิ่นเล็ก คะแนน {TT_BOX['score']:.3f}", WHITE), (f"ต่ำกว่าเกณฑ์ปกติ {TT_T:.3f}", MUTED),
                 (f"ผิดปกติ {TT_ANOM:.1f} ≥ {TT_AN:g}", MUTED), ("ขนาดและตำแหน่งตรงกับปากบิ่น", MUTED), ("เก็บ", GREEN)]
        for n, (ln, col_) in enumerate(lines):
            u = 1.0
            if u > 0:
                d.text((800 + 30 * (1 - u), 330 + n * 100), ln, font=fnt(48 if n in (0, 4) else 40, n in (0, 4)), fill=col_ + (int(255 * u),))
    return c


# ---- scene 7: close ---------------------------------------------------------------------------------------------------
MCOL, MROW, mosaic_side = 18, 11, 106


def scene_close(j):
    c = Image.new("RGB", (W, H), BG)
    z = 1.0 + 0.06 * ease_s(j / 360)
    tw = int(mosaic_side * z)
    ox = W / 2 - MCOL * (tw + 2) / 2
    for n in range(MCOL * MROW):                          # every training picture (repeating), with the final result
        f = order[n % len(order)]
        x, y = ox + (n % MCOL) * (tw + 2), -20 + (n // MCOL) * (tw + 2) - 30 * ease_s(j / 360)
        if -tw < y < H:
            c.paste(thumb(f, tw, GREEN if right[f] else RED), (int(x), int(y)))
    c = Image.blend(c, Image.new("RGB", (W, H), BG), 0.74)
    d = ImageDraw.Draw(c, "RGBA")
    u = ease((j - 15) / 25)
    d.text((W / 2, H / 2 - 150), "DINO-VIII v3", font=fnt(64, True), fill=YELLOW + (int(255 * u),), anchor="mm")
    d.text((W / 2, H / 2 - 40), "144-คนกาฬสินธุ์ขี่ไดโนเสาร์", font=fnt(100, True), fill=WHITE + (int(255 * u),), anchor="mm")
    u2 = ease((j - 60) / 25)
    d.text((W / 2, H / 2 + 90), "github.com/b00001/SIITecHA_diNOO", font=fnt(46, True), fill=WHITE + (int(255 * u2),), anchor="mm")
    d.text((W / 2, H / 2 + 160), "SIITec Hackathon 2569 · รอบคัดเลือก", font=fnt(32), fill=MUTED + (int(255 * u2),), anchor="mm")
    u3 = ease((j - 150) / 25)
    d.text((W / 2, H / 2 + 260), "ขอบคุณครับ", font=fnt(56, True), fill=GREEN + (int(255 * u3),), anchor="mm")
    if j > 330:
        c = Image.blend(c, Image.new("RGB", (W, H), BG), ease_s((j - 330) / 30))
    return c


# ---- the presenter layout: content at 80 % on the left, the speaker's camera slot on the right ---------------------
CS = 0.8
CW, CH = int(W * CS), int(H * CS)                         # 1536 x 864
C0 = (24, (H - CH) // 2)
CAM = (C0[0] + CW + 24, C0[1], W - 24, C0[1] + 416)       # speaker camera slot, 312 x 416 (3:4)
FRAMED = {"data", "ideas", "f1", "hazelnut", "nut", "next"}


def framed(content):
    c = Image.new("RGB", (W, H), BG)
    c.paste(content.resize((CW, CH), Image.LANCZOS), C0)
    ImageDraw.Draw(c).rectangle(CAM, outline=(46, 52, 62), width=2)
    return c


def ideas_timed(j):
    """Ideas 1 to 3 play at 6 s each (written for 225 frames), idea 4 gets 10 s at its own pace."""
    return scene_ideas(int(j * IDEA_LEN / 180)) if j < 540 else scene_ideas(3 * IDEA_LEN + min(299, j - 540))


def warp(fn, made_for, n):
    """Play a scene written for made_for frames in n frames (faster, same animation)."""
    return lambda j: fn(min(made_for - 1, int(j * made_for / n)))


SCENES = [("opening", 420, Video(EXP / "flash_fade_tf.mp4")), ("data", 420, warp(scene_data, 480, 420)),
          ("ideas", 840, ideas_timed), ("f1", 420, warp(scene_f1, 660, 420)),
          ("hazelnut", 1200, Video(EXP / "story" / "s5b_hazelnut.mp4")), ("nut", 1200, Video(EXP / "story" / "s5c_nut.mp4")),
          ("next", 600, scene_next), ("close", 300, warp(scene_close, 360, 300))]
TOTAL = sum(n for _, n, _ in SCENES)
assert TOTAL == 180 * FPS, TOTAL
SPANS, t_ = {}, 0
for name, n, _ in SCENES:
    SPANS[name] = (t_ / FPS, (t_ + n) / FPS); t_ += n
SNAP = os.environ.get("STORY_SNAP")
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
fr, last, marks = 0, None, []
for name, n, fn in SCENES:
    marks.append((name, fr / FPS))
    for j in range(n):
        im = fn(j)
        if name in FRAMED:
            im = framed(im)
        if name == "data" and j < TRANS:                 # one glitch cut out of the opening, then plain cuts
            im = transition(last, im, j)
        if SNAP and fr % 45 == 0:
            im.save(f"{SNAP}/{fr // FPS:03d}_{name}.jpg", quality=85)
        proc.stdin.write(im.tobytes()); fr += 1
    last = im
    print(f"{name} done at {fr / FPS:.1f} s", flush=True)
proc.stdin.close(); proc.wait()
print("TEXT OVERFLOW:", OVERFLOW[:5] if OVERFLOW else "none")
print(f"camera slot x {CAM[0]}-{CAM[2]}, y {CAM[1]}-{CAM[3]} ({CAM[2] - CAM[0]} x {CAM[3] - CAM[1]}) from {SPANS['data'][0]:.0f} s to {SPANS['next'][1]:.0f} s")
print(f"wrote {OUT}: {TOTAL / FPS:.0f} s; scenes at", ", ".join(f"{n} {t:.0f}s" for n, t in marks))
