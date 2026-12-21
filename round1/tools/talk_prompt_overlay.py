"""Graphics over the speaker's clip about the three prompt sets (A, B, C), in the same macOS-style window as
talk_overlay.py. The window on the right shows a chart for each beat: the F1 of every version with the prompt sets as
coloured bands, the per-word F1 bars, and the hazelnut picture before and after rotating. Every number comes from
export/history_csv/f1_by_version.csv, round1/ALL_DATA.md (per-word F1) or the candidates file and the submitted script.
usage: python talk_prompt_overlay.py IN.mp4 OUT.mp4 [SUBS.srt] [OVERLAY.webm]   (SUBS default: docs/talk_prompt_subtitles.srt)"""
import csv, json, math, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
for _dll in (os.environ.get("TALK_FRIBIDI_DIR"), "C:/Program Files/Webots/msys64/mingw64/bin"):
    if _dll and os.path.exists(os.path.join(_dll, "libfribidi-0.dll")):
        os.add_dll_directory(_dll); os.environ["PATH"] = _dll + os.pathsep + os.environ["PATH"]
        break
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

SRC, OUT = sys.argv[1], sys.argv[2]
ROOT = Path(__file__).resolve().parents[2]
SRT = sys.argv[3] if len(sys.argv) > 3 else ROOT / "docs" / "talk_prompt_subtitles.srt"
OVL = sys.argv[4] if len(sys.argv) > 4 else None
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
W, H, FPS = 1280, 720, 25
FONT = os.environ.get("TALK_FONT", "C:/Windows/Fonts/LeelawUI.ttf")
FONT_B = os.environ.get("TALK_FONT_B", os.environ.get("TALK_FONT", "C:/Windows/Fonts/leelawdb.ttf"))
MONO = "C:/Windows/Fonts/consola.ttf"                        # the prompt words, as code
LAYOUT = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
_SCALE = {}


def fnt(s, b=False):
    """Font at size s, scaled so its Thai x-height matches Leelawadee Bold at that size (UPC fonts run small)."""
    path = FONT_B if b else FONT
    idx = 0
    if path.count(":") > 1 or (path.count(":") == 1 and not path[1:3] == ":/" and not path[1:3] == ":\\"):
        path, idx = path.rsplit(":", 1); idx = int(idx)
    if (path, idx) not in _SCALE:
        xh = lambda f: f.getbbox("ก")[3] - f.getbbox("ก")[1]
        ref = ImageFont.truetype("C:/Windows/Fonts/leelawdb.ttf", 100, layout_engine=LAYOUT)
        _SCALE[(path, idx)] = xh(ref) / max(1, xh(ImageFont.truetype(path, 100, index=idx, layout_engine=LAYOUT)))
    return ImageFont.truetype(path, max(8, round(s * _SCALE[(path, idx)])), index=idx, layout_engine=LAYOUT)


def mono(s):
    return ImageFont.truetype(MONO, s)


INK, MUTED, WHITE = (236, 240, 244), (150, 160, 172), (255, 255, 255)
YELLOW, GREEN, RED, ORANGE, BLUE = (255, 196, 40), (46, 214, 140), (255, 90, 90), (255, 150, 60), (90, 190, 255)
WIN_BG = (30, 32, 36)
SET_COL = {"A": YELLOW, "B": GREEN, "C": RED}
f3 = lambda v: f"{math.floor(v * 1000 + 1e-9) / 1000:.3f}"   # three places, cut as in the talk (0.7128 is said 0.712)

# ---- data ---------------------------------------------------------------------------------------------------------------
ROWS = [r for r in csv.DictReader(open(ROOT / "export" / "history_csv" / "f1_by_version.csv", encoding="utf-8-sig"))
        if 1 <= int(r["order"]) <= 19]                       # v1 .. DINO-VIII v3 (the draft and the cleanup rerun left out)
TRAIN = [float(r["train"]) for r in ROWS]
ROT = [float(r["rot"]) for r in ROWS]
FINAL16 = float(ROWS[-1]["train16"])                         # 0.946: training set in float16, as on Colab
BANDS = [("A", 1, 2), ("B", 3, 5), ("C", 6, 7), ("B", 8, 19)]   # which prompt set each version used (prompts.txt)
NV = len(ROWS)
row_of = {r["version"]: int(r["order"]) for r in ROWS}
assert row_of["v2"] == 2 and row_of["v6"] == 6 and row_of["DINO-V"] == 8 and row_of["DINO-VIII v3"] == 19
assert abs(TRAIN[1] - 0.7128) < 1e-4 and abs(ROT[4] - 0.8164) < 1e-4 and abs(ROT[5] - 0.8071) < 1e-4 and abs(FINAL16 - 0.946) < 1e-4
# per-word F1 (round1/ALL_DATA.md, EXPERIMENTS.md): hazelnut_cut on the training set; hazelnut_crack on both sets together
CUT = [("cut on a hazelnut", 0.10, MUTED), ("a cut mark", 0.84, YELLOW)]
CRACK = [("a broken nut shell", 0.33, MUTED), ("a hole in a shell", 0.44, GREEN)]

# the rotated hazelnut: the crack OWLv2 finds with "a hole in a shell" in the rotated set
ns = {"np": np, "cv2": cv2}
exec(compile(open(ROOT / "round1" / "dino_viii" / "script.py", encoding="utf-8").read(), "<script>", "exec"), ns)
FILE = "train_0086.jpg"
THR = ns["THRESHOLD"]["hazelnut_crack"]
cands = json.load(open(f"{WORK}/analysis/cands_d927dfea3d.json"))


def picture(set_):
    im = cv2.cvtColor(cv2.imread(f"{WORK}/{set_}/images/{FILE}"), cv2.COLOR_BGR2RGB)
    rec = next(r for r in json.load(open(f"{WORK}/{set_}/labels.json"))["images"] if r["file"] == FILE)
    top = max((d for d in cands[set_][FILE] if d["label"] == "hazelnut_crack"), key=lambda d: d["score"])
    return im, [b["box"] for b in rec["boxes"]], top, rec.get("transform", "")


IM_T, ANS_T, TOP_T, _ = picture("siitec_round1_train")
IM_R, ANS_R, TOP_R, TF_R = picture("siitec_round1_rot")
assert TOP_R["score"] >= THR and ns["iou"](TOP_R["box"], ANS_R[0]) >= 0.5
TF_TH = {"rot90": "หมุน 90°", "rot180": "หมุน 180°", "rot270": "หมุน 270°", "mirror": "กลับด้าน"}.get(TF_R, TF_R)

# ---- the window (as talk_overlay.py) -------------------------------------------------------------------------------------
PS = 392
LC = (850, 76)
WIN = (LC[0], LC[1] - 36, LC[0] + PS, LC[1] + PS + 60)


def window_chrome(rect):
    x0, y0, x1, y1 = rect
    pad = 24
    tile = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 8, pad + x1 - x0, pad + y1 - y0 + 8], 14, fill=(0, 0, 0, 140))
    tile.alpha_composite(sh.filter(ImageFilter.GaussianBlur(10)))
    td = ImageDraw.Draw(tile)
    td.rounded_rectangle([pad, pad, pad + x1 - x0, pad + y1 - y0], 12, fill=WIN_BG + (255,), outline=(70, 72, 78, 255), width=1)
    td.rounded_rectangle([pad, pad, pad + x1 - x0, pad + 36], 12, fill=(48, 50, 55, 255))
    td.rectangle([pad, pad + 24, pad + x1 - x0, pad + 36], fill=(48, 50, 55, 255))
    td.line([(pad, pad + 36), (pad + x1 - x0, pad + 36)], fill=(20, 21, 24, 255), width=1)
    for n, col_ in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
        cx_ = pad + 20 + n * 22
        td.ellipse([cx_ - 7, pad + 11, cx_ + 7, pad + 25], fill=col_ + (255,))
    return tile, pad


CHROME = window_chrome(WIN)


def ease_out(x):
    x = max(0.0, min(1.0, x)); return 1 - (1 - x) ** 3


def back_out(x):
    x = max(0.0, min(1.0, x)); c1 = 1.70158; c3 = c1 + 1
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def a_(col, al):
    return tuple(col[:3]) + (int(max(0, min(255, al))),)


def dashed(d, b, col, wd=3, dash=10):
    x1, y1, x2, y2 = b
    for ax, ay, bx, by in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        L = math.hypot(bx - ax, by - ay); n = max(1, int(L // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=col, width=wd)


def tick(d, x, y, s, col):
    d.line([(x, y + s * 0.55), (x + s * 0.38, y + s * 0.9), (x + s, y + s * 0.15)], fill=col, width=max(3, s // 7))


def pill(d, x, y, text, col, size=16, anchor="l", al=255):
    """A prompt word in a rounded code pill; (x, y) is its left-middle (or centre with anchor='m'). Returns its width."""
    f = mono(size)
    tw = d.textlength(text, font=f)
    pad = max(8, size // 2)
    wd = tw + 2 * pad
    x0 = x - wd / 2 if anchor == "m" else x
    d.rounded_rectangle([x0, y - size * 0.8, x0 + wd, y + size * 0.8], 7, fill=a_((52, 55, 61), al), outline=a_(col, al), width=1 if size < 20 else 2)
    d.text((x0 + pad, y), text, font=f, fill=a_(col, al), anchor="lm")
    return wd


# ---- views: each draws one PS x PS picture for a beat ----------------------------------------------------------------------
YLO, YHI = 0.5, 1.0


def view_chart(t, t0, name):
    return chart_img(t, t0, CHART[name], PS, PS, 1.0)


def chart_img(t, t0, st, w, h, k):
    """F1 of every version, training (white) and rotated (blue), with the prompt sets as bands; w x h, sizes times k."""
    CX0, CX1, CY0, CY1 = 44 * k, w - 16 * k, 40 * k, h - 50 * k          # plot area
    cx = lambda i: CX0 + (i - 1) / (NV - 1) * (CX1 - CX0)               # i: version number 1..NV
    cy = lambda v: CY1 - (v - YLO) / (YHI - YLO) * (CY1 - CY0)
    STEP = (CX1 - CX0) / (NV - 1)
    im = Image.new("RGBA", (w, h), WIN_BG + (255,))
    d = ImageDraw.Draw(im, "RGBA")
    focus = st.get("focus")
    grow = ease_out((t - t0) / 2.2) if st.get("grow") else 1.0          # the lines draw in from the left
    for v in (0.6, 0.7, 0.8, 0.9, 1.0):
        d.line([(CX0, cy(v)), (CX1, cy(v))], fill=(62, 65, 72), width=1)
        d.text((CX0 - 8 * k, cy(v)), f"{v:.1f}", font=fnt(round(14 * k)), fill=MUTED, anchor="rm")
    for n, (s, i0, i1) in enumerate(BANDS):
        on = focus is None or focus == n
        x0, x1 = cx(i0) - STEP / 2, cx(i1) + STEP / 2
        x0, x1 = max(x0, CX0 - 6 * k), min(x1, CX1 + 6 * k)
        lit = 46 if focus == n else (26 if on else 10)
        d.rectangle([x0 + 1, CY0, x1 - 1, CY1], fill=a_(SET_COL[s], lit))
        d.rounded_rectangle([x0 + 1, CY0 - 24 * k, x1 - 1, CY0 - 4 * k], 5 * k, fill=a_(SET_COL[s], 230 if on else 70))
        d.text(((x0 + x1) / 2, CY0 - 14 * k), s, font=fnt(round(15 * k), True), fill=a_((20, 22, 26), 255 if on else 150), anchor="mm")
    xmax = CX0 + (CX1 - CX0) * grow
    lw = max(1, round(k))
    for vals, col in ((TRAIN, INK), (ROT, BLUE)):
        pts = [(cx(i + 1), cy(v)) for i, v in enumerate(vals)]
        seg = []
        for p, q in zip(pts, pts[1:]):
            if p[0] > xmax:
                break
            if q[0] > xmax:
                f_ = (xmax - p[0]) / (q[0] - p[0]); q = (xmax, p[1] + (q[1] - p[1]) * f_)
            seg.append((p, q))
        for n_, (p, q) in enumerate(seg):
            i = n_ + 1                                          # segment from version i to i+1
            on = focus is None or (BANDS[focus][1] <= i and i + 1 <= BANDS[focus][2] + (1 if focus < 3 else 0))
            d.line([p, q], fill=a_(col, 255 if on else 90), width=(3 if on else 2) * lw)
        for i, p in enumerate(pts):
            if p[0] <= xmax + 0.5:
                on = focus is None or BANDS[focus][1] <= i + 1 <= BANDS[focus][2]
                r0 = 2.5 * k
                d.ellipse([p[0] - r0, p[1] - r0, p[0] + r0, p[1] + r0], fill=a_(col, 255 if on else 90))
    for i, lab in ((1, "v1"), (3, "v3"), (6, "v6"), (8, "DINO-V"), (19, "VIII v3")):
        f = fnt(round(13 * k))
        d.text((min(cx(i), CX1 - d.textlength(lab, font=f) / 2 + 6 * k), CY1 + 13 * k), lab, font=f, fill=MUTED, anchor="mm")
    ly = h - 16 * k                                             # legend
    f = fnt(round(14 * k))
    d.line([(CX0, ly), (CX0 + 22 * k, ly)], fill=INK, width=3 * lw)
    d.text((CX0 + 28 * k, ly), "ชุดฝึก", font=f, fill=INK, anchor="lm")
    d.line([(CX0 + 100 * k, ly), (CX0 + 122 * k, ly)], fill=BLUE, width=3 * lw)
    d.text((CX0 + 128 * k, ly), "ชุดหมุน", font=f, fill=BLUE, anchor="lm")
    if st.get("arc"):                                           # back from C to the first B, over the band headers
        u = ease_out((t - t0 - 0.1) / 0.6)
        xa, xb = (cx(6) + cx(7)) / 2, (cx(3) + cx(5)) / 2
        yb = CY0 + 8 * k
        pts = []
        for k_ in range(0, 41):
            s_ = k_ / 40 * u
            pts.append((xa + (xb - xa) * s_, yb + math.sin(math.pi * s_) * 34 * k))
        if len(pts) > 1:
            d.line(pts, fill=WHITE, width=3 * lw)
            ex, ey = pts[-1]; px_, py_ = pts[-2]
            ang = math.atan2(ey - py_, ex - px_)
            for s_ in (2.5, -2.5):
                d.line([(ex, ey), (ex - 10 * k * math.cos(ang + s_ / 6), ey - 10 * k * math.sin(ang + s_ / 6))], fill=WHITE, width=3 * lw)
    for (i, series, lab, col, at) in st.get("points", []):
        u = (t - t0 - at)
        if u < 0:
            continue
        v = (TRAIN if series == "train" else ROT)[i - 1]
        px_, py_ = cx(i), cy(v)
        r_ = 6 * k * back_out(u / 0.3)
        d.ellipse([px_ - r_, py_ - r_, px_ + r_, py_ + r_], fill=col, outline=WIN_BG, width=2)
        if u < 1.2:
            rr = (6 + 16 * (u / 1.2)) * k
            d.ellipse([px_ - rr, py_ - rr, px_ + rr, py_ + rr], outline=a_(col, 220 * (1 - u / 1.2)), width=2 * lw)
        f = fnt(round(17 * k), True)
        tw = d.textlength(lab, font=f) + 14 * k
        bx = min(max(px_ - tw / 2, 4), w - tw - 4)
        by = py_ + (14 * k if series == "rot" and py_ < CY1 - 40 * k else -40 * k)
        if st.get("left"):
            bx, by = px_ - tw - 12 * k, py_ - 13 * k
        al = 255 * min(1.0, u / 0.2)
        d.rounded_rectangle([bx, by, bx + tw, by + 26 * k], 6 * k, fill=a_(col, al))
        d.text((bx + tw / 2, by + 13 * k), lab, font=f, fill=a_((20, 22, 26), al), anchor="mm")
        if st.get("drop") and u > 0.3:                          # the small drop from 0.816, drawn as a red down arrow
            ax_ = bx + tw + 10 * k
            d.polygon([(ax_ - 7 * k, by + 8 * k), (ax_ + 7 * k, by + 8 * k), (ax_, by + 20 * k)], fill=a_(RED, al))
    if st.get("chip"):
        pill(ImageDraw.Draw(im, "RGBA"), (cx(6) + cx(7)) / 2, CY0 + 30 * k, st["chip"], RED, round(15 * k), anchor="m",
             al=255 * min(1.0, (t - t0) / 0.25))
    return im


def view_bars(t, t0, name):
    """Per-word F1 as bars that grow in, one after the other; the gap is marked on the delta beat."""
    im = Image.new("RGBA", (PS, PS), WIN_BG + (255,))
    d = ImageDraw.Draw(im, "RGBA")
    title, rows, delta = BARS[name]
    t0 = BARS_T0.get(name, t0)
    d.text((20, 26), title, font=fnt(18, True), fill=INK, anchor="lm")
    d.text((20, 52), "F1 เมื่อใช้คำนี้คำเดียว", font=fnt(14), fill=MUTED, anchor="lm")
    bx0, bw = 20, PS - 90
    for n, (word, v, col) in enumerate(rows):
        y = 110 + n * 120
        pill(d, bx0, y, word, col if col != MUTED else (200, 204, 212), 16)
        d.rounded_rectangle([bx0, y + 26, bx0 + bw, y + 58], 6, fill=(48, 51, 57))
        g = v * back_out((t - t0 - 0.15 - n * 0.35) / 0.7) if t - t0 - 0.15 - n * 0.35 > 0 else 0
        if g > 0:
            d.rounded_rectangle([bx0, y + 26, bx0 + max(12, bw * min(1.03, g)), y + 58], 6, fill=col)
        d.text((bx0 + bw * min(1.0, max(g, 0)) + 10, y + 42), f"{max(0.0, min(g, v)):.2f}", font=fnt(20, True), fill=col, anchor="lm")
    if delta and name in DELTA:
        u = ease_out((t - B[name]) / 0.4)
        x = bx0 + bw * rows[0][1]
        x1 = bx0 + bw * rows[1][1]
        y0, y1 = 110 + 42, 110 + 120 + 42
        ym = (y0 + y1) / 2
        d.line([(x, ym), (x + (x1 - x) * u, ym)], fill=WHITE, width=3)
        if u > 0.9:
            d.polygon([(x1, ym), (x1 - 12, ym - 7), (x1 - 12, ym + 7)], fill=WHITE)
            f = fnt(20, True); lab = delta
            tw = d.textlength(lab, font=f) + 16
            mx = (x + x1) / 2
            d.rounded_rectangle([mx - tw / 2, ym - 32, mx + tw / 2, ym - 6], 6, fill=YELLOW)
            d.text((mx, ym - 19), lab, font=f, fill=(20, 22, 26), anchor="mm")
    return im


def fit(im_, size):
    s = size / max(im_.shape[:2])
    return Image.fromarray(cv2.resize(im_, (round(im_.shape[1] * s), round(im_.shape[0] * s)), interpolation=cv2.INTER_AREA)), s


def view_pics(t, t0, name):
    """The same hazelnut in the training set and in the rotated set, side by side."""
    im = Image.new("RGBA", (PS, PS), WIN_BG + (255,))
    d = ImageDraw.Draw(im, "RGBA")
    sz = 178
    for n, (pic, ans, lab) in enumerate(((IM_T, ANS_T, "ชุดฝึก"), (IM_R, ANS_R, f"ชุดหมุน · {TF_TH}"))):
        u = ease_out((t - t0 - n * 0.35) / 0.35)
        if u <= 0:
            continue
        p_, s = fit(pic, sz)
        x0 = 12 + n * (sz + 12); y0 = 96 + int(20 * (1 - u))
        tile = p_.convert("RGBA"); tile.putalpha(int(255 * u))
        im.alpha_composite(tile, (x0, y0))
        d = ImageDraw.Draw(im, "RGBA")
        for b in ans:
            dashed(d, [x0 + b[0] * s, y0 + b[1] * s, x0 + b[2] * s, y0 + b[3] * s], a_(GREEN, 255 * u), 2, 7)
        d.text((x0 + sz / 2, y0 + sz + 22), lab, font=fnt(16, True), fill=a_(INK, 255 * u), anchor="mm")
    d.text((PS / 2, 42), "เลือกคำจากสองชุดรวมกัน", font=fnt(19, True), fill=INK, anchor="mm")
    d.text((PS / 2, 68), "กรอบเส้นประ = รอยแตกในเฉลย", font=fnt(14), fill=MUTED, anchor="mm")
    return im


def view_rot(t, t0, name):
    """The rotated hazelnut with the OWLv2 box from 'a hole in a shell' and the answer."""
    p_, s = fit(IM_R, PS)
    im = Image.new("RGBA", (PS, PS), (0, 0, 0, 255))
    im.alpha_composite(p_.convert("RGBA"), ((PS - p_.width) // 2, (PS - p_.height) // 2))
    d = ImageDraw.Draw(im, "RGBA")
    sb = lambda b: [b[0] * s, b[1] * s, b[2] * s, b[3] * s]
    dashed(d, sb(ANS_R[0]), GREEN, 3)
    u = (t - t0 - 0.3) / 0.25
    if u > 0:
        x1, y1, x2, y2 = sb(TOP_R["box"]); cx_, cy_ = (x1 + x2) / 2, (y1 + y2) / 2
        sc = 0.3 + 0.7 * back_out(u)
        d.rectangle([cx_ - (x2 - x1) / 2 * sc, cy_ - (y2 - y1) / 2 * sc, cx_ + (x2 - x1) / 2 * sc, cy_ + (y2 - y1) / 2 * sc],
                    outline=YELLOW, width=4)
        if u > 1:
            w_ = d.textlength("a hole in a shell", font=mono(15)) + 16
            pill(d, max(6, min(x1, PS - w_ - 6)), max(18, y1 - 18), "a hole in a shell", YELLOW, 15)
    d.text((12, PS - 16), TF_TH, font=fnt(16, True), fill=WHITE, anchor="lm", stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def view_cards(t, t0, name):
    """The three prompt sets, one card each, with the word that set them apart."""
    im = Image.new("RGBA", (PS, PS), WIN_BG + (255,))
    d = ImageDraw.Draw(im, "RGBA")
    cards = [("A", "a cut mark", "v1–v2 · คำสั้นที่ตาเห็น"), ("B", "a hole in a shell", "v3–v5 และ DINO-V จนตัวส่ง"),
             ("C", "a crooked tab", "v6–v7 · ลองแล้วถอยกลับ")]
    for n, (s, word, note) in enumerate(cards):
        u = ease_out((t - t0 - 0.25 - n * 0.4) / 0.35)
        if u <= 0:
            continue
        y = 30 + n * 120 + int(24 * (1 - u)); al = 255 * u
        d.rounded_rectangle([14, y, PS - 14, y + 100], 10, fill=a_((42, 45, 51), al), outline=a_(SET_COL[s], al * 0.8), width=1)
        d.ellipse([28, y + 26, 76, y + 74], fill=a_(SET_COL[s], al))
        d.text((52, y + 50), s, font=fnt(26, True), fill=a_((20, 22, 26), al), anchor="mm")
        pill(d, 92, y + 36, word, SET_COL[s], 16, al=al)
        d.text((92, y + 72), note, font=fnt(15), fill=a_(MUTED, al), anchor="lm")
    return im


# ---- beats (seconds), from the subtitles -------------------------------------------------------------------------------------
B = dict(intro=0.05, filter=3.18, top=5.55, setA=8.66, delta=13.36, a_f1=14.56, setB=18.57, hole=21.85, rotpic=25.99,
         b_f1=28.0, setC=30.87, c_f1=32.78, back=36.29, final=39.2, bye=41.7, end=43.0)
SEQ = list(B.items())
D_YEL, D_GRN, D_RED, D_BLU = YELLOW, GREEN, RED, BLUE
LAST = len(ROWS)
CHART = {
    "filter": dict(grow=True),
    "top": dict(left=True, points=[(LAST, "train", f3(FINAL16), GREEN, 0.0)]),
    "a_f1": dict(focus=0, points=[(2, "train", f3(TRAIN[1]), YELLOW, 0.2)]),
    "b_f1": dict(focus=1, points=[(5, "rot", f3(ROT[4]), GREEN, 0.2)]),
    "setC": dict(focus=2, chip="a crooked tab"),
    "c_f1": dict(focus=2, chip="a crooked tab", drop=True, points=[(6, "rot", f3(ROT[5]), RED, 0.2)]),
    "back": dict(focus=3, arc=True),
    "final": dict(focus=3, left=True, points=[(LAST, "train", f3(FINAL16), GREEN, 0.0)]),
}
CHART["bye"] = CHART["final"]
BARS = {"setA": ("รอยบาก (hazelnut_cut) · ชุดฝึก", CUT, None), "delta": ("รอยบาก (hazelnut_cut) · ชุดฝึก", CUT, f"+{CUT[1][1] - CUT[0][1]:.2f}"),
        "hole": ("รอยแตก (hazelnut_crack) · สองชุดรวมกัน", CRACK, None)}
DELTA = {"delta"}
BARS_T0 = {"delta": B["setA"]}
VIEW = {"intro": view_cards, "setA": view_bars, "delta": view_bars, "hole": view_bars, "setB": view_pics, "rotpic": view_rot}
VIEW.update({k_: view_chart for k_ in CHART})
KIND = lambda n: ("bars_" + BARS[n][1][0][0]) if VIEW[n] is view_bars else VIEW[n].__name__

# Each beat: (title tag, accent, title, big number, its label, gauge or None). gauge: (value, threshold, max)
BEATS = {
    "intro": ("คำค้น", D_YEL, "3 ชุด", "3", "ชุดคำค้น A · B · C", None),
    "filter": ("คำค้น", D_BLU, "ปรับคู่กับ my_filter", f"{NV}", "รุ่น · คำค้นกับ my_filter เปลี่ยนพร้อมกัน", None),
    "top": ("ผลสุดท้าย", D_GRN, "F1 สูงสุด", f3(FINAL16), "F1 ชุดฝึก · float16 แบบ Colab", None),
    "setA": ("ชุด A", D_YEL, "คำสั้นที่ตาเห็น", f"{CUT[1][1]:.2f}", "F1 ของคำ a cut mark", None),
    "delta": ("ชุด A", D_YEL, "คำสั้นชนะขาด", f"+{CUT[1][1] - CUT[0][1]:.2f}", "เทียบ cut on a hazelnut", None),
    "a_f1": ("ชุด A", D_YEL, "v1–v2", f3(TRAIN[1]), "F1 ชุดฝึก · v2", None),
    "setB": ("ชุด B", D_GRN, "วัดภาพหมุนด้วย", "2", "ชุดภาพ · ชุดฝึก + ชุดหมุน", None),
    "hole": ("ชุด B", D_GRN, "a hole in a shell", f"{CRACK[1][1]:.2f}", "F1 รอยแตก · จาก 0.33", None),
    "rotpic": ("ชุด B", D_GRN, "จับได้บนภาพหมุน", f"{TOP_R['score']:.3f}", f"คะแนน OWLv2 · เกณฑ์ {THR}",
               (TOP_R["score"], THR, max(TOP_R["score"], THR) * 1.3)),
    "b_f1": ("ชุด B", D_GRN, "v3–v5", f3(ROT[4]), "F1 ชุดหมุน · v4–v5", None),
    "setC": ("ชุด C", D_RED, "a crooked tab", "v6", "เปลี่ยนคำของขางอ", None),
    "c_f1": ("ชุด C", D_RED, "ชุดหมุนตก", f3(ROT[5]), f"F1 ชุดหมุน · ตกจาก {f3(ROT[4])}", None),
    "back": ("ชุด B", D_GRN, "กลับไปชุด B", "B", "ใช้จนตัวส่ง · ปรับ my_filter ต่อ", None),
    "final": ("ผลสุดท้าย", D_GRN, "DINO-VIII v3", f3(FINAL16), "F1 ชุดฝึก · float16", None),
}
BEATS["bye"] = BEATS["final"]

SUBS = []
for blk in open(SRT, encoding="utf-8").read().strip().split("\n\n"):
    ln_ = blk.strip().split("\n")
    ts = lambda x: int(x[:2]) * 3600 + int(x[3:5]) * 60 + int(x[6:8]) + int(x[9:12]) / 1000
    a0, b0 = ln_[1].split(" --> ")
    SUBS.append((ts(a0), ts(b0), " ".join(ln_[2:])))


def wrap(text, font, width, d):
    lines, cur = [], ""
    for wd in text.split(" "):
        t_ = (cur + " " + wd).strip()
        if d.textlength(t_, font=font) <= width:
            cur = t_; continue
        if cur:
            lines.append(cur); cur = ""
        for ch in wd:
            mk = 0x0E31 == ord(ch) or 0x0E34 <= ord(ch) <= 0x0E3A or 0x0E47 <= ord(ch) <= 0x0E4E
            if d.textlength(cur + ch, font=font) > width and cur and not mk:
                lines.append(cur); cur = ""
            cur += ch
    return lines + [cur]


def subtitle(lay, t):
    cur = next((x for a, b, x in SUBS if a <= t < b), None)
    if not cur:
        return
    d = ImageDraw.Draw(lay, "RGBA")
    f = fnt(30, False)
    lines = wrap(cur, f, 1080, d)
    y = H - 72 - 46 * len(lines)
    for ln in lines:
        d.text((W / 2, y + 20), ln, font=f, fill=WHITE, anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))
        y += 46


def beat(t):
    cur = None
    for name, t0 in SEQ:
        if t >= t0:
            cur = (name, t0)
    return cur


SLIDE = 0.28


def draw_beat(lay, t, name, t0):
    tag, acc, head, big, big_lab, gauge = BEATS[name]
    tile, pad = CHROME
    win_u = min(1.0, (t - B["intro"]) * FPS / 4)
    lift = int(16 * (1 - win_u))
    if win_u < 1:
        tile = tile.copy(); tile.putalpha(tile.getchannel("A").point(lambda v: int(v * win_u)))
    lay.alpha_composite(tile, (WIN[0] - pad, WIN[1] - pad + lift))
    d = ImageDraw.Draw(lay, "RGBA")
    title = f"{tag} · {head}"
    tf = fnt(18, True)
    while d.textlength(title, font=tf) > PS - 110 and tf.size > 13:
        tf = fnt(tf.size - 1, True)
    d.text(((WIN[0] + WIN[2]) / 2 + 30, WIN[1] + 18 + lift), title, font=tf, fill=(225, 228, 233, int(255 * win_u)), anchor="mm")
    names = [n_ for n_, _ in SEQ]
    i_ = names.index(name)
    pic = VIEW[name](t, t0, name)
    if i_ > 0 and names[i_ - 1] not in FULL and KIND(names[i_ - 1]) != KIND(name) and t - t0 < SLIDE:   # the new view pushes the old one out to the left
        pn, pt0 = SEQ[i_ - 1]
        old = VIEW[pn](t0, pt0, pn)
        e = ease_out((t - t0) / SLIDE)
        both = Image.new("RGBA", (PS, PS), WIN_BG + (255,))
        both.paste(old, (int(-PS * e), 0)); both.paste(pic, (int(PS * (1 - e)), 0))
        pic = both
    if win_u < 1:
        pic = pic.copy(); pic.putalpha(int(255 * win_u))
    lay.alpha_composite(pic, (LC[0], LC[1] + lift))
    footer(ImageDraw.Draw(lay, "RGBA"), t, name, t0, lift, acc, big, big_lab, gauge)


def footer(d, t, name, t0, lift, acc_b, big, big_lab, gauge):
    """The key number (counting up), its label and, when there is one, a gauge that fills against the threshold."""
    u = min(1.0, (t - t0) * FPS / 3)
    if u <= 0:
        return
    al = int(255 * u)
    fy = LC[1] + PS + lift
    fx = LC[0] + 14
    q = ease_out((t - t0 - 0.05) / 0.6)
    shown = big
    try:
        v = float(big); dec_ = len(big.split(".")[1]) if "." in big else 0
        shown = ("+" if big.startswith("+") else "") + f"{v * q:.{dec_}f}"
    except ValueError:
        pass
    pop_ = 1 + 0.25 * max(0.0, 1 - (t - t0) / 0.25)
    d.text((fx, fy + 30), shown, font=fnt(int(34 * pop_), True), fill=acc_b + (al,), anchor="lm")
    bw_ = d.textlength(big, font=fnt(34, True))
    if name in ("final", "bye") and q > 0.95:
        tick(d, fx + bw_ + 8, fy + 17, 24, acc_b + (al,)); bw_ += 36
    lx = fx + bw_ + 14
    if gauge:
        val, thr, vmax = gauge
        gx0, gx1 = LC[0] + PS - 120, LC[0] + PS - 16
        d.text((lx, fy + 30), big_lab, font=fnt(15), fill=(200, 204, 212, al), anchor="lm")
        gy = fy + 24
        d.rectangle([gx0, gy, gx1, gy + 10], fill=(70, 74, 82, al))
        fill_ = min(1.0, val / vmax) * back_out((t - t0 - 0.05) / 0.6)
        d.rectangle([gx0, gy, gx0 + (gx1 - gx0) * max(0.0, min(1.02, fill_)), gy + 10], fill=acc_b + (al,))
        tx = gx0 + (gx1 - gx0) * thr / vmax
        d.line([(tx, gy - 7), (tx, gy + 17)], fill=(240, 242, 245, al), width=3)
        if fill_ >= thr / vmax and t - t0 < 1.2:
            r_ = 6 + 14 * min(1.0, (t - t0) / 1.2)
            d.ellipse([tx - r_, gy + 5 - r_, tx + r_, gy + 5 + r_], outline=acc_b + (int(200 * (1 - min(1.0, (t - t0) / 1.2))),), width=2)
    else:
        f = fnt(17)
        while d.textlength(big_lab, font=f) > LC[0] + PS - 12 - lx and f.size > 12:
            f = fnt(f.size - 1)
        d.text((lx, fy + 30), big_lab, font=f, fill=(200, 204, 212, al), anchor="lm")


# ---- left side: each set's prompts.txt and what OWLv2 finds with the old and the new word --------------------------------
def read_prompts(path):
    out, cur = {}, None
    for ln in open(ROOT / path, encoding="utf-8"):
        s_ = ln.split("#", 1)[0].strip()
        if s_.startswith("["):
            cur = s_[1:s_.index("]")]; out[cur] = []
        elif s_ and cur:
            out[cur].append(s_)
    return out


PSETS = {"A": read_prompts("round1/v2/prompts.txt"), "B": read_prompts("round1/v3/prompts.txt"),
         "C": read_prompts("round1/v6/prompts.txt"), "ship": read_prompts("round1/dino_viii/prompts.txt")}
assert PSETS["ship"] == PSETS["B"] and PSETS["A"] == read_prompts("round1/prompts.txt")
CLASSES = list(PSETS["B"])
CMP = json.load(open(ROOT / "round1" / "data" / "prompts" / "compare_boxes.json", encoding="utf-8"))   # from prompt_compare.py
B_CHANGED = [c for c in CLASSES if PSETS["A"][c] != PSETS["B"][c]]
assert B_CHANGED == ["hazelnut_crack", "metal_nut_bent", "metal_nut_scratch"]
assert [c for c in CLASSES if PSETS["B"][c] != PSETS["C"][c]] == ["metal_nut_bent"]
TH_NAME = {"hazelnut_cut": "รอยบาก", "hazelnut_hole": "รูเจาะ", "metal_nut_scratch": "รอยขีด", "metal_nut_color": "สีเปื้อน",
           "hazelnut_crack": "รอยแตก", "metal_nut_bent": "ขางอ"}
# per beat: (prompt set, window title, {class: old word} shown struck out, what the OWLv2 window shows)
LEFT = {}
for n_ in ("intro", "filter", "top"):
    LEFT[n_] = ("ship", "ตัวส่ง (ชุด B)", {}, "gallery")
for n_ in ("setA", "delta", "a_f1"):
    LEFT[n_] = ("A", "ชุด A", {"hazelnut_cut": CMP["pairs"]["cut"]["old"]}, "cut")
for n_ in ("setB", "hole", "rotpic", "b_f1"):
    LEFT[n_] = ("B", "ชุด B", {c: PSETS["A"][c][0] for c in B_CHANGED}, "crack")
for n_ in ("setC", "c_f1"):
    LEFT[n_] = ("C", "ชุด C", {"metal_nut_bent": PSETS["B"]["metal_nut_bent"][0]}, "bent")
for n_ in ("back", "final", "bye"):
    LEFT[n_] = ("ship", "กลับไปชุด B (ตัวส่ง)", {"metal_nut_bent": PSETS["C"]["metal_nut_bent"][0]}, "gallery")
GROUP_T0 = {}
for n_, t_ in SEQ:
    if n_ in LEFT:
        prev = [m for m, _ in SEQ[:[x for x, _ in SEQ].index(n_)] if m in LEFT]
        GROUP_T0[n_] = GROUP_T0[prev[-1]] if prev and LEFT[prev[-1]] == LEFT[n_] else t_
WP = (24, 100, 452, 344)                                   # prompts.txt window
WD = (40, 354, 468, 598)                                  # OWLv2 window, cascaded below it
CHROME_P, CHROME_D = window_chrome(WP), window_chrome(WD)
DW, DH = WD[2] - WD[0], WD[3] - WD[1] - 36
_PIC = {}


def pic(set_, file, size):
    k_ = (set_, file, size)
    if k_ not in _PIC:
        im_ = cv2.cvtColor(cv2.imread(f"{WORK}/{set_}/images/{file}"), cv2.COLOR_BGR2RGB)
        _PIC[k_] = fit(im_, size)
    return _PIC[k_]


def left_prompts(lay, t, name, u_win):
    key, title, changes, _ = LEFT[name]
    g0 = GROUP_T0[name]
    col = SET_COL["B" if key == "ship" else key]
    d = ImageDraw.Draw(lay, "RGBA")
    al = 255 * u_win
    d.text(((WP[0] + WP[2]) / 2 + 30, WP[1] + 18), f"prompts.txt · {title}", font=fnt(17, True), fill=a_((225, 228, 233), al), anchor="mm")
    fm = mono(11)
    x0, y0 = WP[0] + 12, WP[1] + 36 + 18
    for n, c in enumerate(CLASSES):
        y = y0 + n * 18
        ps = PSETS[key][c]
        word = ps[0] + (f" +{len(ps) - 1}" if len(ps) > 1 else "")
        ch = c in changes
        cname = c.replace("metal_nut_", "nut_")
        if ch:
            u = ease_out((t - g0 - 0.2) / 0.3)
            if u > 0:
                mix = tuple(int(WIN_BG[i] + (col[i] - WIN_BG[i]) * 0.2) for i in range(3))
                d.rounded_rectangle([WP[0] + 6, y - 9, WP[0] + 6 + (WP[2] - WP[0] - 12) * u, y + 9], 4, fill=a_(mix, 255 * u_win))
        d.text((x0, y), cname, font=mono(10), fill=a_((205, 209, 216) if ch else MUTED, al), anchor="lm")
        px = x0 + 118
        if not ch:
            d.text((px, y), word, font=fm, fill=a_(INK, al), anchor="lm")
            continue
        old = changes[c]
        ow = d.textlength(old, font=fm)
        d.text((px, y), old, font=fm, fill=a_((130, 136, 146), al), anchor="lm")
        s_ = ease_out((t - g0 - 0.5) / 0.3)
        if s_ > 0:
            d.line([(px, y + 1), (px + ow * s_, y + 1)], fill=a_(RED, al), width=2)
        k_ = int(round(len(word) * max(0.0, min(1.0, (t - g0 - 0.8) / 0.5))))
        if k_ > 0:
            d.text((px + ow + 8, y), "→ " + word[:k_], font=fm, fill=a_(col, al), anchor="lm")


def det_title(kind):
    if kind == "gallery":
        return "OWLv2 · กรอบดีสุดจากคำค้นตัวส่ง"
    if kind == "bent":
        return "OWLv2 · ขางอ · ภาพหมุน · กรอบเดียวกัน"
    pr = CMP["pairs"][kind]
    return f"OWLv2 · {TH_NAME[pr['defect']]} · ตรงเฉลย {pr['old_hits']}/{pr['pictures']} เป็น {pr['new_hits']}/{pr['pictures']} ภาพ"


def det_view(kind, t, g0):
    """The OWLv2 window's content: the shipped prompts on four defects, or one picture with the old and the new word."""
    im = Image.new("RGBA", (DW, DH), WIN_BG + (255,))
    d = ImageDraw.Draw(im, "RGBA")
    if kind == "gallery":
        gal = {g["defect"]: g for g in CMP["gallery"]}
        for n, c in enumerate(("hazelnut_cut", "hazelnut_hole", "metal_nut_scratch", "metal_nut_color")):
            g = gal[c]
            u = (t - g0 - 0.3 - n * 0.15) / 0.3
            if u <= 0:
                continue
            p_, s = pic("siitec_round1_train", g["file"], 96)
            x0, y0 = 12 + n * 104, 40 + int(14 * (1 - ease_out(u)))
            tile = p_.convert("RGBA"); tile.putalpha(int(255 * min(1.0, u)))
            im.alpha_composite(tile, (x0, y0)); d = ImageDraw.Draw(im, "RGBA")
            if u > 1:
                b = g["box"]; d.rectangle([x0 + b[0] * s, y0 + b[1] * s, x0 + b[2] * s, y0 + b[3] * s], outline=GREEN, width=2)
            d.text((x0 + 48, y0 + 106), TH_NAME[c], font=fnt(16, True), fill=INK, anchor="mm")
            fw = mono(10); words = g["prompt"].split(" "); lines, cur = [], ""
            for w_ in words:
                if d.textlength((cur + " " + w_).strip(), font=fw) > 98 and cur:
                    lines.append(cur); cur = w_
                else:
                    cur = (cur + " " + w_).strip()
            for k_, ln in enumerate(lines + [cur]):
                d.text((x0 + 48, y0 + 126 + k_ * 14), ln, font=fw, fill=GREEN, anchor="mm")
        d.text((DW / 2, 22), "คำค้นเดียวกันทั้งชุด ใช้กับทุกภาพ", font=fnt(16), fill=MUTED, anchor="mm")
        return im
    if kind == "bent":
        row = next(x for x in CMP["bent_rot"]["rows"] if x["file"] == "train_0060.jpg")
        halves = [(PSETS["B"]["metal_nut_bent"][0], row["deformed"]["rot"], "ชุด B", GREEN),
                  (PSETS["C"]["metal_nut_bent"][0], row["crooked"]["rot"], "ชุด C", RED)]
        set_, file, ans = "siitec_round1_rot", row["file"], row["answer_rot"]
    else:
        pr = CMP["pairs"][kind]
        x = pr["clear"][0]
        halves = [(pr["old"], x["old"], "คำเดิม", MUTED), (pr["new"], x["new"], "คำใหม่", GREEN)]
        set_, file, ans = x["set"], x["file"], x["answer"]
    sz = 150
    for n, (word, r_, lab, pcol) in enumerate(halves):
        u = (t - g0 - 0.25 - n * 0.6) / 0.3
        if u <= 0:
            continue
        hx = n * DW / 2
        p_, s = pic(set_, file, sz)
        x0, y0 = hx + (DW / 2 - sz) / 2, 30
        tile = p_.convert("RGBA"); tile.putalpha(int(255 * min(1.0, u)))
        im.alpha_composite(tile, (int(x0), y0)); d = ImageDraw.Draw(im, "RGBA")
        pill(d, hx + DW / 4, 16, word, pcol if pcol != MUTED else (205, 209, 216), 12, anchor="m", al=255 * min(1.0, u))
        for a in ans:
            dashed(d, [x0 + a[0] * s, y0 + a[1] * s, x0 + a[2] * s, y0 + a[3] * s], (255, 255, 255, 220), 2, 6)
        if u > 1.2:                                       # the best box pops in
            hit = r_["iou"] >= 0.3
            bc = GREEN if hit else RED
            b = r_["box"]; cx_, cy_ = x0 + (b[0] + b[2]) / 2 * s, y0 + (b[1] + b[3]) / 2 * s
            sc = 0.3 + 0.7 * back_out((u - 1.2) / 0.8)
            hw, hh = (b[2] - b[0]) / 2 * s * sc, (b[3] - b[1]) / 2 * s * sc
            d.rectangle([cx_ - hw, cy_ - hh, cx_ + hw, cy_ + hh], outline=bc, width=3)
            cap = f"{lab} · คะแนน {r_['score']:.3f} · IoU {r_['iou']:.2f}"
            d.text((hx + DW / 4, y0 + sz + 14), cap, font=fnt(15, True), fill=bc, anchor="mm")
    return im


def left(lay, t, name):
    names = [n_ for n_, _ in SEQ]
    for k_, (chrome, rect, t_in) in enumerate(((CHROME_P, WP, B["intro"] + 0.25), (CHROME_D, WD, B["intro"] + 0.5))):
        u_ = min(1.0, max(0.0, (t - t_in) * FPS / 4))
        if u_ <= 0:
            return
        tile, pad = chrome
        lift = int(16 * (1 - u_))
        if u_ < 1:
            tile = tile.copy(); tile.putalpha(tile.getchannel("A").point(lambda v: int(v * u_)))
        lay.alpha_composite(tile, (rect[0] - pad, rect[1] - pad + lift))
        if k_ == 0:
            left_prompts(lay, t, name, u_)
            continue
        kind, g0 = LEFT[name][3], GROUP_T0[name]
        d = ImageDraw.Draw(lay, "RGBA")
        ttl, ts_ = det_title(kind), 17                  # shrink the requested size (fnt scales it, so not tf.size)
        tf = fnt(ts_, True)
        while d.textlength(ttl, font=tf) > DW - 100 and ts_ > 12:
            ts_ -= 1; tf = fnt(ts_, True)
        d.text(((WD[0] + WD[2]) / 2 + 30, WD[1] + 18 + lift), ttl, font=tf, fill=a_((225, 228, 233), 255 * u_), anchor="mm")
        view = det_view(kind, t, g0)
        i_ = names.index(name)
        prev = names[i_ - 1] if i_ > 0 else None
        if prev in LEFT and prev not in FULL and LEFT[prev][3] != kind and t - g0 < SLIDE:
            old = det_view(LEFT[prev][3], g0, GROUP_T0[prev])
            e = ease_out((t - g0) / SLIDE)
            both = Image.new("RGBA", (DW, DH), WIN_BG + (255,))
            both.paste(old, (int(-DW * e), 0)); both.paste(view, (int(DW * (1 - e)), 0))
            view = both
        if u_ < 1:
            view = view.copy(); view.putalpha(int(255 * u_))
        lay.alpha_composite(view, (WD[0], WD[1] + 36 + lift))


# ---- top left: the F1 being talked about, out of the final 0.946 -----------------------------------------------------------
# per beat: (F1, which set and version it is). "filter" follows the training line as the chart draws it.
DRAFT = 0.1233                                                 # the organisers' draft script (f1_by_version.csv row 0)
F1_AT = {"intro": (DRAFT, "ร่างของผู้จัด · ชุดฝึก"), "top": (FINAL16, "ตัวส่ง · ชุดฝึก float16"),
         "setA": (TRAIN[0], "ชุด A · v1 · ชุดฝึก"), "delta": (TRAIN[0], "ชุด A · v1 · ชุดฝึก"), "a_f1": (TRAIN[1], "ชุด A · v2 · ชุดฝึก"),
         "setB": (ROT[2], "ชุด B · v3 · ชุดหมุน"), "hole": (ROT[2], "ชุด B · v3 · ชุดหมุน"), "rotpic": (ROT[2], "ชุด B · v3 · ชุดหมุน"),
         "b_f1": (ROT[4], "ชุด B · v4–v5 · ชุดหมุน"), "setC": (ROT[5], "ชุด C · v6–v7 · ชุดหมุน"), "c_f1": (ROT[5], "ชุด C · v6–v7 · ชุดหมุน"),
         "back": (ROT[7], "ชุด B · DINO-V · ชุดหมุน"), "final": (FINAL16, "ตัวส่ง · ชุดฝึก float16"),
         "bye": (FINAL16, "ตัวส่ง · ชุดฝึก float16")}
BADGE = (24, 12, 452, 90)
BADGE_SET = {"intro": None, "filter": None, "top": "B", "setA": "A", "delta": "A", "a_f1": "A", "setB": "B", "hole": "B", "rotpic": "B",
             "b_f1": "B", "setC": "C", "c_f1": "C", "back": "B", "final": "B", "bye": "B"}


def f1_target(name, t, t0):
    if name == "filter":                                       # the training F1 under the tip of the line being drawn
        x = ease_out((t - t0) / 2.2) * (NV - 1)
        i = min(int(x), NV - 2); f_ = x - i
        return TRAIN[i] + (TRAIN[i + 1] - TRAIN[i]) * f_, "v1 ถึง VIII v3 · ชุดฝึก"
    return F1_AT[name]


def f1_now(t, name, t0):
    """The shown F1 glides (0.5 s) from the previous beat's value to this beat's."""
    v, lab = f1_target(name, t, t0)
    names = [n_ for n_, _ in SEQ]
    i_ = names.index(name)
    if i_ > 0 and name != "filter":
        pn, pt0 = SEQ[i_ - 1]
        pv = f1_target(pn, t0, pt0)[0]
        v = pv + (v - pv) * ease_out((t - t0) / 0.5)
    return v, lab


def badge(lay, t, name, t0):
    u_ = min(1.0, max(0.0, (t - B["intro"]) * FPS / 4))
    if u_ <= 0:
        return
    x0, y0, x1, y1 = BADGE
    lift = int(16 * (1 - u_))
    card = Image.new("RGBA", (x1 - x0 + 48, y1 - y0 + 48), (0, 0, 0, 0))
    sh = Image.new("RGBA", card.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([24, 32, 24 + x1 - x0, 32 + y1 - y0], 14, fill=(0, 0, 0, 140))
    card.alpha_composite(sh.filter(ImageFilter.GaussianBlur(10)))
    ImageDraw.Draw(card).rounded_rectangle([24, 24, 24 + x1 - x0, 24 + y1 - y0], 12, fill=WIN_BG + (255,), outline=(70, 72, 78, 255), width=1)
    if u_ < 1:
        card.putalpha(card.getchannel("A").point(lambda v: int(v * u_)))
    lay.alpha_composite(card, (x0 - 24, y0 - 24 + lift))
    d = ImageDraw.Draw(lay, "RGBA")
    v, lab = f1_now(t, name, t0)
    s_ = BADGE_SET.get(name)
    col = SET_COL[s_] if s_ else INK
    al = 255 * u_
    yb = y0 + lift
    d.text((x0 + 18, yb + 32), "F1", font=fnt(26, True), fill=a_(MUTED, al), anchor="lm")
    fv = fnt(62, True)
    vs = f3(v)
    d.text((x0 + 62, yb + 32), vs, font=fv, fill=a_(col, al), anchor="lm")
    vw = d.textlength(f3(0.888), font=fv)                       # fixed width, so "/0.946" does not jitter while counting
    d.text((x0 + 62 + vw + 4, yb + 38), f"/{f3(FINAL16)}", font=fnt(34, True), fill=a_((120, 126, 136), al), anchor="lm")
    l1, l2 = lab.rsplit(" · ", 1)                                # which set and version, and on which pictures
    lx = x0 + 62 + vw + 4 + d.textlength(f"/{f3(FINAL16)}", font=fnt(34, True)) + 16
    d.text((lx, yb + 26), l1, font=fnt(17, True), fill=a_(col, al), anchor="lm")
    d.text((lx, yb + 48), l2, font=fnt(15), fill=a_((200, 204, 212), al), anchor="lm")
    bx0, bx1, by = x0 + 18, x1 - 18, yb + 68                    # how far along to the final F1
    d.rounded_rectangle([bx0, by - 3, bx1, by + 3], 3, fill=a_((62, 65, 72), al))
    d.rounded_rectangle([bx0, by - 3, bx0 + (bx1 - bx0) * min(1.0, v / FINAL16), by + 3], 3, fill=a_(col, al))


# ---- full screen: the beats with the most to see cover the speaker ------------------------------------------------------------
FULL = {"filter", "top", "setA", "delta", "hole", "rotpic", "setC", "c_f1", "final"}
FBG = (17, 19, 23)
FADE = 0.3
FTITLE = {"filter": "คำค้นกับ my_filter ปรับไปพร้อมกัน ทุกรุ่นตั้งแต่ v1", "top": "F1 สูงสุด 0.946 บนชุดฝึก (float16 แบบ Colab)",
          "setA": "ชุด A · เปลี่ยนคำของรอยบาก (hazelnut_cut)", "delta": "ชุด A · คำสั้นที่ตาเห็น ชนะขาด",
          "hole": "ชุด B · a hole in a shell จับรอยแตกได้ดีกว่าเดิม", "rotpic": "ชุด B · ภาพหมุนก็ยังจับรอยแตกได้",
          "setC": "ชุด C · ลองเปลี่ยนคำของขางอ (metal_nut_bent)", "c_f1": f"ชุด C · F1 ชุดหมุนตกจาก {f3(ROT[4])} เหลือ {f3(ROT[5])}",
          "final": "กลับไปใช้ชุด B แล้วปรับ my_filter ต่อจนถึงตัวส่ง"}
PY0, PY1 = 104, 588                                            # panels stay above the subtitles


def panel(lay, x0, y0, x1, y1, col=None):
    d = ImageDraw.Draw(lay, "RGBA")
    d.rounded_rectangle([x0, y0, x1, y1], 12, fill=WIN_BG + (255,), outline=(col or (62, 65, 72)) + (255,), width=2 if col else 1)
    return d


def full_header(lay, t, name, t0):
    """set pills A B C on the left, the beat's title under them, the F1 being talked about on the right"""
    d = ImageDraw.Draw(lay, "RGBA")
    cur = BADGE_SET.get(name)
    x = 34
    for s_, lab in (("A", "ชุด A · v1–v2"), ("B", "ชุด B · v3–v5 · DINO-V ถึงตัวส่ง"), ("C", "ชุด C · v6–v7")):
        f = fnt(15, s_ == cur)
        wd = d.textlength(lab, font=f) + 24
        if s_ == cur:
            d.rounded_rectangle([x, 16, x + wd, 44], 14, fill=SET_COL[s_] + (255,))
            d.text((x + 12, 30), lab, font=f, fill=(20, 22, 26), anchor="lm")
        else:
            d.rounded_rectangle([x, 16, x + wd, 44], 14, outline=(70, 74, 82, 255), width=1)
            d.text((x + 12, 30), lab, font=f, fill=(150, 156, 166), anchor="lm")
        x += wd + 8
    d.text((34, 76), FTITLE[name], font=fnt(26, True), fill=INK, anchor="lm")
    v, lab = f1_now(t, name, t0)
    col = SET_COL[cur] if cur else INK
    fv = fnt(50, True)
    d.text((1246, 44), f3(v), font=fv, fill=col, anchor="rm")
    d.text((1246 - d.textlength(f3(0.888), font=fv) - 12, 44), "F1", font=fnt(24, True), fill=MUTED, anchor="rm")
    d.text((1246, 82), lab, font=fnt(15), fill=(200, 204, 212), anchor="rm")


def boxed_pic(lay, set_, file, size, x0, y0, ans, r_, u, col_hit=GREEN):
    """a picture with the answer dashed and OWLv2's best box popping in (green on the answer, red off it)"""
    if u <= 0:
        return
    p_, s = pic(set_, file, size)
    yy = y0 + int(14 * (1 - ease_out(min(1.0, u))))
    tile = p_.convert("RGBA"); tile.putalpha(int(255 * min(1.0, u)))
    lay.alpha_composite(tile, (int(x0), yy))
    d = ImageDraw.Draw(lay, "RGBA")
    for a in ans:
        dashed(d, [x0 + a[0] * s, yy + a[1] * s, x0 + a[2] * s, yy + a[3] * s], (255, 255, 255, 220), 2, 7)
    if u > 1.2 and r_ is not None:
        hit = r_["iou"] >= 0.3
        bc = col_hit if hit else RED
        b = r_["box"]; cx_, cy_ = x0 + (b[0] + b[2]) / 2 * s, yy + (b[1] + b[3]) / 2 * s
        sc = 0.3 + 0.7 * back_out((u - 1.2) / 0.8)
        hw, hh = (b[2] - b[0]) / 2 * s * sc, (b[3] - b[1]) / 2 * s * sc
        d.rectangle([cx_ - hw, cy_ - hh, cx_ + hw, cy_ + hh], outline=bc, width=3)
        if u > 1.6:
            d.text((x0 + 6, yy + size - 6), f"{r_['score']:.3f}", font=fnt(15, True), fill=bc, anchor="ld", stroke_width=2, stroke_fill=(0, 0, 0))


def word_rows(lay, pair, n_pics, size, x0, y0, t, g0, f1s=None):
    """two rows, the old word above the new one, each on the same pictures with its best box"""
    pr = CMP["pairs"][pair]
    xs = pr["clear"][:n_pics]
    rows = [(pr["old"], "old", pr["old_hits"], (205, 209, 216), RED), (pr["new"], "new", pr["new_hits"], GREEN, GREEN)]
    for n, (word, side, hits, pcol, ccol) in enumerate(rows):
        ry = y0 + n * (size + 82)
        u0 = (t - g0 - 0.2 - n * 0.9) / 0.3
        if u0 <= 0:
            continue
        d = ImageDraw.Draw(lay, "RGBA")
        al = 255 * min(1.0, u0)
        wd = pill(d, x0, ry + 20, word, pcol, 20, al=al)
        cap = f"กรอบดีสุดตรงเฉลย {hits}/{pr['pictures']} ภาพ"
        if f1s:
            cap += f"  ·  F1 {f1s[n]:.2f}"
        d.text((x0 + wd + 16, ry + 20), cap, font=fnt(19, True), fill=a_(ccol, al), anchor="lm")
        for m, x in enumerate(xs):
            boxed_pic(lay, x["set"], x["file"], size, x0 + m * (size + 14), ry + 46, x["answer"], x[side], (t - g0 - 0.3 - n * 0.9 - m * 0.12) / 0.3)


def prompts_diff(lay, x0, y0, x1, t, g0):
    """prompts.txt of set B and set C, the one changed row struck out and retyped"""
    d = ImageDraw.Draw(lay, "RGBA")
    d.text((x0, y0), "prompts.txt · จากชุด B เป็นชุด C", font=fnt(20, True), fill=INK, anchor="lm")
    fm, fc = mono(15), mono(13)
    for n, c in enumerate(CLASSES):
        y = y0 + 36 + n * 27
        ch = PSETS["B"][c] != PSETS["C"][c]
        if ch:
            u = ease_out((t - g0 - 0.3) / 0.3)
            d.rounded_rectangle([x0 - 8, y - 12, x0 - 8 + (x1 - x0 + 16) * u, y + 12], 5, fill=a_(RED, 52))
        d.text((x0, y), c.replace("metal_nut_", "nut_"), font=fc, fill=(220, 224, 230) if ch else MUTED, anchor="lm")
        px = x0 + 175
        if not ch:
            ps = PSETS["C"][c]
            d.text((px, y), ps[0] + (f" +{len(ps) - 1}" if len(ps) > 1 else ""), font=fm, fill=INK, anchor="lm")
            continue
        old, new = PSETS["B"][c][0], PSETS["C"][c][0]
        ow = d.textlength(old, font=fm)
        d.text((px, y), old, font=fm, fill=(130, 136, 146), anchor="lm")
        s_ = ease_out((t - g0 - 0.6) / 0.3)
        if s_ > 0:
            d.line([(px, y + 1), (px + ow * s_, y + 1)], fill=RED, width=2)
        k_ = int(round(len(new) * max(0.0, min(1.0, (t - g0 - 0.9) / 0.5))))
        if k_ > 0:
            d.text((px + ow + 10, y), "→ " + new[:k_], font=fm, fill=RED, anchor="lm")


_RIM = {}


def full(name, t, t0):
    """the full-screen picture for a beat (opaque)"""
    lay = Image.new("RGBA", (W, H), FBG + (255,))
    full_header(lay, t, name, t0)
    if name in ("filter", "top", "final"):
        panel(lay, 34, PY0, 1246, PY1)
        g0 = B["filter"] if name != "final" else t0
        st = CHART[name] if name != "filter" else dict(grow=True)
        ch = chart_img(t, t0 if name != "filter" else g0, st, 1196, PY1 - PY0 - 16, 1.75)
        lay.alpha_composite(ch, (42, PY0 + 8))
    elif name in ("setA", "delta"):
        g0 = B["setA"]
        panel(lay, 34, PY0, 812, PY1)
        word_rows(lay, "cut", 4, 168, 54, PY0 + 14, t, g0)
        panel(lay, 832, PY0, 1246, PY1)
        bars = view_bars(t, t0, name)
        lay.alpha_composite(bars, (843, PY0 + 50))
    elif name in ("hole", "rotpic"):
        g0 = B["hole"]
        panel(lay, 34, PY0, 504, PY1)
        p_, s = pic("siitec_round1_rot", FILE, 430)
        x0, y0 = 54, PY0 + 18
        lay.alpha_composite(p_.convert("RGBA"), (x0, y0))
        d = ImageDraw.Draw(lay, "RGBA")
        sb = lambda b: [x0 + b[0] * s, y0 + b[1] * s, x0 + b[2] * s, y0 + b[3] * s]
        dashed(d, sb(ANS_R[0]), (255, 255, 255, 230), 3)
        d.text((x0 + 10, y0 + 22), f"ชุดหมุน · {TF_TH}", font=fnt(18, True), fill=WHITE, anchor="lm", stroke_width=2, stroke_fill=(0, 0, 0))
        cap = "เส้นประ = รอยแตกในเฉลย"
        if name == "rotpic":
            u = (t - t0 - 0.2) / 0.25
            if u > 0:
                x1, y1, x2, y2 = sb(TOP_R["box"]); cx_, cy_ = (x1 + x2) / 2, (y1 + y2) / 2
                sc = 0.3 + 0.7 * back_out(u)
                d.rectangle([cx_ - (x2 - x1) / 2 * sc, cy_ - (y2 - y1) / 2 * sc, cx_ + (x2 - x1) / 2 * sc, cy_ + (y2 - y1) / 2 * sc],
                            outline=YELLOW, width=4)
                if u > 1:
                    pill(d, max(x0 + 6, min(x1, x0 + 430 - 200)), max(y0 + 50, y1 - 20), "a hole in a shell", YELLOW, 16)
                    cap = f"คะแนน OWLv2 {TOP_R['score']:.3f} · เกณฑ์ {THR}"
        d.text((269, y0 + 430 + 24), cap, font=fnt(18, True), fill=YELLOW if cap.startswith("คะแนน") else MUTED, anchor="mm")
        panel(lay, 524, PY0, 1246, PY1)
        word_rows(lay, "crack", 3, 168, 544, PY0 + 14, t, g0, f1s=(CRACK[0][1], CRACK[1][1]))
    elif name in ("setC", "c_f1"):
        g0 = B["setC"]
        panel(lay, 34, PY0, 504, PY1)
        prompts_diff(lay, 54, PY0 + 26, 484, t, g0)
        panel(lay, 524, PY0, 1246, PY1)
        ch = chart_img(t, t0, CHART[name], 706, PY1 - PY0 - 16, 1.35)
        lay.alpha_composite(ch, (532, PY0 + 8))
    bg = Image.new("RGBA", (W, H), FBG + (255,))           # translucent marks blend over the background, not punch holes
    bg.alpha_composite(lay)
    return bg


def overlay(t):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    b = beat(t)
    fl = None                                              # (full-screen layer, how opaque) drawn over the windows
    prev = None
    if b is not None:
        name, t0 = b
        names = [n_ for n_, _ in SEQ]
        prev = SEQ[names.index(name) - 1] if names.index(name) > 0 else None
        if name in FULL:
            u = 1.0 if (prev and prev[0] in FULL) else ease_out((t - t0) / FADE)
            fl = (full(name, t, t0), u)
            if u >= 1:
                lay.alpha_composite(fl[0]); subtitle(lay, t)
                return lay
        elif prev and prev[0] in FULL and t - t0 < FADE:
            fl = (full(prev[0], t0, prev[1]), 1 - ease_out((t - t0) / FADE))
    if b is not None and b[0] != "end":
        name, t0 = b
        if name in FULL:                                   # windows under the fade-in show the last windowed beat
            name, t0 = prev
        if name == "bye":                                  # back on the speaker with the final beat as it ended
            name, t0 = "final", B["final"]
        badge(lay, t, name, t0)
        left(lay, t, name)
        draw_beat(lay, t, name, t0)
    if fl:
        f_ = fl[0].copy(); f_.putalpha(int(255 * fl[1]))
        lay.alpha_composite(f_)
    subtitle(lay, t)
    return lay


# ---- render -------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    SNAP = os.environ.get("TALK_SNAP")
    ONLY = os.environ.get("TALK_ONLY")                       # comma-separated seconds: write just those frames to TALK_SNAP
    if ONLY:
        for s_ in ONLY.split(","):
            t = float(s_)
            fr_ = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", SRC, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                  "-s", f"{W}x{H}", "-"], capture_output=True).stdout
            frame = Image.frombytes("RGB", (W, H), fr_).convert("RGBA"); frame.alpha_composite(overlay(t))
            frame.convert("RGB").save(f"{SNAP}/s{t:05.2f}.jpg", quality=88)
        sys.exit()
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", SRC, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-"],
                           stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-i", SRC, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                            "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
    ovl = None
    if OVL:
        ovl = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "30", "-auto-alt-ref", "0", OVL],
                               stdin=subprocess.PIPE)
    fr = 0
    while True:
        raw = dec.stdout.read(W * H * 3)
        if len(raw) < W * H * 3:
            break
        t = fr / FPS
        lay = overlay(t)
        frame = Image.frombytes("RGB", (W, H), raw).convert("RGBA")
        frame.alpha_composite(lay)
        enc.stdin.write(frame.convert("RGB").tobytes())
        if ovl:
            ovl.stdin.write(lay.tobytes())
        if SNAP and fr % FPS == 0:
            frame.convert("RGB").save(f"{SNAP}/t{fr // FPS:02d}.jpg", quality=85)
        fr += 1
    enc.stdin.close(); enc.wait()
    if ovl:
        ovl.stdin.close(); ovl.wait()
    print(f"text layout: {'raqm (Thai shaped)' if LAYOUT == ImageFont.Layout.RAQM else 'basic (Thai marks may overlap)'}")
    print(f"wrote {OUT}: {fr} frames, {fr / FPS:.1f} s · v2 train {TRAIN[1]:.4f} · v4-5 rot {ROT[4]:.4f} · v6 rot {ROT[5]:.4f} · "
          f"final train16 {FINAL16:.4f} · {FILE} {TF_R} crack {TOP_R['score']:.3f} >= {THR}")
