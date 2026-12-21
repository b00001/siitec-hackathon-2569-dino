"""Graphics over the speaker's talking clip about the metal-nut example (train_0144, rotated set, float16).
Each beat follows the speech (transcript timings below) and every number is computed by the submitted script.
Left card: the nut picture with boxes, the smooth band and the traced line. Right card: the numbers. Things enter fast
(about 0.2 s) and stay until the next beat.
The beats with the most to see (the 40 OWLv2 boxes, the flip check, no box passing, the smooth band and the line, both
boxes kept) fill the screen; the rest stay in the window beside the speaker.
usage: python talk_overlay.py IN.mov OUT.mp4 [OVERLAY.webm]   (OVERLAY.webm: the graphics alone, transparent)
env: TALK_SRT subtitles (default docs/talk_nut_subtitles.srt), TALK_OFFSET seconds to add to the subtitle clock to get the
beat clock (the joined clip starts with a 1.8 s opening line: 0.5), TALK_KEEP a JSON {"keep": [[start, end], ...]} of the
parts of the subtitle clock that IN still has (dead air cut out), so graphics and subtitles follow the cut speech"""
import json, math, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
# Thai needs a shaping engine to place tone marks over upper vowels (นั้น, นี้). Pillow's Windows wheel has Raqm but needs a
# FriBiDi DLL: use one if it is on this machine (TALK_FRIBIDI_DIR, or Webots' msys64), else fall back to basic layout.
for _dll in (os.environ.get("TALK_FRIBIDI_DIR"), "C:/Program Files/Webots/msys64/mingw64/bin"):
    if _dll and os.path.exists(os.path.join(_dll, "libfribidi-0.dll")):
        os.add_dll_directory(_dll); os.environ["PATH"] = _dll + os.pathsep + os.environ["PATH"]
        break
from PIL import Image, ImageDraw, ImageFont, features

SRC, OUT = sys.argv[1], sys.argv[2]
OVL = sys.argv[3] if len(sys.argv) > 3 else None
ROOT = Path(__file__).resolve().parents[2]
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
W, H, FPS = 1280, 720, 25
FONT = os.environ.get("TALK_FONT", "C:/Windows/Fonts/LeelawUI.ttf")       # file[:index] for .ttc, e.g. C:/Windows/Fonts/cordia.ttc:0
FONT_B = os.environ.get("TALK_FONT_B", os.environ.get("TALK_FONT", "C:/Windows/Fonts/leelawdb.ttf"))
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
CARD, INK, MUTED, WHITE = (16, 20, 27, 232), (236, 240, 244), (150, 160, 172), (255, 255, 255)
YELLOW, GREEN, RED, ORANGE, BLUE = (255, 196, 40), (46, 214, 140), (255, 90, 90), (255, 150, 60), (90, 190, 255)

# ---- the example, computed with the submitted script ------------------------------------------------------------------
SET, FILE = "siitec_round1_rot", "train_0144.jpg"
ns = {"np": np, "cv2": cv2}
exec(compile(open(ROOT / "round1" / "dino_viii" / "script.py", encoding="utf-8").read(), "<script>", "exec"), ns)
ns["_STORE"] = {}
img = cv2.cvtColor(cv2.imread(f"{WORK}/{SET}/images/{FILE}"), cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]
cands = json.load(open(f"{WORK}/analysis/cands_d927dfea3d_16.json"))
ds = [dict(d, box=list(d["box"])) for d in (cands[SET] if SET in cands else next(iter(cands.values())))[FILE]]
answer = next(r for r in json.load(open(f"{WORK}/{SET}/labels.json"))["images"] if r["file"] == FILE)["boxes"]
out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds])
iou_ans = max(ns["iou"](out[0]["box"], a["box"]) for a in answer)   # as the explainer clips show it
tex, _ = ns["_flip_info"](img, ns["NUT_SIZE"])
ev = ns["_rule_evidence"](img, ds, "metal_nut")
scr = sorted((d for d in ds if d["label"] == "metal_nut_scratch"), key=lambda d: -d["score"])
top_scr = scr[0]
need_scr = ns["_rule_need"](top_scr, ev, w, h)

# replay _rule_scratch_pair to get the parent box, the two children, the line and its support (as explain_clip.py)
area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def contain(p_, c_):
    iw = min(p_[2], c_[2]) - max(p_[0], c_[0]); ih = min(p_[3], c_[3]) - max(p_[1], c_[1]); ca = area(c_)
    return (iw * ih / ca) if (iw > 0 and ih > 0 and ca > 0) else 0.0


am = ev["anomaly"] if ev["anomaly"] is not None else ns["cached"](ns["_anomaly256"], img, "metal_nut", ns["ANOM_MASK_R"]["metal_nut"])
bs, bm, BE = ns["cached"](ns["_band_map"], img, 512)
PAIR = None
for p in scr:
    if PAIR or p["score"] < ns["LINE_PAIR_CONT_LO"]:
        break
    if area(p["box"]) / (w * h) < ns["CONT_AREA"] or not ns["_rule_plausible"](p, ev, w, h):
        continue
    pa = ns["box_anomaly"](am, p["box"], w, h)
    if pa < ns["LINE_PAIR_CONT_ANOM"]:
        continue
    kids = [c for c in scr if c["score"] >= ns["LINE_PAIR_LO"] and area(c["box"]) < ns["CONT_CHILD_AREA"] * area(p["box"])
            and contain(p["box"], c["box"]) >= ns["CONT_CONTAIN"] and ns["_rule_plausible"](c, ev, w, h)
            and ns["box_anomaly"](am, c["box"], w, h) >= pa]
    for i in range(len(kids)):
        for j in range(i + 1, len(kids)):
            c1, c2 = kids[i], kids[j]
            if PAIR or ns["iou"](c1["box"], c2["box"]) >= ns["CONT_DISJOINT_IOU"]:
                continue
            for seed, other in ((c1, c2), (c2, c1)):
                ln = ns["band_line"](BE, bm, seed["box"], bs, ns["LINE_BAND_T"], ns["LINE_MIN_PX"])
                if ln is None:
                    continue
                if ns["LINE_REFINE"]:
                    ln = ns["band_refine"](BE, bm, ln, ns["LINE_BAND_T"], ns["LINE_REFINE"])
                s1 = ns["line_support"](BE, bm, ln, seed["box"], bs, ns["LINE_BAND_T"])
                s2 = ns["line_support"](BE, bm, ln, other["box"], bs, ns["LINE_BAND_T"])
                if s1 is not None and s2 is not None and s1 >= ns["LINE_PAIR_SUP"] and s2 >= ns["LINE_PAIR_SUP"]:
                    PAIR = dict(parent=p, seed=seed, other=other, line=ln, s1=s1, s2=s2)
                    break
assert PAIR, "the scratch-pair rule did not fire on this picture"
SUP_MIN = ns["LINE_PAIR_SUP"]

# ---- left card: the picture ------------------------------------------------------------------------------------------
PS = 392
LC = (850, 76)                                            # the picture inside a macOS-style window on the right
k = PS / max(w, h)
photo = Image.fromarray(img).resize((PS, PS), Image.LANCZOS)
dim = Image.blend(photo, Image.new("RGB", photo.size, (0, 0, 0)), 0.45)
g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
hp = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3 * w / 600))
hp = np.clip(hp / (np.percentile(hp, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
hp_im = Image.fromarray(cv2.cvtColor(cv2.applyColorMap(hp, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)).resize((PS, PS), Image.LANCZOS)
band = ((BE > ns["LINE_BAND_T"]) & bm).astype(np.uint8) * 255
band_im = Image.fromarray(cv2.resize(band, (PS, PS), interpolation=cv2.INTER_NEAREST))
sx = lambda b: [LC[0] + b[0] * k, LC[1] + b[1] * k, LC[0] + b[2] * k, LC[1] + b[3] * k]


def dashed(d, b, col, wd=3, dash=10):
    x1, y1, x2, y2 = b
    for ax, ay, bx, by in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        L = math.hypot(bx - ax, by - ay); n = max(1, int(L // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=col, width=wd)


def tick(d, x, y, s, col):
    d.line([(x, y + s * 0.55), (x + s * 0.38, y + s * 0.9), (x + s, y + s * 0.15)], fill=col, width=max(3, s // 7))


def pop(t, t0):
    """0 before t0, then 1 within 0.2 s: how much of an element is in."""
    return max(0.0, min(1.0, (t - t0) / 0.2))


# ---- beats (seconds), from the transcript ------------------------------------------------------------------------------
B = dict(nut=2.6, iou=4.0, owl=6.0, flip=8.8, scr=13.9, none=19.0, rule=24.8, band=28.7, line=31.3, sup=36.3, both=40.6, verdict=44.0, end=48.9)
SEQ = list(B.items())


def beat(t):
    cur = None
    for name, t0 in SEQ:
        if t >= t0:
            cur = (name, t0)
    return cur


# Each beat: (step tag, accent colour, headline, sub line, gauge or None). A gauge is (value, threshold, max, colour,
# value label, threshold label). The lower third carries this; the picture on the left carries the view.
# darker accents for text on the white wall; the bright ones stay for marks on the dark picture
D_YEL, D_GRN, D_RED, D_BLU, D_ORG, D_INK, D_MUT = (196, 136, 0), (10, 140, 84), (200, 40, 40), (24, 110, 190), (210, 100, 10), (20, 24, 30), (84, 92, 104)


def beats():
    """Each beat: (step tag, accent, headline, sub line, big number, its label, gauge or None).
    A gauge is (value, threshold, max): drawn under the big number with the threshold as a tick."""
    ft = ns["FLIP_TEXTURE"]
    return {
        "nut": ("ตัวอย่าง", D_YEL, "น็อตรอยขีด", "ชุดภาพหมุน/กลับด้าน รันแบบ float16 เหมือน Colab", f"{len(answer)}", "รอยขีดในเฉลย", None),
        "iou": ("ผลลัพธ์", D_GRN, "ตรงกับเฉลย", f"my_filter ส่งคืน {len(out)} กรอบ", f"{iou_ans:.2f}", "IoU ตั้งแต่ 0.3 นับว่าถูก", None),
        "owl": ("ขั้น 0", D_YEL, "OWLv2 เสนอกรอบ", "ส่วนใหญ่ผิด my_filter ต้องคัดให้เหลือของจริง", f"{len(ds)}", "กรอบ", None),
        "flip": ("ขั้น 1", D_BLU, "น็อตคว่ำไหม", "OpenCV วัดความหยาบของผิว ผิวเรียบกว่าเกณฑ์แปลว่าคว่ำ", f"{tex:.2f}",
                 f"ความหยาบผิว · เกณฑ์ {ft} · ไม่คว่ำ", (tex, ft, max(tex, ft) * 1.3)),
        "scr": ("ขั้น 3", D_RED, "รอยขีดไม่ถึงเกณฑ์", "กรอบรอยขีดคะแนนสูงสุดของภาพนี้", f"{top_scr['score']:.3f}",
                f"คะแนน · เกณฑ์ {need_scr:.3f}", (top_scr["score"], need_scr, need_scr * 1.4)),
        "none": ("ขั้น 3", D_RED, "ไม่มีกรอบไหนผ่าน", "ไล่ครบทุกกรอบแล้ว จึงใช้กฎพิเศษ", "0", f"กรอบที่ผ่าน จาก {len(ds)}", None),
        "rule": ("ขั้น 7.5", D_YEL, "กฎรอยขีดคู่", "ใช้เมื่อไม่เหลือกรอบ หากรอบแม่ที่ครอบกรอบรอยขีดเล็กสองกรอบ",
                 f"{PAIR['parent']['score']:.3f}", "คะแนนกรอบแม่ (ประส้ม)", None),
        "band": ("7.5 · หาแถบ", D_BLU, "หาแถบเรียบ", "รอยขีดทำให้ผิวน็อตเรียบเป็นแถบ (สีฟ้า)", f"{PAIR['s1']:.2f}",
                 "แถบเรียบในกรอบเล็กแรก", None),
        "line": ("7.5 · ลากเส้น", D_YEL, "ลากแนวเส้น", "PCA ของแถบในกรอบแรก ลากออกไปทั้งสองทาง", "PCA", "แนวของแถบเรียบ", None),
        "sup": ("7.5 · ชนกรอบ", D_GRN, "ชนกรอบข้างเคียง", f"แนวเส้นตกกรอบรอยขีด {PAIR['other']['score']:.3f}", f"{PAIR['s2']:.2f}",
                f"แถบเรียบในกรอบที่สอง · เกณฑ์ {SUP_MIN:.2f}", (PAIR["s2"], SUP_MIN, max(PAIR["s2"], SUP_MIN) * 1.6)),
        "both": ("ผลลัพธ์", D_GRN, "รับทั้ง 2 กรอบ", f"แนวเดียวกัน รอยขีด {out[0]['score']:.3f} และ {out[1]['score']:.3f}", f"{iou_ans:.2f}",
                 "IoU กับเฉลย", None),
    }


BEATS = beats()
SUBS = []
OFFSET = float(os.environ.get("TALK_OFFSET", "0"))
KEEP = json.load(open(os.environ["TALK_KEEP"]))["keep"] if os.environ.get("TALK_KEEP") else None


def clock(t_out):
    """the subtitle clock at output time t_out: the cut video plays the keep parts back to back"""
    if not KEEP:
        return t_out
    acc = 0.0
    for a_, b_ in KEEP:
        if t_out < acc + (b_ - a_) - 1e-9:
            return a_ + (t_out - acc)
        acc += b_ - a_
    return KEEP[-1][1] + (t_out - acc)


for blk in open(os.environ.get("TALK_SRT", ROOT / "docs" / "talk_nut_subtitles.srt"), encoding="utf-8-sig").read().strip().split("\n\n"):
    ln_ = blk.strip().split("\n")
    ts = lambda x: int(x[:2]) * 3600 + int(x[3:5]) * 60 + int(x[6:8]) + int(x[9:12]) / 1000
    a_, b_ = ln_[1].split(" --> ")
    SUBS.append((ts(a_), ts(b_), " ".join(ln_[2:])))
SHADOW = None
WIN = (LC[0], LC[1] - 36, LC[0] + PS, LC[1] + PS + 60)  # window: 36 px title bar, the picture, a 60 px footer
BRIGHT = {D_YEL: YELLOW, D_GRN: GREEN, D_RED: RED, D_BLU: BLUE, D_ORG: ORANGE}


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


def window_chrome():
    """Shadow, body and title bar of the window (dark macOS look), drawn once and reused."""
    from PIL import ImageFilter
    x0, y0, x1, y1 = WIN
    pad = 24
    tile = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 8, pad + x1 - x0, pad + y1 - y0 + 8], 14, fill=(0, 0, 0, 140))
    tile.alpha_composite(sh.filter(ImageFilter.GaussianBlur(10)))
    td = ImageDraw.Draw(tile)
    td.rounded_rectangle([pad, pad, pad + x1 - x0, pad + y1 - y0], 12, fill=(30, 32, 36, 255), outline=(70, 72, 78, 255), width=1)
    td.rounded_rectangle([pad, pad, pad + x1 - x0, pad + 36], 12, fill=(48, 50, 55, 255))
    td.rectangle([pad, pad + 24, pad + x1 - x0, pad + 36], fill=(48, 50, 55, 255))
    td.line([(pad, pad + 36), (pad + x1 - x0, pad + 36)], fill=(20, 21, 24, 255), width=1)
    for n, col_ in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):   # close, minimise, zoom
        cx_ = pad + 20 + n * 22
        td.ellipse([cx_ - 7, pad + 11, cx_ + 7, pad + 25], fill=col_ + (255,))
    return tile, pad


CHROME = None


def subtitle(lay, t):
    t -= OFFSET                                             # the beat clock back to the subtitle clock
    cur = next((x for a, b, x in SUBS if a <= t < b), None)
    if not cur:
        return
    d = ImageDraw.Draw(lay, "RGBA")
    f = fnt(30, False)                                      # subtitles in the regular weight
    lines = wrap(cur, f, 1080, d)
    y = H - 72 - 46 * len(lines)                            # twice as high off the bottom as before
    for ln in lines:
        tw = d.textlength(ln, font=f)
        d.text((W / 2, y + 20), ln, font=f, fill=WHITE, anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))   # no box, a thin outline
        y += 46


# ---- full screen: the beats with the most to see cover the speaker ------------------------------------------------------------
FULL = {"owl", "flip", "none", "band", "line", "both"}
FBG, WBG = (17, 19, 23), (30, 32, 36)
FADE = 0.3
PY0, PY1 = 104, 588                                        # panels stay above the subtitles
STEPS = [("ขั้น 0", "OWLv2 เสนอกรอบ"), ("ขั้น 1", "น็อตคว่ำไหม"), ("ขั้น 3", "คัดตามเกณฑ์"), ("ขั้น 7.5", "กฎรอยขีดคู่"), ("ผลลัพธ์", "")]
STEP_OF = {"owl": 0, "flip": 1, "scr": 2, "none": 2, "rule": 3, "band": 3, "line": 3, "sup": 3, "both": 4}
TH = {"metal_nut_scratch": "รอยขีด", "metal_nut_color": "สีเปื้อน", "metal_nut_bent": "ขางอ", "metal_nut_flip": "คว่ำ"}
LABCOL = {"metal_nut_scratch": RED, "metal_nut_color": ORANGE, "metal_nut_bent": BLUE, "metal_nut_flip": (200, 160, 255)}


def panel(lay, x0, y0, x1, y1, col=None):
    d = ImageDraw.Draw(lay, "RGBA")
    d.rounded_rectangle([x0, y0, x1, y1], 12, fill=WBG + (255,), outline=(col or (62, 65, 72)) + (255,), width=2 if col else 1)
    return d


def full_header(lay, name):
    d = ImageDraw.Draw(lay, "RGBA")
    cur = STEP_OF[name]
    x = 34
    for i, (tg, lab) in enumerate(STEPS):
        txt = f"{tg} · {lab}" if lab else tg
        f = fnt(16, i == cur)
        wd = d.textlength(txt, font=f) + 26
        if i == cur:
            d.rounded_rectangle([x, 16, x + wd, 46], 15, fill=YELLOW + (255,))
            d.text((x + 13, 31), txt, font=f, fill=(20, 22, 26), anchor="lm")
        else:
            d.rounded_rectangle([x, 16, x + wd, 46], 15, outline=((120, 110, 70) if i < cur else (70, 74, 82)) + (255,), width=1)
            d.text((x + 13, 31), txt, font=f, fill=(190, 194, 202) if i < cur else (110, 116, 126), anchor="lm")
        x += wd + 8
    tag, acc, head, sub, *_ = BEATS[name]
    d.text((34, 80), head, font=fnt(28, True), fill=INK, anchor="lm")
    d.text((34 + d.textlength(head, font=fnt(28, True)) + 18, 82), sub, font=fnt(18), fill=MUTED, anchor="lm")


def gauge_big(d, x0, x1, y, val, thr, vmax, col, t, t0, thr_lab):
    d.rounded_rectangle([x0, y, x1, y + 18], 9, fill=(62, 65, 72, 255))
    f_ = min(1.0, val / vmax) * back_out((t - t0 - 0.1) / 0.7)
    if f_ > 0:
        d.rounded_rectangle([x0, y, x0 + max(18, (x1 - x0) * min(1.02, f_)), y + 18], 9, fill=col + (255,))
    tx = x0 + (x1 - x0) * thr / vmax
    d.line([(tx, y - 10), (tx, y + 28)], fill=WHITE, width=3)
    d.text((tx, y + 44), thr_lab, font=fnt(16), fill=INK, anchor="mm")


def crop_of(box, size):
    """the box's picture area (a little margin), fitted to size x size"""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    mg = int(0.25 * max(x2 - x1, y2 - y1)) + 6
    c = img[max(0, y1 - mg):min(h, y2 + mg), max(0, x1 - mg):min(w, x2 + mg)]
    s_ = size / max(c.shape[:2])
    tile = Image.new("RGB", (size, size), (0, 0, 0))
    pc = Image.fromarray(c).resize((max(1, round(c.shape[1] * s_)), max(1, round(c.shape[0] * s_))), Image.LANCZOS)
    tile.paste(pc, ((size - pc.width) // 2, (size - pc.height) // 2))
    ox, oy = (size - pc.width) // 2 - max(0, x1 - mg) * s_, (size - pc.height) // 2 - max(0, y1 - mg) * s_
    return tile, (lambda b: [ox + b[0] * s_, oy + b[1] * s_, ox + b[2] * s_, oy + b[3] * s_])


def big_pic(lay, t, name, t0, x0, y0, S):
    lay.alpha_composite(view_of(name, S).convert("RGBA"), (x0, y0))
    draw_marks(lay, ImageDraw.Draw(lay, "RGBA"), t, name, t0, x0, y0, S)


def full(name, t, t0):
    lay = Image.new("RGBA", (W, H), FBG + (255,))
    full_header(lay, name)
    S = PY1 - PY0 - 24
    panel(lay, 34, PY0, 58 + S, PY1)
    big_pic(lay, t, name, t0, 46, PY0 + 12, S)
    X0, X1 = 78 + S, 1246
    d = panel(lay, X0, PY0, X1, PY1)
    cx = (X0 + X1) / 2
    if name == "owl":                                      # how many boxes so far, and of which kind
        n_ = sum(1 for n in range(len(ds)) if t >= owl_at(n))
        d.text((X0 + 30, PY0 + 70), str(n_), font=fnt(96, True), fill=YELLOW, anchor="lm")
        d.text((X0 + 30 + d.textlength("40", font=fnt(96, True)) + 20, PY0 + 70), "กรอบที่ OWLv2 เสนอมา", font=fnt(24, True), fill=INK, anchor="lm")
        order = sorted(ds, key=lambda d_: -d_["score"])
        shown = order[:n_]
        for i, lab in enumerate(TH):
            y = PY0 + 160 + i * 74
            c_ = sum(1 for d_ in shown if d_["label"] == lab)
            tot = sum(1 for d_ in ds if d_["label"] == lab)
            d.text((X0 + 30, y), TH[lab], font=fnt(24, True), fill=LABCOL[lab], anchor="lm")
            d.text((X0 + 150, y), lab, font=ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 15), fill=MUTED, anchor="lm")
            bx0, bx1 = X0 + 30, X1 - 90
            d.rounded_rectangle([bx0, y + 20, bx1, y + 34], 7, fill=(52, 55, 61, 255))
            if c_:
                d.rounded_rectangle([bx0, y + 20, bx0 + max(14, (bx1 - bx0) * c_ / tot), y + 34], 7, fill=LABCOL[lab] + (255,))
            d.text((X1 - 30, y + 27), str(c_), font=fnt(24, True), fill=INK, anchor="rm")
        d.text((X0 + 30, PY1 - 30), "ส่วนใหญ่ผิด my_filter ต้องคัดให้เหลือของจริง", font=fnt(18), fill=MUTED, anchor="lm")
    elif name == "flip":
        ft = ns["FLIP_TEXTURE"]
        d.text((X0 + 30, PY0 + 40), "ความหยาบของผิว (ภาพซ้าย: high-pass)", font=fnt(20, True), fill=INK, anchor="lm")
        q = ease_out((t - t0 - 0.1) / 0.7)
        d.text((X0 + 30, PY0 + 120), f"{tex * q:.2f}", font=fnt(84, True), fill=BLUE, anchor="lm")
        vmax = max(tex, ft) * 1.3
        gauge_big(d, X0 + 30, X1 - 30, PY0 + 200, tex, ft, vmax, BLUE, t, t0, f"เกณฑ์ {ft}")
        d.text((X0 + 30, PY0 + 300), "ผิวเรียบกว่าเกณฑ์ = ด้านหลัง (คว่ำ)", font=fnt(19), fill=MUTED, anchor="lm")
        d.text((X0 + 30, PY0 + 332), "ผิวหยาบกว่าเกณฑ์ = ด้านหน้า", font=fnt(19), fill=MUTED, anchor="lm")
        if t - t0 > 1.0:
            u = back_out((t - t0 - 1.0) / 0.4)
            f = fnt(int(40 * max(0.3, u)), True)
            d.rounded_rectangle([X0 + 30, PY0 + 380, X1 - 30, PY0 + 450], 12, fill=(26, 60, 46, 255), outline=GREEN + (255,), width=2)
            d.text((cx, PY0 + 415), "ไม่คว่ำ", font=f, fill=GREEN, anchor="mm")
    elif name == "none":                                   # the best box of each kind, none reaching its bar
        q = ease_out((t - t0) / 2.0)
        d.text((X0 + 30, PY0 + 60), str(int(round(len(ds) * (1 - q)))), font=fnt(80, True), fill=RED, anchor="lm")
        d.text((X0 + 30 + d.textlength("40", font=fnt(80, True)) + 18, PY0 + 60), "กรอบที่ยังผ่าน", font=fnt(22, True), fill=INK, anchor="lm")
        sz = 138
        for i, lab in enumerate(TH):
            dd = max((d_ for d_ in ds if d_["label"] == lab), key=lambda d_: d_["score"])
            x = X0 + 24 + i * (sz + 12); y = PY0 + 140
            u = (t - t0 - 0.2 - i * 0.25) / 0.3
            if u <= 0:
                continue
            tile, mp = crop_of(dd["box"], sz)
            tile = tile.convert("RGBA"); tile.putalpha(int(255 * min(1.0, u)))
            lay.alpha_composite(tile, (x, y)); d = ImageDraw.Draw(lay, "RGBA")
            bb = mp(dd["box"]); d.rectangle([x + bb[0], y + bb[1], x + bb[2], y + bb[3]], outline=LABCOL[lab] + (255,), width=2)
            d.text((x + sz / 2, y + sz + 22), TH[lab], font=fnt(20, True), fill=LABCOL[lab], anchor="mm")
            d.text((x + sz / 2, y + sz + 50), f"{dd['score']:.3f}", font=fnt(20, True), fill=INK, anchor="mm")
            if u > 1.3:                                    # stamped: not passed
                v = back_out((u - 1.3) / 0.6)
                r_ = 22 * max(0.2, v)
                ccx, ccy = x + sz - 24, y + 24
                d.ellipse([ccx - r_, ccy - r_, ccx + r_, ccy + r_], fill=RED + (255,))
                d.line([(ccx - r_ * 0.45, ccy - r_ * 0.45), (ccx + r_ * 0.45, ccy + r_ * 0.45)], fill=WHITE, width=4)
                d.line([(ccx - r_ * 0.45, ccy + r_ * 0.45), (ccx + r_ * 0.45, ccy - r_ * 0.45)], fill=WHITE, width=4)
        d.text((X0 + 30, PY1 - 70), "คะแนนสูงสุดของแต่ละชนิด ยังไม่ถึงเกณฑ์ของชนิดนั้น", font=fnt(18), fill=MUTED, anchor="lm")
        d.text((X0 + 30, PY1 - 38), "จึงใช้กฎพิเศษ ขั้น 7.5", font=fnt(20, True), fill=YELLOW, anchor="lm")
    elif name in ("band", "line"):                         # zoom on the parent box, then the three steps of the rule
        ZW, ZH = X1 - X0 - 40, 250
        Sz = 1400
        zl = Image.new("RGBA", (Sz, Sz), (0, 0, 0, 255))
        big_pic(zl, t, name, t0, 0, 0, Sz)
        kz = Sz / max(w, h)
        pb = PAIR["parent"]["box"]
        cxp, cyp = (pb[0] + pb[2]) / 2 * kz, (pb[1] + pb[3]) / 2 * kz
        half_w = max((pb[2] - pb[0]) * kz * 0.65, (pb[3] - pb[1]) * kz * 0.65 * ZW / ZH)
        half_h = half_w * ZH / ZW
        crop = zl.crop((int(cxp - half_w), int(cyp - half_h), int(cxp + half_w), int(cyp + half_h))).resize((ZW, ZH), Image.LANCZOS)
        lay.alpha_composite(crop, (X0 + 20, PY0 + 20))
        d = ImageDraw.Draw(lay, "RGBA")
        d.rounded_rectangle([X0 + 20, PY0 + 20, X0 + 20 + ZW, PY0 + 20 + ZH], 8, outline=ORANGE + (255,), width=2)
        d.text((X0 + 30, PY0 + 36), "ซูมกรอบแม่", font=fnt(16, True), fill=ORANGE, anchor="lm", stroke_width=2, stroke_fill=(0, 0, 0))
        steps = [("หาแถบเรียบในกรอบเล็กแรก", f"แถบเรียบ {PAIR['s1']:.2f}", "band"),
                 ("PCA ลากแนวเส้นออกไปทั้งสองทาง", "แนวของแถบ", "line"), ("ดูว่าเส้นชนรอยในกรอบที่สองไหม", "ขั้นถัดไป", "sup")]
        for i, (txt, val, nm) in enumerate(steps):
            y = PY0 + 300 + i * 58
            on = nm == name; done = (nm == "band" and name == "line")
            col = YELLOW if on else (GREEN if done else (110, 116, 126))
            d.ellipse([X0 + 26, y - 15, X0 + 56, y + 15], fill=col + (255,))
            d.text((X0 + 41, y), str(i + 1), font=fnt(17, True), fill=(20, 22, 26), anchor="mm")
            d.text((X0 + 70, y), txt, font=fnt(20, on), fill=INK if (on or done) else (110, 116, 126), anchor="lm")
            if on or done:
                d.text((X1 - 26, y), val, font=fnt(18, True), fill=col, anchor="rm")
    elif name == "both":
        d.text((X0 + 30, PY0 + 40), "รับทั้ง 2 กรอบ · แนวเดียวกัน", font=fnt(22, True), fill=GREEN, anchor="lm")
        sz = 170
        for i, o in enumerate(out[:2]):
            x = X0 + 30 + i * (sz + 24); y = PY0 + 74
            u = (t - t0 - 0.2 - i * 0.3) / 0.3
            if u <= 0:
                continue
            tile, mp = crop_of(o["box"], sz)
            tile = tile.convert("RGBA"); tile.putalpha(int(255 * min(1.0, u)))
            lay.alpha_composite(tile, (x, y)); d = ImageDraw.Draw(lay, "RGBA")
            bb = mp(o["box"]); d.rectangle([x + bb[0], y + bb[1], x + bb[2], y + bb[3]], outline=GREEN + (255,), width=3)
            d.text((x + sz / 2, y + sz + 22), f"รอยขีด {o['score']:.3f}", font=fnt(19, True), fill=INK, anchor="mm")
        q = ease_out((t - t0 - 0.8) / 0.7)
        if q > 0:
            d.text((X0 + 30, PY0 + 340), f"{iou_ans * q:.2f}", font=fnt(80, True), fill=GREEN, anchor="lm")
            bw_ = d.textlength(f"{iou_ans:.2f}", font=fnt(80, True))
            if q > 0.95:
                tick(d, X0 + 40 + bw_, PY0 + 316, 44, GREEN + (255,))
            d.text((X0 + 30, PY0 + 400), "IoU กับเฉลย (ตั้งแต่ 0.3 นับว่าถูก)", font=fnt(19), fill=MUTED, anchor="lm")
    bg = Image.new("RGBA", (W, H), FBG + (255,))            # translucent marks blend over the background, not punch holes
    bg.alpha_composite(lay)
    return bg


def overlay(t):
    """The graphics layer at time t (beat clock), RGBA, transparent where nothing is drawn."""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    b = beat(t)
    fl, prev = None, None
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
        if name == "verdict":                              # back on the speaker with both boxes kept
            name, t0 = "both", B["both"]
        draw_beat(lay, t, name, t0)
    if fl:
        f_ = fl[0].copy(); f_.putalpha(int(255 * fl[1]))
        lay.alpha_composite(f_)
    subtitle(lay, t)
    return lay


def ease_out(x):
    x = max(0.0, min(1.0, x)); return 1 - (1 - x) ** 3


def back_out(x):
    """0 to 1 with a small overshoot past 1, for things that bounce in."""
    x = max(0.0, min(1.0, x)); c1 = 1.70158; c3 = c1 + 1
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def view_of(name, S=PS):
    kind = "hp" if name == "flip" else ("dim" if name in ("rule", "band", "line", "sup", "both", "verdict") else "photo")
    if S == PS:
        return {"hp": hp_im, "dim": dim, "photo": photo}[kind]
    if (kind, S) not in _VIEW:
        ph = Image.fromarray(img).resize((S, S), Image.LANCZOS)
        _VIEW[(kind, S)] = {"photo": ph, "dim": Image.blend(ph, Image.new("RGB", ph.size, (0, 0, 0)), 0.45),
                            "hp": Image.fromarray(cv2.cvtColor(cv2.applyColorMap(hp, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)).resize((S, S), Image.LANCZOS)}[kind]
    return _VIEW[(kind, S)]


_VIEW, _BAND = {}, {}


def band_at(S):
    if S == PS:
        return band_im
    if S not in _BAND:
        _BAND[S] = Image.fromarray(cv2.resize(band, (S, S), interpolation=cv2.INTER_NEAREST))
    return _BAND[S]


SLIDE = 0.28                                              # seconds for one picture to push the other out


def draw_beat(lay, t, name, t0):
    global CHROME
    tag, acc, head, sub, big, big_lab, gauge = BEATS[name]
    acc_b = BRIGHT.get(acc, acc)
    if CHROME is None:
        CHROME = window_chrome()
    tile, pad = CHROME
    win_u = min(1.0, (t - B["nut"]) * FPS / 4)               # the window pops in over 4 frames, then stays
    lift = int(16 * (1 - win_u))
    if win_u < 1:
        tile = tile.copy(); tile.putalpha(tile.getchannel("A").point(lambda v: int(v * win_u)))
    lay.alpha_composite(tile, (WIN[0] - pad, WIN[1] - pad + lift))
    d = ImageDraw.Draw(lay, "RGBA")
    # title: the step, centred in the title bar
    title = f"{tag} · {head}"
    tf = fnt(18, True)
    while d.textlength(title, font=tf) > PS - 110 and tf.size > 13:
        tf = fnt(tf.size - 1, True)
    d.text(((WIN[0] + WIN[2]) / 2 + 30, WIN[1] + 18 + lift), title, font=tf, fill=(225, 228, 233, int(255 * win_u)), anchor="mm")
    # ---- the picture, in the view this beat needs
    view = view_of(name)
    names = [n_ for n_, _ in SEQ]
    i_ = names.index(name)
    prev = view_of(names[i_ - 1]) if i_ > 0 and names[i_ - 1] in BEATS and names[i_ - 1] not in FULL else None
    sliding = prev is not None and prev is not view and t - t0 < SLIDE
    if sliding:                                           # the new view pushes the old one out to the left
        e = ease_out((t - t0) / SLIDE)
        pic = Image.new("RGBA", (PS, PS), (0, 0, 0, 255))
        pic.paste(prev.convert("RGBA"), (int(-PS * e), 0))
        pic.paste(view.convert("RGBA"), (int(PS * (1 - e)), 0))
    else:
        pic = view.convert("RGBA")
    if win_u < 1:
        pic.putalpha(int(255 * win_u))
    lay.alpha_composite(pic, (LC[0], LC[1] + lift))
    d = ImageDraw.Draw(lay, "RGBA")
    if not sliding:
        d = draw_marks(lay, d, t, name, t0)
    footer(lay, d, t, name, t0, lift, acc_b, big, big_lab, gauge)


def draw_marks(lay, d, t, name, t0, ox=None, oy=None, S=PS):
    ox = LC[0] if ox is None else ox; oy = LC[1] if oy is None else oy
    kk = S / max(w, h); m = S / PS                          # m: line widths and sizes relative to the window
    sx = lambda b: [ox + b[0] * kk, oy + b[1] * kk, ox + b[2] * kk, oy + b[3] * kk]
    lw = lambda v: max(1, round(v * m))
    if name in ("iou", "both"):
        for a in answer:
            dashed(d, sx(a["box"]), GREEN, lw(3), lw(10))
        for o in out:
            d.rectangle(sx(o["box"]), outline=ORANGE if name == "iou" else GREEN, width=lw(4))
    if name == "owl":                                         # the 40 boxes bounce in one after another
        for n, dd in enumerate(sorted(ds, key=lambda d: -d["score"])):
            pq = (t - owl_at(n)) / 0.18
            if pq <= 0:
                continue
            sc = 0.25 + 0.75 * back_out(pq)
            x1, y1, x2, y2 = sx(dd["box"]); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            hw, hh = (x2 - x1) / 2 * sc, (y2 - y1) / 2 * sc
            flash = pq < 1
            d.rectangle([cx - hw, cy - hh, cx + hw, cy + hh], outline=(YELLOW if flash else (255, 255, 255)) + (int(230 * min(1, pq * 2)),),
                        width=lw(2) if flash else lw(1))
    if name == "scr":
        d.rectangle(sx(top_scr["box"]), outline=RED, width=lw(4))
    if name == "none" and t - t0 < 1.0:
        for dd in scr:
            d.rectangle(sx(dd["box"]), outline=RED + (150,), width=lw(2))
    if name in ("rule", "band", "line", "sup", "both"):
        dashed(d, sx(PAIR["parent"]["box"]), ORANGE, lw(3), lw(10))
        if name != "both":
            for kd in (PAIR["seed"], PAIR["other"]):
                d.rectangle(sx(kd["box"]), outline=(235, 238, 242), width=lw(2))
    if name in ("band", "line", "sup"):
        bl = Image.new("RGBA", (S, S), BLUE + (0,)); bl.putalpha(band_at(S).point(lambda v: int(v * 0.65)))
        lay.alpha_composite(bl, (int(ox), int(oy)))
        d = ImageDraw.Draw(lay, "RGBA")
        d.rectangle(sx(PAIR["seed"]["box"]), outline=GREEN, width=lw(4))
    if name in ("line", "sup", "both"):                      # the PCA line, drawn out from the first box in about 1 s
        mu, nv, wd, _ = PAIR["line"]
        dv = np.array([-nv[1], nv[0]]); c0 = np.array(mu, float)
        grow = 700 * (min(1.0, (t - t0) / 1.0) if name == "line" else 1.0)
        a_, b_ = c0 - grow * dv, c0 + grow * dv
        strip = Image.new("RGBA", (S, S), (0, 0, 0, 0)); sd = ImageDraw.Draw(strip)
        corners = [a_ - wd / 2 * nv, b_ - wd / 2 * nv, b_ + wd / 2 * nv, a_ + wd / 2 * nv]
        sd.polygon([(q[0] / bs * kk, q[1] / bs * kk) for q in corners], fill=YELLOW + (70,), outline=YELLOW)
        sd.line([(a_[0] / bs * kk, a_[1] / bs * kk), (b_[0] / bs * kk, b_[1] / bs * kk)], fill=YELLOW, width=lw(3))
        lay.alpha_composite(strip, (int(ox), int(oy)))
        d = ImageDraw.Draw(lay, "RGBA")
        if (name == "line" and t - t0 > 1.0) or name in ("sup", "both"):
            for kd in (PAIR["seed"], PAIR["other"]):
                d.rectangle(sx(kd["box"]), outline=GREEN, width=lw(4))
    return d


def owl_at(n):
    """When the n-th OWLv2 box appears in the AI-scan beat."""
    return B["owl"] + 0.15 + n * 0.03


def footer(lay, d, t, name, t0, lift, acc_b, big, big_lab, gauge):
    """The key number (counting up), its label and, when there is one, a gauge that fills against the threshold."""
    u = min(1.0, (t - t0) * FPS / 3)
    if u <= 0:
        return
    al = int(255 * u)
    fy = LC[1] + PS + lift
    fx = LC[0] + 14
    q = ease_out((t - t0 - 0.05) / 0.6)
    shown = big
    if name == "owl":
        shown = str(sum(1 for n in range(len(ds)) if t >= owl_at(n)))
    elif name == "none":
        shown = str(int(round(len(ds) * (1 - q))))
    else:
        try:
            v = float(big); dec_ = len(big.split(".")[1]) if "." in big else 0
            shown = f"{v * q:.{dec_}f}"
        except ValueError:
            pass
    pop_ = 1 + 0.25 * max(0.0, 1 - (t - t0) / 0.25) if name != "owl" else 1.0
    d.text((fx, fy + 30), shown, font=fnt(int(34 * pop_), True), fill=acc_b + (al,), anchor="lm")
    bw_ = d.textlength(big, font=fnt(34, True))
    if name in ("iou", "both") and q > 0.95:
        tick(d, fx + bw_ + 8, fy + 17, 24, acc_b + (al,))
    if name in ("iou", "both"):
        bw_ += 36
    lx = fx + bw_ + 14
    if gauge:
        val, thr, vmax = gauge
        gx0, gx1 = LC[0] + PS - 150, LC[0] + PS - 16
        if d.textlength(big_lab, font=fnt(15)) < gx0 - lx - 10:
            d.text((lx, fy + 30), big_lab, font=fnt(15), fill=(200, 204, 212, al), anchor="lm")
        gy = fy + 24
        d.rectangle([gx0, gy, gx1, gy + 10], fill=(70, 74, 82, al))
        fill_ = min(1.0, val / vmax) * back_out((t - t0 - 0.05) / 0.6)    # fills with a small overshoot
        d.rectangle([gx0, gy, gx0 + (gx1 - gx0) * max(0.0, min(1.02, fill_)), gy + 10], fill=acc_b + (al,))
        tx = gx0 + (gx1 - gx0) * thr / vmax
        crossed = fill_ >= thr / vmax
        d.line([(tx, gy - 7), (tx, gy + 17)], fill=(240, 242, 245, al), width=3)
        if crossed and t - t0 < 1.2:                      # a ring where the bar passes the threshold
            r_ = 6 + 14 * min(1.0, (t - t0) / 1.2)
            d.ellipse([tx - r_, gy + 5 - r_, tx + r_, gy + 5 + r_], outline=acc_b + (int(200 * (1 - min(1.0, (t - t0) / 1.2))),), width=2)
    else:
        d.text((lx, fy + 30), big_lab, font=fnt(17), fill=(200, 204, 212, al), anchor="lm")


# ---- render -------------------------------------------------------------------------------------------------------------
if os.environ.get("TALK_ONLY"):                              # comma-separated output seconds: write just those frames to TALK_SNAP
    for s_ in os.environ["TALK_ONLY"].split(","):
        to = float(s_)
        fr_ = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(to), "-i", SRC, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{W}x{H}", "-"], capture_output=True).stdout
        frame = Image.frombytes("RGB", (W, H), fr_).convert("RGBA"); frame.alpha_composite(overlay(clock(to) + OFFSET))
        frame.convert("RGB").save(f"{os.environ['TALK_SNAP']}/s{to:05.2f}.jpg", quality=88)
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
SNAP = os.environ.get("TALK_SNAP")
fr = 0
while True:
    raw = dec.stdout.read(W * H * 3)
    if len(raw) < W * H * 3:
        break
    t = clock(fr / FPS) + OFFSET                           # beat clock of this output frame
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
print(f"wrote {OUT}: {fr} frames, {fr / FPS:.1f} s · flip texture {tex:.2f} · top scratch {top_scr['score']:.3f} < {need_scr:.3f} · "
      f"pair support {PAIR['s1']:.2f}/{PAIR['s2']:.2f} ≥ {SUP_MIN} · IoU {iou_ans:.2f}")
