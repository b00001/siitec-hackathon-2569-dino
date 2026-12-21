"""Graphics over the speaker's clip that walks through my_filter step by step, in the macOS windows of the other talk
clips. Left: the picture window, showing what each step looks at on a real picture (OpenCV maps, OWLv2 boxes, the box
picked). Right: the six steps with the current one lit, and a second window with the numbers or a small chart.
Every map, box and number is computed here by the submitted script (round1/dino_viii/script.py) on the training set
(the shoulder example is from the rotated set, the only picture where that rule fires).
usage: python talk_filter_overlay.py IN.mp4 OUT.mp4 [SUBS.srt]   (SUBS default: docs/talk_filter_subtitles.srt)"""
import json, math, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
for _dll in (os.environ.get("TALK_FRIBIDI_DIR"), "C:/Program Files/Webots/msys64/mingw64/bin"):
    if _dll and os.path.exists(os.path.join(_dll, "libfribidi-0.dll")):
        os.add_dll_directory(_dll); os.environ["PATH"] = _dll + os.pathsep + os.environ["PATH"]
        break
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

SRC, OUT = sys.argv[1], sys.argv[2]
ROOT = Path(__file__).resolve().parents[2]
SRT = sys.argv[3] if len(sys.argv) > 3 else ROOT / "docs" / "talk_filter_subtitles.srt"
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
W, H, FPS = 1280, 720, 25
FONT = os.environ.get("TALK_FONT", "C:/Windows/Fonts/LeelawUI.ttf")
FONT_B = os.environ.get("TALK_FONT_B", os.environ.get("TALK_FONT", "C:/Windows/Fonts/leelawdb.ttf"))
MONO = "C:/Windows/Fonts/consola.ttf"
LAYOUT = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
_SCALE, _FC = {}, {}


def fnt(s, b=False):
    """Font at size s, scaled so its Thai x-height matches Leelawadee Bold at that size (UPC fonts run small)."""
    key = (s, b)
    if key in _FC:
        return _FC[key]
    path = FONT_B if b else FONT
    idx = 0
    if path.count(":") > 1 or (path.count(":") == 1 and not path[1:3] == ":/" and not path[1:3] == ":\\"):
        path, idx = path.rsplit(":", 1); idx = int(idx)
    if (path, idx) not in _SCALE:
        xh = lambda f: f.getbbox("ก")[3] - f.getbbox("ก")[1]
        ref = ImageFont.truetype("C:/Windows/Fonts/leelawdb.ttf", 100, layout_engine=LAYOUT)
        _SCALE[(path, idx)] = xh(ref) / max(1, xh(ImageFont.truetype(path, 100, index=idx, layout_engine=LAYOUT)))
    _FC[key] = ImageFont.truetype(path, max(8, round(s * _SCALE[(path, idx)])), index=idx, layout_engine=LAYOUT)
    return _FC[key]


def mono(s):
    if ("m", s) not in _FC:
        _FC[("m", s)] = ImageFont.truetype(MONO, s)
    return _FC[("m", s)]


INK, MUTED, WHITE, DARK = (236, 240, 244), (150, 160, 172), (255, 255, 255), (20, 22, 26)
YELLOW, GREEN, RED, ORANGE, BLUE, PINK, CYAN = (255, 196, 40), (46, 214, 140), (255, 90, 90), (255, 150, 60), (90, 190, 255), (255, 80, 200), (80, 230, 255)
WIN_BG = (30, 32, 36)

# ---- the submitted script and the examples -------------------------------------------------------------------------------
ns = {"np": np, "cv2": cv2}
exec(compile(open(ROOT / "round1" / "dino_viii" / "script.py", encoding="utf-8").read(), "<script>", "exec"), ns)
ns["_STORE"] = {}
CANDS = json.load(open(f"{WORK}/analysis/cands_d927dfea3d.json"))
LABELS = {s: {r["file"]: r for r in json.load(open(f"{WORK}/{s}/labels.json"))["images"]} for s in ("siitec_round1_train", "siitec_round1_rot")}
iou = ns["iou"]
TR, RT = "siitec_round1_train", "siitec_round1_rot"


class Ex:
    def __init__(self, set_, file):
        self.set, self.file = set_, file
        self.img = cv2.cvtColor(cv2.imread(f"{WORK}/{set_}/images/{file}"), cv2.COLOR_BGR2RGB)
        self.h, self.w = self.img.shape[:2]
        self.ds = [dict(d, box=list(d["box"])) for d in CANDS[set_][file]]
        self.ans = LABELS[set_][file]["boxes"]
        self.part = ns["part_of"](self.ds[0]["label"])
        self.out = ns["my_filter"](self.img, [dict(d, box=list(d["box"])) for d in self.ds])
        self.ev = ns["_rule_evidence"](self.img, self.ds, self.part)

    def photo(self, size):
        return Image.fromarray(self.img).resize((size, size), Image.LANCZOS)


FLIP, NORMAL = Ex(TR, "train_0013.jpg"), Ex(TR, "train_0144.jpg")
STAIN = Ex(TR, "train_0020.jpg")
SORT = Ex(TR, "train_0110.jpg")
CHIP = Ex(TR, "train_0095.jpg")
SHLD = Ex(RT, "train_0048.jpg")
COV = Ex(TR, "train_0035.jpg")

# 1) flip: roughness of every nut in the training set, this nut's, and the box pick_owl returns
TEX = []
for f, r in LABELS[TR].items():
    if r["category"] == "metal_nut":
        im_ = cv2.cvtColor(cv2.imread(f"{WORK}/{TR}/images/{f}"), cv2.COLOR_BGR2RGB)
        TEX.append((ns["_flip_info"](im_, ns["NUT_SIZE"])[0], any(b["label"] == "metal_nut_flip" for b in r["boxes"])))
FT = ns["FLIP_TEXTURE"]
assert max(t for t, f in TEX if f) < FT < min(t for t, f in TEX if not f)
TEX_F, REGION_F = ns["_flip_info"](FLIP.img, ns["NUT_SIZE"])
TEX_N = ns["_flip_info"](NORMAL.img, ns["NUT_SIZE"])[0]
PICK_F = ns["pick_owl"](FLIP.ds, REGION_F, "metal_nut_flip")
assert FLIP.out and FLIP.out[0]["box"] == PICK_F["box"]
IOU_F = iou(PICK_F["box"], FLIP.ans[0]["box"])
N_FLIP, N_NUT = sum(f for _, f in TEX), len(TEX)


def texture_map(ex, size):
    """|picture - blurred| inside the nut, as nut_texture measures it, coloured"""
    g = cv2.cvtColor(ex.img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    s = ns["NUT_SIZE"] / max(ex.w, ex.h)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hf = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3))
    hf = np.clip(hf / 12.0 * 255, 0, 255).astype(np.uint8)              # one fixed scale, so the two nuts compare
    rgb = cv2.cvtColor(cv2.applyColorMap(hf, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).resize((size, size), Image.LANCZOS)


# 2) evidence on the stained nut: colour pixels, dark ink, asymmetry, roughness
COLOUR = STAIN.ev["color"]
INKM = STAIN.ev["dark_ink"]
ANOM = ns["cached"](ns["nut_anomaly"], STAIN.img)
COL_FRAC = float(COLOUR.mean())

# 3) score order on the hazelnut: the verdict of each box, as my_filter's loop decides it
VERDICT = []
_kept = {}
for d in sorted(SORT.ds, key=lambda d: -d["score"]):
    c = d["label"]
    if c in ns["OPENCV_CLASSES"]:
        v = "opencv"; need = None
    else:
        need = ns["_rule_need"](d, SORT.ev, SORT.w, SORT.h)
        if d["score"] < need:
            v = "low"
        elif not ns["_rule_plausible"](d, SORT.ev, SORT.w, SORT.h):
            v = "rule"
        else:
            k_ = _kept.setdefault(c, [])
            if len(k_) >= ns["TOP_K"].get(c, 1):
                v = "full"
            elif any(iou(d["box"], x["box"]) > ns["DUP_IOU"] for x in k_):
                v = "dup"
            else:
                k_.append(d); v = "keep"
    VERDICT.append((d, need, v))
SHOW_N = 5
assert [v for _, _, v in VERDICT[:2]] == ["rule", "keep"]

# 4) print: the training hazelnut whose OpenCV print region the picked OWLv2 box matches best
best_p = None
for f, r in LABELS[TR].items():
    if any(b["label"] == "hazelnut_print" for b in r["boxes"]):
        ex = Ex(TR, f)
        reg = ns["_print"](ex.img, ns["PRINT_WHITE"])
        pk = ns["pick_owl"](ex.ds, reg, "hazelnut_print") if reg is not None else None
        if pk is not None:
            sc = iou(pk["box"], ex.ans[0]["box"])
            if best_p is None or sc > best_p[0]:
                best_p = (sc, ex, reg, pk)
IOU_P, PRINT, REG_P, PICK_P = best_p
shell = ns["cached"](ns["shell_mask"], PRINT.img)
inner = cv2.erode(shell, np.ones((15, 15), np.uint8)) > 0
hsv = cv2.cvtColor(PRINT.img, cv2.COLOR_RGB2HSV)
WHITE_M = (hsv[..., 1] < 60) & (hsv[..., 2] > 170) & inner
WHITE_FRAC = float(WHITE_M.sum() / max(1, inner.sum()))
PW = ns["PRINT_WHITE"]

# 4.5) stain rescue on the stained nut
COLS = sorted([d for d in STAIN.ds if d["label"] == "metal_nut_color"], key=lambda d: -d["score"])
TOP_C = COLS[0]
NEED_C = ns["_rule_need"](TOP_C, STAIN.ev, STAIN.w, STAIN.h)
assert TOP_C["score"] < NEED_C
SB = ns["cached"](ns["nut_stain_bbox"], STAIN.img, ns["DARK_INK_DL"], ns["DARK_INK_DA"], ns["CHROMA_SYM_MIN"], ns["STAIN_MIN_PX"])
SMS = ns["STAIN_MIN_SCORE"]
OK_S = [g for g in STAIN.ds if g["score"] >= SMS]
PICK_S = max(OK_S, key=lambda g: (iou(g["box"], SB), g["score"]))
IOU_SB = iou(PICK_S["box"], SB)
assert IOU_SB >= ns["STAIN_PICK_IOU"] and STAIN.out[0]["box"] == PICK_S["box"]
IOU_S = iou(PICK_S["box"], STAIN.ans[0]["box"])


def stain_mask(ex):
    """the stain pixels nut_stain_bbox groups (dark ink or a colour that differs from all three 90-degree turns)"""
    im = ns["_shrink"](ex.img, 512)
    filled, _ = ns["_fill_largest"](ns["_otsu"](cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 9))
    inn = cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 2)
    L, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    c = ns["_refine_center"](L, ns["_centroid"](filled), inn, 90, (2, 1, 0.5))
    dl = np.min([ns["_rot"](L, c, ang) - L for ang in (90, 180, 270)], axis=0)
    union = filled > 0
    for ang in (90, 180, 270):
        union |= ns["_rot"](filled, c, ang) > 0
    st = (dl > ns["DARK_INK_DL"]) & ((a_ch - float(np.median(a_ch[inn]))) > ns["DARK_INK_DA"]) & union
    d_ab = np.min([np.hypot(a_ch - ns["_rot"](a_ch, c, ang), b_ch - ns["_rot"](b_ch, c, ang)) for ang in (90, 180, 270)], axis=0)
    return st | ((d_ab > ns["CHROMA_SYM_MIN"]) & inn)


STAIN_M = stain_mask(STAIN)

# 5) bottles: the rim unrolled in polar coordinates, the chip on it, and the bright line over the shoulder
s_c, C_C, R_C, _ = ns["cached"](ns["_bottle_polar_lab"], CHIP.img, 384)
EZ, BEX, SEC_BOX, SEC_SPAN = ns["cached"](ns["bottle_lip_fracture"], CHIP.img, *ns["LIP_R_BAND"], ns["LIP_DTHETA_DEG"], ns["LIP_BORE_L_MAX"])
assert CHIP.out and CHIP.out[0]["label"] == "bottle_broken_small"
IOU_CH = iou(CHIP.out[0]["box"], CHIP.ans[0]["box"])
small_c = ns["_shrink"](CHIP.img, 384)
POLAR_RGB = cv2.warpPolar(small_c, (int(R_C), 720), (float(C_C[0]), float(C_C[1])), R_C, cv2.WARP_POLAR_LINEAR)


def edge_curve(ex):
    """G_theta z-score around the dark lip ring, as bottle_lip_fracture computes it (720 angles)"""
    _, _, R, pol = ns["cached"](ns["_bottle_polar_lab"], ex.img, 384)
    r1, r2 = int(round(ns["LIP_R_BAND"][0] * 2 * R)), int(round(ns["LIP_R_BAND"][1] * 2 * R))
    L_lip = cv2.blur(pol[:, r1:r2, 0], (3, 1)); b_lip = cv2.blur(pol[:, r1:r2, 2], (3, 1))
    half = max(1, int(round(ns["LIP_DTHETA_DEG"])))
    dL = np.abs(np.roll(L_lip, -half, 0) - np.roll(L_lip, half, 0)); db = np.abs(np.roll(b_lip, -half, 0) - np.roll(b_lip, half, 0))
    g = np.percentile(dL + db, 90, axis=1)
    med = float(np.median(g)); mad = float(np.median(np.abs(g - med))) + 0.5
    return (g - med) / mad


EZC = edge_curve(CHIP)
assert abs(EZC.max() - EZ) < 1e-3
SHM = ns["cached"](ns["bottle_shoulder_bridge"], SHLD.img, tuple(ns["SHLDR_R_BAND"]), ns["SHLDR_DL"], ns["SHLDR_MAX_DEG"])
s_s, C_S, R_S, _ = ns["cached"](ns["_bottle_polar_lab"], SHLD.img, 384)
assert SHLD.out and SHLD.out[0]["label"] == "bottle_contamination"
IOU_SH = iou(SHLD.out[0]["box"], SHLD.ans[0]["box"])

# 6) COVER: the box kept before the finish, its reference (x1.45 for contamination), and the OWLv2 box nearest to it
_pre = {}
_fin = ns["_rule_finish"]


def _spy(d, dets, w, h):
    _pre[d["label"]] = d
    return _fin(d, dets, w, h)


ns["_rule_finish"] = _spy
ns["_STORE"] = {}
COV_OUT = ns["my_filter"](COV.img, [dict(d, box=list(d["box"])) for d in COV.ds])
ns["_rule_finish"] = _fin
KEPT_C = _pre["bottle_contamination"]
kx = ns["COVER_SCALE"]["bottle_contamination"]
x1, y1, x2, y2 = KEPT_C["box"]
cx_, cy_, hw_, hh_ = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2 * kx, (y2 - y1) / 2 * kx
REF_C = [max(0, cx_ - hw_), max(0, cy_ - hh_), min(COV.w, cx_ + hw_), min(COV.h, cy_ + hh_)]
FIN_C = COV_OUT[0]
assert FIN_C["box"] != KEPT_C["box"] and any(FIN_C["box"] == d["box"] for d in COV.ds)
IOU_K, IOU_FIN = iou(KEPT_C["box"], COV.ans[0]["box"]), iou(FIN_C["box"], COV.ans[0]["box"])
IOU_KR, IOU_FR = iou(KEPT_C["box"], REF_C), iou(FIN_C["box"], REF_C)

# ---- drawing helpers --------------------------------------------------------------------------------------------------------
def ease_out(x):
    x = max(0.0, min(1.0, x)); return 1 - (1 - x) ** 3


def back_out(x):
    x = max(0.0, min(1.0, x)); c1 = 1.70158; c3 = c1 + 1
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def a_(col, al):
    return tuple(col[:3]) + (int(max(0, min(255, al))),)


def mix(c1, c2, k):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * k) for i in range(3))


def dashed(d, b, col, wd=3, dash=10):
    x1, y1, x2, y2 = b
    for ax, ay, bx, by in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        L = math.hypot(bx - ax, by - ay); n = max(1, int(L // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=col, width=wd)


def tick(d, x, y, s, col):
    d.line([(x, y + s * 0.55), (x + s * 0.38, y + s * 0.9), (x + s, y + s * 0.15)], fill=col, width=max(3, s // 7))


def cross(d, x, y, s, col):
    d.line([(x, y), (x + s, y + s)], fill=col, width=max(3, s // 6)); d.line([(x + s, y), (x, y + s)], fill=col, width=max(3, s // 6))


def pill(d, x, y, text, col, size=14, anchor="l", al=255, fg=None, font=None):
    f = font or fnt(size, True)
    tw = d.textlength(text, font=f)
    wd = tw + 16
    x0 = x - wd / 2 if anchor == "m" else (x - wd if anchor == "r" else x)
    d.rounded_rectangle([x0, y - size * 0.85, x0 + wd, y + size * 0.85], 7, fill=a_(col, al))
    d.text((x0 + 8, y), text, font=f, fill=a_(fg or DARK, al), anchor="lm")
    return wd


def tint(base, mask, col, alpha):
    """base PIL RGB with mask (bool array, any size) painted in col at alpha"""
    m = Image.fromarray((mask.astype(np.uint8) * int(255 * alpha))).resize(base.size, Image.NEAREST)
    over = Image.new("RGB", base.size, col)
    return Image.composite(over, base, m)


def heat(base, arr, vmax, alpha=0.75, cmap=cv2.COLORMAP_JET, floor=0.12):
    """arr (any size) as a colour map over base where it is above floor * vmax"""
    a = np.clip(arr / vmax, 0, 1)
    rgb = cv2.cvtColor(cv2.applyColorMap((a * 255).astype(np.uint8), cmap), cv2.COLOR_BGR2RGB)
    rgb = Image.fromarray(rgb).resize(base.size, Image.BILINEAR)
    m = Image.fromarray(((a > floor) * alpha * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    return Image.composite(rgb, base, m)


def window_chrome(rect, title_bar=True):
    x0, y0, x1, y1 = rect
    pad = 24
    tile = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 8, pad + x1 - x0, pad + y1 - y0 + 8], 14, fill=(0, 0, 0, 140))
    tile.alpha_composite(sh.filter(ImageFilter.GaussianBlur(10)))
    td = ImageDraw.Draw(tile)
    td.rounded_rectangle([pad, pad, pad + x1 - x0, pad + y1 - y0], 12, fill=WIN_BG + (255,), outline=(70, 72, 78, 255), width=1)
    if title_bar:
        td.rounded_rectangle([pad, pad, pad + x1 - x0, pad + 36], 12, fill=(48, 50, 55, 255))
        td.rectangle([pad, pad + 24, pad + x1 - x0, pad + 36], fill=(48, 50, 55, 255))
        td.line([(pad, pad + 36), (pad + x1 - x0, pad + 36)], fill=(20, 21, 24, 255), width=1)
        for n, col_ in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
            cx_ = pad + 20 + n * 22
            td.ellipse([cx_ - 7, pad + 11, cx_ + 7, pad + 25], fill=col_ + (255,))
    return tile, pad


# ---- layout -------------------------------------------------------------------------------------------------------------------
PS = 420                                                     # the picture
LC = (34, 70)                                                # its top-left on screen
WL = (LC[0], LC[1] - 36, LC[0] + PS, LC[1] + PS + 58)        # left window: title bar, picture, footer
WS = (850, 34, 1250, 282)                                    # the six steps
WA = (850, 296, 1250, 560)                                   # the numbers / chart for this beat
AW, AH = WA[2] - WA[0], WA[3] - WA[1] - 36
CH_L, CH_S, CH_A = window_chrome(WL), window_chrome(WS), window_chrome(WA)
STEPS = ["น็อตคว่ำไหม", "หลักฐานจากภาพ", "ไล่กรอบตามคะแนน", "ตัวพิมพ์ · คราบสี", "ตำหนิบนขวด", "เลือกกรอบที่คลุมที่สุด"]
STEP_COL = [BLUE, PINK, YELLOW, CYAN, ORANGE, GREEN]


def sx(ex, b, size=PS):
    k = size / ex.w
    return [b[0] * k, b[1] * k, b[2] * k, b[3] * k]


# ---- beats (seconds, from the subtitles) ----------------------------------------------------------------------------------
B = dict(intro=0.0, flipq=0.82, owlno=2.3, tex=4.45, flipyes=6.58, pick=8.74,
         ev=12.0, col=16.9, anom=19.38, rough=20.75,
         sort=22.12, check=24.4,
         prt=28.12, white=29.86, pickp=32.6,
         stain=35.72, blob=38.45, okscore=39.9, best=42.75, why=46.2,
         bottle=49.0, polar=50.46, chip=54.16, shoulder=55.9,
         cover=57.7, ref=58.44, cpick=60.2, keep=61.4, end=64.4)
SEQ = list(B.items())
STEP_OF = {"intro": 0, "flipq": 0, "owlno": 0, "tex": 0, "flipyes": 0, "pick": 0, "ev": 1, "col": 1, "anom": 1, "rough": 1,
           "sort": 2, "check": 2, "prt": 3, "white": 3, "pickp": 3, "stain": 3, "blob": 3, "okscore": 3, "best": 3, "why": 3,
           "bottle": 4, "polar": 4, "chip": 4, "shoulder": 4, "cover": 5, "ref": 5, "cpick": 5, "keep": 5}


def f2(v):
    return f"{v:.2f}"


def f3(v):
    return f"{v:.3f}"


# title of the picture window, footer number and its label, per beat
LEFT_TXT = {
    "intro": ("my_filter", f"{len(FLIP.ds)}", "กรอบที่ OWLv2 เสนอมาในภาพนี้"),
    "flipq": ("ขั้น 1 · น็อตคว่ำไหม", "?", "น็อตตัวนี้คว่ำอยู่"),
    "owlno": ("ขั้น 1 · OWLv2 แยกไม่ออก", "0", "F1 ของคำค้นน็อตคว่ำ 8 คำที่ลอง"),
    "tex": ("ขั้น 1 · ความหยาบของผิว", f2(TEX_F), f"ความหยาบผิว · เกณฑ์ {FT}"),
    "flipyes": ("ขั้น 1 · เรียบกว่าเกณฑ์ = คว่ำ", f2(TEX_F), f"น้อยกว่า {FT} จึงนับว่าคว่ำ"),
    "pick": ("ขั้น 1 · เลือกกรอบ OWLv2", f2(IOU_F), "IoU กับเฉลย · จบภาพนี้ทันที"),
    "ev": ("ขั้น 2 · หลักฐานจากภาพ", "4", "แผนที่ที่ OpenCV คำนวณ"),
    "col": ("ขั้น 2 · สีและคราบหมึกเข้ม", f"{int(INKM.sum()):,}", "พิกเซลคราบหมึกเข้ม (ภาพ 512 px)"),
    "anom": ("ขั้น 2 · ความไม่สมมาตร", "90°", "หมุนเทียบกับตัวเอง 3 มุม"),
    "rough": ("ขั้น 2 · ความหยาบของผิว", "", "ผิวขรุขระสว่าง ผิวเรียบมืด"),
    "sort": ("ขั้น 3 · เรียงตามคะแนน", f"{len(SORT.ds)}", "กรอบ เรียงจากคะแนนมากไปน้อย"),
    "check": ("ขั้น 3 · ตรวจทีละกรอบ", "1", "กรอบที่เก็บไว้"),
    "prt": ("ขั้น 4 · ตัวพิมพ์บนเฮเซลนัท", "", "ตัดสินด้วย OpenCV ไม่ใช่คะแนน"),
    "white": ("ขั้น 4 · พิกเซลสีขาว", f"{WHITE_FRAC * 100:.1f}%", f"ของเปลือก · เกณฑ์ {PW * 100:.1f}%"),
    "pickp": ("ขั้น 4 · กรอบที่ครอบตัวอักษร", f2(IOU_P), "IoU กับเฉลย"),
    "stain": ("ขั้น 4 · คราบสี", f3(TOP_C["score"]), f"คะแนนกรอบคราบสีสูงสุด · เกณฑ์ {f3(NEED_C)}"),
    "blob": ("ขั้น 4 · แต่เห็นคราบชัด", "", "ก้อนคราบจาก OpenCV"),
    "okscore": ("ขั้น 4 · คัดกรอบที่คะแนนถึงก่อน", f"{len(OK_S)}", f"กรอบที่คะแนน ≥ {SMS} จาก {len(STAIN.ds)}".replace("≥", "ถึง")),
    "best": ("ขั้น 4 · ทับก้อนคราบมากสุด", f2(IOU_SB), f"IoU กับก้อนคราบ · เกณฑ์ {ns['STAIN_PICK_IOU']}"),
    "why": ("ขั้น 4 · ไม่พลาดคราบที่เห็นชัด", f2(IOU_S), "IoU กับเฉลย"),
    "bottle": ("ขั้น 5 · ขวดมองจากด้านบน", "", "เป็นวงซ้อนกัน"),
    "polar": ("ขั้น 5 · คลี่วงเป็นแถบ", "720", "มุม × รัศมี (พิกัดเชิงขั้ว)"),
    "chip": ("ขั้น 5 · รอยบิ่นปากขวด", f"{EZ:.1f}", f"ยอดความต่างตามมุม · เกณฑ์ {ns['LIP_EDGE_STRONG']}"),
    "shoulder": ("ขั้น 5 · สิ่งแปลกปลอมไหล่ขวด", f2(IOU_SH), "IoU กับเฉลย"),
    "cover": ("ขั้น 6 · เลือกกรอบที่คลุมที่สุด", f2(IOU_K), "กรอบที่ผ่านมา · IoU กับเฉลย"),
    "ref": ("ขั้น 6 · กรอบอ้างอิง COVER", f"×{kx}", "ขยายกรอบเดิมเป็นกรอบอ้างอิง"),
    "cpick": ("ขั้น 6 · กรอบ OWLv2 ที่ตรงอ้างอิงสุด", f2(IOU_FR), f"IoU กับกรอบอ้างอิง · เดิม {f2(IOU_KR)}"),
    "keep": ("ขั้น 6 · พิกัดเป็นของ OWLv2", f2(IOU_FIN), f"IoU กับเฉลย · เดิม {f2(IOU_K)}"),
}


# ---- left views: each draws the PS x PS picture for a beat --------------------------------------------------------------------
_CACHE = {}


def once(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def base(ex, dim=0.0):
    p = once(("photo", ex.file, ex.set), lambda: ex.photo(PS))
    return p if dim == 0 else once(("dim", ex.file, ex.set, dim), lambda: Image.blend(p, Image.new("RGB", p.size, (0, 0, 0)), dim))


def boxes_bounce(d, ex, dets, t, t0, col=WHITE, step=0.03, width=1):
    for n, dd in enumerate(sorted(dets, key=lambda g: -g["score"])):
        q = (t - t0 - n * step) / 0.18
        if q <= 0:
            continue
        x1, y1, x2, y2 = sx(ex, dd["box"]); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        sc = 0.25 + 0.75 * back_out(q)
        hw, hh = (x2 - x1) / 2 * sc, (y2 - y1) / 2 * sc
        d.rectangle([cx - hw, cy - hh, cx + hw, cy + hh], outline=(YELLOW if q < 1 else col) + (int(220 * min(1, q * 2)),), width=width)


def pop_box(d, b, t, t0, col, width=4):
    q = (t - t0) / 0.25
    if q <= 0:
        return
    x1, y1, x2, y2 = b; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    sc = 0.3 + 0.7 * back_out(q)
    d.rectangle([cx - (x2 - x1) / 2 * sc, cy - (y2 - y1) / 2 * sc, cx + (x2 - x1) / 2 * sc, cy + (y2 - y1) / 2 * sc], outline=col, width=width)


def stamp(d, x, y, text, col, t, t0):
    q = (t - t0) / 0.3
    if q <= 0:
        return
    sz = int(30 * (1 + 0.6 * (1 - back_out(q))))
    f = fnt(sz, True)
    tw = d.textlength(text, font=f)
    d.rounded_rectangle([x - tw / 2 - 14, y - sz * 0.8, x + tw / 2 + 14, y + sz * 0.8], 10, outline=a_(col, 255 * min(1, q)), width=4,
                        fill=a_((0, 0, 0), 120 * min(1, q)))
    d.text((x, y), text, font=f, fill=a_(col, 255 * min(1, q)), anchor="mm")


def v_left(name, t, t0):
    im = Image.new("RGBA", (PS, PS), (0, 0, 0, 255))
    if name == "intro":
        im.paste(base(FLIP), (0, 0)); d = ImageDraw.Draw(im, "RGBA")
        boxes_bounce(d, FLIP, FLIP.ds, t, t0 + 0.05, step=0.018)
    elif name == "flipq":
        im.paste(base(FLIP), (0, 0)); d = ImageDraw.Draw(im, "RGBA")
        pill(d, 12, 22, "ด้านหลังของน็อต (คว่ำ)", BLUE)
    elif name == "owlno":
        im.paste(base(FLIP, 0.35), (0, 0)); d = ImageDraw.Draw(im, "RGBA")
        fl = sorted([g for g in FLIP.ds if g["label"] == "metal_nut_flip"], key=lambda g: -g["score"])[:5]
        for n, g in enumerate(fl):
            if t - t0 > 0.2 + n * 0.25:
                b = sx(FLIP, g["box"]); d.rectangle(b, outline=RED, width=2)
                pill(d, b[0] + 2, b[1] + 12, f"{g['score']:.3f}", RED, 12)
    elif name in ("tex", "flipyes"):
        tm = once("texF", lambda: texture_map(FLIP, PS))
        if name == "tex":
            u = ease_out((t - t0 - 0.1) / 0.8)                  # the map wipes in from the left over the photo
            im.paste(base(FLIP), (0, 0))
            im.paste(tm.crop((0, 0, max(1, int(PS * u)), PS)), (0, 0))
            d = ImageDraw.Draw(im, "RGBA")
            if u < 1:
                d.line([(PS * u, 0), (PS * u, PS)], fill=WHITE, width=3)
        else:
            im.paste(tm, (0, 0)); d = ImageDraw.Draw(im, "RGBA")
            stamp(d, PS / 2, PS / 2, "คว่ำ", BLUE, t, t0 + 0.4)
        pill(d, 12, 22, "ต่างจากภาพเบลอมาก = ผิวหยาบ (สว่าง)", (60, 62, 68), 13, fg=INK)
    elif name == "pick":
        im.paste(base(FLIP, 0.4), (0, 0)); d = ImageDraw.Draw(im, "RGBA")
        for g in FLIP.ds:
            d.rectangle(sx(FLIP, g["box"]), outline=(255, 255, 255, 60), width=1)
        dashed(d, sx(FLIP, REGION_F), WHITE, 2)
        if t - t0 > 0.2:
            pill(d, sx(FLIP, REGION_F)[0] + 4, sx(FLIP, REGION_F)[3] - 14, "เส้นรอบรูปจาก OpenCV", (60, 62, 68), 12, fg=INK)
        pop_box(d, sx(FLIP, PICK_F["box"]), t, t0 + 0.9, GREEN, 4)
        stamp(d, PS / 2, PS / 2, "จบ · ส่ง 1 กรอบ", GREEN, t, t0 + 1.9)
    elif name in ("ev", "col", "anom", "rough"):
        p = base(STAIN)
        if name == "col":
            p = once("col", lambda: tint(tint(base(STAIN), COLOUR, PINK, 0.85), INKM > 0, ORANGE, 0.9))
        elif name == "anom":
            p = once("anom", lambda: heat(base(STAIN, 0.3), ANOM, float(np.percentile(ANOM[ANOM > 0], 99.5))))
        elif name == "rough":
            p = once("roughS", lambda: texture_map(STAIN, PS))
        if name != "ev":
            u = ease_out((t - t0) / 0.5)
            im.paste(base(STAIN), (0, 0)); im.paste(p.crop((0, 0, max(1, int(PS * u)), PS)), (0, 0))
        else:
            im.paste(p, (0, 0))
        d = ImageDraw.Draw(im, "RGBA")
        lab = {"ev": None, "col": "ชมพู = มีสี · ส้ม = หมึกเข้ม", "anom": "ต่างจากขาอื่นทุกมุม = สว่าง", "rough": "สว่าง = ผิวหยาบ"}[name]
        if lab:
            pill(d, 12, 22, lab, (60, 62, 68), 13, fg=INK)
    elif name in ("sort", "check"):
        im.paste(base(SORT, 0.3), (0, 0)); d = ImageDraw.Draw(im, "RGBA")
        if name == "sort":
            boxes_bounce(d, SORT, SORT.ds, t, t0 + 0.1, step=0.02)
        else:
            cur = check_row(t)
            for n, (g, _, v) in enumerate(VERDICT[:SHOW_N]):
                if n < cur:
                    if v == "keep":
                        d.rectangle(sx(SORT, g["box"]), outline=GREEN, width=4)
                elif n == cur:
                    d.rectangle(sx(SORT, g["box"]), outline=YELLOW, width=4)
    elif name in ("prt", "white", "pickp"):
        if name == "white":
            p = once("white", lambda: tint(base(PRINT, 0.45), cv2.dilate(WHITE_M.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, CYAN, 1.0))
            im.paste(p, (0, 0))
        else:
            im.paste(base(PRINT, 0.35 if name == "pickp" else 0), (0, 0))
        d = ImageDraw.Draw(im, "RGBA")
        if name == "white":
            pill(d, 12, 22, "ฟ้า = พิกเซลขาวบนเปลือก (S < 60, V > 170)", (60, 62, 68), 13, fg=INK)
        if name == "pickp":
            for g in PRINT.ds:
                if g["label"] == "hazelnut_print":
                    d.rectangle(sx(PRINT, g["box"]), outline=(255, 255, 255, 70), width=1)
            dashed(d, sx(PRINT, REG_P), CYAN, 3)
            pop_box(d, sx(PRINT, PICK_P["box"]), t, t0 + 0.8, GREEN, 4)
    elif name in ("stain", "blob", "okscore", "best", "why"):
        if name == "blob":
            im.paste(once("blob", lambda: tint(base(STAIN, 0.35), STAIN_M, PINK, 0.95)), (0, 0))
        else:
            im.paste(base(STAIN, 0.0 if name == "stain" else 0.35), (0, 0))
        d = ImageDraw.Draw(im, "RGBA")
        if name == "stain":
            for n, g in enumerate(COLS[:3]):
                if t - t0 > 0.2 + n * 0.2:
                    b = sx(STAIN, g["box"]); d.rectangle(b, outline=RED, width=3 if n == 0 else 1)
                    if n == 0:
                        pill(d, b[0], b[1] - 14, f"สีเปื้อน {g['score']:.3f} ต่ำกว่าเกณฑ์", RED, 12)
        if name in ("blob", "okscore", "best", "why"):
            dashed(d, sx(STAIN, SB), PINK, 3)
        if name == "okscore":
            for n, g in enumerate(sorted(STAIN.ds, key=lambda g: -g["score"])):
                ok = g["score"] >= SMS
                if t - t0 > 0.1 + n * 0.02:
                    d.rectangle(sx(STAIN, g["box"]), outline=(WHITE + (200,)) if ok else (255, 255, 255, 25), width=2 if ok else 1)
        if name in ("best", "why"):
            pop_box(d, sx(STAIN, PICK_S["box"]), t, t0 + 0.2 if name == "best" else -1, GREEN, 4)
        if name == "why":
            for a in STAIN.ans:
                dashed(d, sx(STAIN, a["box"]), WHITE, 2, 7)
            pill(d, 12, 22, "เส้นประขาว = เฉลย", (60, 62, 68), 13, fg=INK)
    elif name == "bottle":
        im.paste(base(CHIP), (0, 0)); d = ImageDraw.Draw(im, "RGBA")
        k = PS / CHIP.w / s_c
        for n, r_ in enumerate((0.17, 0.25, 0.30, 0.36, 0.45)):
            if t - t0 > 0.15 + n * 0.12:
                rr = r_ * 2 * R_C * k
                d.ellipse([C_C[0] * k - rr, C_C[1] * k - rr, C_C[0] * k + rr, C_C[1] * k + rr], outline=(255, 255, 255, 150), width=2)
    elif name == "polar":
        polar_view(im, t, t0)
    elif name == "chip":
        polar_view(im, t, t0, done=True, chip=True)
    elif name == "shoulder":
        im.paste(once("shm", lambda: tint(base(SHLD, 0.3), cv2.dilate(SHM.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, YELLOW, 1.0)), (0, 0))
        d = ImageDraw.Draw(im, "RGBA")
        k = PS / SHLD.w / s_s
        for r_ in ns["SHLDR_R_BAND"]:
            rr = r_ * 2 * R_S * k
            d.ellipse([C_S[0] * k - rr, C_S[1] * k - rr, C_S[0] * k + rr, C_S[1] * k + rr], outline=(255, 255, 255, 110), width=1)
        pop_box(d, sx(SHLD, SHLD.out[0]["box"]), t, t0 + 0.5, GREEN, 4)
        pill(d, 12, 22, "เหลือง = เส้นสว่างพาดข้ามไหล่ขวด", (60, 62, 68), 13, fg=INK)
    elif name in ("cover", "ref", "cpick", "keep"):
        im.paste(base(COV, 0.3 if name != "cover" else 0.0), (0, 0)); d = ImageDraw.Draw(im, "RGBA")
        kb, rb, fb = sx(COV, KEPT_C["box"]), sx(COV, REF_C), sx(COV, FIN_C["box"])
        if name == "cpick":
            for g in COV.ds:
                d.rectangle(sx(COV, g["box"]), outline=(255, 255, 255, 55), width=1)
        d.rectangle(kb, outline=ORANGE, width=3 if name in ("cover", "ref") else 2)
        if name == "cover":
            pill(d, kb[0], kb[1] - 14, f"กรอบที่ผ่าน {KEPT_C['score']:.3f}", ORANGE, 12)
        if name in ("ref", "cpick", "keep"):
            u = ease_out((t - t0 - 0.1) / 0.6) if name == "ref" else 1.0
            rbu = [kb[i] + (rb[i] - kb[i]) * u for i in range(4)]     # grows out of the kept box
            dashed(d, rbu, WHITE, 3)
            pill(d, rbu[0], rbu[3] + 14, f"กรอบอ้างอิง ×{kx}", (235, 238, 242), 12)
        if name in ("cpick", "keep"):
            pop_box(d, fb, t, t0 + (0.6 if name == "cpick" else -1), GREEN, 4)
        if name == "keep":
            for a in COV.ans:
                dashed(d, sx(COV, a["box"]), GREEN, 2, 7)
            txt = "[" + ", ".join(f"{v:.0f}" for v in FIN_C["box"]) + "]"
            pill(d, fb[0], fb[1] - 14, f"OWLv2 {FIN_C['score']:.3f} · {txt}", GREEN, 12)
    return im


def polar_view(im, t, t0, done=False, chip=False):
    """top: the bottle with a ray sweeping round; bottom: the rim unrolled, angle left to right, radius top to bottom"""
    d = ImageDraw.Draw(im, "RGBA")
    ph = 190
    small = base(CHIP).resize((ph, ph), Image.LANCZOS)
    im.paste(small, ((PS - ph) // 2, 6))
    u = 1.0 if done else ease_out((t - t0 - 0.2) / 2.2)
    k = ph / CHIP.w / s_c
    cxp, cyp = (PS - ph) / 2 + C_C[0] * k, 6 + C_C[1] * k
    rr = R_C * k
    ang = 2 * math.pi * u
    lo, hi = ns["LIP_R_BAND"]
    for r_ in (lo, hi):
        q = r_ * 2 * R_C * k
        d.ellipse([cxp - q, cyp - q, cxp + q, cyp + q], outline=(255, 255, 255, 140), width=1)
    if not done:
        d.line([(cxp, cyp), (cxp + rr * math.cos(ang), cyp + rr * math.sin(ang))], fill=YELLOW, width=3)
    strip = once("strip", lambda: Image.fromarray(np.ascontiguousarray(np.transpose(POLAR_RGB, (1, 0, 2)))).resize((PS - 20, 200), Image.LANCZOS))
    sy = 6 + ph + 18
    vis = strip.crop((0, 0, max(1, int((PS - 20) * u)), 200))
    im.paste(vis, (10, sy))
    d = ImageDraw.Draw(im, "RGBA")
    ky = 200 / R_C
    for r_ in (lo, hi):
        y = sy + r_ * 2 * R_C * ky
        d.line([(10, y), (10 + (PS - 20) * u, y)], fill=(255, 255, 255, 140), width=1)
    d.text((10, sy - 9), "0°", font=fnt(12), fill=MUTED, anchor="lm")
    d.text((PS - 10, sy - 9), "360°", font=fnt(12), fill=MUTED, anchor="rm")
    d.text((PS / 2, sy - 9), "มุมรอบขวด", font=fnt(12), fill=MUTED, anchor="mm")
    if chip:
        a0, a1 = SEC_SPAN
        if a1 < a0:
            a1 += 360
        q = ease_out((t - t0 - 0.1) / 0.4)
        X = lambda a: 10 + (a % 360) / 360 * (PS - 20)
        if a1 <= 360:
            d.rectangle([X(a0), sy, X(a0) + (X(a1) - X(a0)) * q, sy + 200], outline=RED, width=3)
        else:                                               # wraps round: two pieces, at the right end and the left
            d.rectangle([X(a0), sy, PS - 10, sy + 200], outline=a_(RED, 255 * q), width=3)
            d.rectangle([10, sy, X(a1 - 360), sy + 200], outline=a_(RED, 255 * q), width=3)
        th0, th1 = math.radians(a0), math.radians(a1)
        pts = [(cxp, cyp)] + [(cxp + rr * 0.62 * math.cos(th0 + (th1 - th0) * i / 20), cyp + rr * 0.62 * math.sin(th0 + (th1 - th0) * i / 20)) for i in range(21)]
        d.polygon(pts, fill=a_(RED, 70 * q), outline=a_(RED, 255 * q))
        kk = ph / CHIP.w
        b = CHIP.out[0]["box"]
        if t - t0 > 0.7:
            d.rectangle([(PS - ph) / 2 + b[0] * kk, 6 + b[1] * kk, (PS - ph) / 2 + b[2] * kk, 6 + b[3] * kk], outline=GREEN, width=3)


def check_row(t):
    """which row of the score list is being checked now (rows before it have their verdict)"""
    return int((t - B["check"] - 0.1) / 0.55)


# ---- right: the six steps, and the aux window --------------------------------------------------------------------------------
def draw_steps(lay, t, name, u_):
    tile, pad = CH_S
    lift = int(16 * (1 - u_))
    if u_ < 1:
        tile = tile.copy(); tile.putalpha(tile.getchannel("A").point(lambda v: int(v * u_)))
    lay.alpha_composite(tile, (WS[0] - pad, WS[1] - pad + lift))
    d = ImageDraw.Draw(lay, "RGBA")
    al = 255 * u_
    d.text(((WS[0] + WS[2]) / 2 + 30, WS[1] + 18 + lift), "my_filter · 6 ขั้น", font=fnt(17, True), fill=a_((225, 228, 233), al), anchor="mm")
    cur = STEP_OF[name]
    t_step = min(t0_ for n_, t0_ in SEQ if STEP_OF.get(n_) == cur)
    for i, s in enumerate(STEPS):
        y = WS[1] + 36 + 20 + i * 34 + lift
        col = STEP_COL[i]
        if i == cur:
            q = ease_out((t - t_step) / 0.3)
            d.rounded_rectangle([WS[0] + 8, y - 15, WS[0] + 8 + (WS[2] - WS[0] - 16) * q, y + 15], 7, fill=a_(mix(WIN_BG, col, 0.25), al))
        ccol = col if i <= cur else (90, 94, 102)
        d.ellipse([WS[0] + 18, y - 11, WS[0] + 40, y + 11], fill=a_(ccol, al))
        if i < cur:
            tick(d, WS[0] + 22, y - 7, 14, a_(DARK, al))
        else:
            d.text((WS[0] + 29, y), str(i + 1), font=fnt(14, True), fill=a_(DARK, al), anchor="mm")
        d.text((WS[0] + 52, y), s, font=fnt(17, i == cur), fill=a_(INK if i == cur else (MUTED if i > cur else (190, 194, 202)), al), anchor="lm")
        if i == 0 and cur == 0 and name == "pick" and t - B["pick"] > 1.9:
            d.text((WS[2] - 14, y), "คว่ำ = จบ", font=fnt(14, True), fill=a_(BLUE, al), anchor="rm")


AUX_TITLE = {"intro": "my_filter", "flipq": "ปกติ กับ คว่ำ", "owlno": "คำค้นน็อตคว่ำ", "tex": "ความหยาบผิว", "flipyes": "น็อตทุกตัวในชุดฝึก",
             "pick": "pick_owl", "ev": "หลักฐาน 4 อย่าง", "col": "หลักฐาน 4 อย่าง", "anom": "หลักฐาน 4 อย่าง", "rough": "หลักฐาน 4 อย่าง",
             "sort": "กรอบเรียงตามคะแนน", "check": "กรอบเรียงตามคะแนน", "prt": "ตัวพิมพ์", "white": "สัดส่วนพิกเซลขาว", "pickp": "pick_owl",
             "stain": "คราบสี", "blob": "ก้อนคราบ", "okscore": "คัดก่อน แล้วค่อยเลือก", "best": "IoU กับก้อนคราบ", "why": "ผลลัพธ์",
             "bottle": "ขวด", "polar": "พิกัดเชิงขั้ว", "chip": "ความต่างตามมุมบนขอบปาก", "shoulder": "ไหล่ขวด",
             "cover": "COVER", "ref": "COVER", "cpick": "COVER", "keep": "COVER"}
V_TXT = {"keep": ("เก็บ", GREEN), "low": ("ต่ำกว่าเกณฑ์", RED), "rule": ("ไม่ผ่านกฎ", ORANGE), "opencv": ("OpenCV ตัดสิน", CYAN),
         "dup": ("ซ้ำ", MUTED), "full": ("ครบแล้ว", MUTED)}
SHORT = lambda c: c.replace("metal_nut_", "nut_").replace("hazelnut_", "").replace("bottle_", "")


def v_aux(name, t, t0):
    im = Image.new("RGBA", (AW, AH), WIN_BG + (255,))
    d = ImageDraw.Draw(im, "RGBA")
    if name == "intro":
        for n, (txt, col) in enumerate((("OWLv2 เสนอกรอบมาหลายสิบกรอบ", INK), ("ส่วนใหญ่ไม่ใช่ตำหนิ", MUTED),
                                         ("my_filter คัดให้เหลือตำหนิจริง", GREEN), ("ทุกกรอบที่ส่งเป็นกรอบของ OWLv2", YELLOW))):
            if t - t0 > 0.1 + n * 0.12:
                d.text((20, 40 + n * 46), txt, font=fnt(19, n in (2, 3)), fill=col, anchor="lm")
    elif name == "flipq":
        for n, (ex, lab) in enumerate(((NORMAL, "ปกติ (ด้านหน้า)"), (FLIP, "คว่ำ (ด้านหลัง)"))):
            u = ease_out((t - t0 - n * 0.3) / 0.3)
            if u <= 0:
                continue
            p_ = ex.photo(170).convert("RGBA"); p_.putalpha(int(255 * u))
            im.alpha_composite(p_, (15 + n * 200, 20)); d = ImageDraw.Draw(im, "RGBA")
            d.text((100 + n * 200, 210), lab, font=fnt(16, True), fill=a_(BLUE if n else INK, 255 * u), anchor="mm")
    elif name == "owlno":
        rows = [("the back side of a metal nut", "0.000"), ("an upside down metal nut", "0.000"), ("a flipped metal nut", "0.000"),
                ("a nut", "0.000"), ("a polished metal part", "0.318")]
        d.text((16, 22), "F1 ของคำค้น (8 คำ ได้ 0 ทั้งหมด)", font=fnt(16, True), fill=INK, anchor="lm")
        for n, (w_, v) in enumerate(rows):
            if t - t0 > 0.15 + n * 0.15:
                y = 56 + n * 30
                d.text((16, y), w_, font=mono(13), fill=(205, 209, 216), anchor="lm")
                d.text((AW - 16, y), v, font=fnt(17, True), fill=RED if v == "0.000" else ORANGE, anchor="rm")
        if t - t0 > 1.0:
            d.text((16, AH - 22), "polished ทักผิด 25 กรอบ · OWLv2 แยกหน้า/หลังไม่ได้", font=fnt(14), fill=MUTED, anchor="lm")
    elif name == "tex":
        for n, (ex, v, lab) in enumerate(((NORMAL, TEX_N, "ปกติ"), (FLIP, TEX_F, "คว่ำ"))):
            u = ease_out((t - t0 - n * 0.3) / 0.3)
            if u <= 0:
                continue
            p_ = once(("tm170", ex.file), lambda: texture_map(ex, 170)).convert("RGBA"); p_.putalpha(int(255 * u))
            im.alpha_composite(p_, (15 + n * 200, 14)); d = ImageDraw.Draw(im, "RGBA")
            d.text((100 + n * 200, 204), f"{lab} {v:.2f}", font=fnt(18, True), fill=a_(BLUE if n else INK, 255 * u), anchor="mm")
    elif name == "flipyes":
        strip_chart(d, t, t0)
    elif name == "pick":
        for n, (txt, col) in enumerate(((f"OpenCV ได้เส้นรอบรูปน็อต (เส้นประ)", INK), ("pick_owl เลือกกรอบ OWLv2 ที่ทับมากสุด", GREEN),
                                         (f"IoU กับเฉลย {IOU_F:.2f}", GREEN), ("ข้ามขั้น 2–6 ทั้งหมด", BLUE))):
            if t - t0 > 0.2 + n * 0.45:
                d.text((20, 40 + n * 46), txt, font=fnt(18, n > 0), fill=col, anchor="lm")
    elif name in ("ev", "col", "anom", "rough"):
        tiles = [("สีของพิกเซล", "col", PINK), ("คราบหมึกเข้ม", "col", ORANGE), ("ความไม่สมมาตร", "anom", YELLOW), ("ความหยาบผิว", "rough", BLUE)]
        order = ["ev", "col", "anom", "rough"]
        for n, (lab, when, col) in enumerate(tiles):
            x0, y0 = 14 + (n % 2) * 192, 10 + (n // 2) * 112
            lit = order.index(name) >= order.index(when)
            now = name == when
            q = ease_out((t - t0 - 0.1 - n * 0.1) / 0.3) if name == "ev" else 1.0
            if q <= 0:
                continue
            d.rounded_rectangle([x0, y0, x0 + 180, y0 + 102], 9, fill=a_(mix(WIN_BG, col, 0.28 if lit else 0.08), 255 * q),
                                outline=a_(col if now else (70, 72, 78), 255 * q), width=2 if now else 1)
            th = {"สีของพิกเซล": once("t_col", lambda: tint(STAIN.photo(78), COLOUR, PINK, 0.9)),
                  "คราบหมึกเข้ม": once("t_ink", lambda: tint(STAIN.photo(78), INKM > 0, ORANGE, 1.0)),
                  "ความไม่สมมาตร": once("t_an", lambda: heat(STAIN.photo(78), ANOM, float(np.percentile(ANOM[ANOM > 0], 99.5)))),
                  "ความหยาบผิว": once("t_ro", lambda: texture_map(STAIN, 78))}[lab]
            if lit:
                im.paste(th, (x0 + 51 - 39, y0 + 6))
            d = ImageDraw.Draw(im, "RGBA")
            txt = lab.replace("ความ", "ความ\n") if lit else lab          # two lines next to the thumbnail
            d.multiline_text((x0 + 132, y0 + 51) if lit else (x0 + 90, y0 + 51), txt, font=fnt(14, True),
                             fill=a_(INK if lit else MUTED, 255 * q), anchor="mm", align="center")
    elif name in ("sort", "check"):
        cur = check_row(t) if name == "check" else -1
        for n, (g, need, v) in enumerate(VERDICT[:SHOW_N]):
            if name == "sort" and t - t0 < 0.3 + n * 0.12:
                continue
            y = 22 + n * 37
            hl = n == cur
            if hl:
                d.rounded_rectangle([6, y - 16, AW - 6, y + 16], 6, fill=mix(WIN_BG, YELLOW, 0.18))
            d.text((14, y), SHORT(g["label"]), font=mono(13), fill=INK, anchor="lm")
            bx0, bx1 = 118, 238
            d.rectangle([bx0, y - 5, bx1, y + 5], fill=(52, 55, 61))
            d.rectangle([bx0, y - 5, bx0 + (bx1 - bx0) * min(1.0, g["score"] / 0.6), y + 5], fill=(200, 204, 212))
            if need:
                tx = bx0 + (bx1 - bx0) * need / 0.6
                d.line([(tx, y - 10), (tx, y + 10)], fill=WHITE, width=2)
            d.text((bx1 + 8, y), f"{g['score']:.3f}", font=fnt(15, True), fill=INK, anchor="lm")
            if name == "check" and n < cur:
                tv, tc = V_TXT[v]
                d.text((AW - 12, y), tv, font=fnt(15, True), fill=tc, anchor="rm")
        if name == "check" and cur >= SHOW_N:
            d.text((AW / 2, AH - 14), f"... อีก {len(VERDICT) - SHOW_N} กรอบต่ำกว่าเกณฑ์ทั้งหมด", font=fnt(14), fill=MUTED, anchor="mm")
        else:
            d.text((AW / 2, AH - 14), "เส้นขาว = เกณฑ์ของแบบนั้น", font=fnt(14), fill=MUTED, anchor="mm")
    elif name == "prt":
        crop = once("pcrop", lambda: Image.fromarray(PRINT.img[int(REG_P[1]):int(REG_P[3]), int(REG_P[0]):int(REG_P[2])]))
        cw = 360; ch_ = int(crop.height * cw / crop.width)
        if ch_ > 150:
            ch_ = 150; cw = int(crop.width * ch_ / crop.height)
        im.paste(crop.resize((cw, ch_), Image.LANCZOS), ((AW - cw) // 2, 14))
        d = ImageDraw.Draw(im, "RGBA")
        d.text((AW / 2, 14 + ch_ + 26), "OWLv2 หาตัวพิมพ์ได้ไม่แม่น", font=fnt(17, True), fill=INK, anchor="mm")
        d.text((AW / 2, 14 + ch_ + 52), "จึงให้ OpenCV ตัดสินว่ามีตัวพิมพ์ไหม", font=fnt(16), fill=CYAN, anchor="mm")
    elif name == "white":
        rows = [("ภาพนี้", WHITE_FRAC * 100, CYAN), ("เกณฑ์", PW * 100, WHITE), ("ภาพที่ไม่มีตัวพิมพ์ (สูงสุด)", 0.28, MUTED)]
        vmax = WHITE_FRAC * 100 * 1.05
        d.text((20, 26), "% พิกเซลขาวบนเปลือก", font=fnt(16), fill=MUTED, anchor="lm")
        for n, (lab, v, col) in enumerate(rows):
            y = 66 + n * 52
            q = ease_out((t - t0 - 0.1 - n * 0.2) / 0.5)
            d.text((20, y), lab, font=fnt(15, True), fill=col, anchor="lm")
            d.rectangle([20, y + 14, 20 + max(3, (AW - 110) * v / vmax * q), y + 28], fill=col)
            d.text((28 + max(3, (AW - 110) * v / vmax * q), y + 21), f"{v * min(1.0, q):.2f}%", font=fnt(15, True), fill=col, anchor="lm")
    elif name == "pickp":
        for n, (txt, col) in enumerate((("OpenCV รวมตัวอักษรเป็นกลุ่ม (เส้นประฟ้า)", INK), ("เลือกกรอบ OWLv2 ที่ทับกลุ่มนี้มากสุด", GREEN),
                                         (f"IoU กับเฉลย {IOU_P:.2f}", GREEN))):
            if t - t0 > 0.2 + n * 0.45:
                d.text((20, 40 + n * 46), txt, font=fnt(17, n > 0), fill=col, anchor="lm")
    elif name == "stain":
        gauge(d, t, t0, TOP_C["score"], NEED_C, NEED_C * 1.3, "คะแนนกรอบสีเปื้อนสูงสุด", RED, fmt="{:.3f}")
        d.text((20, 160), "ไม่มีกรอบสีเปื้อนผ่านเกณฑ์", font=fnt(17, True), fill=RED, anchor="lm")
    elif name == "blob":
        n_px = int(STAIN_M.sum())
        d.text((20, 40), f"ก้อนคราบ {n_px:,} พิกเซล", font=fnt(22, True), fill=PINK, anchor="lm")
        d.text((20, 80), f"(ที่ภาพ 512 px · ขั้นต่ำ {ns['STAIN_MIN_PX']})", font=fnt(15), fill=MUTED, anchor="lm")
        d.text((20, 130), "สีต่างจากขาอื่นทุกมุม 90°", font=fnt(17), fill=INK, anchor="lm")
        d.text((20, 160), "หรือหมึกเข้มกว่าขาอื่นทุกมุม", font=fnt(17), fill=INK, anchor="lm")
    elif name == "okscore":
        tot = len(STAIN.ds); ok = len(OK_S)
        q = ease_out((t - t0 - 0.2) / 0.6)
        d.text((20, 36), f"{tot} กรอบ", font=fnt(20, True), fill=MUTED, anchor="lm")
        d.rectangle([20, 62, AW - 20, 82], fill=(52, 55, 61))
        d.rectangle([20, 62, 20 + (AW - 40) * (1 - (1 - ok / tot) * q), 82], fill=WHITE)
        d.text((20, 112), f"เหลือ {ok} กรอบที่คะแนนถึง {SMS}", font=fnt(19, True), fill=INK, anchor="lm")
        d.text((20, 150), "ขั้นแรก: ตัดกรอบคะแนนต่ำมากทิ้ง", font=fnt(16), fill=MUTED, anchor="lm")
        d.text((20, 178), "ขั้นสอง: เลือกกรอบที่ทับก้อนคราบมากสุด", font=fnt(16), fill=MUTED, anchor="lm")
    elif name == "best":
        gauge(d, t, t0, IOU_SB, ns["STAIN_PICK_IOU"], 1.0, "IoU กับก้อนคราบ", GREEN)
        d.text((20, 160), f"กรอบ OWLv2 คะแนน {PICK_S['score']:.3f}", font=fnt(17, True), fill=GREEN, anchor="lm")
        d.text((20, 190), "ติดป้ายสีเปื้อน พิกัดเดิมของ OWLv2", font=fnt(16), fill=MUTED, anchor="lm")
    elif name == "why":
        d.text((20, 40), "คะแนนต่ำกว่าเกณฑ์ แต่ตาเห็นชัด", font=fnt(18, True), fill=INK, anchor="lm")
        d.text((20, 80), f"กู้กลับมาได้ · IoU กับเฉลย {IOU_S:.2f}", font=fnt(18, True), fill=GREEN, anchor="lm")
        d.text((20, 130), "ใช้เฉพาะเมื่อไม่มีกรอบสีเปื้อนผ่านเลย", font=fnt(16), fill=MUTED, anchor="lm")
    elif name == "bottle":
        for n, (txt, col) in enumerate((("ขวดมองจากด้านบนเป็นวงซ้อนกัน", INK), ("ขวดดีทุกมุมรอบวงเหมือนกัน", MUTED),
                                         ("มุมที่ต่างจากมุมอื่น = ตำหนิ", ORANGE))):
            if t - t0 > 0.2 + n * 0.3:
                d.text((20, 40 + n * 46), txt, font=fnt(18, n == 2), fill=col, anchor="lm")
    elif name == "polar":
        for n, (txt, col) in enumerate((("หมุนเส้นรอบขวด 360°", INK), ("แต่ละมุมกลายเป็นหนึ่งคอลัมน์", INK),
                                         ("วงกลมกลายเป็นเส้นตรง", YELLOW), ("ขอบปากเทียบกันได้ทุกมุม", MUTED))):
            if t - t0 > 0.2 + n * 0.5:
                d.text((20, 36 + n * 44), txt, font=fnt(18, n == 2), fill=col, anchor="lm")
    elif name == "chip":
        curve_chart(d, t, t0)
    elif name == "shoulder":
        for n, (txt, col) in enumerate((("เส้นสว่างแคบพาดข้ามไหล่ขวด", YELLOW), ("ไหล่ขวดดีไม่มีเส้นแบบนี้", MUTED),
                                         (f"ยืนยันกรอบปนเปื้อน · IoU {IOU_SH:.2f}", GREEN), ("(ภาพจากชุดหมุน)", MUTED))):
            if t - t0 > 0.2 + n * 0.35:
                d.text((20, 40 + n * 44), txt, font=fnt(17, n in (0, 2)), fill=col, anchor="lm")
    elif name in ("cover", "ref", "cpick", "keep"):
        rows = [("กรอบที่ผ่านมา", ORANGE, f"IoU เฉลย {IOU_K:.2f}", "cover"),
                (f"ขยาย ×{kx} เป็นกรอบอ้างอิง", WHITE, "ไม่ส่งกรอบนี้", "ref"),
                ("กรอบ OWLv2 ที่ตรงอ้างอิงสุด", GREEN, f"IoU อ้างอิง {IOU_FR:.2f}", "cpick"),
                ("ส่งกรอบ OWLv2 พิกัดเดิม", GREEN, f"IoU เฉลย {IOU_FIN:.2f}", "keep")]
        order = ["cover", "ref", "cpick", "keep"]
        for n, (txt, col, val, when) in enumerate(rows):
            if order.index(name) < order.index(when):
                continue
            y = 34 + n * 52
            d.text((20, y), txt, font=fnt(17, True), fill=col, anchor="lm")
            d.text((20, y + 22), val, font=fnt(15), fill=MUTED, anchor="lm")
            if when == "ref":
                dashed(d, [AW - 50, y - 10, AW - 20, y + 20], WHITE, 2, 5)
            else:
                d.rectangle([AW - 50, y - 10, AW - 20, y + 20], outline=col, width=3)
    return im


def gauge(d, t, t0, val, thr, vmax, lab, col, fmt="{:.2f}"):
    q = back_out((t - t0 - 0.1) / 0.6)
    d.text((20, 40), lab, font=fnt(16), fill=MUTED, anchor="lm")
    gx0, gx1, gy = 20, AW - 20, 76
    d.rounded_rectangle([gx0, gy, gx1, gy + 18], 5, fill=(52, 55, 61))
    d.rounded_rectangle([gx0, gy, gx0 + max(8, (gx1 - gx0) * min(1.02, val / vmax * q)), gy + 18], 5, fill=col)
    tx = gx0 + (gx1 - gx0) * thr / vmax
    d.line([(tx, gy - 10), (tx, gy + 28)], fill=WHITE, width=3)
    d.text((tx, gy + 42), f"เกณฑ์ {fmt.format(thr)}", font=fnt(14, True), fill=WHITE, anchor="mm")
    d.text((gx0, gy + 42), fmt.format(val * min(1.0, max(0.0, q))), font=fnt(20, True), fill=col, anchor="lm")


def strip_chart(d, t, t0, w=None, h=None, k=1.0):
    """every nut in the training set on one roughness axis; the threshold splits flipped from upright (w x h, fonts x k)"""
    w, h = w or AW, h or AH
    x0, x1, y = 24 * k, w - 24 * k, h * 0.53
    lo, hi = 1.5, 7.5
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    d.line([(x0, y), (x1, y)], fill=(90, 94, 102), width=2)
    for v in (2, 3, 4, 5, 6, 7):
        d.text((X(v), y + h * 0.22), str(v), font=fnt(int(13 * k)), fill=MUTED, anchor="mm")
    rng = np.random.default_rng(3)
    jit = rng.uniform(-h * 0.12, h * 0.12, len(TEX))
    r = 4 * k
    for n, ((v, fl), j) in enumerate(zip(TEX, jit)):
        if t - t0 < 0.1 + n * 0.012:
            continue
        col = BLUE if fl else (200, 204, 212)
        d.ellipse([X(v) - r, y + j - r, X(v) + r, y + j + r], fill=col)
    tx = X(FT)
    d.line([(tx, y - h * 0.18), (tx, y + h * 0.17)], fill=WHITE, width=3)
    d.text((tx, y - h * 0.23), f"เกณฑ์ {FT}", font=fnt(int(14 * k), True), fill=WHITE, anchor="mm")
    d.text((X(2.6), h * 0.1), f"คว่ำ {N_FLIP} ตัว", font=fnt(int(16 * k), True), fill=BLUE, anchor="mm")
    d.text((X(5.7), h * 0.1), f"ปกติ {N_NUT - N_FLIP} ตัว", font=fnt(int(16 * k), True), fill=INK, anchor="mm")
    if t - t0 > 1.0:
        xv = X(TEX_F)
        d.ellipse([xv - 2.2 * r, y - 2.2 * r, xv + 2.2 * r, y + 2.2 * r], outline=YELLOW, width=3)
        d.text((w / 2, h - 22 * k), "แยกขาดจากกัน · OpenCV ได้ F1 1.00 (12/12)", font=fnt(int(15 * k), True), fill=GREEN, anchor="mm")


def curve_chart(d, t, t0, w=None, h=None, k=1.0):
    """G_theta z-score round the lip: one peak where the chip is (w x h, fonts x k)"""
    w, h = w or AW, h or AH
    x0, x1, y0, y1 = 36 * k, w - 14, 18 * k, h - 40 * k
    zmax = max(float(EZC.max()) * 1.1, 14)
    X = lambda i: x0 + i / 720 * (x1 - x0)
    Y = lambda z: y1 - (max(z, -2) + 2) / (zmax + 2) * (y1 - y0)
    for z in (0, 5, 10):
        d.line([(x0, Y(z)), (x1, Y(z))], fill=(55, 58, 64), width=1)
        d.text((x0 - 6, Y(z)), str(z), font=fnt(int(12 * k)), fill=MUTED, anchor="rm")
    u = ease_out((t - t0) / 1.0)
    n = int(720 * u)
    pts = [(X(i), Y(float(EZC[i]))) for i in range(0, max(2, n), 2)]
    if len(pts) > 1:
        d.line(pts, fill=ORANGE, width=2 if k < 1.3 else 3)
    thr = ns["LIP_EDGE_STRONG"]
    d.line([(x0, Y(thr)), (x1, Y(thr))], fill=WHITE, width=2)
    d.text((x0 + 6, Y(thr) - 10 * k), f"เกณฑ์ {thr}", font=fnt(int(13 * k), True), fill=WHITE, anchor="lm")
    if u >= 1:
        kk = int(np.argmax(EZC))
        d.ellipse([X(kk) - 7 * k, Y(EZ) - 7 * k, X(kk) + 7 * k, Y(EZ) + 7 * k], outline=RED, width=3)
        d.text((X(kk) + (12 if kk < 500 else -12) * k, Y(EZ)), f"{EZ:.1f}", font=fnt(int(16 * k), True), fill=RED, anchor="lm" if kk < 500 else "rm")
    d.text(((x0 + x1) / 2, h - 14 * k), "มุมรอบปากขวด 0–360°", font=fnt(int(13 * k)), fill=MUTED, anchor="mm")


# ---- full screen: the beats with the most to see cover the speaker ------------------------------------------------------------
FULL = {"tex", "flipyes", "col", "anom", "rough", "check", "okscore", "best", "polar", "chip"}
FBG = (17, 19, 23)
FADE = 0.3


def panel(lay, x0, y0, x1, y1, title=None, col=None):
    """a dark card with an optional title strip, drawn straight on the full-screen layer"""
    d = ImageDraw.Draw(lay, "RGBA")
    d.rounded_rectangle([x0, y0, x1, y1], 12, fill=WIN_BG + (255,), outline=(col or (62, 65, 72)) + (255,), width=2 if col else 1)
    if title:
        d.text((x0 + 16, y0 + 22), title, font=fnt(18, True), fill=col or INK, anchor="lm")
    return d


def full_header(lay, name):
    d = ImageDraw.Draw(lay, "RGBA")
    cur = STEP_OF[name]
    x = 34
    for i, s_ in enumerate(STEPS):
        lab = f"{i + 1} {s_}"
        f = fnt(15, i == cur)
        wd = d.textlength(lab, font=f) + 24
        col = STEP_COL[i]
        if i == cur:
            d.rounded_rectangle([x, 16, x + wd, 44], 14, fill=col + (255,))
            d.text((x + 12, 30), lab, font=f, fill=DARK, anchor="lm")
        else:
            d.rounded_rectangle([x, 16, x + wd, 44], 14, outline=(mix(WIN_BG, col, 0.6) if i < cur else (70, 74, 82)) + (255,), width=1)
            d.text((x + 12, 30), lab, font=f, fill=(190, 194, 202) if i < cur else (110, 116, 126), anchor="lm")
        x += wd + 8
    d.text((34, 76), LEFT_TXT[name][0], font=fnt(26, True), fill=INK, anchor="lm")


def paste_photo(lay, img, x, y, alpha=1.0):
    p_ = img.convert("RGBA")
    if alpha < 1:
        p_.putalpha(int(255 * alpha))
    lay.alpha_composite(p_, (int(x), int(y)))


def full(name, t, t0):
    """the full-screen picture for a beat (opaque)"""
    lay = Image.new("RGBA", (W, H), FBG + (255,))
    full_header(lay, name)
    if name in ("tex", "flipyes"):
        for n, (ex, v, lab, col) in enumerate(((NORMAL, TEX_N, "ปกติ", INK), (FLIP, TEX_F, "คว่ำ", BLUE))):
            x = 34 + n * 330
            panel(lay, x, 100, x + 314, 470)
            ph = once(("photo300", ex.file), lambda: ex.photo(290))
            tm = once(("tm290", ex.file), lambda: texture_map(ex, 290))
            u = ease_out((t - B["tex"] - 0.2 - n * 0.3) / 0.8)
            paste_photo(lay, ph, x + 12, 112)
            if u > 0:
                paste_photo(lay, tm.crop((0, 0, max(1, int(290 * u)), 290)), x + 12, 112)
            d = ImageDraw.Draw(lay, "RGBA")
            d.text((x + 157, 432), f"{lab}  {v:.2f}" if u >= 1 else lab, font=fnt(28, True), fill=col, anchor="mm")
            if name == "flipyes" and n == 1:
                stamp(d, x + 157, 257, "คว่ำ", BLUE, t, t0 + 0.3)
        d = ImageDraw.Draw(lay, "RGBA")
        d.text((34, 500), "สว่าง = ภาพต่างจากภาพเบลอมาก = ผิวหยาบ  ·  ด้านหลังของน็อตเรียบกว่า", font=fnt(18), fill=MUTED, anchor="lm")
        x0 = 700
        if name == "tex":
            panel(lay, x0, 100, 1246, 470, "วัดอย่างไร", YELLOW)
            for n, (txt, col) in enumerate((("ปรับขนาดน็อตให้กว้าง 600 px ก่อน", INK), ("ลบภาพเบลอออก เหลือแต่รายละเอียดผิว", INK),
                                             ("เฉลี่ยเฉพาะในตัวน็อต (หดขอบ 25 px)", INK), (f"น้อยกว่า {FT} = คว่ำ", BLUE))):
                if t - t0 > 0.3 + n * 0.4:
                    d.text((x0 + 24, 160 + n * 64), txt, font=fnt(22, n == 3), fill=col, anchor="lm")
        else:
            panel(lay, x0, 100, 1246, 470, "น็อตทุกตัวในชุดฝึก", YELLOW)
            img = Image.new("RGBA", (530, 320), WIN_BG + (255,))
            strip_chart(ImageDraw.Draw(img, "RGBA"), t, t0, 530, 320, 1.5)
            lay.alpha_composite(img, (x0 + 8, 140))
    elif name in ("col", "anom", "rough"):
        order = ["col", "anom", "rough"]
        tiles = [("ภาพจริง", None, INK, "ev", once(("photo228", STAIN.file), lambda: STAIN.photo(228)), ""),
                 ("สีของพิกเซล", "col", PINK, "col", once("f_col", lambda: tint(STAIN.photo(228), COLOUR, PINK, 0.9)), f"S เกิน 90 = มีสี · ตัวนี้แค่ {int((COLOUR > 0).sum()):,} px"),
                 ("คราบหมึกเข้ม", "col", ORANGE, "col", once("f_ink", lambda: tint(STAIN.photo(228), INKM > 0, ORANGE, 1.0)),
                  f"มืดกว่าขาอื่นทุกมุม · {int(INKM.sum()):,} px"),
                 ("ความไม่สมมาตร", "anom", YELLOW, "anom", once("f_an", lambda: heat(STAIN.photo(228), ANOM, float(np.percentile(ANOM[ANOM > 0], 99.5)))),
                  "หมุน 90° แล้วต่างจากตัวเอง"),
                 ("ความหยาบผิว", "rough", BLUE, "rough", once("f_ro", lambda: texture_map(STAIN, 228)), "ต่างจากภาพเบลอมาก")]
        for n, (lab, when, col, _, im_, note) in enumerate(tiles):
            x = 34 + n * 244
            lit = when is None or order.index(name) >= order.index(when)
            now = when == name
            q = 1.0 if when is None or not now else ease_out((t - t0 - 0.1) / 0.4)
            panel(lay, x, 110, x + 236, 470, None, col if now else None)
            if lit:
                paste_photo(lay, im_, x + 4, 114, q if now else 1.0)
            d = ImageDraw.Draw(lay, "RGBA")
            if not lit:
                d.rectangle([x + 4, 114, x + 232, 342], fill=(38, 40, 46))
            d.text((x + 118, 380), lab, font=fnt(22, True), fill=col if lit else (110, 116, 126), anchor="mm")
            if lit and note:
                d.text((x + 118, 418), note, font=fnt(15), fill=MUTED, anchor="mm")
        d = ImageDraw.Draw(lay, "RGBA")
        d.text((34, 510), "OpenCV คำนวณแผนที่เหล่านี้ไว้ก่อน แล้วขั้นต่อๆ ไปใช้ตัดสินกรอบของ OWLv2", font=fnt(18), fill=MUTED, anchor="lm")
    elif name == "check":
        panel(lay, 34, 100, 514, 580)
        big = once(("dim470", SORT.file), lambda: Image.blend(SORT.photo(466), Image.new("RGB", (466, 466), (0, 0, 0)), 0.3))
        paste_photo(lay, big, 41, 107)
        d = ImageDraw.Draw(lay, "RGBA")
        cur = int((t - t0 - 0.1) / 0.45)
        rows = VERDICT[:7]
        kk = 466 / SORT.w
        for n, (g, need, v) in enumerate(rows):
            b = [41 + g["box"][0] * kk, 107 + g["box"][1] * kk, 41 + g["box"][2] * kk, 107 + g["box"][3] * kk]
            if n < cur and v == "keep":
                d.rectangle(b, outline=GREEN, width=4)
            elif n == cur:
                d.rectangle(b, outline=YELLOW, width=4)
        panel(lay, 534, 100, 1246, 580, "เรียงจากคะแนนมากไปน้อย แล้วตรวจทีละกรอบ", YELLOW)
        for n, (g, need, v) in enumerate(rows):
            y = 160 + n * 56
            if n == cur:
                d.rounded_rectangle([544, y - 22, 1236, y + 22], 8, fill=mix(WIN_BG, YELLOW, 0.2) + (255,))
            d.text((560, y), f"{n + 1}", font=fnt(20, True), fill=MUTED, anchor="lm")
            d.text((596, y), SHORT(g["label"]), font=mono(20), fill=INK, anchor="lm")
            bx0, bx1 = 760, 980
            d.rectangle([bx0, y - 7, bx1, y + 7], fill=(52, 55, 61))
            d.rectangle([bx0, y - 7, bx0 + (bx1 - bx0) * min(1.0, g["score"] / 0.6), y + 7], fill=(200, 204, 212))
            if need:
                tx = bx0 + (bx1 - bx0) * need / 0.6
                d.line([(tx, y - 14), (tx, y + 14)], fill=WHITE, width=3)
            d.text((bx1 + 12, y), f"{g['score']:.3f}", font=fnt(20, True), fill=INK, anchor="lm")
            if n < cur:
                tv, tc = V_TXT[v]
                d.text((1226, y), tv, font=fnt(20, True), fill=tc, anchor="rm")
                if v == "keep":
                    tick(d, 1226 - d.textlength(tv, font=fnt(20, True)) - 34, y - 13, 24, GREEN)
        d.text((560, 560), f"เส้นขาว = เกณฑ์ของแบบนั้น · อีก {len(VERDICT) - len(rows)} กรอบต่ำกว่าเกณฑ์", font=fnt(16), fill=MUTED, anchor="lm")
    elif name in ("okscore", "best"):
        panel(lay, 34, 100, 514, 580)
        ph = once(("dim466", STAIN.file), lambda: Image.blend(STAIN.photo(466), Image.new("RGB", (466, 466), (0, 0, 0)), 0.35))
        paste_photo(lay, ph, 41, 107)
        d = ImageDraw.Draw(lay, "RGBA")
        kk = 466 / STAIN.w
        S_ = lambda b: [41 + b[0] * kk, 107 + b[1] * kk, 41 + b[2] * kk, 107 + b[3] * kk]
        dashed(d, S_(SB), PINK, 3)
        tb = t - B["okscore"]
        for n, g in enumerate(sorted(STAIN.ds, key=lambda g: -g["score"])):
            ok = g["score"] >= SMS
            if tb > 0.1 + n * 0.02 and (name == "okscore" or ok):
                cut = tb > 0.7 and not ok                  # once the second bar is up, the boxes under the threshold go dim
                d.rectangle(S_(g["box"]), outline=(70, 72, 80) if cut else (225, 228, 233), width=1)
        if name == "best":
            pop_box(d, S_(PICK_S["box"]), t, t0 + 0.2, GREEN, 5)
        panel(lay, 534, 100, 1246, 580, "คัดก่อน แล้วค่อยเลือก", CYAN)
        tot, ok = len(STAIN.ds), len(OK_S)
        rows = [(f"OWLv2 เสนอ {tot} กรอบ", tot, (120, 126, 136), "okscore"), (f"คะแนนถึง {SMS}: เหลือ {ok} กรอบ", ok, WHITE, "okscore"),
                (f"ทับก้อนคราบมากสุด: 1 กรอบ · IoU {IOU_SB:.2f}", 1, GREEN, "best")]
        for n, (txt, v, col, when) in enumerate(rows):
            if when == "best" and name != "best":
                continue
            st = B[when] + (0.2 + n * 0.5 if when == "okscore" else 0.2)
            q = ease_out((t - st) / 0.5)
            if q <= 0:
                continue
            y = 170 + n * 110
            d.text((556, y), txt, font=fnt(24, True), fill=col, anchor="lm")
            wbar = (1246 - 20 - 556) * v / tot
            d.rounded_rectangle([556, y + 26, 556 + max(10, wbar * q), y + 52], 6, fill=col)
        if name == "best":
            d.text((556, 520), f"เกณฑ์ IoU {ns['STAIN_PICK_IOU']} · ติดป้ายสีเปื้อน พิกัดเป็นของ OWLv2", font=fnt(18), fill=MUTED, anchor="lm")
        else:
            d.text((556, 520), "เส้นประชมพู = ก้อนคราบจาก OpenCV · กรอบจาง = คะแนนไม่ถึง", font=fnt(18), fill=PINK, anchor="lm")
    elif name in ("polar", "chip"):
        panel(lay, 34, 100, 414, 480)
        ph = 364
        small = once(("photo364", CHIP.file), lambda: CHIP.photo(ph))
        paste_photo(lay, small, 42, 108)
        d = ImageDraw.Draw(lay, "RGBA")
        k = ph / CHIP.w / s_c
        cxp, cyp = 42 + C_C[0] * k, 108 + C_C[1] * k
        rr = R_C * k
        u = ease_out((t - B["polar"] - 0.2) / 2.4)
        for r_ in ns["LIP_R_BAND"]:
            q_ = r_ * 2 * R_C * k
            d.ellipse([cxp - q_, cyp - q_, cxp + q_, cyp + q_], outline=(255, 255, 255, 150), width=2)
        if name == "polar":
            ang = 2 * math.pi * u
            d.line([(cxp, cyp), (cxp + rr * math.cos(ang), cyp + rr * math.sin(ang))], fill=YELLOW, width=4)
        sw, shh = 812, 240
        panel(lay, 434, 100, 1246, 360)
        strip = once("strip_big", lambda: Image.fromarray(np.ascontiguousarray(np.transpose(POLAR_RGB, (1, 0, 2)))).resize((sw - 20, shh - 20), Image.LANCZOS))
        uu = u if name == "polar" else 1.0
        paste_photo(lay, strip.crop((0, 0, max(1, int((sw - 20) * uu)), shh - 20)), 444, 110)
        d = ImageDraw.Draw(lay, "RGBA")
        ky = (shh - 20) / R_C
        for r_ in ns["LIP_R_BAND"]:
            y = 110 + r_ * 2 * R_C * ky
            d.line([(444, y), (444 + (sw - 20) * uu, y)], fill=(255, 255, 255, 150), width=1)
        d.text((444, 350), "0°", font=fnt(15), fill=MUTED, anchor="lm")
        d.text((1236, 350), "360°", font=fnt(15), fill=MUTED, anchor="rm")
        d.text((840, 350), "มุมรอบขวด (แต่ละมุม = หนึ่งคอลัมน์ · ขอบปากกลายเป็นเส้นตรง)", font=fnt(15), fill=MUTED, anchor="mm")
        if name == "chip":
            a0, a1 = SEC_SPAN
            if a1 < a0:
                a1 += 360
            q = ease_out((t - t0 - 0.1) / 0.4)
            X = lambda a: 444 + (a % 360) / 360 * (sw - 20)
            if a1 <= 360:
                d.rectangle([X(a0), 110, X(a1), 110 + shh - 20], outline=a_(RED, 255 * q), width=4)
            else:
                d.rectangle([X(a0), 110, 1236, 110 + shh - 20], outline=a_(RED, 255 * q), width=4)
                d.rectangle([444, 110, X(a1 - 360), 110 + shh - 20], outline=a_(RED, 255 * q), width=4)
            th0, th1 = math.radians(a0), math.radians(a1)
            pts = [(cxp, cyp)] + [(cxp + rr * 0.62 * math.cos(th0 + (th1 - th0) * i / 20), cyp + rr * 0.62 * math.sin(th0 + (th1 - th0) * i / 20)) for i in range(21)]
            sec = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(sec).polygon(pts, fill=a_(RED, 90 * q), outline=a_(RED, 255 * q))
            lay.alpha_composite(sec)
            d = ImageDraw.Draw(lay, "RGBA")
            if t - t0 > 0.7:
                kk = ph / CHIP.w; b = CHIP.out[0]["box"]
                d.rectangle([42 + b[0] * kk, 108 + b[1] * kk, 42 + b[2] * kk, 108 + b[3] * kk], outline=GREEN, width=4)
            panel(lay, 434, 372, 1246, 580)
            img = Image.new("RGBA", (800, 200), WIN_BG + (255,))
            curve_chart(ImageDraw.Draw(img, "RGBA"), t, t0, 800, 200, 1.3)
            lay.alpha_composite(img, (440, 376))
        else:
            for n, txt in enumerate(("หมุนเส้นรอบขวด 360°", "วงกลมกลายเป็นเส้นตรง เทียบได้ทุกมุม")):
                if t - t0 > 0.4 + n * 0.8:
                    d.text((444 + 10, 410 + n * 44), txt, font=fnt(24, n == 1), fill=YELLOW if n else INK, anchor="lm")
        d.text((34, 510), f"ขอบปากขวดดีเหมือนกันทุกมุม · มุมที่ต่างชัด = รอยบิ่น", font=fnt(18), fill=MUTED, anchor="lm")
    lay.putalpha(255)                                      # translucent marks were blended in place; keep the screen opaque
    return lay


# ---- frame ---------------------------------------------------------------------------------------------------------------------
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


def place(lay, chrome, rect, u_):
    tile, pad = chrome
    lift = int(16 * (1 - u_))
    if u_ < 1:
        tile = tile.copy(); tile.putalpha(tile.getchannel("A").point(lambda v: int(v * u_)))
    lay.alpha_composite(tile, (rect[0] - pad, rect[1] - pad + lift))
    return lift


def slide(name, t, t0):
    """this beat's picture, pushed in from the right over the last one when the picture changes"""
    names = [n_ for n_, _ in SEQ]
    i_ = names.index(name)
    cur = v_left(name, t, t0)
    if i_ > 0 and t - t0 < SLIDE and LEFT_KIND(names[i_ - 1]) != LEFT_KIND(name):
        pn, pt0 = SEQ[i_ - 1]
        old = v_left(pn, t0, pt0)
        e = ease_out((t - t0) / SLIDE)
        both = Image.new("RGBA", (PS, PS), WIN_BG + (255,))
        both.paste(old, (int(-PS * e), 0)); both.paste(cur, (int(PS * (1 - e)), 0))
        return both
    return cur


def LEFT_KIND(n_):
    """beats that show the same picture do not slide between them"""
    pics = {"flipnut": ("intro", "flipq", "owlno", "tex", "flipyes", "pick"), "ev": ("ev", "col", "anom", "rough"), "sort": ("sort", "check"),
            "print": ("prt", "white", "pickp"), "stain": ("stain", "blob", "okscore", "best", "why"), "bottle": ("bottle",),
            "polar": ("polar", "chip"), "shoulder": ("shoulder",), "cover": ("cover", "ref", "cpick", "keep")}
    return next(k for k, v in pics.items() if n_ in v)


def footer(lay, t, name, t0, lift, col):
    _, big, lab = LEFT_TXT[name]
    u = min(1.0, (t - t0) * FPS / 3)
    if u <= 0:
        return
    d = ImageDraw.Draw(lay, "RGBA")
    al = int(255 * u)
    fy = LC[1] + PS + lift
    fx = LC[0] + 14
    q = ease_out((t - t0 - 0.05) / 0.6)
    shown = big
    try:
        v = float(big.rstrip("%").replace(",", "")); dec_ = len(big.rstrip("%").split(".")[1]) if "." in big else 0
        shown = (f"{int(v * q):,}" if "," in big else f"{v * q:.{dec_}f}") + ("%" if big.endswith("%") else "")
    except ValueError:
        pass
    pop_ = 1 + 0.25 * max(0.0, 1 - (t - t0) / 0.25)
    if big:
        d.text((fx, fy + 29), shown, font=fnt(int(34 * pop_), True), fill=a_(col, al), anchor="lm")
    bw_ = d.textlength(big, font=fnt(34, True)) + 14 if big else 0
    f = fnt(17)
    sz = 17
    while d.textlength(lab, font=f) > PS - 28 - bw_ and sz > 12:
        sz -= 1; f = fnt(sz)
    d.text((fx + bw_, fy + 29), lab, font=f, fill=(200, 204, 212, al), anchor="lm")


def overlay(t):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    b = beat(t)
    fl = None                                              # (full-screen layer, how opaque) drawn over the windows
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
    if b is not None and b[0] != "end" and (b[0] not in FULL or (fl and prev)):
        name, t0 = b
        if name in FULL:                                   # windows under the fade-in show the last windowed beat
            name, t0 = prev[0], prev[1]
        col = STEP_COL[STEP_OF[name]]
        u1 = min(1.0, max(0.0, (t - 0.05) * FPS / 4))
        u2 = min(1.0, max(0.0, (t - 0.2) * FPS / 4))
        u3 = min(1.0, max(0.0, (t - 0.35) * FPS / 4))
        if u1 > 0:                                        # left: the picture
            lift = place(lay, CH_L, WL, u1)
            d = ImageDraw.Draw(lay, "RGBA")
            title = LEFT_TXT[name][0]
            ts_ = 18
            while d.textlength(title, font=fnt(ts_, True)) > PS - 110 and ts_ > 13:
                ts_ -= 1
            d.text(((WL[0] + WL[2]) / 2 + 30, WL[1] + 18 + lift), title, font=fnt(ts_, True), fill=(225, 228, 233, int(255 * u1)), anchor="mm")
            pic = slide(name, t, t0)
            if u1 < 1:
                pic = pic.copy(); pic.putalpha(int(255 * u1))
            lay.alpha_composite(pic, (LC[0], LC[1] + lift))
            footer(lay, t, name, t0, lift, col)
        if u2 > 0:
            draw_steps(lay, t, name, u2)
        if u3 > 0:                                        # right bottom: numbers or a chart
            lift = place(lay, CH_A, WA, u3)
            d = ImageDraw.Draw(lay, "RGBA")
            d.text(((WA[0] + WA[2]) / 2 + 30, WA[1] + 18 + lift), AUX_TITLE[name], font=fnt(17, True), fill=(225, 228, 233, int(255 * u3)), anchor="mm")
            names = [n_ for n_, _ in SEQ]
            i_ = names.index(name)
            same = i_ > 0 and AUX_TITLE[names[i_ - 1]] == AUX_TITLE[name] and name not in ("check",)
            view = v_aux(name, t, t0)
            if i_ > 0 and t - t0 < SLIDE and not same:
                pn, pt0 = SEQ[i_ - 1]
                old = v_aux(pn, t0, pt0)
                e = ease_out((t - t0) / SLIDE)
                both = Image.new("RGBA", (AW, AH), WIN_BG + (255,))
                both.paste(old, (int(-AW * e), 0)); both.paste(view, (int(AW * (1 - e)), 0))
                view = both
            if u3 < 1:
                view = view.copy(); view.putalpha(int(255 * u3))
            lay.alpha_composite(view, (WA[0], WA[1] + 36 + lift))
    if fl:
        f_, u = fl
        f_ = f_.copy(); f_.putalpha(int(255 * u))
        lay.alpha_composite(f_)
    subtitle(lay, t)
    return lay


if __name__ == "__main__":
    SNAP = os.environ.get("TALK_SNAP")
    ONLY = os.environ.get("TALK_ONLY")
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
    fr = 0
    while True:
        raw = dec.stdout.read(W * H * 3)
        if len(raw) < W * H * 3:
            break
        t = fr / FPS
        frame = Image.frombytes("RGB", (W, H), raw).convert("RGBA")
        frame.alpha_composite(overlay(t))
        enc.stdin.write(frame.convert("RGB").tobytes())
        if SNAP and fr % FPS == 0:
            frame.convert("RGB").save(f"{SNAP}/t{fr // FPS:02d}.jpg", quality=85)
        fr += 1
    enc.stdin.close(); enc.wait()
    print(f"text layout: {'raqm (Thai shaped)' if LAYOUT == ImageFont.Layout.RAQM else 'basic (Thai marks may overlap)'}")
    print(f"wrote {OUT}: {fr} frames · flip tex {TEX_F:.2f} (normal {TEX_N:.2f}) IoU {IOU_F:.2f} · print white {WHITE_FRAC:.4f} IoU {IOU_P:.2f} "
          f"({PRINT.file}) · stain IoU {IOU_S:.2f} · chip z {EZ:.1f} IoU {IOU_CH:.2f} · shoulder IoU {IOU_SH:.2f} · cover {IOU_K:.2f} -> {IOU_FIN:.2f}")
