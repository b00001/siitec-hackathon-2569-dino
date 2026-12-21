import collections
import time
import cv2
import numpy as np

# ==============================================================================
# DINO Round 2 — PCB Defect Inspector (OWLv2 + OpenCV / Log-Retinex)
# ==============================================================================
# Pipeline (called by organizer's siitec_app.py):
#   1. my_preprocess(image)            -> locates printed card box; passes full frame to OWLv2
#   2. my_filter(image, detections)    -> finds board frame, classifies board type, checks parts
#   3. my_control(found, sensors)      -> majority vote over recent frames -> Arduino light commands
#   4. my_draw(image, found, answers)  -> draws checked part boxes, verdict banner, top-5 OWLv2 scores
#
# Board types & fault light codes:
#   - us_front : 2 ultrasonic grilles      -> missing: red    ("grille")
#   - us_back  : 3 black IC chips          -> missing: blue   ("ic")
#   - ir       : blue trimpot + black LED  -> missing: yellow ("pot_ir")
#   - charger  : micro-USB connector       -> missing: magenta ("usb")
#   - OK       : all parts present         -> green  ("OK")
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. CONFIGURATION & THRESHOLDS
# ------------------------------------------------------------------------------

# Display & part-size filtering
THRESHOLD = {
    "grille": 0.14, "cap": 0.12, "chip": 0.15, "pot": 0.02, "usb": 0.08,
    "usfront": 0.30, "silver": 0.08, "potw": 0.14, "photo": 0.20,
    "socket": 0.20, "cled": 0.25,
}
DEFAULT_THRESHOLD = 0.20
MAX_PART = {
    "grille": 0.30, "cap": 0.30, "silver": 0.30, "chip": 0.12,
    "pot": 0.10, "usb": 0.12, "potw": 0.10, "cled": 0.08,
}

# Reference board grid & layout board-typing
REF_GX, REF_GY, REF_SIZE = 16, 8, (320, 160)
REF_MIN_FRAC = 0.30         # ignore board frames shorter than 30% of card (avoids pin-header lock)
REF_TURN_ASPECT = 1.5       # nearly square boards are also tried rotated 90 deg
REF_TYPE_MARGIN = 0.25      # camera mode: reference overrides OWLv2 type when margin >= this
REF_PIC_MARGIN = 0.40       # pictures mode: reference overrides OWLv2 type when margin >= this
LAYOUT_MARGIN = 0.25        # box-layout cosine template overrides board type when margin >= this

# Camera mode — board type thresholds
CAM_SILVER = 0.20
CAM_USFRONT = 0.30
CAM_GRILLE = 0.10
CAM_CAP = 0.10
CAM_POTW = 0.35
CAM_POT = 0.10
CAM_CHIP2 = 0.20

# Camera mode — ultrasonic front (grille)
CAM_GRILLE2_OK = 0.14
CAM_GRILLE2_SURE = 0.28
CAM_GRILLE2_MIN = 0.08
CAM_CAP_NG = 0.12
CAM_CAP_UNSURE = 0.07
CAM_CAP_SURE = 0.18
CAM_SILVER_PAIR = 0.10
CAM_RING_MIN_AREA = 0.0015
CAM_RING_MIN_PX = 10
CAM_RING_INNER = 0.50
CAM_TEX_RATIO_NG = 0.45
CAM_TEX_SOFT_NG = 0.62
CAM_RAW_TEX_NG = 0.70
CAM_RAW_TEX_SOFT = 0.80
CAM_CAP_MIN_BR = 0.78
CAM_BRIGHT_RATIO_NG = 1.40
CAM_Q30_RATIO_NG = 1.50
CAM_AI_BR_NG = 1.25
CAM_AI_Q30_NG = 1.35
CAM_TWIN_TEX_OK = 0.76
CAM_TWIN_BR_OK = 1.18
CAM_TWIN_Q30_OK = 1.20
CAM_TWIN_MAX_Q30 = 0.70
GRILLE_REF_Z = 0.60
GRILLE_REGION = (4, 3, 5, 7)
GRILLE_TEX_OK = 0.33
GRILLE_TEX_C = (0.25, 0.62, 0.07)
EYE_BRIGHT_NG = 0.92

# Camera mode — ultrasonic back (IC)
CAM_CHIP3_OK = 0.18
IC_END_OK = 0.15
IC_UV = (0.30, 0.70, 0.45, 0.85)
IC_W = (0.12, 0.32)

# Camera mode — IR sensor (Log-Retinex trimpot chroma + cross, IR LED dark + end + pair)
CAM_POT_OK = 0.02
POT_CIRCLE_WIN = (95, 65, 195, 145)   # search window for '+' inside circle on 320x160 IR board
POT_CROSS_WIN = (110, 80, 180, 140)   # chromaticity window on trimpot body
POT_CIRC_ONLY_OK = 0.39               # pure-shape fallback when lamp has <2 active colour channels
POT_FUSED_K = 2.5                    # fused = cross_in_circle - POT_FUSED_K * retinex_chroma
POT_FUSED_OK = -0.03
POT_CIRC_NO_BOX = 0.36                # min '+' inside circle match when no valid small pot box exists
POT_CH_MIN = 0.04                     # ignore degenerate flat/clipped patches with near-zero chroma
POT_IR_ASP = (1.75, 4.5)              # valid IR board length/width ratio (rejects card-border lock)
POT_MAX_W = 0.15                      # max pot box side / board length (real '+' ~0.07 vs bare pads ~0.17)
POT_MAX_AREA = 0.055                  # max pot box area / board area (real '+' ~0.015 vs bare pads ~0.09)
IRLED_DARK_REGION = (14, 2, 16, 7)
IRLED_DARK = -1.2
IRLED_END_NG = 0.20
IRLED_PAIR_S = 0.12
IRLED_PAIR_ZONE = (0.80, 0.50)

# Camera mode — charger (micro-USB)
CAM_USB_OK = 0.08
USB_UV = (0.00, 0.30, 0.28, 0.74)
USB_SHAPE = (0.05, 1.8, 0.30, 0.45)  # (min_score, max_aspect, min_w/L, max_w/L)
USB_MISS_FAKE = (0.08, 1.8, 0.22, 0.17)  # (min_score, max_aspect, min_w/L, min_short/L) -> too large to be bare pad
USB_BOX_LABELS = ("usb", "chip", "socket", "potw")  # OWLv2 labels that can fire on a real silver micro-USB shell

# Pictures mode (20 practice pictures: full-frame, high sharpness)
PIC_SHARP = 420
PIC_SILVER = 0.08
PIC_PHOTO = 0.20
PIC_POTW = 0.35
PIC_SOCKET = 0.20
PIC_GRILLE2_OK = 0.08
PIC_POT_OK = 0.14
PIC_USB_OK = 0.10
PIC_DARK_V = 60
PIC_IC_BLOB = 0.002
PIC_IRLED_OK = 0.013

# Frame steadiness, majority voting & Arduino light codes
VOTE = 5
STEADY_IOU = 0.85
SNAP_GAP = 1.0
NEW_CARD_IOU = 0.50

COLORS = {
    "OK": [0, 255, 0],
    "grille": [255, 0, 0],
    "ic": [0, 0, 255],
    "pot_ir": [255, 255, 0],
    "usb": [255, 0, 255],
}
LIGHTS = {
    "OK":     ["LED R 0", "RGB 0 255 0"],
    "grille": ["LED R 1", "RGB 255 0 0"],
    "ic":     ["LED R 1", "RGB 0 0 255"],
    "pot_ir": ["LED R 1", "RGB 255 255 0"],
    "usb":    ["LED R 1", "RGB 255 0 255"],
}


# ------------------------------------------------------------------------------
# 2. RUNTIME STATE & BOX UTILITIES
# ------------------------------------------------------------------------------

STATE = {
    "kind": "?", "verdict": None, "why": "", "mode": "?",
    "card_box": None, "card_full": True, "last_box": None, "last_t": 0.0,
}
HISTORY = collections.deque(maxlen=VOTE)
DETS_ALL = []
_REF_ARR = None


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def in_card(d):
    x0, y0, x1, y1 = STATE["card_box"] or (0, 0, 1e9, 1e9)
    a, b, c, e = d["box"]
    return x0 <= (a + c) / 2 <= x1 and y0 <= (b + e) / 2 <= y1


def parts_in_card(detections, label):
    """Boxes of `label` inside the card and part-sized, sorted by score, NMS 0.3."""
    x0, y0, x1, y1 = STATE["card_box"] or (0, 0, 1e9, 1e9)
    carea = max(1.0, (x1 - x0) * (y1 - y0))
    out = []
    for d in sorted(detections, key=lambda d: -d["score"]):
        if d["label"] != label or not in_card(d):
            continue
        a, b, c, e = d["box"]
        if (c - a) * (e - b) / carea > MAX_PART.get(label, 1.0):
            continue
        if any(iou(d["box"], k["box"]) > 0.3 for k in out):
            continue
        out.append(d)
    return out


def top(detections, label):
    return max([d["score"] for d in detections if d["label"] == label and in_card(d)] or [0.0])


def nth(boxes, n):
    return boxes[n - 1]["score"] if len(boxes) >= n else 0.0


def mark(boxes, n, part, ok, ng):
    return [dict(d, part=part, ok=ok, ng=ng) for d in boxes[:n]]


def dark_blobs(image):
    """Dark blob areas (share of image), largest first. Used in pictures mode."""
    v = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 2]
    dark = (v < PIC_DARK_V).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    return sorted((s[4] / dark.size for s in st[1:]), reverse=True)


def steady(box):
    """Require card box to be still between consecutive video frames (snapshots pass immediately)."""
    now = time.time()
    last, t = STATE["last_box"], STATE["last_t"]
    STATE["last_box"], STATE["last_t"] = box, now
    if last is None or now - t > SNAP_GAP:
        HISTORY.clear()
        return True
    if iou(box, last) < NEW_CARD_IOU:
        HISTORY.clear()
    return iou(box, last) >= STEADY_IOU


# ------------------------------------------------------------------------------
# 3. CARD DETECTION, LOG-RETINEX COLOR NORMALIZATION & BOARD FRAME GEOMETRY
# ------------------------------------------------------------------------------

def find_card(rgb):
    """Locate the printed card photo (dark region on bright paper/table) using brightest channel."""
    h, w = rgb.shape[:2]
    g = cv2.GaussianBlur(rgb.max(2), (0, 0), 3)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (g < t).astype(np.uint8)
    k = max(3, int(min(h, w) * 0.02)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return {"full": True, "box": (0, 0, w, h)}
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, bw, bh, area = st[i]
    frac = area / (w * h)
    touches = (x <= 2) + (y <= 2) + (x + bw >= w - 2) + (y + bh >= h - 2)
    spans = bw >= 0.92 * w and bh >= 0.92 * h
    if frac > 0.6 or touches >= 3 or frac < 0.04 or spans:
        return {"full": True, "box": (0, 0, w, h)}
    m = int(0.04 * max(bw, bh))
    return {"full": False, "box": (max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m))}


def _ch_weights(rgb):
    """Per-channel SNR weights so dead channels under monochromatic lamps do not amplify noise."""
    p90 = np.percentile(rgb.reshape(-1, 3), 90, axis=0).astype(np.float32)
    w = np.clip((p90 - 18.0) / 42.0, 0.0, 1.0)
    if w.sum() < 0.05:
        w = np.ones(3, np.float32)
    return w / w.sum()


def _retinex_refl(rgb, sigma=25.0):
    """Log-Retinex reflectance: divides out both coloured lamp tint and uneven lighting gradients."""
    h, w_img = rgb.shape[:2]
    f = np.log(rgb.astype(np.float32) + 12.0)
    if sigma > 8.0 and min(h, w_img) >= 64:
        ds = min(8.0, sigma / 4.0)
        sw, sh = max(8, int(round(w_img / ds))), max(8, int(round(h / ds)))
        bg = cv2.resize(
            cv2.GaussianBlur(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA), (0, 0), sigma / ds),
            (w_img, h), interpolation=cv2.INTER_LINEAR,
        )
    else:
        bg = cv2.GaussianBlur(f, (0, 0), sigma)
    return f - bg, _ch_weights(rgb)


def _retinex_gray(rgb, sigma=21.0):
    refl, w = _retinex_refl(rgb, sigma)
    return (refl[:, :, 0] * w[0] + refl[:, :, 1] * w[1] + refl[:, :, 2] * w[2]).astype(np.float32)


def _ref_board_rect(rgb, box):
    """Primary board minAreaRect from luminance Canny edge density."""
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    g = cv2.GaussianBlur(crop.max(2), (0, 0), 1.2)
    v = float(np.median(g))
    e = cv2.Canny(g, int(max(10, 0.33 * v)), int(min(255, 1.0 * v + 40)))
    dens = cv2.GaussianBlur((e > 0).astype(np.float32), (0, 0), max(3, crop.shape[1] / 70))
    m = (dens > max(0.06, np.percentile(dens, 70))).astype(np.uint8)
    k = max(5, crop.shape[1] // 40) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    pts = (np.column_stack(np.where(lab == i))[:, ::-1] + [x0, y0]).astype(np.float32)
    return cv2.minAreaRect(pts)


def _board_rect_color_fallback(rgb, box):
    """Fallback board minAreaRect from lamp-safe Log-Retinex colour-difference edges."""
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    h, w = crop.shape[:2]
    sc = min(1.0, 320.0 / max(h, w, 1))
    small = (cv2.resize(crop, (max(16, int(round(w * sc))), max(16, int(round(h * sc)))),
                        interpolation=cv2.INTER_AREA) if sc < 1.0 else crop)
    refl, cw = _retinex_refl(small, sigma=max(11.0, 0.12 * max(small.shape[:2])))
    mag2 = np.zeros(small.shape[:2], np.float32)
    for c in range(3):
        if cw[c] <= 0.02:
            continue
        sm = cv2.GaussianBlur(refl[:, :, c], (0, 0), 1.0)
        gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
        mag2 += cw[c] * (gx * gx + gy * gy)
    mag = np.sqrt(mag2)
    e = (mag > max(0.08, float(np.percentile(mag, 82)))).astype(np.float32)
    dens = cv2.GaussianBlur(e, (0, 0), max(2.0, small.shape[1] / 70.0))
    m = (dens > max(0.06, float(np.percentile(dens, 70)))).astype(np.uint8)
    k = max(5, small.shape[1] // 40) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    pts = (np.column_stack(np.where(lab == i))[:, ::-1].astype(np.float32) / sc) + [x0, y0]
    return cv2.minAreaRect(pts.astype(np.float32))


def _ref_warp(rgb, rect, flip=False, turn=False):
    """Warp the rotated board rect straight (long side horizontal, width 320 px)."""
    (cx, cy), (w, h), a = rect
    if w < h:
        w, h, a = h, w, a + 90
    if turn:
        w, h, a = h, w, a + 90
    H = max(8, int(round(320 * h / max(w, 1))))
    M = cv2.getRotationMatrix2D((cx, cy), a + (180 if flip else 0), 320 / max(w, 1))
    M[0, 2] += 160 - cx
    M[1, 2] += H / 2 - cy
    return cv2.warpAffine(rgb, M, (320, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def board_uv(box, rect, pose):
    """Box centre & size as fractions of the straightened board: (u along, v across, size / length)."""
    flip, turn = pose
    (cx, cy), (w, h), a = rect
    if w < h:
        w, h, a = h, w, a + 90
    if turn:
        w, h, a = h, w, a + 90
    t = np.deg2rad(a + (180 if flip else 0))
    x, y = (box[0] + box[2]) / 2 - cx, (box[1] + box[3]) / 2 - cy
    xr = np.cos(t) * x + np.sin(t) * y
    yr = -np.sin(t) * x + np.cos(t) * y
    return float(0.5 + xr / max(w, 1)), float(0.5 + yr / max(h, 1)), float(max(box[2] - box[0], box[3] - box[1]) / max(w, 1))


def parts_at(boxes, kind, inside):
    """Keep boxes whose board (u, v) passes `inside(u, v)`. Returns None if no board frame."""
    rect, fl = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get(kind)
    if rect is None or fl is None:
        return None
    return [d for d in boxes if inside(*board_uv(d["box"], rect, fl)[:2])]


def side_boxes(D, kind, labels, sides=((0.10, 0.42), (0.58, 0.90)), vrange=(0.30, 0.95), max_w=0.5, min_w=0.18):
    """Best EXISTING OWLv2 box per u-window on the straightened board (never invents new boxes)."""
    rect, pose = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get(kind)
    if rect is None or pose is None:
        return None
    best = [None] * len(sides)
    for d in D:
        if d["label"] not in labels:
            continue
        u, v, w = board_uv(d["box"], rect, pose)
        if w > max_w or w < min_w or not vrange[0] <= v <= vrange[1]:
            continue
        for i, (a, b) in enumerate(sides):
            if a <= u <= b and (best[i] is None or d["score"] > best[i]["score"]):
                best[i] = d
    return best


# ------------------------------------------------------------------------------
# 4. REFERENCE MATCHING, BOX-LAYOUT MATCHING & BOARD TYPING
# ------------------------------------------------------------------------------

def _ref_features(canon):
    """16x8 grid x 3 colour-free features: normalized brightness, Canny edge share, gradient magnitude."""
    g = canon.max(2).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-3)
    g8 = np.clip(g * 40 + 128, 0, 255).astype(np.uint8)
    e = cv2.Canny(cv2.GaussianBlur(g8, (0, 0), 1.0), 40, 110) > 0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    H, W = g.shape
    f = np.zeros((3, REF_GY, REF_GX), np.float32)
    for j in range(REF_GY):
        for i in range(REF_GX):
            sl = (slice(j * H // REF_GY, (j + 1) * H // REF_GY), slice(i * W // REF_GX, (i + 1) * W // REF_GX))
            f[0, j, i] = g[sl].mean()
            f[1, j, i] = e[sl].mean()
            f[2, j, i] = mag[sl].mean()
    return f


def _board_rect_inside_card(rgb, box):
    """Board minAreaRect using edges strictly inside the dark printed card interior
    (strips diagonal/outer black-white card borders so tilted cards warp cleanly)."""
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    h, w = crop.shape[:2]
    g0 = cv2.GaussianBlur(crop.max(2), (0, 0), 3)
    t, _ = cv2.threshold(g0, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (g0 < t).astype(np.uint8)
    kc = max(3, int(min(h, w) * 0.03)) | 1
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    if n <= 1:
        return None
    ci = 1 + int(np.argmax(st[1:, 4]))
    card_m = (lab == ci).astype(np.uint8)
    if card_m.mean() < 0.15:
        return None
    cnts, _ = cv2.findContours(card_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(card_m)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    er = max(5, int(min(h, w) * 0.07)) | 1
    inner = cv2.erode(filled, np.ones((er, er), np.uint8))
    if inner.sum() < 200:
        return None
    g = cv2.GaussianBlur(crop.max(2), (0, 0), 1.2)
    v = float(np.median(g[inner > 0]))
    e = cv2.Canny(g, int(max(10, 0.33 * v)), int(min(255, 1.0 * v + 40))) * inner
    dens = cv2.GaussianBlur((e > 0).astype(np.float32), (0, 0), max(3, w / 70)) * inner
    m = (dens > max(0.06, float(np.percentile(dens[inner > 0], 70)))).astype(np.uint8)
    k = max(5, w // 40) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    pts = (np.column_stack(np.where(lab == i))[:, ::-1] + [x0, y0]).astype(np.float32)
    return cv2.minAreaRect(pts)


def _score_rect(image, rect):
    """Evaluate a candidate board rect against all OK board references."""
    asp = max(rect[1]) / max(1.0, min(rect[1]))
    poses = [(f, t) for t in ((False, True) if asp < REF_TURN_ASPECT else (False,)) for f in (False, True)]
    warps = [cv2.resize(_ref_warp(image, rect, f, t), REF_SIZE, interpolation=cv2.INTER_AREA) for f, t in poses]
    fs = [_ref_features(w) for w in warps]
    maps, feats, flips, front_c = {}, {}, {}, None
    for t, (mu, sp) in _REF_ARR.items():
        zs = [np.abs(f - mu) / sp for f in fs]
        k = int(np.argmin([float(z.mean()) for z in zs]))
        maps[t], feats[t], flips[t] = zs[k], fs[k], poses[k]
        if t == "us_front":
            front_c = warps[k]
    order = sorted(maps, key=lambda t: float(maps[t].mean()))
    return order[0], float(maps[order[0]].mean()), maps, feats, flips, front_c, order


def ref_match(image):
    """Match the detected board against OK reference grids per board type.
    Tries card-interior rect on bordered/tilted camera cards and keeps whichever matches OK refs better."""
    global _REF_ARR
    STATE["ref_rect"], STATE["ref_flip"], STATE["front_canon"] = None, {}, None
    if _REF_ARR is None:
        _REF_ARR = {t: (np.array(v["mean"], np.float32), np.array(v["spread"], np.float32)) for t, v in REFS.items()}
    box = STATE.get("card_box") or (0, 0, image.shape[1], image.shape[0])
    min_len = REF_MIN_FRAC * max(box[2] - box[0], box[3] - box[1])
    rect = _ref_board_rect(image, box)
    if rect is None or max(rect[1]) < min_len:
        rect = _board_rect_color_fallback(image, box)
    cand = [rect] if (rect is not None and max(rect[1]) >= min_len) else []
    if not STATE.get("card_full"):
        r_in = _board_rect_inside_card(image, box)
        if r_in is not None and max(r_in[1]) >= min_len:
            cand.append(r_in)
    if not cand:
        return None, 0.0, {}
    best = (cand[0], _score_rect(image, cand[0]))
    if len(cand) > 1:
        alt = _score_rect(image, cand[1])
        carea = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        o_fill = (cand[0][1][0] * cand[0][1][1]) / carea
        if alt[1] < best[1][1] - 0.03 or (o_fill > 0.65 and alt[1] < best[1][1] + 0.02):
            best = (cand[1], alt)
    rect, (top_t, _, maps, feats, flips, front_c, order) = best
    STATE["ref_feats"], STATE["ref_flip"], STATE["ref_rect"], STATE["front_canon"] = feats, flips, rect, front_c
    margin = float(maps[order[1]].mean() - maps[order[0]].mean()) if len(order) > 1 else 0.0
    return top_t, margin, maps


def layout_type(D, image):
    """Classify board type from spatial layout of all OWLv2 boxes + board aspect ratio."""
    box = STATE.get("card_box") or (0, 0, image.shape[1], image.shape[0])
    rect = STATE.get("ref_rect") or _ref_board_rect(image, box)
    if rect is None or max(rect[1]) < REF_MIN_FRAC * max(box[2] - box[0], box[3] - box[1]):
        return None, 0.0
    UB, VB, WB, AB, labs = LAYOUT["UB"], LAYOUT["VB"], LAYOUT["WB"], LAYOUT["AB"], LAYOUT["labels"]
    bi = lambda B, x: int(min(max(np.searchsorted(B, x, "right") - 1, 0), len(B) - 2))
    h = np.zeros((len(labs), len(UB) - 1, len(VB) - 1, len(WB) - 1), np.float32)
    for d in D:
        if d["label"] not in labs:
            continue
        u, v, w = board_uv(d["box"], rect, (False, False))
        i, a, b, c = labs.index(d["label"]), bi(UB, abs(u - 0.5)), bi(VB, abs(v - 0.5)), bi(WB, w)
        h[i, a, b, c] = max(h[i, a, b, c], d["score"])
    asp = np.zeros(len(AB) - 1, np.float32)
    asp[bi(AB, max(rect[1]) / max(1.0, min(rect[1])))] = 1.0
    x = np.concatenate([h.ravel(), 0.5 * asp])
    sims = {t: float(x @ np.asarray(v) / (np.linalg.norm(x) * np.linalg.norm(v) + 1e-6)) for t, v in LAYOUT["tmpl"].items()}
    order = sorted(sims, key=lambda t: -sims[t])
    return order[0], sims[order[0]] - sims[order[1]]


def _pic_type(D):
    if top(D, "silver") >= PIC_SILVER:
        return "us_front"
    if top(D, "photo") >= PIC_PHOTO or top(D, "potw") >= PIC_POTW:
        return "ir"
    if top(D, "socket") >= PIC_SOCKET:
        return "charger"
    return "us_back"


def _owl_type_camera(P, D):
    if (top(D, "silver") >= CAM_SILVER or top(D, "usfront") >= CAM_USFRONT
            or nth(P["grille"], 1) >= CAM_GRILLE or nth(P["cap"], 1) >= CAM_CAP):
        return "us_front"
    if top(D, "potw") >= CAM_POTW or nth(P["pot"], 1) >= CAM_POT:
        return "ir"
    if nth(P["chip"], 2) >= CAM_CHIP2:
        return "us_back"
    return "charger"


def board_type(P, D, pictures):
    """3-stage board typing: OWLv2 rules -> OK reference grid override -> box-layout override."""
    t = _pic_type(D) if pictures else _owl_type_camera(P, D)
    rt, margin, _ = STATE.get("ref") or (None, 0.0, {})
    req = REF_PIC_MARGIN if pictures else REF_TYPE_MARGIN
    if rt is not None and rt != t and margin >= req:
        t = rt
    if STATE.get("image") is not None:
        lt, lm = layout_type(D, STATE["image"])
        STATE["layout"] = (lt, round(lm, 2))
        if lt is not None and lt != t and lm >= LAYOUT_MARGIN:
            t = lt
    return t


# ------------------------------------------------------------------------------
# 5. PER-BOARD DEFECT CHECKERS
# ------------------------------------------------------------------------------

# --- 5A. Ultrasonic Front (grille) ---

def _lamp_white(rgb, card_box):
    """Estimate local lamp RGB colour from brightest 5% of pixels around the card."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in (card_box or (0, 0, w, h))]
    px, py = max(1, (x1 - x0) // 5), max(1, (y1 - y0) // 5)
    roi = rgb[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
    if roi.size == 0:
        roi = rgb
    step = max(1, min(roi.shape[:2]) // 64)
    sample = roi[::step, ::step].reshape(-1, 3).astype(np.float32)
    white = np.percentile(sample, 95, axis=0)
    norm = float(np.linalg.norm(white))
    if norm < 1e-3:
        return None, 1.0
    return (white / norm).astype(np.float32), norm


def _ring_stats(rgb, u, norm, box, r_ref):
    h, w = rgb.shape[:2]
    x1, y1 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    x2, y2 = min(w, int(round(box[2]))), min(h, int(round(box[3])))
    bw, bh = x2 - x1, y2 - y1
    if bw < CAM_RING_MIN_PX or bh < CAM_RING_MIN_PX:
        return None
    crop = rgb[y1:y2, x1:x2]
    patch = (crop.max(axis=2).astype(np.float32) / np.float32(255.0)
             if u is None else (crop.astype(np.float32) @ u) / np.float32(norm))
    patch = np.ascontiguousarray(patch)
    yy, xx = np.ogrid[:bh, :bw]
    cx, cy = (bw - 1) / 2.0, (bh - 1) / 2.0
    rx, ry = max(1.0, bw / 2.0), max(1.0, bh / 2.0)
    mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= CAM_RING_INNER ** 2
    if int(mask.sum()) < 9:
        return None
    sig_lo = 0.028 * r_ref
    lo_img = cv2.GaussianBlur(patch, (0, 0), sig_lo) if sig_lo >= 0.25 else patch
    hi_img = cv2.GaussianBlur(patch, (0, 0), max(1.5, 0.12 * r_ref))
    dog = lo_img - hi_img
    inside = patch[mask]
    vals = np.sort(np.abs(dog[mask]))
    tex = float(vals[:max(1, int(len(vals) * 0.8))].mean())
    med = float(np.median(inside))
    q30 = float(np.percentile(inside, 30))
    return {"tex": tex, "med": med, "q30": q30, "rel_tex": tex / max(med, 0.10)}


def _is_ring_box(d, card_area):
    a, b, c, e = d["box"]
    w, h = c - a, e - b
    return w >= CAM_RING_MIN_PX and h >= CAM_RING_MIN_PX and 0.50 <= w / h <= 2.0 and (w * h) / card_area >= CAM_RING_MIN_AREA


def _is_sibling_pair(d1, d2):
    if iou(d1["box"], d2["box"]) >= 0.10:
        return False
    a1, b1, c1, e1 = d1["box"]
    a2, b2, c2, e2 = d2["box"]
    area1, area2 = (c1 - a1) * (e1 - b1), (c2 - a2) * (e2 - b2)
    if min(area1, area2) / max(area1, area2, 1.0) < 0.40:
        return False
    dist = float(np.hypot((a1 + c1 - a2 - c2) / 2.0, (b1 + e1 - b2 - e2) / 2.0))
    diam = 0.5 * (np.sqrt(area1) + np.sqrt(area2))
    return 0.85 * diam <= dist <= 3.2 * diam


def _cap_on_ring(cap_box, ring_box):
    if iou(cap_box, ring_box) >= 0.20:
        return True
    cx, cy = (cap_box[0] + cap_box[2]) / 2.0, (cap_box[1] + cap_box[3]) / 2.0
    return ring_box[0] <= cx <= ring_box[2] and ring_box[1] <= cy <= ring_box[3]


def _find_ring_pair(P, card_area, allow_alt=True):
    grilles = [d for d in P["grille"] if _is_ring_box(d, card_area)]
    for i, b1 in enumerate(grilles):
        for b2 in grilles[i + 1:]:
            if _is_sibling_pair(b1, b2):
                return b1, b2, "grille"
    if allow_alt and grilles and grilles[0]["score"] >= CAM_GRILLE:
        b1 = grilles[0]
        alts = sorted(
            [d for d in P["silver"] if d["score"] >= CAM_SILVER_PAIR]
            + [d for d in P["cap"] if d["score"] >= CAM_CAP_UNSURE],
            key=lambda d: -d["score"],
        )
        for b2 in alts:
            if _is_ring_box(b2, card_area) and _is_sibling_pair(b1, b2):
                return b1, b2, b2["label"]
    return None


def check_grille_camera(image, P, card_box):
    """OWLv2 grille/cap rule with pairwise transducer texture & brightness verification when unsure."""
    g2, cap = nth(P["grille"], 2), nth(P["cap"], 1)
    base_missing = g2 < CAM_GRILLE2_OK or cap >= CAM_CAP_NG
    base_why = f"grille2 {g2:.2f} cap {cap:.2f}"
    base_marks = (mark(P["grille"], 1, "grille", True, "grille") + mark(P["cap"], 1, "grille", False, "grille")
                  if base_missing else mark(P["grille"], 2, "grille", True, "grille"))

    if not base_missing and g2 >= CAM_GRILLE2_SURE and cap < CAM_CAP_UNSURE:
        return False, base_why, base_marks
    if base_missing and (g2 < CAM_GRILLE2_MIN or (g2 < CAM_GRILLE2_OK and cap > 0.0)):
        return True, base_why, base_marks

    x0, y0, x1, y1 = card_box or (0, 0, image.shape[1], image.shape[0])
    card_area = max(1.0, (x1 - x0) * (y1 - y0))
    pair = _find_ring_pair(P, card_area, allow_alt=not base_missing)
    if pair is None:
        return base_missing, base_why, base_marks

    b1, b2, pair_src = pair
    u, norm = _lamp_white(image, card_box)
    r1 = 0.5 * min(b1["box"][2] - b1["box"][0], b1["box"][3] - b1["box"][1])
    r2 = 0.5 * min(b2["box"][2] - b2["box"][0], b2["box"][3] - b2["box"][1])
    s1 = _ring_stats(image, u, norm, b1["box"], 0.5 * (r1 + r2))
    s2 = _ring_stats(image, u, norm, b2["box"], 0.5 * (r1 + r2))
    if s1 is None or s2 is None:
        return base_missing, base_why, base_marks

    lo_box, lo, hi_box, hi = (b1, s1, b2, s2) if s1["rel_tex"] <= s2["rel_tex"] else (b2, s2, b1, s1)
    tex_r = lo["rel_tex"] / hi["rel_tex"] if hi["rel_tex"] > 1e-6 else 1.0
    raw_tex_r = lo["tex"] / hi["tex"] if hi["tex"] > 1e-6 else 1.0
    br_r = max(lo["med"], 0.10) / max(hi["med"], 0.10)
    q30_r = max(lo["q30"], 0.10) / max(hi["q30"], 0.10)
    cap_lo = max([c["score"] for c in P["cap"] if _cap_on_ring(c["box"], lo_box["box"])] or [0.0])
    cap_hi = max([c["score"] for c in P["cap"] if _cap_on_ring(c["box"], hi_box["box"])] or [0.0])
    cap_pair = max(cap_lo, cap_hi)
    cap_rel = max([c["score"] for c in P["cap"]
                   if _cap_on_ring(c["box"], b1["box"]) or _cap_on_ring(c["box"], b2["box"])
                   or (_is_ring_box(c, card_area) and (_is_sibling_pair(b1, c) or _is_sibling_pair(b2, c)))] or [0.0])
    pair_g2 = b2["score"] if pair_src == "grille" else 0.0

    flat_cap = tex_r < CAM_TEX_RATIO_NG and raw_tex_r < CAM_RAW_TEX_SOFT and br_r >= CAM_CAP_MIN_BR
    bright_cap = (tex_r < CAM_TEX_SOFT_NG and raw_tex_r < CAM_RAW_TEX_NG
                  and (br_r >= CAM_BRIGHT_RATIO_NG or q30_r >= CAM_Q30_RATIO_NG))
    ai_cap = (cap_lo >= CAM_CAP_UNSURE and tex_r < CAM_TEX_SOFT_NG and raw_tex_r < CAM_RAW_TEX_SOFT
              and (br_r >= CAM_AI_BR_NG or q30_r >= CAM_AI_Q30_NG))
    looks_like_cap = flat_cap or bright_cap or ai_cap

    looks_like_twins = (
        pair_src == "grille" and b1["score"] >= CAM_GRILLE2_OK and pair_g2 >= CAM_GRILLE2_MIN
        and tex_r >= CAM_TWIN_TEX_OK
        and (1.0 / CAM_TWIN_BR_OK) <= br_r <= CAM_TWIN_BR_OK
        and (1.0 / CAM_TWIN_Q30_OK) <= q30_r <= CAM_TWIN_Q30_OK
        and min(lo["q30"], hi["q30"]) < CAM_TWIN_MAX_Q30
    )

    why = f"g2 {g2:.2f} cap {cap:.2f}({cap_lo:.2f}) texR {tex_r:.2f} rawR {raw_tex_r:.2f} brR {br_r:.2f} q30R {q30_r:.2f}"
    ok_marks = [dict(b1, part="grille", ok=True, ng="grille"), dict(b2, part="grille", ok=True, ng="grille")]
    cap_marks = [dict(hi_box, part="grille", ok=True, ng="grille"), dict(lo_box, part="grille", ok=False, ng="grille")]

    if not base_missing:
        return (True, why, cap_marks) if looks_like_cap else (False, why, ok_marks)
    if g2 >= CAM_GRILLE2_OK and cap_rel < CAM_CAP_NG and pair_g2 >= CAM_GRILLE2_OK:
        return (True, why, cap_marks) if looks_like_cap else (False, why, ok_marks)
    if g2 >= CAM_GRILLE2_OK and cap_pair >= CAM_CAP_NG:
        if cap_rel < CAM_CAP_SURE and pair_g2 >= CAM_CAP_SURE and pair_g2 > cap_rel and looks_like_twins:
            return False, why, ok_marks
        return True, why, base_marks
    if g2 < CAM_GRILLE2_OK and cap == 0.0 and looks_like_twins:
        return False, why, ok_marks
    return True, why, base_marks


def grille_ref_dev(maps):
    if "us_front" not in maps:
        return None
    gx0, gy0, gx1, gy1 = GRILLE_REGION
    z = maps["us_front"].mean(0)
    return float(max(z[gy0:gy1, gx0:gx1].mean(), z[gy0:gy1, REF_GX - gx1:REF_GX - gx0].mean()))


def grille_tex_sides():
    """Fine Laplacian texture energy inside left & right transducers relative to the board."""
    can = STATE.get("front_canon")
    if can is None:
        return None
    g = can.max(2).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-3)
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 0.7), cv2.CV_32F))
    H, W = lap.shape
    yy, xx = np.mgrid[0:H, 0:W]
    cu, cv_, rr = GRILLE_TEX_C
    t = [lap[(xx - u * W) ** 2 + ((yy - cv_ * H) * 2) ** 2 <= (rr * W) ** 2].mean() for u in (cu, 1 - cu)]
    return [float(x / (lap.mean() + 1e-3)) for x in t]


def front_marks(marks, missing):
    """Per-transducer EXISTING boxes (fallback when eye_check cannot locate both eyes)."""
    rect = STATE.get("ref_rect")
    if rect is not None:
        L = max(rect[1])
        sb = side_boxes(DETS_ALL, "us_front", {"grille", "cap"}, sides=((0.12, 0.38), (0.62, 0.88)))
        tx = grille_tex_sides()
        if sb is not None and tx is not None and any(sb):
            ok = [True, True]
            if missing:
                if all(t < GRILLE_TEX_OK for t in tx):
                    ok = [False, False]
                else:
                    ok[min(range(2), key=lambda i: (0 if sb[i] and sb[i]["label"] == "cap" else 1,
                                                    sb[i]["score"] if sb[i] else 0.0))] = False
            new = [dict(b, part="grille", ok=o, ng="grille", score=round(b["score"], 2)) for b, o in zip(sb, ok) if b]
            marks = new + [m for m in marks if m.get("part") != "grille" and all(iou(m["box"], b["box"]) < 0.3 for b in sb if b)]
        marks = [m for m in marks if m.get("part") != "grille"
                 or max(m["box"][2] - m["box"][0], m["box"][3] - m["box"][1]) >= 0.18 * L]
    gm = [m for m in marks if m.get("part") == "grille"]
    if not missing:
        for m in gm:
            m["ok"] = True
    elif gm and all(m.get("ok", True) for m in gm):
        min(gm, key=lambda m: (0 if m.get("label") == "cap" else 1, m.get("score", 0.0)))["ok"] = False
    return marks


def front_eyes(D, image):
    """Locate both transducer eyes along the board's long axis (mirrors if only 1 found)."""
    box = STATE.get("card_box") or (0, 0, image.shape[1], image.shape[0])
    rect = STATE.get("ref_rect") or _ref_board_rect(image, box)
    if rect is None or max(rect[1]) < REF_MIN_FRAC * max(box[2] - box[0], box[3] - box[1]):
        return None
    (cx, cy), (w, h), a = rect
    if w < h:
        w, h, a = h, w, a + 90
    t = np.deg2rad(a)
    u = np.array([np.cos(t), np.sin(t)])
    v = np.array([-u[1], u[0]])
    c0 = np.array([cx, cy])
    cand = []
    for d in D:
        if d["label"] not in ("grille", "cap", "silver", "usfront"):
            continue
        x0, y0, x1, y1 = d["box"]
        bw, bh = x1 - x0, y1 - y0
        if not 0.6 <= bw / max(bh, 1) <= 1.6 or not 0.16 * w <= max(bw, bh) <= 0.5 * w:
            continue
        p = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - c0
        cand.append((d["score"], p @ u / w, p @ v / w, 0.25 * (bw + bh)))
    best, bs = None, -1.0
    for A in cand:
        for B in cand:
            sep = B[1] - A[1]
            if A is B or not 0.38 <= sep <= 0.70 or abs(A[2] - B[2]) > 0.10 or abs(A[1] + B[1]) > 0.15:
                continue
            sc = A[0] + B[0] - abs(A[2] - B[2]) - abs(A[1] + B[1])
            if sc > bs:
                bs, best = sc, (A, B)
    to_xy = lambda pu, pv, r: (float(c0[0] + pu * w * u[0] + pv * w * v[0]),
                               float(c0[1] + pu * w * u[1] + pv * w * v[1]), float(r))
    if best is not None:
        return [to_xy(e[1], e[2], e[3]) for e in best], 2
    one = [e for e in cand if 0.15 <= abs(e[1]) <= 0.38]
    if not one:
        return None
    e = max(one, key=lambda e: e[0])
    return [to_xy(e[1], e[2], e[3]), to_xy(-e[1], e[2], e[3])], 1


def eye_bright(image, eye):
    cx, cy, r = eye
    x0, y0 = max(0, int(cx - 1.2 * r)), max(0, int(cy - 1.2 * r))
    g = image[y0:int(cy + 1.2 * r) + 1, x0:int(cx + 1.2 * r) + 1].max(2).astype(np.float32)
    if g.size < 50:
        return None
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    d = np.hypot(xx + x0 - cx, yy + y0 - cy)
    inner, ring = g[d <= 0.5 * r], g[(d >= 0.85 * r) & (d <= 1.15 * r)]
    if inner.size < 10 or ring.size < 10:
        return None
    return float(np.median(inner) / (np.percentile(ring, 90) + 1))


def eye_check(image, verdict, why, marks):
    """Compare eye centre brightness vs white ring (OR mode) and draw square boxes on both eyes."""
    fe = front_eyes(DETS_ALL, image)
    if fe is None:
        return verdict, why, marks
    eyes, nfound = fe
    br = [eye_bright(image, e) for e in eyes]
    if any(b is None for b in br):
        return verdict, why, marks
    miss = (verdict == "grille") or (max(br) >= EYE_BRIGHT_NG)
    verdict = "grille" if miss else "OK"
    why += f" eyes {br[0]:.2f}/{br[1]:.2f}({nfound})"
    ok = [b < EYE_BRIGHT_NG for b in br] if miss else [True, True]
    if miss and all(ok):
        ok[int(np.argmax(br))] = False
    sq = [dict(label="eye", score=round(1.0 - b, 2),
               box=[int(e[0] - e[2]), int(e[1] - e[2]), int(e[0] + e[2]), int(e[1] + e[2])],
               part="grille", ok=o, ng="grille") for e, b, o in zip(eyes, br, ok)]
    return verdict, why, sq + [m for m in marks if m.get("part") != "grille"]


def check_us_front(image, P, pictures):
    if pictures:
        g2, cap = nth(P["grille"], 2), nth(P["cap"], 1)
        why = f"grille2 {g2:.2f} cap {cap:.2f}"
        missing = g2 < PIC_GRILLE2_OK
        marks = (mark(P["grille"], 1, "grille", True, "grille") + mark(P["cap"], 1, "grille", False, "grille")
                 if missing else mark(P["grille"], 2, "grille", True, "grille"))
    else:
        missing, why, marks = check_grille_camera(image, P, STATE["card_box"])
        maps = (STATE.get("ref") or (None, 0.0, {}))[2]
        rd = grille_ref_dev(maps)
        txs = grille_tex_sides()
        if rd is not None and txs is not None:
            tx = min(txs)
            missing = (int(missing) + int(rd >= GRILLE_REF_Z) + int(tx < GRILLE_TEX_OK)) >= 2
            why += f" ref {rd:.2f} tex {tx:.2f}"
    verdict = "grille" if missing else "OK"
    marks = front_marks(marks, verdict == "grille")
    return eye_check(image, verdict, why, marks)


# --- 5B. Ultrasonic Back (IC chips) ---

def check_us_back(image, P, pictures):
    if pictures:
        ics = sum(1 for a in dark_blobs(image) if a >= PIC_IC_BLOB)
        why, missing = f"IC blobs {ics}", ics < 3
    else:
        c3 = nth(P["chip"], 3)
        why, missing = f"chip3 {c3:.2f}", c3 < CAM_CHIP3_OK
        rect = STATE.get("ref_rect")
        chips = ([d for d in P["chip"] if IC_W[0] * max(rect[1]) <= max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) <= IC_W[1] * max(rect[1])]
                 if rect else P["chip"])
        end_chips = parts_at(chips, "us_back",
                             lambda u, v: (-0.02 <= u <= IC_UV[0] or IC_UV[1] <= u <= 1.02) and IC_UV[2] <= v <= IC_UV[3])
        if end_chips is not None:
            e = nth(end_chips, 1)
            why += f" end chip {e:.2f}"
            missing = e < IC_END_OK
    marks = mark(P["chip"], 2 if missing else 3, "ic", True, "ic")
    return ("ic" if missing else "OK"), why, marks


# --- 5C. IR Sensor (trimpot + black IR LED) ---

_POT_TMPLS = None


def _pot_circle_templates():
    """Cached multi-angle templates for a dark '+' slot inside a size-bounded bright circle.
    Radius r in (7, 9, 11) px on the 320x160 canonical board (~4-7% of board length),
    angles 0/22.5/45/67.5 deg so rotated trimpot screws still match while bare pads fail."""
    global _POT_TMPLS
    if _POT_TMPLS is not None:
        return _POT_TMPLS
    tmpls = []
    for r in (7, 9, 11):
        pad = 3
        s = 2 * (r + pad) + 1
        c = r + pad
        yy, xx = np.mgrid[0:s, 0:s] - c
        dist = np.hypot(xx, yy)
        in_circ = dist <= r
        rim = (dist > r) & (dist <= r + 2.5)
        arm = max(1.3, 0.24 * r)
        for deg in (0.0, 22.5, 45.0, 67.5):
            rad = np.deg2rad(deg)
            xr = np.cos(rad) * xx + np.sin(rad) * yy
            yr = -np.sin(rad) * xx + np.cos(rad) * yy
            cross = (dist <= 0.88 * r) & ((np.abs(xr) <= arm) | (np.abs(yr) <= arm))
            T = np.zeros((s, s), np.float32)
            T[in_circ & (~cross)] = 1.0
            T[cross] = -1.2
            T[rim] = -0.35
            mask = in_circ | rim
            T[mask] = (T[mask] - T[mask].mean()) / (T[mask].std() + 1e-6)
            tmpls.append(T)
    _POT_TMPLS = tmpls
    return tmpls


def pot_cross_in_circle(canon):
    """Best match of a size-bounded dark '+' inside a white circle on the Retinex IR board."""
    g = _retinex_gray(canon, sigma=21.0)
    x0, y0, x1, y1 = POT_CIRCLE_WIN
    p = g[y0:y1, x0:x1]
    return max(float(cv2.matchTemplate(p, T, cv2.TM_CCOEFF_NORMED).max()) for T in _pot_circle_templates())


def pot_retinex_chroma(canon):
    """Log-Retinex chromaticity std at the trimpot spot (white dial ~0.12 vs exposed blue PCB ~0.19)."""
    refl, w = _retinex_refl(canon, sigma=25.0)
    active = w > 0.15
    if active.sum() < 2:
        return None
    x0, y0, x1, y1 = POT_CROSS_WIN
    return float(np.std(refl[y0:y1, x0:x1, active], axis=2).mean())

def irled_ref_dark(maps):
    """Darkest brightness cell at either end of the straightened IR board (in board z-units)."""
    f = (STATE.get("ref_feats") or {}).get("ir")
    if f is None or not maps:
        return None
    gx0, gy0, gx1, gy1 = IRLED_DARK_REGION
    v1 = float(f[0, gy0:gy1, gx0:gx1].min())
    v2 = float(f[0, REF_GY - gy1:REF_GY - gy0, REF_GX - gx1:REF_GX - gx0].min())
    return min(v1, v2)


def irled_end(image):
    """10th-percentile brightness at the IR LED end / board 90th percentile."""
    rect, pose = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get("ir")
    if rect is None or pose is None:
        return None
    c = cv2.resize(_ref_warp(image, rect, *pose), (320, 160), interpolation=cv2.INTER_AREA)
    g = c.max(2).astype(np.float32)
    g /= np.percentile(g[20:140, 40:260], 90) + 1
    return float(np.percentile(g[70:135, 275:320], 10))


def irled_pair(D):
    """Check whether OWLv2 places boxes on the paired LEDs (top clear, bottom black) at the IR end."""
    rect, pose = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get("ir")
    if rect is None or pose is None:
        return None
    u0, vb = IRLED_PAIR_ZONE
    top_hit = bot_hit = False
    for d in D:
        if d["score"] < IRLED_PAIR_S:
            continue
        u, v, w = board_uv(d["box"], rect, pose)
        if not (u0 <= u <= 1.2 and 0.05 <= w <= 0.35):
            continue
        if -0.1 <= v <= 0.45:
            top_hit = True
        elif vb <= v <= 1.15:
            bot_hit = True
    return top_hit, bot_hit


def _is_valid_pot_box(d, L, S):
    """True when an OWLv2 pot box matches the small '+' circle (rejects oversized bare-pad boxes)."""
    x0, y0, x1, y1 = d["box"]
    bw, bh = x1 - x0, y1 - y0
    return max(bw, bh) <= POT_MAX_W * L and (bw * bh) <= POT_MAX_AREA * L * S


def check_ir(image, P, pictures):
    rect, pose = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get("ir")
    L = max(rect[1]) if rect is not None else 0.0
    S = max(1.0, min(rect[1])) if rect is not None else 1.0
    ir_rect_ok = (rect is not None and pose is not None and POT_IR_ASP[0] <= L / S <= POT_IR_ASP[1])

    if pictures:
        pot = nth(P["potw"], 1)
        blobs = dark_blobs(image)
        irled = blobs[0] if blobs else 0.0
        why = f"pot {pot:.2f} IR LED {irled:.3f}"
        pot_ok = pot >= PIC_POT_OK
        if ir_rect_ok:
            canon = cv2.resize(_ref_warp(image, rect, *pose), (320, 160), interpolation=cv2.INTER_AREA)
            circ = pot_cross_in_circle(canon)
            ch = pot_retinex_chroma(canon)
            if ch is not None and ch >= POT_CH_MIN:
                fused = circ - POT_FUSED_K * ch
                pot_ok = (fused >= POT_FUSED_OK) and (circ >= POT_CIRC_NO_BOX)
                why += f" circ {circ:.2f} ch {ch:.3f} f {fused:.2f}"
            else:
                pot_ok = circ >= POT_CIRC_ONLY_OK
                why += f" circ {circ:.2f}"
        missing = (not pot_ok) or (irled < PIC_IRLED_OK)
        marks = mark(P["potw"], 1, "pot", not missing, "pot_ir")
        return ("pot_ir" if missing else "OK"), why, marks

    # Size-bounded OWLv2 pot box (real '+' in circle ~0.07 of board; bare pads ~0.17 -> rejected)
    if L > 0:
        pots = [d for d in P["pot"] if _is_valid_pot_box(d, L, S)]
    else:
        cb = STATE.get("card_box") or (0, 0, image.shape[1], image.shape[0])
        cL = max(1.0, cb[2] - cb[0], cb[3] - cb[1])
        pots = [d for d in P["pot"] if max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) <= 0.12 * cL]
    pot_cand = pots[0] if pots else (P["pot"][0] if P["pot"] else None)
    pot_box = pot_cand["box"] if pot_cand else None
    pot = pot_cand["score"] if pot_cand else 0.0
    pot_ok = (pot >= CAM_POT_OK) if pots else False
    why = f"pot {pot:.2f}" + ("" if pots or pot_cand is None else "(big)")

    # Trimpot check: size-bounded '+' inside circle fused with Log-Retinex chromaticity
    if rect is not None and pose is not None:
        canon = cv2.resize(_ref_warp(image, rect, *pose), (320, 160), interpolation=cv2.INTER_AREA)
        circ = pot_cross_in_circle(canon)
        ch = pot_retinex_chroma(canon)
        if (bool(pots) or ir_rect_ok) and ch is not None and ch >= POT_CH_MIN:
            fused = circ - POT_FUSED_K * ch
            # When no valid tight pot box exists (missing or oversized bare-pad box), require clear '+' in circle + valid IR aspect
            pot_ok = (fused >= POT_FUSED_OK) and (bool(pots) or circ >= POT_CIRC_NO_BOX)
            why += f" circ {circ:.2f} ch {ch:.3f} f {fused:.2f}"
        else:
            # Corrupted board rect (e.g. diagonal card border without valid pot box) or monochromatic lamp -> require pure '+' shape
            pot_ok = circ >= POT_CIRC_ONLY_OK
            why += f" circ {circ:.2f}"

    # Black IR LED check: ref darkness AND end darkness AND paired-box check
    maps = (STATE.get("ref") or (None, 0.0, {}))[2]
    v_ref = irled_ref_dark(maps)
    ir_miss = (v_ref >= IRLED_DARK) if v_ref is not None else False
    if v_ref is not None:
        why += f" ref {v_ref:.2f}"
    e = irled_end(image)
    if e is not None:
        ir_miss = ir_miss and (e >= IRLED_END_NG)
        why += f" end {e:.2f}"
    pr = irled_pair(DETS_ALL)
    if pr is not None:
        ir_miss = ir_miss and (not pr[1])
        why += f" pair {int(pr[0])}{int(pr[1])}"

    missing = (not pot_ok) or ir_miss
    # Never draw an oversized rejected bare-pad box in green OK; only show it in yellow when MISSING
    show_box = (pots[0]["box"] if pots else None) if pot_ok else pot_box
    marks = ([{"label": "pot", "score": pot, "box": list(show_box), "part": "pot", "ok": pot_ok, "ng": "pot_ir"}]
             if show_box is not None else [])
    return ("pot_ir" if missing else "OK"), why, marks

# --- 5D. Charger (micro-USB) ---

def usb_by_shape(P):
    """Find an OWLv2 USB box near either board end matching a real micro-USB aspect & width/board-length."""
    rect = STATE.get("ref_rect")
    pose = (STATE.get("ref_flip") or {}).get("charger")
    if rect is None:
        return None
    smin, amax, w0, w1 = USB_SHAPE
    L = max(rect[1])
    for d in sorted(P.get("usb", []), key=lambda d: -d["score"]):
        x0, y0, x1, y1 = d["box"]
        bw, bh = x1 - x0, y1 - y0
        if not (d["score"] >= smin and max(bw, bh) / max(1.0, min(bw, bh)) <= amax and w0 <= max(bw, bh) / L <= w1):
            continue
        if pose is not None:
            u, _, _ = board_uv(d["box"], rect, pose)
            if abs(u - 0.5) < 0.20:
                continue
        return d
    return None


def _is_usb_sized(d):
    """True when a box at the USB spot is far too large to be a missing-USB solder pad."""
    rect = STATE.get("ref_rect")
    if rect is None or d.get("label") not in USB_BOX_LABELS:
        return False
    L, S = max(rect[1]), max(1.0, min(rect[1]))
    if L / S > REF_TURN_ASPECT:  # charger boards are compact (~1.1-1.4); reject long us_back/ir/us_front boards
        return False
    smin, amax, wmin, s_min = USB_MISS_FAKE
    x0, y0, x1, y1 = d["box"]
    bw, bh = x1 - x0, y1 - y0
    return (d["score"] >= smin and max(bw, bh) / max(1.0, min(bw, bh)) <= amax
            and max(bw, bh) / L >= wmin and min(bw, bh) / L >= s_min)


def check_charger(image, P, pictures):
    usbs = P["usb"]
    g = parts_at(usbs, "charger", lambda u, v: USB_UV[0] <= u <= USB_UV[1] and USB_UV[2] <= v <= USB_UV[3])
    if g is not None:
        usbs = g
    usb = nth(usbs, 1)
    why = f"usb {usb:.2f}"
    missing = usb < (PIC_USB_OK if pictures else CAM_USB_OK)
    ub = None
    if not pictures:
        ub = usb_by_shape(P)
        if ub is not None:
            missing, why = False, why + f" usb shape {ub['score']:.2f}"
    marks = []
    if missing:
        sb = side_boxes(DETS_ALL, "charger", set(MAX_PART) | {"socket", "photo", "usfront"},
                        sides=((USB_UV[0], USB_UV[1]),), vrange=(USB_UV[2], USB_UV[3]), max_w=0.45, min_w=0.0)
        b = sb[0] if sb else None
        if b is not None and _is_usb_sized(b):
            # Real missing-USB boxes are tiny (~0.08-0.14 of board); a full USB-sized box here means USB is present
            L = max(STATE["ref_rect"][1])
            wf = max(b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]) / L
            missing = False
            why += f" usb box {b['score']:.2f}({wf:.2f})"
            marks = [dict(b, part="usb", ok=True, ng="usb")]
        elif not pictures and b is not None:
            marks = [dict(b, part="usb place", ok=False, ng="usb")]
    else:
        marks = mark(usbs, 1, "usb", True, "usb") or (mark([ub], 1, "usb", True, "usb") if ub is not None else [])
    return ("usb" if missing else "OK"), why, marks


# ------------------------------------------------------------------------------
# 6. ORGANIZER APP ENTRY POINTS (my_preprocess / my_filter / my_control / my_draw)
# ------------------------------------------------------------------------------

def my_preprocess(image):
    """Locate the printed card for my_filter; pass the full uncropped frame to OWLv2."""
    c = find_card(image)
    STATE["card_box"], STATE["card_full"] = c["box"], c["full"]
    return image


def my_filter(image, detections):
    global DETS_ALL
    if STATE["card_box"] is None:
        my_preprocess(image)
    pictures = (bool(STATE["card_full"])
                and cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var() >= PIC_SHARP)
    STATE["mode"] = "pictures" if pictures else "camera"
    STATE["image"] = image
    DETS_ALL = detections

    P = {k: parts_in_card(detections, k) for k in MAX_PART}
    STATE["ref"] = ref_match(image)
    kind = board_type(P, detections, pictures)

    checkers = {
        "us_front": check_us_front,
        "us_back": check_us_back,
        "ir": check_ir,
        "charger": check_charger,
    }
    verdict, why, marks = checkers[kind](image, P, pictures)

    if not steady(STATE["card_box"]):
        verdict, why = None, why + " (card moving: wait)"
    STATE.update(kind=kind, verdict=verdict, why=why)

    rest = [d for d in detections if d["score"] >= THRESHOLD.get(d["label"], DEFAULT_THRESHOLD)
            and all(iou(d["box"], m["box"]) < 0.5 for m in marks)][:10]
    return marks + rest


def my_control(found, sensors):
    """Send Arduino red LED + RGB colour commands using majority vote over recent frames."""
    if STATE.get("verdict") is None:
        return []
    HISTORY.append(STATE["verdict"])
    verdict = collections.Counter(HISTORY).most_common(1)[0][0]
    print(STATE["mode"], STATE["kind"], STATE["why"], "->", verdict)
    return list(LIGHTS[verdict])


def _label(img, text, x, y, color, scale=0.5):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(th + 4, y)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def my_draw(image, found, answers):
    """Draw checked part boxes, card frame, top-left verdict, and top-right top-5 OWLv2 scores."""
    img = image.copy()
    t = max(2, img.shape[0] // 300)
    for d in found:
        x1, y1, x2, y2 = map(int, d["box"])
        if "part" in d:
            ok = d.get("ok", True)
            color = tuple(COLORS["OK"] if ok else COLORS[d.get("ng", "grille")])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, t + (0 if ok else 1))
            _label(img, f'{d["part"]} {d.get("score", 0):.2f}' + ("" if ok else " MISSING"), x1, y1 - 4, color)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), (150, 150, 150), 1)

    v = STATE.get("verdict")
    shown = v if v is not None else (collections.Counter(HISTORY).most_common(1)[0][0] if HISTORY else None)
    if shown is not None:
        color = tuple(COLORS[shown])
        if STATE.get("card_box") and not STATE.get("card_full"):
            x0, y0, x1, y1 = STATE["card_box"]
            cv2.rectangle(img, (x0, y0), (x1, y1), color, t)
        _label(img, f'{STATE["kind"]}: {"OK" if shown == "OK" else "NG " + shown}' + ("" if v is not None else " (wait)"),
               8, 30, color, 0.8)

    ranked = sorted(((d["label"], d["score"]) for d in DETS_ALL), key=lambda kv: -kv[1])
    W = img.shape[1]
    for k, (lab, sc) in enumerate(ranked[:5]):
        text = f"{k + 1}. {lab} {sc:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        _label(img, text, W - tw - 10, 22 + k * (th + 8), (255, 255, 255))
    return img


# ------------------------------------------------------------------------------
# 7. COMPACT OK REFERENCE TABLES (per board type — verified essential: +5.0% / +1.4% yield)
# ------------------------------------------------------------------------------
REFS = {"charger":{"mean":[[[-0.936,-0.212,-0.433,-0.175,-0.099,-0.277,-0.175,0.03,0.144,-0.082,0.083,-0.02,-0.002,-0.32,-0.403,-0.444],[-0.982,-0.607,-0.808,-0.5,-0.196,-0.197,-0.254,-0.116,0.015,-0.171,0.591,0.128,0.428,-0.253,-0.347,-0.315],[0.273,0.485,0.737,0.154,-0.24,0.165,0.093,0.005,0.41,-0.136,0.186,-0.021,0.124,-0.207,-0.175,-0.325],[0.913,1.084,1.069,0.625,-0.167,-0.005,0.172,-0.15,0.043,-0.157,0.166,-0.077,0.199,0.126,0.379,-0.186],[1.064,1.138,1.106,0.46,-0.287,-0.132,0.13,-0.137,0.394,-0.563,-1.02,-1.0,-0.797,-0.087,0.195,-0.426],[0.137,0.907,1.032,0.379,-0.212,0.226,0.274,0.149,0.819,-0.483,-1.14,-1.224,-0.902,0.418,0.677,-0.244],[-0.815,-0.213,-0.375,-0.346,-0.369,-0.167,0.064,0.267,0.089,0.044,0.072,0.028,-0.07,-0.252,-0.415,-0.389],[-0.632,0.004,-0.225,0.148,0.171,-0.033,0.279,0.453,0.397,0.143,0.038,0.008,-0.03,-0.12,-0.374,-0.148]],[[0.05,0.128,0.15,0.132,0.148,0.108,0.118,0.168,0.18,0.145,0.192,0.178,0.172,0.112,0.118,0.11],[0.052,0.1,0.11,0.065,0.06,0.058,0.058,0.125,0.192,0.085,0.215,0.198,0.205,0.115,0.1,0.11],[0.108,0.132,0.085,0.148,0.118,0.182,0.165,0.145,0.2,0.1,0.21,0.192,0.202,0.125,0.108,0.122],[0.05,0.012,0,0.118,0.145,0.188,0.175,0.188,0.2,0.135,0.228,0.212,0.22,0.202,0.165,0.105],[0.05,0.05,0.018,0.145,0.142,0.158,0.175,0.165,0.138,0.115,0.068,0.062,0.078,0.12,0.092,0.105],[0.11,0.098,0.088,0.155,0.1,0.148,0.118,0.14,0.165,0.132,0.008,0,0.068,0.235,0.235,0.112],[0.05,0.105,0.118,0.072,0.06,0.082,0.1,0.205,0.242,0.178,0.162,0.17,0.15,0.132,0.172,0.115],[0.048,0.125,0.138,0.142,0.16,0.1,0.13,0.22,0.245,0.142,0.1,0.1,0.1,0.132,0.148,0.12]],[[1.075,1.932,2.06,2.092,2.177,1.8,2.024,2.548,2.748,2.416,2.542,2.608,2.513,1.956,1.951,1.88],[1.235,1.414,1.519,1.264,1.047,1.083,1.067,1.904,2.188,1.573,2.949,2.871,2.63,1.504,1.459,1.844],[2.066,2.1,1.461,2.195,1.669,2.805,2.39,2.234,2.861,1.698,2.702,2.69,2.639,1.972,1.641,1.912],[0.974,0.531,0.368,1.596,2.338,2.203,2.606,2.961,3.133,2.306,3.063,2.8,2.959,2.758,2.513,2.125],[0.896,0.704,0.547,1.958,1.957,1.958,2.575,2.506,1.814,2.121,1.436,1.429,1.517,1.896,1.532,1.891],[2.036,1.583,1.524,2.197,1.767,1.947,1.698,2.016,2.172,1.942,0.834,0.741,1.302,3.109,3.004,2.17],[1.266,1.545,1.64,1.234,0.934,1.265,1.694,2.783,3.588,2.621,2.606,2.698,2.385,2.041,2.063,1.918],[1.128,2.134,2.256,2.279,2.238,1.693,2.2,2.911,3.018,2.315,1.855,1.851,1.986,2.004,2.169,2.186]]],"spread":[[[0.844,0.502,0.314,0.431,0.474,0.47,0.416,0.51,0.576,0.467,0.534,0.492,0.612,0.39,0.402,0.564],[0.776,0.529,0.535,0.407,0.467,0.354,0.365,0.408,0.425,0.498,0.513,0.453,0.751,0.31,0.463,0.48],[0.626,0.955,0.795,0.544,0.324,0.434,0.343,0.373,0.449,0.342,0.368,0.373,0.477,0.416,0.531,0.53],[0.855,1.033,0.615,0.745,0.388,0.355,0.335,0.288,0.314,0.323,0.489,0.346,0.453,0.433,0.9,0.598],[0.991,1.025,0.652,0.628,0.39,0.377,0.467,0.388,0.589,0.515,0.403,0.389,0.781,0.667,0.8,0.449],[0.9,1.098,1.281,0.707,0.363,0.492,0.51,0.378,0.84,0.639,1.061,1.056,0.857,0.754,1.367,0.74],[0.797,0.732,0.548,0.359,0.403,0.376,0.463,0.504,0.453,0.53,0.609,0.576,0.508,0.339,0.429,0.673],[1.306,0.972,0.951,0.913,0.94,1.014,0.811,0.687,0.761,0.888,1.064,1.062,1.058,1.057,1.026,1.269]],[[0.1,0.128,0.114,0.114,0.134,0.091,0.115,0.118,0.13,0.095,0.142,0.128,0.145,0.112,0.12,0.11],[0.102,0.148,0.11,0.111,0.098,0.086,0.078,0.114,0.105,0.126,0.108,0.091,0.147,0.106,0.12,0.11],[0.108,0.12,0.105,0.106,0.102,0.131,0.116,0.115,0.106,0.106,0.098,0.084,0.114,0.101,0.108,0.122],[0.098,0.088,0.075,0.132,0.105,0.11,0.094,0.078,0.085,0.085,0.097,0.092,0.105,0.098,0.165,0.132],[0.092,0.1,0.086,0.135,0.095,0.108,0.088,0.081,0.088,0.113,0.111,0.09,0.118,0.118,0.109,0.105],[0.11,0.132,0.104,0.131,0.114,0.138,0.1,0.118,0.131,0.104,0.171,0.18,0.135,0.136,0.182,0.124],[0.1,0.125,0.134,0.1,0.106,0.086,0.09,0.111,0.136,0.118,0.112,0.12,0.106,0.111,0.162,0.115],[0.098,0.125,0.138,0.142,0.16,0.1,0.128,0.146,0.15,0.125,0.1,0.1,0.1,0.132,0.148,0.128]],[[0.886,0.942,0.97,0.772,0.84,0.551,0.711,1.105,1.105,0.793,1.196,1.14,1.25,0.699,0.972,0.993],[0.806,0.886,0.542,0.474,0.585,0.374,0.382,0.783,0.586,0.594,1.082,1.127,1.448,0.704,0.903,0.917],[0.971,1.249,0.623,0.892,0.848,1.416,0.914,0.93,1.062,0.638,0.961,0.955,1.059,0.692,0.857,0.871],[0.613,0.495,0.366,1.155,0.923,1.038,0.946,0.854,0.808,0.752,1.072,1.018,1.244,1.174,1.355,1.124],[0.599,0.514,0.637,0.963,0.547,0.87,1.002,0.99,0.83,1.283,1.023,0.79,0.66,0.579,0.86,0.603],[0.801,0.822,0.648,0.977,0.902,1.061,0.969,0.686,0.763,0.775,0.781,0.939,0.924,1.516,1.769,1.008],[0.748,0.749,0.594,0.671,0.754,0.504,0.587,1.168,1.592,1.239,1.141,1.167,0.966,0.662,1.066,0.972],[0.998,0.992,1.012,1.108,1.022,0.796,1.065,1.09,1.383,1.062,0.735,0.681,0.838,0.856,1.07,1.407]]]},"us_front":{"mean":[[[-0.793,-0.772,-0.775,-0.773,-0.786,-0.756,-0.655,-0.784,-0.829,-0.8,-0.948,-0.884,-0.857,-0.819,-0.789,-0.852],[-0.691,-0.782,-1.169,-1.252,-1.259,-1.237,-1.004,-0.92,-0.972,-0.887,-1.063,-1.077,-1.003,-0.981,-0.992,-1.02],[0.113,0.717,0.762,0.768,0.387,-0.059,-0.064,0.009,0.034,0.245,0.317,0.654,0.709,0.314,0.088,-0.413],[0.172,1.037,1.113,0.873,0.996,0.822,-0.056,0.01,-0.032,0.119,0.68,0.864,0.88,1.129,0.742,-0.408],[0.235,0.661,-0.035,0.449,0.652,1.044,0.407,-0.296,-0.302,0.281,0.746,0.187,0.445,0.453,0.96,-0.015],[0.329,-0.335,0.164,0.568,0.744,0.248,0.694,0.304,0.19,0.69,0.037,0.381,0.631,0.576,-0.168,0.068],[0.226,0.283,-0.413,-0.245,-0.563,0.256,0.806,0.815,0.529,0.673,0.352,-0.293,-0.286,-0.73,0.139,0.08],[-0.403,0.306,0.26,-0.016,0.21,0.259,0.312,0.409,0.355,0.204,0.133,0.233,-0.04,0.06,0.098,-0.365]],[[0,0,0,0,0,0,0.095,0.102,0.1,0.092,0,0,0,0,0,0],[0.022,0.012,0.015,0.018,0.04,0.05,0.122,0.14,0.14,0.125,0.05,0.05,0.05,0.05,0.05,0.032],[0.122,0.05,0.075,0.115,0.112,0.078,0.158,0.162,0.15,0.148,0.068,0.102,0.142,0.112,0.17,0.132],[0.05,0.09,0.115,0.115,0.12,0.168,0.128,0.14,0.132,0.1,0.18,0.115,0.102,0.13,0.178,0.065],[0.07,0.11,0.128,0.065,0.095,0.158,0.108,0,0,0.105,0.17,0.108,0.068,0.138,0.142,0.105],[0.08,0.105,0.028,0,0.068,0.118,0.14,0.075,0.128,0.128,0.11,0.042,0,0.022,0.102,0.1],[0.068,0.11,0.08,0.052,0.09,0.122,0.12,0.1,0.08,0.12,0.125,0.078,0.055,0.08,0.108,0.092],[0.12,0.118,0.112,0.1,0.115,0.11,0.108,0.1,0.1,0.11,0.118,0.11,0.1,0.108,0.11,0.11]],[[0.376,0.383,0.424,0.431,0.44,0.449,1.74,1.99,1.832,1.404,0.393,0.38,0.381,0.385,0.396,0.366],[0.542,0.674,0.782,0.806,0.771,0.833,2.123,2.486,2.437,2.045,0.966,1.017,1.092,1.011,0.963,0.756],[1.537,1.337,1.299,1.556,1.749,1.271,1.833,1.943,1.769,1.654,1.196,1.549,1.744,1.715,1.8,1.498],[1.148,0.968,1.275,1.515,1.37,1.673,1.732,1.677,1.587,1.511,1.735,1.477,1.429,1.385,1.677,1.072],[1.337,1.598,1.484,1.069,1.246,1.49,1.558,0.828,0.821,1.646,1.863,1.277,1.04,1.508,1.664,1.424],[1.363,1.924,0.822,0.877,1.038,2.071,1.59,1.403,1.619,1.704,1.86,0.83,0.998,1.006,1.944,1.491],[1.307,1.791,1.498,1.141,1.439,2.102,1.629,1.467,1.459,1.877,2.059,1.466,1.104,1.328,1.874,1.468],[1.662,1.474,2.213,2.3,2.355,1.574,1.473,1.169,1.167,1.458,1.697,2.361,2.368,2.386,1.58,1.655]]],"spread":[[[0.426,0.437,0.458,0.483,0.451,0.327,0.41,0.374,0.416,0.391,0.375,0.394,0.411,0.438,0.487,0.466],[0.499,0.493,0.407,0.392,0.408,0.397,0.407,0.334,0.306,0.387,0.358,0.456,0.398,0.397,0.404,0.417],[0.687,0.674,0.686,0.608,0.5,0.618,0.51,0.469,0.529,0.632,0.779,0.675,0.597,0.679,0.677,0.54],[0.761,0.69,0.533,0.451,0.438,0.417,0.524,0.476,0.573,0.612,0.51,0.567,0.677,0.888,0.783,0.646],[0.764,0.676,0.521,0.47,0.478,0.46,0.465,0.642,0.761,0.527,0.572,0.477,0.648,0.583,0.915,0.665],[0.712,0.693,0.561,0.526,0.586,0.619,0.4,0.51,0.551,0.461,0.493,0.568,0.655,0.72,0.624,0.606],[0.816,0.782,0.581,0.637,0.617,0.572,0.486,0.393,0.418,0.418,0.71,0.474,0.554,0.527,0.793,0.651],[0.72,0.725,0.593,0.583,0.657,0.556,0.516,0.555,0.488,0.466,0.499,0.504,0.514,0.512,0.615,0.521]],[[0.05,0.05,0.05,0.05,0.05,0.05,0.095,0.1,0.1,0.11,0.05,0.05,0.05,0.05,0.05,0.05],[0.073,0.088,0.085,0.082,0.09,0.1,0.102,0.098,0.095,0.118,0.098,0.1,0.1,0.1,0.1,0.082],[0.111,0.13,0.103,0.115,0.105,0.101,0.14,0.132,0.122,0.135,0.098,0.102,0.141,0.101,0.168,0.13],[0.081,0.14,0.121,0.115,0.13,0.138,0.092,0.095,0.12,0.1,0.14,0.097,0.102,0.126,0.155,0.114],[0.095,0.112,0.128,0.115,0.112,0.13,0.106,0.078,0.08,0.11,0.11,0.116,0.118,0.128,0.111,0.105],[0.087,0.101,0.078,0.106,0.118,0.078,0.116,0.116,0.144,0.105,0.096,0.092,0.133,0.098,0.088,0.1],[0.108,0.084,0.082,0.076,0.105,0.078,0.09,0.1,0.1,0.088,0.071,0.078,0.084,0.078,0.085,0.092],[0.108,0.108,0.07,0.088,0.091,0.098,0.087,0.1,0.1,0.088,0.089,0.075,0.07,0.077,0.102,0.095]],[[0.257,0.267,0.278,0.256,0.305,0.271,0.837,0.871,0.901,0.916,0.211,0.204,0.178,0.183,0.224,0.198],[0.475,0.466,0.48,0.485,0.47,0.497,1.017,1.064,1.101,0.952,0.505,0.521,0.613,0.572,0.601,0.539],[0.744,0.65,0.581,0.75,0.714,0.509,0.761,0.877,0.78,0.832,0.538,0.665,0.856,0.714,0.992,0.787],[0.384,0.558,0.521,0.761,0.717,0.762,0.712,0.709,0.667,0.625,0.814,0.659,0.589,0.512,0.724,0.665],[0.5,0.675,0.596,0.536,0.607,0.539,0.69,0.511,0.448,0.788,0.571,0.643,0.576,0.666,0.562,0.705],[0.633,0.833,0.509,0.49,0.51,0.764,0.647,0.588,0.761,0.591,0.743,0.559,0.592,0.528,0.71,0.65],[0.472,0.692,0.705,0.67,0.904,0.94,0.757,0.673,0.616,0.741,0.573,0.658,0.528,0.668,0.631,0.548],[0.993,0.462,0.643,0.748,0.865,0.458,0.425,0.323,0.288,0.513,0.504,0.52,0.683,0.655,0.539,0.805]]]},"ir":{"mean":[[[-0.277,-0.459,-0.332,-0.335,-0.302,-0.383,-0.47,-0.703,-0.568,-0.415,-0.418,-0.404,-0.608,-0.927,-0.937,-0.689],[-0.269,-0.365,0.04,0.381,0.957,0.765,0.068,-0.511,-0.011,0.31,0.128,0.673,0.444,0.35,-0.525,-0.309],[-0.298,-0.371,-0.348,0.412,0.949,0.544,-0.05,-0.809,-0.428,-0.008,0.323,0.684,0.328,0.112,-0.388,-0.418],[-0.449,-0.48,-0.571,-0.239,0.081,0.649,0.62,-0.04,0.007,-0.007,0.311,0.85,0.358,-0.121,-0.684,-0.789],[-0.504,-0.525,-0.483,-0.069,0.03,0.817,1.424,1.479,0.612,-0.025,0.294,0.551,-0.658,-1.405,-1.519,-1.228],[-0.287,-0.206,0.236,0.882,0.911,0.902,1.101,1.003,0.515,0.327,0.499,0.609,-0.659,-1.487,-1.536,-1.154],[-0.355,-0.404,0.808,1.129,1.159,0.886,1.398,1.443,0.83,0.867,0.537,0.67,-0.545,-1.343,-1.225,-0.548],[-0.335,-0.334,0.139,0.257,0.267,0.148,0.308,0.279,0.186,0.149,-0.032,-0.15,-0.483,-0.734,-0.544,-0.431]],[[0,0.01,0.068,0.082,0.082,0.082,0.082,0.088,0.088,0.092,0.058,0.05,0.065,0,0,0.005],[0,0,0.068,0.15,0.142,0.155,0.125,0.082,0.178,0.168,0.058,0.16,0.162,0.135,0.055,0.092],[0.05,0.078,0.162,0.125,0.132,0.17,0.095,0.05,0.155,0.185,0.052,0.198,0.195,0.152,0.075,0.112],[0.032,0.058,0.115,0.082,0.092,0.118,0.108,0.092,0.185,0.17,0.058,0.165,0.158,0.122,0.082,0.085],[0.032,0.06,0.118,0.102,0.1,0.098,0.04,0.05,0.14,0.185,0.052,0.165,0.11,0,0,0.018],[0.082,0.098,0.15,0.128,0.155,0.13,0.078,0.105,0.135,0.155,0.06,0.188,0.115,0,0.018,0.03],[0,0,0.105,0.122,0.122,0.108,0.045,0.015,0.138,0.14,0.048,0.168,0.108,0,0,0],[0,0.03,0.095,0.102,0.102,0.09,0.075,0.07,0.11,0.105,0.065,0.092,0.058,0,0,0]],[[0.314,0.426,1.156,1.294,1.369,1.305,1.249,1.213,1.217,1.265,1.129,1.124,1.19,0.358,0.298,0.463],[0.341,0.538,1.265,1.569,1.455,1.601,1.522,1.219,2.01,1.658,1.119,1.651,1.74,1.802,1.101,1.218],[0.698,0.9,1.62,1.573,1.577,1.726,1.279,1.021,2.039,1.727,0.931,1.746,1.855,1.92,1.321,1.403],[0.582,0.871,1.43,1.408,1.378,1.51,1.737,1.716,1.996,1.76,0.927,1.628,1.947,1.648,1.281,1.064],[0.609,0.915,1.412,1.485,1.533,1.417,0.921,0.892,1.671,1.754,0.844,1.699,1.501,0.445,0.287,0.455],[1.03,1.035,1.653,1.645,1.683,1.548,1.426,1.483,1.618,1.658,0.867,1.761,1.715,0.351,0.493,0.677],[0.381,0.522,1.443,1.417,1.315,1.328,0.918,0.678,1.531,1.699,0.754,1.786,1.567,0.468,0.478,0.435],[0.374,0.665,1.247,1.292,1.325,1.296,1.35,1.353,1.467,1.371,1.134,1.177,0.935,0.304,0.334,0.211]]],"spread":[[[0.558,0.413,0.45,0.45,0.483,0.393,0.356,0.228,0.391,0.37,0.408,0.399,0.407,0.347,0.33,0.387],[0.578,0.495,0.73,0.843,0.936,0.637,0.842,0.494,0.653,0.525,0.577,0.668,0.868,0.901,0.494,0.547],[0.552,0.416,0.895,0.987,0.905,0.8,0.844,0.499,0.497,0.504,0.698,0.617,0.757,0.722,0.585,0.558],[0.705,0.414,0.443,0.581,0.942,0.455,1.463,0.557,0.407,0.429,0.614,0.634,0.661,0.731,0.379,0.373],[0.592,0.372,0.507,0.797,0.875,0.707,0.593,0.595,0.893,0.462,0.779,0.665,0.694,0.64,0.632,0.515],[0.652,0.436,0.891,0.701,0.739,0.626,0.594,0.696,0.827,0.719,0.82,0.738,0.692,0.648,0.501,0.55],[0.588,0.881,1.035,0.639,1.063,0.591,0.631,0.843,0.816,0.761,0.827,0.863,0.796,0.713,0.707,0.501],[0.622,0.597,0.521,0.47,0.586,0.426,0.42,0.492,0.394,0.465,0.514,0.459,0.451,0.46,0.515,0.467]],[[0.102,0.09,0.102,0.086,0.082,0.09,0.113,0.096,0.092,0.103,0.102,0.1,0.099,0.064,0.053,0.075],[0.099,0.116,0.129,0.165,0.166,0.124,0.156,0.133,0.178,0.164,0.108,0.166,0.139,0.105,0.105,0.11],[0.11,0.128,0.159,0.16,0.151,0.152,0.145,0.126,0.14,0.172,0.104,0.19,0.161,0.117,0.11,0.112],[0.088,0.108,0.115,0.172,0.114,0.128,0.126,0.122,0.125,0.169,0.109,0.162,0.132,0.102,0.096,0.09],[0.096,0.11,0.102,0.144,0.105,0.099,0.09,0.1,0.162,0.168,0.102,0.138,0.126,0.072,0.076,0.103],[0.128,0.148,0.179,0.148,0.135,0.164,0.12,0.122,0.139,0.155,0.11,0.17,0.142,0.068,0.08,0.085],[0.13,0.135,0.155,0.164,0.124,0.152,0.095,0.089,0.186,0.19,0.098,0.18,0.158,0.1,0.1,0.098],[0.129,0.115,0.095,0.102,0.102,0.09,0.109,0.119,0.11,0.105,0.102,0.098,0.102,0.07,0.05,0.05]],[[0.464,0.547,0.528,0.57,0.589,0.482,0.637,0.515,0.536,0.613,0.555,0.483,0.595,0.271,0.22,0.379],[0.55,0.519,0.776,0.794,0.919,0.863,0.959,0.959,1.121,0.922,0.6,0.938,1.218,0.791,0.621,0.525],[0.814,0.862,0.87,0.894,0.754,0.898,0.951,0.914,1.031,0.979,0.552,1.056,1.553,0.987,0.739,0.658],[0.686,0.787,0.735,0.724,0.537,0.781,0.659,0.592,0.804,0.84,0.554,0.889,1.027,0.732,0.524,0.466],[0.754,0.787,0.688,0.724,0.519,0.494,0.495,0.623,0.975,0.827,0.521,0.84,0.686,0.345,0.311,0.811],[0.609,0.938,1.188,0.796,0.738,0.954,0.701,0.864,0.969,0.797,0.604,1.141,0.916,0.301,0.45,0.461],[0.715,0.688,1.089,0.911,0.98,0.902,0.607,0.459,1.157,1.033,0.57,1.229,1.009,0.401,0.386,0.331],[0.754,0.648,0.549,0.457,0.403,0.381,0.517,0.617,0.676,0.644,0.511,0.503,0.456,0.259,0.288,0.207]]]},"us_back":{"mean":[[[-0.915,-0.897,-0.869,-0.92,-1.095,-1.323,-1.08,-0.954,-0.992,-1.029,-1.256,-1.303,-1.301,-1.287,-1.286,-1.276],[-0.492,-0.279,-0.262,-0.323,-0.634,-0.877,-0.802,-0.784,-0.744,-0.713,-0.84,-0.749,-0.724,-0.742,-0.705,-0.939],[0.211,0.509,0.737,0.724,0.475,0.309,0.072,-0.373,-0.36,0.09,0.727,0.566,0.246,0.226,0.387,-0.173],[0.343,0.564,0.268,0.38,0.683,1.234,0.049,-0.007,0.206,0.246,1.276,0.904,0.167,0.016,0.061,-0.057],[0.362,0.639,0.373,0.17,0.815,1.287,0.025,-0.259,-0.322,-0.207,1.14,0.932,-0.013,-0.043,-0.013,-0.308],[0.245,0.644,0.266,0.219,0.564,1.141,0.096,0.108,-0.06,0.185,1.237,0.834,-0.214,-0.021,-0.006,-0.155],[0.108,0.51,0.305,0.412,0.5,0.552,0.118,0.24,0.096,0.318,0.593,0.713,0.064,0.035,0.034,-0.034],[-0.237,0.269,0.433,0.414,0.349,0.234,0.199,0.186,0.224,0.266,0.141,0.134,0.074,0.146,0.173,-0.182]],[[0,0,0,0,0,0,0.06,0.112,0.105,0.1,0,0,0,0,0,0],[0.05,0.072,0.062,0.05,0.06,0.082,0.122,0.152,0.148,0.138,0.078,0.05,0.05,0.05,0.052,0.042],[0.108,0.06,0.115,0.13,0.098,0.142,0.202,0.19,0.185,0.202,0.21,0.11,0.05,0.048,0.05,0.128],[0.14,0.128,0.158,0.212,0.162,0.205,0.138,0.202,0.172,0.135,0.202,0.19,0.152,0.07,0.072,0.11],[0.17,0.072,0.212,0.092,0.165,0.198,0.15,0.12,0.105,0.13,0.22,0.178,0.145,0.135,0.092,0.125],[0.17,0.075,0.21,0.062,0.152,0.232,0.172,0.182,0.17,0.16,0.218,0.168,0.14,0.18,0.178,0.138],[0.128,0.128,0.15,0.17,0.13,0.115,0.048,0.122,0.088,0.082,0.11,0.122,0.135,0.035,0.048,0.1],[0.122,0.1,0.09,0.1,0.085,0.1,0.112,0.142,0.142,0.105,0.1,0.1,0.1,0.1,0.108,0.128]],[[0.305,0.323,0.298,0.303,0.313,0.348,1.03,1.62,1.459,1.418,0.336,0.292,0.28,0.258,0.277,0.255],[1.139,1.426,1.435,1.413,1.57,1.576,1.864,1.971,2.018,1.992,1.567,1.355,1.369,1.356,1.576,1.046],[1.816,1.079,1.57,1.496,1.545,2.189,3.336,3.213,3.269,3.225,2.374,1.379,0.788,0.762,0.992,2.188],[2.002,1.746,2.479,2.386,2.249,2.728,2.435,2.49,2.552,2.541,2.649,1.986,2.034,1.612,1.593,1.932],[2.157,1.219,3.118,1.529,1.892,2.682,2.422,2.327,2.3,2.456,2.88,2.089,1.687,2.248,1.763,2.131],[2.496,1.122,2.959,1.402,2.13,2.962,2.756,3.028,3.098,2.476,2.812,2.005,2.249,3.286,3.039,2.223],[2.214,1.625,1.937,2.125,1.797,1.957,1.076,1.722,1.375,1.307,1.804,1.503,1.802,0.945,0.942,1.669],[2.139,1.862,1.599,1.616,1.69,1.853,2.067,2.334,2.438,1.911,1.8,1.859,1.772,1.745,1.782,1.986]]],"spread":[[[0.442,0.49,0.437,0.552,0.411,0.354,0.449,0.419,0.343,0.379,0.328,0.311,0.324,0.338,0.362,0.344],[0.605,0.671,0.663,0.678,0.635,0.463,0.416,0.434,0.377,0.368,0.498,0.588,0.617,0.609,0.633,0.472],[0.824,0.762,0.517,0.602,0.562,0.412,0.386,0.354,0.319,0.541,0.613,0.635,0.732,0.798,0.814,0.547],[0.787,0.51,0.471,0.41,0.529,0.797,0.587,0.247,0.254,0.415,0.716,0.605,0.496,0.598,0.615,0.592],[0.698,0.569,0.498,0.666,0.489,0.738,0.581,0.464,0.433,0.383,0.575,0.576,0.464,0.463,0.441,0.566],[0.664,0.621,0.482,0.544,0.463,0.657,0.418,0.518,0.542,0.499,0.61,0.565,0.352,0.46,0.507,0.674],[0.526,0.357,0.342,0.352,0.527,0.348,0.579,0.31,0.466,0.568,0.545,0.473,0.446,0.62,0.642,0.569],[0.596,0.469,0.479,0.43,0.455,0.384,0.33,0.299,0.345,0.426,0.385,0.435,0.477,0.434,0.431,0.638]],[[0.05,0.05,0.05,0.05,0.05,0.05,0.11,0.098,0.083,0.1,0.058,0.05,0.05,0.05,0.05,0.05],[0.1,0.122,0.11,0.1,0.09,0.082,0.085,0.095,0.085,0.092,0.085,0.1,0.1,0.1,0.102,0.092],[0.108,0.1,0.115,0.12,0.095,0.105,0.087,0.075,0.072,0.087,0.125,0.122,0.1,0.098,0.095,0.105],[0.125,0.12,0.105,0.105,0.092,0.098,0.088,0.098,0.09,0.078,0.105,0.1,0.1,0.085,0.117,0.11],[0.142,0.118,0.122,0.12,0.117,0.095,0.095,0.09,0.075,0.082,0.105,0.102,0.12,0.122,0.112,0.087],[0.162,0.108,0.113,0.112,0.102,0.1,0.1,0.09,0.082,0.098,0.112,0.095,0.103,0.092,0.09,0.108],[0.105,0.103,0.1,0.108,0.115,0.098,0.082,0.102,0.09,0.105,0.1,0.105,0.107,0.085,0.098,0.1],[0.11,0.098,0.09,0.1,0.085,0.1,0.112,0.11,0.105,0.103,0.1,0.1,0.1,0.1,0.095,0.125]],[[0.245,0.259,0.278,0.232,0.236,0.283,0.881,0.745,0.623,0.759,0.304,0.24,0.236,0.23,0.234,0.221],[0.833,0.862,0.786,0.653,0.5,0.54,0.627,0.691,0.738,0.729,0.708,0.792,0.967,1.073,1.3,0.947],[0.749,0.51,0.653,0.711,0.577,0.872,1.109,0.999,0.962,0.913,1.037,0.662,0.528,0.589,0.565,0.892],[1.014,0.695,0.996,1.075,0.984,0.956,0.733,0.874,0.814,0.699,1.217,0.782,0.802,0.911,1.056,1.042],[1.2,0.724,1.316,0.982,1.059,0.864,0.568,0.674,0.604,0.57,1.316,0.954,0.577,1.019,0.911,1.101],[1.154,0.681,1.177,0.989,0.977,1.059,0.782,0.771,0.936,0.665,1.12,0.843,0.903,1.205,1.331,1.161],[0.824,0.689,0.637,0.666,0.498,0.631,0.446,0.725,0.51,0.273,0.638,0.513,0.698,0.555,0.479,0.698],[1.037,0.737,0.501,0.518,0.52,0.598,0.453,0.648,0.625,0.522,0.513,0.536,0.622,0.599,0.691,1.179]]]}}
LAYOUT = {"tmpl":{"charger":[0,0,0,0.004,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.063,0.1,0.002,0.229,0.077,0.025,0,0.01,0.034,0.03,0.003,0,0.034,0.075,0.011,0.008,0.097,0.035,0.01,0,0.032,0.011,0,0,0.016,0.047,0.03,0,0.024,0.04,0.003,0,0.031,0.014,0,0.002,0.052,0.068,0.194,0,0.033,0.011,0.006,0,0.037,0.063,0,0.002,0.015,0,0.034,0,0.009,0.002,0,0,0.012,0.022,0,0,0,0,0,0.019,0,0.001,0,0,0.006,0,0,0,0,0,0,0.002,0,0,0,0,0.01,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0.003,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0.004,0,0,0,0,0,0,0,0.001,0.024,0,0.001,0,0.006,0,0,0,0.002,0.002,0,0,0.007,0,0,0,0.002,0.001,0,0.006,0.003,0,0.001,0.001,0.004,0.011,0,0.001,0.002,0.002,0,0.008,0.005,0,0,0,0.012,0.111,0,0.001,0.001,0.005,0,0,0.001,0,0,0,0.001,0.019,0,0.002,0,0,0,0,0,0,0,0,0.001,0,0.014,0,0,0,0,0,0,0.001,0,0,0.012,0.001,0.002,0.001,0.001,0.002,0,0,0,0,0,0,0.001,0.008,0,0.001,0.002,0,0,0.001,0,0,0,0,0,0.042,0,0.002,0,0.001,0,0.002,0.001,0,0,0,0,0.006,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0.001,0,0,0.005,0,0,0.002,0,0.001,0,0,0,0,0,0,0,0.006,0,0.003,0,0,0,0.002,0,0,0,0.001,0,0.031,0,0.004,0.001,0.001,0,0.014,0.005,0,0,0,0,0.005,0,0,0,0,0,0.002,0,0,0,0.001,0.016,0,0.138,0.004,0.001,0,0.004,0.005,0,0.001,0,0.001,0.029,0.003,0.006,0.006,0.004,0.006,0,0.002,0.001,0,0,0.008,0.013,0.016,0,0.004,0.013,0.002,0,0.001,0.002,0,0,0.002,0.004,0.137,0,0.009,0.003,0.005,0,0.018,0.032,0,0,0.002,0,0.02,0,0.005,0.001,0,0,0.004,0.01,0,0,0.028,0.037,0,0.022,0.012,0.004,0,0.002,0.005,0.003,0.002,0,0.006,0.042,0.004,0.002,0.023,0.011,0.006,0,0.003,0.001,0,0,0.004,0.021,0.018,0,0.012,0.018,0.003,0,0.008,0.002,0,0,0.025,0.013,0.114,0,0.014,0.002,0.004,0,0.042,0.026,0,0,0.003,0,0.016,0,0.004,0,0,0,0.014,0.008,0,0,0,0,0,0.091,0,0,0,0.009,0,0,0.002,0,0,0,0,0.008,0,0,0,0,0,0,0,0,0,0,0.007,0,0,0,0,0,0,0.001,0,0,0,0,0.05,0,0,0.001,0.003,0,0.001,0.003,0,0,0,0,0.01,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0.254,0.225,0.007,0.014],"ir":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0.007,0,0,0,0.001,0,0,0,0,0,0,0,0.009,0,0,0,0.001,0,0,0,0,0,0,0,0.004,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0.003,0.02,0.025,0.002,0.35,0.061,0.166,0.007,0.039,0.02,0.002,0,0.002,0.013,0.007,0.002,0.024,0.038,0.007,0.003,0.007,0.003,0,0.001,0.001,0.02,0.019,0.004,0.005,0.015,0.006,0,0,0.006,0,0,0,0.012,0.112,0.003,0,0.016,0.095,0.012,0,0.001,0.004,0,0,0.009,0.114,0.004,0,0.009,0.088,0.002,0,0.004,0.004,0,0.002,0.016,0.015,0,0.024,0.06,0.055,0.006,0.01,0.01,0.002,0,0.002,0.003,0.005,0,0.005,0.004,0.002,0.003,0.002,0.004,0,0.002,0,0.001,0,0.001,0,0.002,0.001,0,0,0.004,0,0,0,0,0.002,0,0,0,0.002,0,0,0,0.001,0,0,0,0,0,0,0,0.002,0,0,0,0.001,0,0,0.001,0.001,0,0.113,0.001,0.021,0.001,0.004,0,0,0,0,0.002,0,0,0.003,0.002,0,0,0.001,0.002,0,0,0,0.013,0.003,0,0.001,0.011,0.005,0,0,0.005,0,0,0,0.01,0.067,0.002,0.001,0.005,0.129,0.025,0,0,0.001,0,0,0.013,0.103,0.007,0,0.009,0.103,0.006,0,0,0.002,0,0,0,0,0,0.117,0,0.009,0,0.005,0,0,0,0,0.016,0,0,0.004,0.001,0,0,0.001,0,0,0,0.001,0.064,0.005,0,0.002,0,0.002,0,0,0.001,0,0,0,0.015,0.034,0.001,0,0,0.057,0.002,0,0,0.003,0,0,0,0.005,0,0,0,0.002,0.002,0.001,0,0,0,0,0,0,0,0,0.002,0,0,0,0,0,0,0,0.009,0,0,0,0.001,0,0,0,0,0,0,0.001,0.044,0.002,0,0,0,0.001,0,0,0,0,0,0,0.011,0.008,0,0,0,0.036,0,0,0,0,0,0,0,0.001,0,0,0.002,0.003,0,0,0,0,0,0,0.006,0.022,0,0.407,0.025,0.133,0.005,0.023,0,0,0,0.001,0.009,0.005,0.002,0.014,0.004,0.005,0.001,0.003,0,0,0.001,0,0.015,0.01,0.002,0.007,0.002,0.003,0,0,0.003,0,0,0,0.007,0.074,0.005,0,0.002,0.099,0.023,0,0,0.003,0,0,0.005,0.096,0.007,0,0.003,0.056,0.003,0,0,0.003,0,0.001,0.013,0.01,0,0.25,0.068,0.115,0.004,0.013,0.006,0,0,0,0.023,0.003,0,0.004,0.004,0.003,0,0.004,0.001,0,0,0,0.095,0.008,0,0.004,0.002,0.003,0,0,0.005,0,0,0,0.035,0.08,0.001,0,0.007,0.101,0.008,0,0,0.003,0,0,0.016,0.123,0.005,0,0.011,0.108,0.004,0,0.006,0.004,0,0.001,0,0.001,0,0.16,0,0.014,0.001,0.005,0,0,0,0,0,0,0.001,0.012,0.002,0.002,0,0.001,0,0,0,0,0.002,0.004,0,0,0.007,0.002,0,0,0,0,0,0,0,0.048,0,0,0.002,0.047,0.005,0,0,0,0,0,0,0.018,0,0,0,0.005,0.001,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0.002,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0.025,0.025,0.012,0.438],"us_back":[0,0.004,0,0.015,0,0,0.001,0.003,0,0.021,0.002,0.003,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.002,0.001,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.013,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.005,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.002,0,0,0,0,0,0,0,0,0,0,0,0,0.004,0.215,0.002,0.263,0.002,0.025,0.004,0.036,0.043,0.209,0.029,0.002,0.003,0.004,0.11,0,0.001,0.002,0.004,0,0.004,0.032,0,0,0.023,0.005,0.017,0.003,0.036,0.005,0.002,0,0.009,0,0,0,0.01,0.223,0.029,0,0.006,0.032,0,0,0.017,0,0,0,0.004,0.047,0.004,0,0.029,0,0.008,0,0.027,0,0,0,0,0,0,0.008,0,0,0,0.003,0.005,0,0,0.004,0.001,0,0.001,0.003,0.001,0,0,0,0,0,0,0.002,0,0,0,0,0,0,0.002,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.004,0.07,0,0.026,0,0.007,0.001,0.003,0.001,0.083,0.009,0.004,0.002,0.001,0.011,0,0,0.002,0.001,0,0,0.017,0,0.003,0,0.003,0,0,0,0.002,0,0,0,0,0,0,0,0.095,0.009,0,0,0.007,0,0,0,0,0,0,0,0.015,0,0,0,0,0.001,0,0.002,0,0,0.001,0,0.009,0,0.016,0,0.001,0,0.007,0,0.004,0.001,0.009,0,0,0,0.001,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.004,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0.028,0,0.001,0,0.005,0,0,0.003,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.013,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.005,0,0,0,0.001,0,0,0,0,0.101,0.003,0.171,0,0.011,0.002,0.016,0,0.12,0.018,0.002,0.001,0.002,0.039,0,0,0.001,0.001,0,0,0.002,0,0,0.001,0.002,0.019,0.004,0.004,0.003,0.001,0,0.003,0,0,0,0,0.112,0.019,0,0,0.017,0,0,0,0,0,0,0,0.015,0,0,0,0,0.003,0,0,0,0,0,0.003,0.128,0.001,0.042,0.001,0.014,0.002,0.012,0.019,0.113,0.018,0.005,0.001,0,0,0.002,0,0,0,0,0.004,0.015,0,0,0,0.002,0,0,0.003,0.002,0,0,0.002,0,0,0,0.003,0.113,0.011,0,0,0.008,0,0,0.004,0,0,0,0.004,0.015,0,0,0.042,0,0.004,0,0.044,0,0,0,0,0.004,0,0.102,0,0.002,0,0.015,0,0.005,0,0.005,0,0.001,0.007,0.001,0,0.002,0,0.003,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.021,0.001,0,0,0.001,0,0,0,0,0,0,0,0.004,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0.025,0.008,0.45,0.017],"us_front":[0,0.002,0.002,0.249,0,0.003,0.001,0.01,0.003,0.146,0.003,0.004,0,0.002,0.002,0,0,0,0,0.003,0,0.007,0.001,0.001,0,0.005,0.051,0.002,0,0.002,0.215,0.008,0,0,0,0,0,0,0.004,0.002,0,0,0.019,0,0,0,0.006,0,0,0,0.001,0.002,0,0,0,0,0.001,0,0.002,0,0,0,0,0.003,0,0,0,0.005,0,0,0,0.007,0,0,0,0.001,0,0,0,0,0,0,0,0.008,0,0,0.001,0.006,0,0.003,0.006,0.005,0,0,0,0.002,0,0.001,0.001,0.001,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0.002,0.01,0.004,0.134,0.003,0.006,0.003,0.015,0.019,0.269,0.003,0.001,0.002,0.002,0,0,0.003,0,0,0.001,0.002,0.024,0,0.001,0,0.001,0,0,0,0.002,0.002,0,0,0.001,0,0,0,0,0,0.002,0.001,0,0,0,0,0.001,0.002,0,0,0,0,0,0,0,0,0,0.001,0.001,0.004,0,0,0,0,0.004,0.001,0,0,0.004,0.001,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0.001,0.002,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0.003,0.001,0.014,0,0.001,0.002,0,0.011,0.112,0.003,0.001,0,0.001,0,0,0,0,0,0,0.001,0.016,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0.002,0.001,0.236,0,0.001,0,0.009,0,0.066,0.002,0.002,0,0,0.001,0.001,0,0,0,0.003,0.001,0.002,0.001,0.001,0,0.001,0.018,0.001,0,0.001,0.067,0.002,0,0,0,0.001,0,0,0.002,0.002,0,0,0.004,0.001,0,0,0.001,0,0,0,0,0.001,0.001,0,0,0,0.001,0,0.001,0,0,0.007,0.001,0.079,0.002,0.002,0.001,0.009,0.004,0.13,0.005,0.003,0,0,0.001,0.001,0.002,0,0,0,0.002,0.003,0.001,0.002,0.005,0.004,0.047,0.012,0.001,0.041,0.165,0.008,0,0,0.001,0.001,0,0.001,0.005,0.003,0.002,0,0.006,0.001,0.001,0.001,0.002,0.002,0,0,0,0.001,0.006,0,0,0,0.005,0,0.001,0,0,0.001,0.003,0.236,0,0.001,0.001,0.007,0.005,0.119,0,0.001,0,0.001,0,0,0,0,0,0.003,0.002,0.007,0,0,0,0,0,0,0,0,0.002,0,0,0,0,0,0,0,0,0.002,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0.005,0.001,0.212,0.002,0.005,0.002,0.008,0.022,0.246,0.004,0.001,0,0.001,0.001,0,0,0,0,0.002,0.002,0.02,0.001,0.003,0.002,0.003,0.004,0,0.001,0.02,0.05,0,0.002,0.001,0.001,0.001,0.001,0,0.001,0.004,0.001,0,0.004,0,0,0,0.002,0,0,0,0,0,0.016,0,0,0,0.013,0.001,0.002,0,0,0.001,0,0.13,0,0.001,0,0.014,0,0.027,0.001,0.001,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0.001,0,0.002,0,0,0,0,0,0,0,0,0,0,0,0.005,0,0.002,0.003,0.002,0,0.02,0.021,0.001,0,0,0,0.002,0,0,0.002,0.001,0,0,0.002,0,0,0,0.001,0,0,0,0,0.001,0,0,0,0,0,0,0,0.001,0.035,0.083,0.347,0.035]},"UB":[0,0.1,0.2,0.3,0.4,9],"VB":[0,0.15,0.3,9],"WB":[0,0.12,0.25,0.45,9],"AB":[0,1.3,1.6,2.0,9],"labels":["grille","cap","chip","pot","usb","usfront","silver","potw","photo","socket","cled"]}
