import time
import collections
import numpy as np
import cv2

# DINO round 2, version 2.1.
# OWLv2 looks at the whole camera picture (cutting the card out did not help it: prompt sweep, 12 Dec).
# my_filter works only inside the card: it finds the printed photo on the white paper, decides the board type from
# what OWLv2 found there (no colour rules), then checks that board's part:
#   ultrasonic front  - 2 grilles      -> missing: red
#   ultrasonic back   - 3 IC chips     -> missing: blue
#   IR sensor         - trimpot, IR LED -> missing: yellow
#   charger           - micro USB port -> missing: magenta
# Two modes, chosen by itself: CAMERA (a printed card on the table: white paper found around the photo) and
# PICTURES (the app's 20 practice pictures: no paper around and a sharp picture). OWLv2 scores are much lower on the practice pictures than on
# camera photos of the prints, so each mode has its own numbers. Numbers set on the practice pictures, the team's
# real photos and synthetic lamp scenes.

# ---- OWLv2 boxes kept for the screen (my_draw) ----
THRESHOLD = {"grille": 0.14, "cap": 0.12, "chip": 0.15, "pot": 0.02, "usb": 0.08, "usfront": 0.30,
             "silver": 0.08, "potw": 0.14, "photo": 0.20, "socket": 0.20, "cled": 0.25}
DEFAULT_THRESHOLD = 0.2
MAX_PART = {"grille": 0.30, "cap": 0.30, "silver": 0.30, "chip": 0.12, "pot": 0.10, "usb": 0.12, "potw": 0.10, "cled": 0.08}   # part-sized boxes

# ---- CAMERA mode: board type (first rule that matches wins; balanced type accuracy 83 %) ----
CAM_SILVER = 0.20      # "a round silver sensor" anywhere on the card -> ultrasonic front (AUC 1.00 real)
CAM_USFRONT = 0.30     # "an ultrasonic distance sensor" -> ultrasonic front
CAM_GRILLE = 0.10      # a grille box -> ultrasonic front
CAM_CAP = 0.10         # a white cap (missing grille) -> ultrasonic front (card 12 has two)
CAM_POTW = 0.35        # "a blue square trimmer potentiometer" anywhere -> IR (also when the trimpot is gone)
CAM_POT = 0.10         # "a blue square with a white cross" part -> IR
CAM_CHIP2 = 0.20       # 2nd chip box -> ultrasonic back (2-3 big chips; the others have 1); else charger
# ---- CAMERA mode: part checks (balanced accuracy on real + lamp pictures) ----
CAM_GRILLE2_OK = 0.14  # 2nd grille box below this -> a grille is missing (main OWLv2 rule)
CAM_GRILLE2_SURE = 0.28  # 2nd grille at or above this (with low cap) -> OWLv2 sure OK, skip pixel check
CAM_GRILLE2_MIN = 0.08   # 2nd grille below this -> OWLv2 sure NG, no pixel rescue
CAM_CAP_NG = 0.12      # a white plastic disc at or above this -> a grille is missing (main OWLv2 rule)
CAM_CAP_UNSURE = 0.07  # cap score near CAM_CAP_NG -> run / confirm pairwise pixel check
CAM_CAP_SURE = 0.18    # on-transducer cap at or above this -> OWLv2 sure NG (also min g2 for cap rescue)
CAM_SILVER_PAIR = 0.10 # fallback "round silver sensor" score to locate the 2nd transducer circle
CAM_RING_MIN_AREA = 0.0015  # minimum transducer box share of card area
CAM_RING_MIN_PX = 10   # minimum transducer box width/height in pixels
CAM_RING_INNER = 0.50  # inner ellipse radius share (inside mesh / cap, away from rim)
CAM_TEX_RATIO_NG = 0.45    # smoother/rougher relative-texture ratio below this -> flat cap (missing grille)
CAM_TEX_SOFT_NG = 0.62     # softer texture-ratio cutoff when the smoother circle is brighter or cap-like
CAM_RAW_TEX_NG = 0.70      # raw texture ratio needed for bright-cap trigger (guards glare on OK grilles)
CAM_RAW_TEX_SOFT = 0.80    # raw texture ratio guard for flat-cap / cap-confirmed triggers (guards additive glare)
CAM_CAP_MIN_BR = 0.78      # smoother box must not be much darker than the grille (guards dark shadows)
CAM_BRIGHT_RATIO_NG = 1.40 # median brightness ratio (smoother / rougher) -> bright white cap
CAM_Q30_RATIO_NG = 1.50    # 30th-percentile brightness ratio (no dark mesh holes) -> white cap
CAM_AI_BR_NG = 1.25        # min median brightness ratio when local cap score confirms a smoother box
CAM_AI_Q30_NG = 1.35       # min 30th-percentile brightness ratio when local cap confirms a smoother box
CAM_TWIN_TEX_OK = 0.76     # min relative-texture ratio between both circles to rescue borderline NG -> OK
CAM_TWIN_BR_OK = 1.18      # max median brightness ratio between both circles to rescue borderline NG -> OK
CAM_TWIN_Q30_OK = 1.20     # max 30th-percentile brightness ratio between both circles to rescue borderline NG -> OK
CAM_TWIN_MAX_Q30 = 0.70    # at least one inner circle must be darker than this share of white paper (guards 2 caps)
CAM_CHIP3_OK = 0.18    # 3rd chip box below this -> an IC is missing              (92 %)
CAM_POT_OK = 0.02      # trimpot below this -> trimpot missing                     (95 %)
CAM_POT_SURE = 0.14    # trimpot score below this is verified bright vs local mat (rejects empty dark PCB)
CAM_POT_BRIGHT = 1.02  # trimpot peak brightness vs local green mat (trimpot ~1.4-1.8, empty PCB ~0.7-1.0)
CAM_WB_FLOOR = 0.20    # damped paper white-balance floor (fraction of brightest channel; limits pure-lamp noise)
CAM_CLED_CONTRAST = 1.20  # clear LED local contrast vs surrounding mat to trust an OWLv2 clear-LED box
CAM_IRLED_DARK = 0.66  # black IR LED spot brightness vs local green mat: above this -> black IR LED missing
CAM_USB_OK = 0.08      # micro USB below this -> USB missing                       (96 %)

# ---- PICTURES mode (no paper around: the practice pictures) ----
PIC_SHARP = 420        # practice pictures are sharp (Laplacian variance >= 429); webcam frames mostly < 400
PIC_SILVER = 0.08      # front: 0.10-0.28 on every front picture, <= 0.06 on the others
PIC_PHOTO = 0.20       # IR: "a dark photodiode" 0.24-0.41 on IR, <= 0.13 on back / charger
PIC_POTW = 0.35        # IR: trimmer potentiometer anywhere 0.37-0.59 on IR, <= 0.33 on back / charger
PIC_SOCKET = 0.20      # charger: "a USB socket" 0.24-0.37 on chargers, <= 0.17 on the backs; else back
PIC_GRILLE2_OK = 0.08  # 2nd grille: 0.11-0.18 with both grilles, <= 0.06 with one
PIC_POT_OK = 0.14      # trimmer potentiometer part box: 0.17-0.23 with it, 0.11 without
PIC_USB_OK = 0.10      # micro USB: 0.12-0.17 with it, <= 0.08 without
PIC_DARK_V = 60        # OpenCV: "dark" = brightness below this (0-255)
PIC_IC_BLOB = 0.002    # an IC = a dark blob at least this share of the picture; 3 or more = all ICs there
PIC_IRLED_OK = 0.013   # biggest dark blob share: black IR LED there ~0.02, missing ~0.008

VOTE = 5               # last N decisions, majority wins (steadier lights)
STEADY_IOU = 0.85      # the card box must stay this still between pictures before we judge it
SNAP_GAP = 1.0         # seconds: a picture this long after the last one is a snapshot -> judged at once
NEW_CARD_IOU = 0.5     # card box overlap below this between pictures = a different card: votes start again

COLORS = {"OK": [0, 255, 0], "grille": [255, 0, 0], "ic": [0, 0, 255],
          "pot_ir": [255, 255, 0], "usb": [255, 0, 255]}

# PDF page 27 (light code): red LED says OK / NG, the RGB colour says which part is missing
LIGHTS = {"OK":     ["LED R 0", "RGB 0 255 0"],      # every part in place
          "grille": ["LED R 1", "RGB 255 0 0"],      # ultrasonic sensor grille missing
          "ic":     ["LED R 1", "RGB 0 0 255"],      # IC chip missing
          "pot_ir": ["LED R 1", "RGB 255 255 0"],    # blue trimpot or IR LED missing
          "usb":    ["LED R 1", "RGB 255 0 255"]}    # micro USB port missing

STATE = {"kind": "?", "verdict": None, "why": "", "mode": "?", "card_box": None, "card_full": True,
         "last_box": None, "last_t": 0.0}
HISTORY = collections.deque(maxlen=VOTE)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def find_card(rgb):
    """The printed photo = the big region clearly darker than the white paper / table around it. The brightest
    channel is used, so it works under any lamp colour (paper reflects every colour more than the photo)."""
    h, w = rgb.shape[:2]
    g = cv2.GaussianBlur(rgb.max(2), (0, 0), 3)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (g < t).astype(np.uint8)
    k = max(3, int(min(h, w) * 0.02)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return {"full": True, "box": (0, 0, w, h)}
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, bw, bh, area = st[i]
    frac = area / (w * h)
    touches = (x <= 2) + (y <= 2) + (x + bw >= w - 2) + (y + bh >= h - 2)
    spans = bw >= 0.92 * w and bh >= 0.92 * h         # the "photo" fills the whole frame (black practice pictures)
    if frac > 0.6 or touches >= 3 or frac < 0.04 or spans:   # no paper around it (practice pictures): whole frame
        return {"full": True, "box": (0, 0, w, h)}
    m = int(0.04 * max(bw, bh))
    return {"full": False, "box": (max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m))}


def my_preprocess(image):
    """OWLv2 sees the whole picture as it is (that scored best). Here we only find the card for my_filter."""
    c = find_card(image)
    STATE["card_box"], STATE["card_full"] = c["box"], c["full"]
    return image


def in_card(d):
    x0, y0, x1, y1 = STATE["card_box"] or (0, 0, 1e9, 1e9)
    a, b, c, e = d["box"]
    return x0 <= (a + c) / 2 <= x1 and y0 <= (b + e) / 2 <= y1


def parts_in_card(detections, label):
    """This label's boxes inside the card and part-sized (not a whole-board box), best first, one per spot."""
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
    """Best score of this label anywhere on the card (any box size)."""
    return max([d["score"] for d in detections if d["label"] == label and in_card(d)] or [0.0])


def nth(boxes, n):
    return boxes[n - 1]["score"] if len(boxes) >= n else 0.0


def board_type(P, D, pictures):
    if pictures:
        if top(D, "silver") >= PIC_SILVER:
            return "us_front"
        if top(D, "photo") >= PIC_PHOTO or top(D, "potw") >= PIC_POTW:
            return "ir"
        if top(D, "socket") >= PIC_SOCKET:
            return "charger"
        return "us_back"
    if top(D, "silver") >= CAM_SILVER or top(D, "usfront") >= CAM_USFRONT or nth(P["grille"], 1) >= CAM_GRILLE \
            or nth(P["cap"], 1) >= CAM_CAP:
        return "us_front"
    if top(D, "potw") >= CAM_POTW or nth(P["pot"], 1) >= CAM_POT:
        return "ir"
    if nth(P["chip"], 2) >= CAM_CHIP2:
        return "us_back"
    return "charger"


def dark_blobs(image):
    """Dark (not coloured: just dark) blobs, biggest first, as a share of the picture. Practice pictures only."""
    v = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 2]
    dark = (v < PIC_DARK_V).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    return sorted((s[4] / dark.size for s in st[1:]), reverse=True)


def _ir_photo_geom(rgb, card_box, card_full):
    """Printed photo silhouette, oriented axes (u long, v short) and lamp-compensated brightness inside card_box."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in (card_box or (0, 0, w, h))]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    rx0, ry0, rx1, ry1 = x0, y0, x1, y1
    photo, paper = None, None
    if not card_full:
        pad = int(0.08 * max(x1 - x0, y1 - y0))
        rx0, ry0, rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        roi = rgb[ry0:ry1, rx0:rx1]
        g = cv2.GaussianBlur(roi.max(2), (0, 0), 3)
        t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = (g < t).astype(np.uint8)
        k = max(3, int(min(h, w) * 0.02)) | 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
        cx0, cy0 = int((x0 - rx0) + 0.2 * (x1 - x0)), int((y0 - ry0) + 0.2 * (y1 - y0))
        cx1, cy1 = int((x0 - rx0) + 0.8 * (x1 - x0)), int((y0 - ry0) + 0.8 * (y1 - y0))
        best_i, best_cnt = 0, 0
        if n > 1 and cy1 > cy0 and cx1 > cx0:
            mid = lab[cy0:cy1, cx0:cx1]
            for i in range(1, n):
                cnt = int((mid == i).sum())
                if cnt > best_cnt:
                    best_i, best_cnt = i, cnt
        if best_i > 0 and st[best_i, 4] >= 100:
            raw_photo = (lab == best_i).astype(np.uint8)
            photo = np.zeros_like(raw_photo)
            cnts = cv2.findContours(raw_photo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            cv2.drawContours(photo, cnts, -1, 1, -1)
            ring = cv2.dilate(photo, np.ones((3 * k, 3 * k), np.uint8)) & (1 - photo) & (g >= t).astype(np.uint8)
            if int(ring.sum()) >= 50:
                paper = np.percentile(roi[ring > 0], 75, axis=0).astype(np.float32)
    if photo is None:
        rx0, ry0, rx1, ry1 = x0, y0, x1, y1
        roi = rgb[ry0:ry1, rx0:rx1]
        photo = np.ones(roi.shape[:2], np.uint8)
    else:
        roi = rgb[ry0:ry1, rx0:rx1]
    if paper is None:
        paper = np.percentile(roi.reshape(-1, 3), 98, axis=0).astype(np.float32)
    rh, rw = roi.shape[:2]
    psum = int(photo.sum())
    if not card_full and 0 < psum < rh * rw:
        pts = np.column_stack(np.where(photo > 0))[:, ::-1].astype(np.float32)
        box4 = cv2.boxPoints(cv2.minAreaRect(pts))
        c = box4.mean(axis=0).astype(np.float32)
        e0, e1 = box4[1] - box4[0], box4[2] - box4[1]
        l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
        if l0 >= l1:
            u, v, wp, hp = (e0 / max(l0, 1.0)).astype(np.float32), (e1 / max(l1, 1.0)).astype(np.float32), l0, l1
        else:
            u, v, wp, hp = (e1 / max(l1, 1.0)).astype(np.float32), (e0 / max(l0, 1.0)).astype(np.float32), l1, l0
    else:
        c = np.array([rw / 2.0, rh / 2.0], np.float32)
        if rw >= rh:
            u, v, wp, hp = np.array([1.0, 0.0], np.float32), np.array([0.0, 1.0], np.float32), float(rw), float(rh)
        else:
            u, v, wp, hp = np.array([0.0, 1.0], np.float32), np.array([1.0, 0.0], np.float32), float(rh), float(rw)
    if wp < 20 or hp < 20:
        return None
    ek = max(3, int(round(0.06 * hp)) | 1)
    inner = cv2.erode(photo, np.ones((ek, ek), np.uint8))
    if int(inner.sum()) < 50:
        inner = photo
    pmax = max(float(paper.max()), 1.0)
    denom = np.maximum(paper, max(CAM_WB_FLOOR * pmax, 25.0))
    wb = np.clip(roi.astype(np.float32) / denom[None, None, :], 0.0, 1.5)
    wb_v = wb.max(axis=2)
    wb_gray = 0.299 * wb[..., 0] + 0.587 * wb[..., 1] + 0.114 * wb[..., 2]
    mat_v = max(float(np.median(wb_v[inner > 0])), 1e-4)
    mat_g = max(float(np.median(wb_gray[inner > 0])), 1e-4)
    ks_cl = max(3, int(round(0.08 * hp)) | 1)
    ks_bg = max(ks_cl + 2, int(round(0.32 * hp)) | 1)
    ks_dk = max(3, int(round(0.06 * hp)) | 1)
    g_clean = np.where(inner > 0, wb_gray, mat_g).astype(np.float32)
    sm_g = cv2.blur(g_clean, (ks_cl, ks_cl))
    bg_g = np.maximum(cv2.blur(g_clean, (ks_bg, ks_bg)), 1e-4)
    sm_v = cv2.blur(np.where(inner > 0, wb_v, mat_v).astype(np.float32), (ks_dk, ks_dk))
    return dict(rx0=rx0, ry0=ry0, rw=rw, rh=rh, c=c, u=u, v=v, wp=wp, hp=hp, inner=inner,
                wb_v=wb_v, wb_gray=wb_gray, sm_g=sm_g, bg_g=bg_g, sm_v=sm_v, mat_v=mat_v, mat_g=mat_g)


def check_ir_camera(rgb, P, card_box, card_full):
    """Camera-mode IR check: verify trimpot, then find the clear LED and check beside it for the dark black IR LED."""
    geom = _ir_photo_geom(rgb, card_box, card_full)
    if geom is None:
        pot = nth(P["pot"], 1)
        pot_ok = pot >= CAM_POT_OK
        return pot_ok, pot, (P["pot"][0]["box"] if pot_ok else None), False, True, 0.0, None

    rx0, ry0, rw, rh = geom["rx0"], geom["ry0"], geom["rw"], geom["rh"]
    c, u, v, wp, hp = geom["c"], geom["u"], geom["v"], geom["wp"], geom["hp"]
    inner, wb_v, wb_gray = geom["inner"], geom["wb_v"], geom["wb_gray"]
    sm_g, bg_g, sm_v = geom["sm_g"], geom["bg_g"], geom["sm_v"]
    contrast = sm_g / bg_g

    yy, xx = np.mgrid[0:rh, 0:rw]
    dx = xx.astype(np.float32) - c[0]
    dy = yy.astype(np.float32) - c[1]
    du_px = dx * u[0] + dy * u[1]
    dv_px = dx * v[0] + dy * v[1]
    su = du_px / max(wp, 1.0)
    sv = dv_px / max(hp, 1.0)

    # 1) Trimpot check: keep OWLv2 pot box, rejecting low-score boxes on dark empty PCB
    pot_score, pot_box, pot_dark = nth(P["pot"], 1), None, False
    for d in P["pot"]:
        if d["score"] < CAM_POT_OK:
            break
        if d["score"] < CAM_POT_SURE:
            bx0, by0, bx1, by1 = d["box"]
            mx, my = 0.1 * (bx1 - bx0), 0.1 * (by1 - by0)
            ix0, iy0 = max(0, int(bx0 + mx) - rx0), max(0, int(by0 + my) - ry0)
            ix1, iy1 = min(rw, int(bx1 - mx) - rx0), min(rh, int(by1 - my) - ry0)
            if ix1 > ix0 and iy1 > iy0:
                pc = np.array([(ix0 + ix1) / 2.0, (iy0 + iy1) / 2.0], np.float32)
                p_su = float(np.dot(pc - c, u)) / max(wp, 1.0)
                pref = (inner > 0) & (np.abs(su - p_su) <= 0.12) & (np.abs(sv) >= 0.24) & (np.abs(sv) <= 0.42)
                loc_g = max(float(np.median(wb_gray[pref])) if int(pref.sum()) >= 30 else geom["mat_g"], 1e-4)
                if float(sm_g[iy0:iy1, ix0:ix1].max()) < CAM_POT_BRIGHT * loc_g:
                    pot_dark = True
                    continue
        pot_score, pot_box = d["score"], d["box"]
        break
    pot_ok = pot_box is not None

    # 2) Find the clear LED (OWLv2 box first, else highest local-contrast bright blob at the photo ends)
    led_xy = None
    for d in P.get("cled", []):
        if pot_box is not None and iou(d["box"], pot_box) >= 0.2:
            continue
        bx0, by0, bx1, by1 = d["box"]
        ix0, iy0 = max(0, int(bx0) - rx0), max(0, int(by0) - ry0)
        ix1, iy1 = min(rw, int(bx1) - rx0), min(rh, int(by1) - ry0)
        if ix1 - ix0 < 4 or iy1 - iy0 < 4:
            continue
        bc = np.array([(ix0 + ix1) / 2.0, (iy0 + iy1) / 2.0], np.float32)
        b_su = float(np.dot(bc - c, u)) / max(wp, 1.0)
        b_sv = float(np.dot(bc - c, v)) / max(hp, 1.0)
        if max(wp, hp) / max(min(wp, hp), 1.0) < 1.15 and abs(b_sv) > abs(b_su):
            u, v, wp, hp = v, u, hp, wp
            du_px, dv_px = dv_px, du_px
            su, sv = du_px / max(wp, 1.0), dv_px / max(hp, 1.0)
            b_su, b_sv = b_sv, b_su
        if not (0.18 <= abs(b_su) <= 0.48 and abs(b_sv) <= 0.30):
            continue
        sub = np.where(inner[iy0:iy1, ix0:ix1] > 0, contrast[iy0:iy1, ix0:ix1], -1.0)
        if sub.size == 0 or float(sub.max()) < CAM_CLED_CONTRAST:
            continue
        py, px = np.unravel_index(int(np.argmax(sub)), sub.shape)
        led_xy = np.array([float(ix0 + px), float(iy0 + py)], np.float32)
        break

    if led_xy is None:
        outer = (inner > 0) & (np.abs(su) >= 0.26) & (np.abs(su) <= 0.44) & (np.abs(sv) <= 0.24)
        if max(wp, hp) / max(min(wp, hp), 1.0) < 1.15:
            outer_alt = (inner > 0) & (np.abs(sv) >= 0.26) & (np.abs(sv) <= 0.44) & (np.abs(su) <= 0.24)
            v1 = float(contrast[outer].max()) if outer.any() else 0.0
            v2 = float(contrast[outer_alt].max()) if outer_alt.any() else 0.0
            if v2 > v1:
                u, v, wp, hp = v, u, hp, wp
                du_px, dv_px = dv_px, du_px
                su, sv = du_px / max(wp, 1.0), dv_px / max(hp, 1.0)
                outer = outer_alt
        if not outer.any():
            return pot_ok, pot_score, pot_box, pot_dark, True, 0.0, None
        py, px = np.unravel_index(int(np.argmax(np.where(outer, contrast, -1.0))), contrast.shape)
        led_xy = np.array([float(px), float(py)], np.float32)

    # 3) Check side-by-side next to the clear LED (trimpot / centerline side) for the dark black IR LED
    su_l = float(np.dot(led_xy - c, u)) / max(wp, 1.0)
    sv_l = float(np.dot(led_xy - c, v)) / max(hp, 1.0)
    sign_u = 1.0 if su_l >= 0 else -1.0
    s_target = -1.0 if sv_l >= 0 else 1.0
    if pot_box is not None:
        px0, py0, px1, py1 = pot_box
        pc = np.array([(px0 + px1) / 2.0 - rx0, (py0 + py1) / 2.0 - ry0], np.float32)
        if abs(float(np.dot(pc - c, u))) < 0.25 * wp:
            dv_pot = float(np.dot(pc - led_xy, v))
            if abs(dv_pot) >= 0.04 * hp:
                s_target = 1.0 if dv_pot > 0 else -1.0

    lx, ly = led_xy[0], led_xy[1]
    du_out = ((xx.astype(np.float32) - lx) * u[0] + (yy.astype(np.float32) - ly) * u[1]) * sign_u / max(wp, 1.0)
    dv_tgt = ((xx.astype(np.float32) - lx) * v[0] + (yy.astype(np.float32) - ly) * v[1]) * s_target / max(hp, 1.0)

    tgt_v = (inner > 0) & (dv_tgt >= 0.10) & (dv_tgt <= 0.24)
    tgt_mask = tgt_v & (du_out >= -0.02) & (du_out <= 0.08) & (np.abs(su) >= 0.295)
    if int(tgt_mask.sum()) < 10:
        tgt_mask = tgt_v & (du_out >= 0.00) & (du_out <= 0.08)
    if int(tgt_mask.sum()) < 10:
        return pot_ok, pot_score, pot_box, pot_dark, True, 0.0, None

    ref_u = (du_out >= -0.04) & (du_out <= 0.09)
    ref_mask = (inner > 0) & ref_u & (
        ((dv_tgt >= -0.28) & (dv_tgt <= -0.12)) | ((dv_tgt >= 0.27) & (dv_tgt <= 0.39))
    )
    local_mat = max(float(np.median(wb_v[ref_mask])) if int(ref_mask.sum()) >= 30 else geom["mat_v"], 1e-4)

    ratio = float(sm_v[tgt_mask].min()) / local_mat
    ir_ok = ratio <= CAM_IRLED_DARK
    ys, xs = np.where(tgt_mask)
    h, w = rgb.shape[:2]
    ir_box = [max(0, rx0 + int(xs.min())), max(0, ry0 + int(ys.min())),
              min(w, rx0 + int(xs.max()) + 1), min(h, ry0 + int(ys.max()) + 1)]
    if ir_box[2] <= ir_box[0] or ir_box[3] <= ir_box[1]:
        ir_box = None
    return pot_ok, pot_score, pot_box, pot_dark, ir_ok, ratio, ir_box


def _lamp_white(rgb, card_box):
    """Estimate the lamp's RGB colour from the brightest 5% of pixels around the card (local white paper ~= 1)."""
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
    """Scale-aware fine mesh texture (DoG locked to transducer radius r_ref) and lamp-invariant brightness."""
    h, w = rgb.shape[:2]
    x1, y1 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    x2, y2 = min(w, int(round(box[2]))), min(h, int(round(box[3])))
    bw, bh = x2 - x1, y2 - y1
    if bw < CAM_RING_MIN_PX or bh < CAM_RING_MIN_PX:
        return None
    crop = rgb[y1:y2, x1:x2]
    if u is None:
        patch = crop.max(axis=2).astype(np.float32) / np.float32(255.0)
    else:
        patch = (crop.astype(np.float32) @ u) / np.float32(norm)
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
    if w < CAM_RING_MIN_PX or h < CAM_RING_MIN_PX:
        return False
    return 0.50 <= w / h <= 2.0 and (w * h) / card_area >= CAM_RING_MIN_AREA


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
    """True when a cap box overlaps or sits centered inside a transducer ring box."""
    if iou(cap_box, ring_box) >= 0.20:
        return True
    cx, cy = (cap_box[0] + cap_box[2]) / 2.0, (cap_box[1] + cap_box[3]) / 2.0
    return ring_box[0] <= cx <= ring_box[2] and ring_box[1] <= cy <= ring_box[3]


def _find_ring_pair(P, card_area, allow_alt=True):
    """Best geometrically valid pair of round transducer circles: two grilles, or 1 grille + 1 silver/cap sibling."""
    grilles = [d for d in P["grille"] if _is_ring_box(d, card_area)]
    for i, b1 in enumerate(grilles):
        for b2 in grilles[i + 1:]:
            if _is_sibling_pair(b1, b2):
                return b1, b2, "grille"
    if allow_alt and grilles and grilles[0]["score"] >= CAM_GRILLE:
        b1 = grilles[0]
        alts = ([d for d in P["silver"] if d["score"] >= CAM_SILVER_PAIR] +
                [d for d in P["cap"] if d["score"] >= CAM_CAP_UNSURE])
        alts.sort(key=lambda d: -d["score"])
        for b2 in alts:
            if _is_ring_box(b2, card_area) and _is_sibling_pair(b1, b2):
                return b1, b2, b2["label"]
    return None


def check_grille_camera(image, P, card_box):
    """Camera-mode ultrasonic front check: OWLv2 grille2/cap is the main rule; when OWLv2 is unsure (scores near
    the thresholds), compare scale-aware texture and brightness of the two round transducers on the same board."""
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
    r_ref = 0.5 * (r1 + r2)
    s1, s2 = _ring_stats(image, u, norm, b1["box"], r_ref), _ring_stats(image, u, norm, b2["box"], r_ref)
    if s1 is None or s2 is None:
        return base_missing, base_why, base_marks

    if s1["rel_tex"] <= s2["rel_tex"]:
        lo_box, lo, hi_box, hi = b1, s1, b2, s2
    else:
        lo_box, lo, hi_box, hi = b2, s2, b1, s1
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
        pair_src == "grille"
        and b1["score"] >= CAM_GRILLE2_OK
        and pair_g2 >= CAM_GRILLE2_MIN
        and tex_r >= CAM_TWIN_TEX_OK
        and (1.0 / CAM_TWIN_BR_OK) <= br_r <= CAM_TWIN_BR_OK
        and (1.0 / CAM_TWIN_Q30_OK) <= q30_r <= CAM_TWIN_Q30_OK
        and min(lo["q30"], hi["q30"]) < CAM_TWIN_MAX_Q30
    )

    why = f"g2 {g2:.2f} cap {cap:.2f}({cap_lo:.2f}) texR {tex_r:.2f} rawR {raw_tex_r:.2f} brR {br_r:.2f} q30R {q30_r:.2f}"
    ok_marks = [dict(b1, part="grille", ok=True, ng="grille"), dict(b2, part="grille", ok=True, ng="grille")]
    cap_marks = [dict(hi_box, part="grille", ok=True, ng="grille"), dict(lo_box, part="grille", ok=False, ng="grille")]

    if not base_missing:
        if looks_like_cap:
            return True, why, cap_marks
        return False, why, ok_marks

    if g2 >= CAM_GRILLE2_OK and cap_rel < CAM_CAP_NG and pair_g2 >= CAM_GRILLE2_OK:
        if not looks_like_cap:
            return False, why, ok_marks
        return True, why, cap_marks

    if g2 >= CAM_GRILLE2_OK and cap_pair >= CAM_CAP_NG:
        if cap_rel < CAM_CAP_SURE and pair_g2 >= CAM_CAP_SURE and pair_g2 > cap_rel and looks_like_twins:
            return False, why, ok_marks
        return True, why, base_marks

    if g2 < CAM_GRILLE2_OK and cap == 0.0 and looks_like_twins:
        return False, why, ok_marks

    return True, why, base_marks


def steady(box):
    """Judge only a card that lies still: the box must match the last picture's (or come after a pause = snapshot)."""
    now = time.time()
    last, t = STATE["last_box"], STATE["last_t"]
    STATE["last_box"], STATE["last_t"] = box, now
    if last is None or now - t > SNAP_GAP:
        HISTORY.clear()                               # a snapshot / first picture: judge it on its own
        return True
    if iou(box, last) < NEW_CARD_IOU:                 # the card box jumped: a new card, forget the old votes
        HISTORY.clear()
    return iou(box, last) >= STEADY_IOU


def mark(boxes, n, part, ok, ng):
    return [dict(d, part=part, ok=ok, ng=ng) for d in boxes[:n]]


def my_filter(image, detections):
    if STATE["card_box"] is None:                     # my_preprocess did not run (should not happen)
        my_preprocess(image)
    pictures = bool(STATE["card_full"]) and \
        cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var() >= PIC_SHARP
    STATE["mode"] = "pictures" if pictures else "camera"
    P = {k: parts_in_card(detections, k) for k in MAX_PART}
    kind = board_type(P, detections, pictures)
    verdict, why, marks = "OK", "", []
    if kind == "us_front":
        if pictures:
            g2, cap = nth(P["grille"], 2), nth(P["cap"], 1)
            why = f"grille2 {g2:.2f} cap {cap:.2f}"
            missing = g2 < PIC_GRILLE2_OK
            if missing:
                verdict = "grille"
                marks = mark(P["grille"], 1, "grille", True, "grille") + mark(P["cap"], 1, "grille", False, "grille")
            else:
                marks = mark(P["grille"], 2, "grille", True, "grille")
        else:
            missing, why, marks = check_grille_camera(image, P, STATE["card_box"])
            if missing:
                verdict = "grille"
    elif kind == "us_back":
        if pictures:
            ics = sum(1 for a in dark_blobs(image) if a >= PIC_IC_BLOB)
            why, missing = f"IC blobs {ics}", ics < 3
        else:
            c3 = nth(P["chip"], 3)
            why, missing = f"chip3 {c3:.2f}", c3 < CAM_CHIP3_OK
        marks = mark(P["chip"], 2 if missing else 3, "ic", True, "ic")
        if missing:
            verdict = "ic"
    elif kind == "ir":
        if pictures:
            pot = nth(P["potw"], 1)
            blobs = dark_blobs(image)
            irled = blobs[0] if blobs else 0.0
            why = f"pot {pot:.2f} IR LED {irled:.3f}"
            missing = pot < PIC_POT_OK or irled < PIC_IRLED_OK
            marks = mark(P["potw"], 1, "pot", True, "pot_ir")
        else:
            pot_ok, pot, pot_box, pot_dark, ir_ok, ir_ratio, ir_box = check_ir_camera(
                image, P, STATE["card_box"], STATE["card_full"])
            why = f"pot {pot:.2f}{'(dark)' if pot_dark and not pot_ok else ''} irled {ir_ratio:.2f}"
            missing = (not pot_ok) or (not ir_ok)
            if pot_box is not None:
                marks = [{"label": "pot", "score": pot, "box": list(pot_box),
                          "part": "pot", "ok": True, "ng": "pot_ir"}]
            elif P["pot"]:
                marks = mark(P["pot"], 1, "pot", False, "pot_ir")
            if ir_box is not None:
                marks.append({"label": "irled", "score": round(max(0.0, 1.0 - ir_ratio), 2),
                              "box": ir_box, "part": "irled", "ok": ir_ok, "ng": "pot_ir"})
        if missing:
            verdict = "pot_ir"
    else:
        usb = nth(P["usb"], 1)
        why = f"usb {usb:.2f}"
        if usb < (PIC_USB_OK if pictures else CAM_USB_OK):
            verdict = "usb"
        else:
            marks = mark(P["usb"], 1, "usb", True, "usb")
    if not steady(STATE["card_box"]):
        verdict, why = None, why + " (card moving: wait)"
    STATE.update(kind=kind, verdict=verdict, why=why)
    rest = [d for d in detections if d["score"] >= THRESHOLD.get(d["label"], DEFAULT_THRESHOLD) and
            all(iou(d["box"], m["box"]) < 0.5 for m in marks)][:10]
    return marks + rest


def my_control(found, sensors):
    """Light code from the PDF, both lights every time. While the card is still moving: keep the lights."""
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
    """Every checked part gets its own box: green = the part is there, otherwise the colour of its LED code
    (red grille, blue IC, yellow trimpot / IR LED, magenta micro USB). Other AI boxes: thin grey.
    The card gets a frame in the colour of the decision, with the decision written on top."""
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
    return img
