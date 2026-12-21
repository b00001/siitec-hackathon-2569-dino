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
             "silver": 0.08, "potw": 0.14, "photo": 0.20, "socket": 0.20}
DEFAULT_THRESHOLD = 0.2
MAX_PART = {"grille": 0.30, "cap": 0.30, "chip": 0.12, "pot": 0.10, "usb": 0.12, "potw": 0.10}   # part-sized boxes

# ---- CAMERA mode: board type (first rule that matches wins; balanced type accuracy 83 %) ----
CAM_SILVER = 0.20      # "a round silver sensor" anywhere on the card -> ultrasonic front (AUC 1.00 real)
CAM_USFRONT = 0.30     # "an ultrasonic distance sensor" -> ultrasonic front
CAM_GRILLE = 0.10      # a grille box -> ultrasonic front
CAM_CAP = 0.10         # a white cap (missing grille) -> ultrasonic front (card 12 has two)
CAM_POTW = 0.35        # "a blue square trimmer potentiometer" anywhere -> IR (also when the trimpot is gone)
CAM_POT = 0.10         # "a blue square with a white cross" part -> IR
CAM_CHIP2 = 0.20       # 2nd chip box -> ultrasonic back (2-3 big chips; the others have 1); else charger
# ---- CAMERA mode: part checks (balanced accuracy on real + lamp pictures) ----
CAM_GRILLE2_OK = 0.14  # 2nd grille box below this -> a grille is missing        (84 %)
CAM_CAP_NG = 0.12      # a white plastic disc at or above this -> a grille is missing
CAM_CHIP3_OK = 0.18    # 3rd chip box below this -> an IC is missing              (92 %)
CAM_POT_OK = 0.02      # trimpot below this -> trimpot missing                     (95 %)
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


def steady(box):
    """Judge only a card that lies still: the box must match the last picture's (or come after a pause = snapshot)."""
    now = time.time()
    last, t = STATE["last_box"], STATE["last_t"]
    STATE["last_box"], STATE["last_t"] = box, now
    if last is None or now - t > SNAP_GAP:
        return True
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
        g2, cap = nth(P["grille"], 2), nth(P["cap"], 1)
        why = f"grille2 {g2:.2f} cap {cap:.2f}"
        missing = g2 < PIC_GRILLE2_OK if pictures else (g2 < CAM_GRILLE2_OK or cap >= CAM_CAP_NG)
        if missing:
            verdict = "grille"
            marks = mark(P["grille"], 1, "grille", True, "grille") + mark(P["cap"], 1, "grille", False, "grille")
        else:
            marks = mark(P["grille"], 2, "grille", True, "grille")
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
            pot = nth(P["pot"], 1)
            why, missing = f"pot {pot:.2f}", pot < CAM_POT_OK
            marks = mark(P["pot"], 1, "pot", True, "pot_ir")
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
