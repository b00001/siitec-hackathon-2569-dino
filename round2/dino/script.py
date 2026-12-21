import time
import collections
import numpy as np
import cv2

# Rough version 1: board type from the background colour, then one check per board type.
#   grey  background + little board-blue -> ultrasonic FRONT : OWLv2 [grille] score       -> NG red
#   grey  background + much  board-blue  -> ultrasonic BACK  : count black IC blobs       -> NG blue
#   green background                     -> IR sensor        : light-blue trimpot + black IR LED -> NG yellow
#   dark  background                     -> charger          : OWLv2 [usb] score          -> NG purple

THRESHOLD = {"grille": 0.3, "usb": 0.1, "chip": 0.3, "pot": 0.3, "led": 0.3}
DEFAULT_THRESHOLD = 0.2
MIN_SIZE = 0.001
MAX_SIZE = 0.9
MAX_BOXES = 10
OVERLAP = 1.0

GRILLE_OK = 0.4        # best grille score: both grilles in place scores ~0.5-0.6, one missing ~0.25
USB_OK = 0.1           # best usb score: port present ~0.12-0.17, missing ~0.06-0.08
BACK_BLUE = 0.10       # share of saturated board-blue pixels: back of HC-SR04 ~0.14, front ~0.04-0.07
IC_BLOB = 0.002        # an IC = dark blob at least this share of the picture
IC_COUNT_OK = 3
POT_OK = 0.012         # light-blue trimpot pixels share: present ~0.022, missing ~0.005
IRLED_OK = 0.013       # biggest black blob share: black IR LED present ~0.02, missing ~0.008
VOTE = 5               # last N decisions, majority wins (steadier lights on the live camera)

COLORS = {"OK": [0, 255, 0], "grille": [255, 0, 0], "ic": [0, 0, 255],
          "pot_ir": [255, 255, 0], "usb": [255, 0, 255]}

STATE = {"kind": "?", "verdict": "OK", "why": ""}
HISTORY = collections.deque(maxlen=VOTE)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def my_preprocess(image):
    return image


def board_kind(image):
    """'ir', 'charger', 'us_front' or 'us_back' from the colour around the edge of the picture."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, w = hsv.shape[:2]
    b = max(4, int(min(h, w) * 0.06))
    edge = np.concatenate([hsv[:b].reshape(-1, 3), hsv[-b:].reshape(-1, 3),
                           hsv[:, :b].reshape(-1, 3), hsv[:, -b:].reshape(-1, 3)])
    _, s, v = np.median(edge, axis=0)
    if s > 100:
        return "ir", hsv
    if v < 60:
        return "charger", hsv
    H, S = hsv[..., 0], hsv[..., 1]
    blue = ((H >= 95) & (H <= 125) & (S > 170)).mean()
    return ("us_back" if blue > BACK_BLUE else "us_front"), hsv


def dark_blobs(hsv, v_max=60):
    dark = (hsv[..., 2] < v_max).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    area = dark.size
    return sorted((s[4] / area for s in st[1:]), reverse=True)


def my_filter(image, detections):
    h, w = image.shape[:2]
    keep = []
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        size = (x2 - x1) * (y2 - y1) / (w * h)
        if d["score"] < THRESHOLD.get(d["label"], DEFAULT_THRESHOLD):
            continue
        if size < MIN_SIZE or size > MAX_SIZE:
            continue
        keep.append(d)
    keep.sort(key=lambda d: d["score"], reverse=True)
    final = []
    for d in keep:
        if any(iou(d["box"], k["box"]) > OVERLAP for k in final):
            continue
        final.append(d)

    # ---- decide on this picture ----
    best = {}
    for d in detections:
        best[d["label"]] = max(best.get(d["label"], 0.0), d["score"])
    kind, hsv = board_kind(image)
    verdict, why = "OK", ""
    if kind == "us_front":
        why = f"grille {best.get('grille', 0):.2f}"
        if best.get("grille", 0) < GRILLE_OK:
            verdict = "grille"
    elif kind == "us_back":
        ics = sum(1 for a in dark_blobs(hsv) if a >= IC_BLOB)
        why = f"ICs {ics}"
        if ics < IC_COUNT_OK:
            verdict = "ic"
    elif kind == "ir":
        H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        pot = ((H >= 95) & (H <= 115) & (S >= 60) & (S <= 170) & (V >= 170)).mean()
        blobs = dark_blobs(hsv)
        irled = blobs[0] if blobs else 0.0
        why = f"pot {pot:.3f} irled {irled:.3f}"
        if pot < POT_OK or irled < IRLED_OK:
            verdict = "pot_ir"
    else:
        why = f"usb {best.get('usb', 0):.2f}"
        if best.get("usb", 0) < USB_OK:
            verdict = "usb"
    STATE.update(kind=kind, verdict=verdict, why=why)
    return final[:MAX_BOXES]


def my_control(found, sensors):
    HISTORY.append(STATE["verdict"])
    verdict = collections.Counter(HISTORY).most_common(1)[0][0]
    r, g, b = COLORS[verdict]
    red = "LED R 0" if verdict == "OK" else "LED R 1"
    print(STATE["kind"], STATE["why"], "->", verdict)
    return [red, f"RGB {r} {g} {b}"]


def my_draw(image, found, answers):
    img = image.copy()
    t = max(2, img.shape[0] // 300)
    for d in found:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 140, 0), t)
        cv2.putText(img, f'{d["label"]} {d["score"]:.2f}', (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, t / 4, (255, 140, 0), max(1, t // 2), cv2.LINE_AA)
    v = STATE["verdict"]
    color = (0, 200, 0) if v == "OK" else (255, 0, 0)
    cv2.putText(img, f'{STATE["kind"]}: {"OK" if v == "OK" else "NG " + v}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return img
