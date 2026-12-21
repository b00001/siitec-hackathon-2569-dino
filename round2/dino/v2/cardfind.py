"""v2 building blocks for my_preprocess (pasted into script.py later): find the printed photo of the card in the camera
frame and correct the light with the white paper around it. OpenCV/NumPy only; nothing is learned or memorised.

find_card(rgb)  -> dict(full=bool, box=(x0, y0, x1, y1), rect=minAreaRect, paper=(r, g, b) white reference)
correct(rgb, white)  -> picture with the paper made neutral white (gain per channel, capped)
"""
import cv2
import numpy as np


def find_card(rgb):
    """The printed photo is the big region clearly darker than the white paper / table around it, in every lamp colour
    (the paper reflects every colour of the lamp more than the photo does), so use the brightest channel."""
    h, w = rgb.shape[:2]
    g = cv2.GaussianBlur(rgb.max(2), (0, 0), 3)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (g < t).astype(np.uint8)
    k = max(3, int(min(h, w) * 0.02)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return {"full": True, "box": (0, 0, w, h), "rect": None, "paper": None, "area": 0.0}
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, bw, bh, area = st[i]
    frac = area / (w * h)
    touches = (x <= 2) + (y <= 2) + (x + bw >= w - 2) + (y + bh >= h - 2)
    if frac > 0.6 or touches >= 3 or frac < 0.04:
        # no white paper around (the practice pictures themselves) or nothing card-like: use the whole frame
        return {"full": True, "box": (0, 0, w, h), "rect": None, "paper": None, "area": float(frac)}
    pts = np.column_stack(np.where(lab == i))[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    m = int(0.04 * max(bw, bh))                                   # a little margin around the photo
    box = (max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m))
    # paper reference: bright pixels in a ring just outside the photo
    ring = cv2.dilate((lab == i).astype(np.uint8), np.ones((4 * k, 4 * k), np.uint8)) - \
        cv2.dilate((lab == i).astype(np.uint8), np.ones((k, k), np.uint8))
    px = rgb[ring > 0].reshape(-1, 3)
    paper = np.percentile(px, 90, axis=0) if len(px) > 50 else None
    return {"full": False, "box": tuple(int(v) for v in box), "rect": rect, "paper": paper, "area": float(frac)}


def correct(rgb, white=None, cap=3.0):
    """Make the paper neutral white: per-channel gain (capped so a channel the lamp drowned does not explode)."""
    img = rgb.astype(np.float32)
    if white is None:                                             # no paper seen: grey-world on the brightest pixels
        v = img.max(2)
        white = np.percentile(img[v >= np.percentile(v, 90)].reshape(-1, 3), 50, axis=0)
    white = np.maximum(np.asarray(white, np.float32), 1.0)
    gain = np.clip(235.0 / white, 0.5, cap)
    return np.clip(img * gain, 0, 255).astype(np.uint8)


def preprocess(rgb, mode="crop_wb"):
    """What my_preprocess will do. mode: 'raw' | 'crop' | 'crop_wb'. Returns (picture, x0, y0) like the app expects."""
    if mode == "raw":
        return rgb, 0, 0
    c = find_card(rgb)
    x0, y0, x1, y1 = c["box"]
    out = rgb[y0:y1, x0:x1]
    if mode == "crop_wb" and c["paper"] is not None:          # no paper seen: leave colours alone (the brightest
        out = correct(out, c["paper"])                       # spot is usually the lamp, not white)
    return out, x0, y0
