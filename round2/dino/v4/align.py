"""Colour-free board alignment: find the PCB as the densest-edge region inside the card, fit a rotated rectangle,
warp it to a horizontal canonical frame (long side across). 180-degree ambiguity is left to the caller."""
import cv2, numpy as np

CANON_W = 320

def board_rect(rgb, box=None):
    x0, y0, x1, y1 = box or (0, 0, rgb.shape[1], rgb.shape[0])
    crop = rgb[y0:y1, x0:x1]
    g = cv2.GaussianBlur(crop.max(2), (0, 0), 1.2)
    v = np.median(g)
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

def warp(rgb, rect, flip=False):
    (cx, cy), (w, h), a = rect
    if w < h:
        w, h, a = h, w, a + 90
    H = max(8, int(round(CANON_W * h / w)))
    M = cv2.getRotationMatrix2D((cx, cy), a + (180 if flip else 0), CANON_W / w)
    M[0, 2] += CANON_W / 2 - cx; M[1, 2] += H / 2 - cy
    return cv2.warpAffine(rgb, M, (CANON_W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
