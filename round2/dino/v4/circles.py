"""Ultrasonic front: find the two transducer circles (OpenCV Hough, no OWLv2) by the line idea, then a mesh-grid score
inside each. Line idea: the two eyes are a pair of equal circles on a line along the board's long axis, about 3 radii
apart; circles that fit that line get the votes. Grid: crossing lines inside the circle -> energy in two orientations."""
import cv2, numpy as np

def find_eyes(rgb, card_box, board_angle=None):
    x0, y0, x1, y1 = card_box
    crop = rgb[y0:y1, x0:x1]
    g = crop.max(2)
    L = max(x1 - x0, y1 - y0)
    s = 480.0 / max(g.shape)                       # work at a fixed size
    gs = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gs = cv2.GaussianBlur(gs, (0, 0), 1.5)
    Ls = L * s
    cs = cv2.HoughCircles(gs, cv2.HOUGH_GRADIENT, dp=1.2, minDist=0.12 * Ls, param1=90, param2=22,
                          minRadius=int(0.07 * Ls), maxRadius=int(0.22 * Ls))
    if cs is None:
        return None
    cs = cs[0][:30]
    best, bscore = None, -1
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            (xa, ya, ra), (xb, yb, rb) = cs[i], cs[j]
            rr = min(ra, rb) / max(ra, rb)
            if rr < 0.75:
                continue
            r = (ra + rb) / 2
            d = np.hypot(xb - xa, yb - ya) / r
            if not 2.2 <= d <= 3.8:
                continue
            sc = rr + (1 - abs(d - 2.9) / 1.0)
            if board_angle is not None:                # the line through both eyes runs along the board
                ang = np.degrees(np.arctan2(yb - ya, xb - xa)) % 180
                diff = min(abs(ang - board_angle % 180), 180 - abs(ang - board_angle % 180))
                if diff > 20:
                    continue
                sc += 1 - diff / 20
            if sc > bscore:
                bscore, best = sc, (cs[i], cs[j])
    if best is None:
        return None
    return [(x0 + c[0] / s, y0 + c[1] / s, c[2] / s) for c in best], bscore


def grid_score(rgb, eye, inner=0.55):
    """Mesh = fine crossing lines: high-frequency energy inside the eye (rim left out), relative to the patch."""
    cx, cy, r = eye
    ri = max(4, int(inner * r))
    x0, y0 = int(cx - ri), int(cy - ri)
    p = rgb[max(0, y0):y0 + 2 * ri, max(0, x0):x0 + 2 * ri].max(2).astype(np.float32)
    if p.size < 64:
        return 0.0
    p = cv2.resize(p, (48, 48), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:48, 0:48]
    m = (xx - 23.5) ** 2 + (yy - 23.5) ** 2 <= 23.5 ** 2
    hp = p - cv2.GaussianBlur(p, (0, 0), 2.0)
    return float(np.abs(hp[m]).mean() / (p[m].std() + 8.0))


def eyes_from_boxes(D, rect):
    """The two eyes from EXISTING round OWLv2 boxes + the line idea: along the board's long axis, the two eyes sit
    about half a board apart at the same distance from the axis. One eye found -> the other is its mirror across the
    board centre along that line (forced box). -> ([(cx, cy, r), (cx, cy, r)], how many came from OWLv2) or None"""
    (cx, cy), (w, h), a = rect
    if w < h:
        w, h, a = h, w, a + 90
    t = np.deg2rad(a)
    u = np.array([np.cos(t), np.sin(t)]); v = np.array([-u[1], u[0]])
    c0 = np.array([cx, cy])
    cand = []
    for d in D:
        if d["label"] not in ("grille", "cap", "silver", "usfront"):
            continue
        x0, y0, x1, y1 = d["box"]; bw, bh = x1 - x0, y1 - y0
        if not 0.6 <= bw / max(bh, 1) <= 1.6 or not 0.16 * w <= max(bw, bh) <= 0.5 * w:
            continue
        p = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - c0
        cand.append((d["score"], p @ u / w, p @ v / w, 0.25 * (bw + bh), d))
    best, bs = None, -1
    for i in range(len(cand)):
        for j in range(len(cand)):
            if i == j: continue
            A, B = cand[i], cand[j]
            sep = B[1] - A[1]
            if not 0.38 <= sep <= 0.70 or abs(A[2] - B[2]) > 0.10 or abs(A[1] + B[1]) > 0.15:
                continue
            sc = A[0] + B[0] - abs(A[2] - B[2]) - abs(A[1] + B[1])
            if sc > bs:
                bs, best = sc, (A, B)
    if best is not None:
        return [(c0[0] + e[1] * w * u[0] + e[2] * w * v[0], c0[1] + e[1] * w * u[1] + e[2] * w * v[1], e[3]) for e in best], 2
    one = [e for e in cand if 0.15 <= abs(e[1]) <= 0.38]
    if not one:
        return None
    e = max(one, key=lambda e: e[0])
    m = (-e[1], e[2])                                   # mirror along the long axis through the board centre
    pts = [(e[1], e[2]), m]
    return [(c0[0] + p[0] * w * u[0] + p[1] * w * v[0], c0[1] + p[0] * w * u[1] + p[1] * w * v[1], e[3]) for p in pts], 1


def grid_scores(rgb, eye):
    """Several mesh measures inside the eye (rim left out): hp = fine detail energy; xr = crossing-lines energy
    (two orientations ~90 deg apart, both strong); fft = mid-frequency peak share."""
    cx, cy, r = eye
    ri = max(4, int(0.6 * r))
    x0, y0 = int(cx - ri), int(cy - ri)
    p = rgb[max(0, y0):max(0, y0) + 2 * ri, max(0, x0):max(0, x0) + 2 * ri].max(2).astype(np.float32)
    if p.shape[0] < 8 or p.shape[1] < 8:
        return {"hp": 0.0, "xr": 0.0, "fft": 0.0}
    p = cv2.resize(p, (64, 64), interpolation=cv2.INTER_LINEAR)
    yy, xx = np.mgrid[0:64, 0:64]
    m = (xx - 31.5) ** 2 + (yy - 31.5) ** 2 <= 31.5 ** 2
    hp = p - cv2.GaussianBlur(p, (0, 0), 1.6)
    hps = float(np.abs(hp[m]).mean() / (p[m].std() + 6.0))
    gx = cv2.Sobel(hp, cv2.CV_32F, 1, 0); gy = cv2.Sobel(hp, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)[m]; ang = (np.degrees(np.arctan2(gy, gx))[m]) % 180
    hist = np.bincount((ang // 15).astype(int) % 12, weights=mag, minlength=12)
    k = int(np.argmax(hist)); perp = hist[(k + 6) % 12]
    xr = float(min(hist[k], perp) / (hist.sum() + 1e-3) * 12 * hps)
    F = np.abs(np.fft.fftshift(np.fft.fft2((p - p.mean()) * np.hanning(64)[:, None] * np.hanning(64)[None, :])))
    rr = np.hypot(xx - 32, yy - 32)
    band = (rr >= 6) & (rr <= 22); low = (rr >= 1) & (rr < 6)
    fft = float(F[band].max() / (F[low].mean() + 1e-3))
    return {"hp": hps, "xr": xr, "fft": fft}
