# ---- reference boards (colour-free number sets from OK boards, one set per board TYPE) ----
# Each board is turned straight (long side across), scaled to REF_SIZE and split into REF_GX x REF_GY cells; each cell
# has 3 numbers: brightness relative to the board, share of edge pixels, gradient strength. REFS holds, per board
# type, the OK mean and spread of every number (from OK boards only; never per card number).
REF_GX, REF_GY, REF_SIZE = 16, 8, (320, 160)
REF_TYPE_MODE = "margin"   # board type: "owl" (OWLv2 rules only) | "ref" (nearest reference) | "margin" (OWLv2,
                           # but the reference wins when it is clearly closer: margin >= REF_TYPE_MARGIN)
ROT_MODE = False           # turn the picture so the board lies flat (long side horizontal) before OWLv2 sees it;
                           # same picture size, so the app moves no boxes; my_filter turns the boxes back.
BOARD_ONLY = None          # drop part boxes whose centre is outside the board frame by more than this (fraction of
                           # the board's length / width); None = off. Parts outside the board are not defects.
IC_W = (0.0, 9.0)          # T-line chip check: a chip box's size (fraction of the board length) must be in this range
ASPECT_TYPE = None         # board type from its side lengths (long / short): (charger up to, ultrasonic from, ultrasonic
                           # up to, IR from), e.g. (1.42, 1.55, 2.05, 2.40). A type outside its band is replaced by the
                           # closest reference type inside the band. None = off.
BOARD_CROP = None          # OWLv2 sees only the board: crop around the board frame, this x board length added on
                           # every side (None = off). The app moves the boxes back by the offset we return.
CROP_SCALE = None          # OWLv2 looks at a square crop around the card (side = this x the card's longer side);
                           # None = the whole picture. The app moves the boxes back by the offset we return.
REF_MIN_FRAC = 0.0         # a board frame shorter than this share of the card box is a part, not the board: ignored
REF_TURN_ASPECT = 0.0      # boards with long/short side below this are also tried turned a quarter (0 = never)
REF_TYPE_MARGIN = 0.25     # (2nd closest - closest) mean deviation of the reference match
REF_PIC_MARGIN = None      # still pictures (card fills the frame): the reference overrules the picture rules when
                           # it is this clearly closer (None = never). Close-up camera shots land in this mode too.
LAYOUT_MARGIN = None       # board type from the LAYOUT of all OWLv2 boxes (label, place, size as fractions of the
                           # board frame, folded so any turn looks the same) + board aspect, vs. templates from OK
                           # boards per type: overrules the type when this clearly closer (None = off)
USB_REF_MODE = "owl"       # micro USB check: "owl" | "ref" | "and" (both say missing) | "or" (either says missing)
USB_REF_Z = 1.2            # mean deviation in the USB region above this = the port is not like an OK board's
USB_REGION = (0, 3, 3, 5)  # cells (gx0, gy0, gx1, gy1) of the micro USB port on the turned-straight charger
USB_REF_CH = (0, 1, 2)     # which numbers: 0 brightness, 1 edge share, 2 gradient
IRLED_REF_MODE = "owl"     # black IR LED check: "owl" (photo geometry) | "ref" | "and" | "or"
IRLED_REF_Z = 1.6          # mean deviation in the IR LED region above this = the black LED is not there
IRLED_REGION = (14, 3, 15, 6)   # cells of the black IR LED (sticks out at the end, beside the clear LED)
IRLED_REF_CH = (0,)
POT_RATIO_OK = None        # trimpot (IR, camera): pot score / score of an always-there part (POT_RATIO_LABEL) below this
                           # -> trimpot missing. A ratio, so a coloured lamp that lowers every OWLv2 score cancels out.
POT_RATIO_LABEL = "pads"
POT_REF_MODE = "owl"       # trimpot (IR board, camera): "owl" | "ref" | "and" (missing only if both say so) | "or"
POT_REF_Z = 0.8
POT_REGION = (6, 4, 8, 5)  # cells of the blue trimpot on the turned-straight IR board
POT_REF_CH = (0, 1, 2)
POT_EITHER = False         # take the better of the trimpot region and its 180-degree turn (IR turn is unreliable)
USB_POS = False            # count only micro USB boxes that sit where the port is (fractions of the board frame)
USB_SHAPE = None          # USB found = no defect, at once, if an OWLv2 'usb' box has a USB's shape: (min score, max long/short
                           # side, min size, max size), size = box long side / board length, e.g. (0.05, 1.8, 0.28, 0.45)
USB_SHORT = None          # USB by the short sides: (u_max, v_half) = a box counts if its centre is within u_max of
                           # EITHER short side (fraction of the board length) and within v_half of the middle line
                           # across it. Uses only the board frame, so a board turned 180 degrees checks the same.
USB_UV = (0.0, 0.30, 0.30, 0.72)        # u from, u to (along the board), v from, v to (across)
IC_POS_MODE = "owl"        # IC check: "owl" (3rd chip box) | "pos" (a chip box at an end of the board) | "and" | "or"
IC_END_OK = 0.15           # best chip box at an end of the board below this -> the end IC is missing
IC_UV = (0.30, 0.70, 0.45, 0.85)        # an end: u <= 0.30 or u >= 0.70, and v inside this
GRILLE_REF_MODE = "owl"    # ultrasonic front: "owl" | "ref" | "and" | "or" with the reference transducer region
GRILLE_REF_Z = 1.0         # the worse transducer's mean deviation above this -> a grille is missing
GRILLE_REGION = (4, 3, 5, 7)    # cells of the left transducer's mesh; the right one is its left-right mirror
IRLED_END_MODE = "off"     # black IR LED by darkness at its end of the straightened IR board: "off" | "end" | "or" | "and"
IRLED_END_NG = 0.30        # 10th-percentile brightness there (/ board's 90th percentile); no dark LED -> brighter
IRLED_PAIR_MODE = "off"    # IR LED end must show a PAIR of boxes (clear LED + black LED side by side): "off" | "pair" |
                           # "or" | "and" | "vote" (2 of 3: reference dark spot, end darkness, pair)
IRLED_PAIR_S = 0.12        # a box counts at the LED end from this OWLv2 score
IRLED_PAIR_ZONE = (0.80, 0.50)   # LED end = u from this (along the straightened IR board); black LED half = v from this
POT_CROSS_MODE = "off"     # IR trimpot by its white cross on the straightened board: "off" | "cross" | "or" | "and"
POT_CROSS_OK = 0.60        # best match of a "+" shape near the trimpot spot; the bare pads (no trimpot) match less
POT_CROSS_WIN = (110, 80, 180, 140)   # where to look on the 320 x 160 straightened IR board (x0, y0, x1, y1)
EYE_MODE = "off"           # ultrasonic front by its two "eyes": "off" | "eye" (the eye check decides) | "or" | "and"
EYE_BRIGHT_NG = 0.88       # eye centre brightness / its white ring's: a white disc (no grille) is as bright as the
                           # ring (~0.95), the mesh is darker (~0.78). A ratio, so a coloured lamp cancels out.
GRILLE_VOTE = False        # ultrasonic front: missing when 2 of 3 say so: OWLv2 check, reference region, mesh texture
GRILLE_TEX_OK = 0.33       # the weaker transducer's fine-texture (Laplacian) energy / board's, below this -> no mesh
GRILLE_TEX_C = (0.25, 0.62, 0.07)       # transducer centre u (left one; right = 1 - u), v, mesh radius (board lengths)
GRILLE_POS_MODE = "owl"    # ultrasonic front: "owl" (grille2 + ring check) | "pos" (a grille box on EACH transducer)
                           # | "and" (missing only if both say so) | "or"
GRILLE_SIDE_OK = 0.10      # the weaker transducer's best grille box below this -> that grille is missing
GRILLE_UV = (0.10, 0.42, 0.20, 1.00)    # left transducer: u from, u to, v from, v to (right one: u mirrored)
GRILLE_MAX_W = 0.5         # a grille box longer than half the board is the whole board, not one transducer
IRLED_REF_KIND = "dev"     # "dev": mean deviation in IRLED_REGION >= IRLED_REF_Z | "dark": the darkest cell of
                           # IRLED_DARK_REGION (brightness relative to the board) >= IRLED_DARK = no black LED there
IRLED_DARK_REGION = (14, 4, 16, 7)
IRLED_DARK = -0.9
IRLED_EITHER_END = False   # "dark": take the darker of the region and its 180-degree turn (the IR board's turn is
                           # often wrong: the LED end and the pin end look alike to the reference)


def _ref_board_rect(rgb, box):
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


def _ref_warp(rgb, rect, flip=False, turn=False):
    (cx, cy), (w, h), a = rect
    if w < h:
        w, h, a = h, w, a + 90
    if turn:                                          # nearly square board: also try it turned a quarter
        w, h, a = h, w, a + 90
    H = max(8, int(round(320 * h / max(w, 1))))
    M = cv2.getRotationMatrix2D((cx, cy), a + (180 if flip else 0), 320 / max(w, 1))
    M[0, 2] += 160 - cx; M[1, 2] += H / 2 - cy
    return cv2.warpAffine(rgb, M, (320, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def _ref_features(canon):
    g = canon.max(2).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-3)
    g8 = np.clip(g * 40 + 128, 0, 255).astype(np.uint8)
    e = cv2.Canny(cv2.GaussianBlur(g8, (0, 0), 1.0), 40, 110) > 0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    H, W = g.shape
    f = np.zeros((3, REF_GY, REF_GX), np.float32)
    for j in range(REF_GY):
        for i in range(REF_GX):
            sl = (slice(j * H // REF_GY, (j + 1) * H // REF_GY), slice(i * W // REF_GX, (i + 1) * W // REF_GX))
            f[0, j, i] = g[sl].mean(); f[1, j, i] = e[sl].mean(); f[2, j, i] = mag[sl].mean()
    return f


_REF_ARR = None


def ref_match(image):
    """Compare the board with every reference type. -> (closest type, margin to the 2nd, {type: deviation map})."""
    global _REF_ARR
    STATE["ref_rect"], STATE["ref_flip"], STATE["front_canon"] = None, {}, None
    if _REF_ARR is None:
        _REF_ARR = {t: (np.array(v["mean"], np.float32), np.array(v["spread"], np.float32)) for t, v in REFS.items()}
    box = STATE.get("card_box") or (0, 0, image.shape[1], image.shape[0])
    rect = _ref_board_rect(image, box)
    if rect is None or max(rect[1]) < REF_MIN_FRAC * max(box[2] - box[0], box[3] - box[1]):
        return None, 0.0, {}                          # no frame, or it caught one part (pin header), not the board
    asp = max(rect[1]) / max(1.0, min(rect[1]))
    poses = [(f, t) for t in ((False, True) if asp < REF_TURN_ASPECT else (False,)) for f in (False, True)]
    fs = [_ref_features(cv2.resize(_ref_warp(image, rect, f, t), REF_SIZE, interpolation=cv2.INTER_AREA)) for f, t in poses]
    maps, feats, flips = {}, {}, {}
    for t, (mu, sp) in _REF_ARR.items():
        zs = [np.abs(f - mu) / sp for f in fs]
        k = int(np.argmin([float(z.mean()) for z in zs]))
        maps[t], feats[t] = zs[k], fs[k]
        if t == "us_front":
            STATE["front_canon"] = cv2.resize(_ref_warp(image, rect, *poses[k]), REF_SIZE, interpolation=cv2.INTER_AREA)
        flips[t] = poses[k]
    STATE["ref_feats"], STATE["ref_flip"], STATE["ref_rect"] = feats, flips, rect
    order = sorted(maps, key=lambda t: float(maps[t].mean()))
    margin = float(maps[order[1]].mean() - maps[order[0]].mean()) if len(order) > 1 else 0.0
    return order[0], margin, maps


def board_uv(box, rect, pose):
    """A box's centre and size as fractions of the turned-straight board: u along the long side (0 left .. 1 right),
    v across (0 top .. 1 bottom), w = box width / board length. Colour-free: only where the box sits."""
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
    """The part boxes whose place on the board (fractions u, v of the board frame) passes inside(u, v).
    None: no board frame (no reference match) -> the caller keeps all boxes."""
    rect, fl = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get(kind)
    if rect is None or fl is None:
        return None
    return [d for d in boxes if inside(*board_uv(d["box"], rect, fl)[:2])]


def grille_sides(P):
    """Best grille box on the left and on the right transducer (by place on the board). None: no board frame."""
    a, b, c, d = GRILLE_UV
    rect, fl = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get("us_front")
    if rect is None or fl is None:
        return None
    best = [None, None]
    for g in P["grille"]:
        u, v, w = board_uv(g["box"], rect, fl)
        if w > GRILLE_MAX_W or not c <= v <= d:
            continue
        side = 0 if a <= u <= b else 1 if 1 - b <= u <= 1 - a else None
        if side is not None and (best[side] is None or g["score"] > best[side]["score"]):
            best[side] = g
    return best


def ref_region_dev(maps, kind, region, ch):
    """Mean deviation (in OK spreads) of the cells of one part on the board's own reference. None: no match."""
    if kind not in maps:
        return None
    gx0, gy0, gx1, gy1 = region
    return float(maps[kind][list(ch), gy0:gy1, gx0:gx1].mean())


def irled_ref_value(maps):
    """-> (value, threshold) for the black IR LED check, or (None, 0) when there is no reference match."""
    if IRLED_REF_KIND == "dark":
        f = (STATE.get("ref_feats") or {}).get("ir")
        if f is None or not maps:
            return None, 0.0
        gx0, gy0, gx1, gy1 = IRLED_DARK_REGION
        v = float(f[0, gy0:gy1, gx0:gx1].min())
        if IRLED_EITHER_END:
            v = min(v, float(f[0, REF_GY - gy1:REF_GY - gy0, REF_GX - gx1:REF_GX - gx0].min()))
        return v, IRLED_DARK
    return ref_region_dev(maps, "ir", IRLED_REGION, IRLED_REF_CH), IRLED_REF_Z


def grille_ref_dev(maps):
    if "us_front" not in maps:
        return None
    gx0, gy0, gx1, gy1 = GRILLE_REGION
    z = maps["us_front"].mean(0)
    return float(max(z[gy0:gy1, gx0:gx1].mean(), z[gy0:gy1, REF_GX - gx1:REF_GX - gx0].mean()))


def grille_tex():
    """Fine-texture energy inside each transducer of the turned-straight front board: (weaker side / board) or None."""
    t = grille_tex_sides()
    return None if t is None else min(t)


def grille_tex_sides():
    """[left, right] fine-texture energy of the two transducers / the board's, or None (no board frame)."""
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


def side_boxes(D, kind, labels, sides=((0.10, 0.42), (0.58, 0.90)), vrange=(0.30, 0.95), max_w=0.5, min_w=0.18):
    """For each side window (u range on the board), the best EXISTING OWLv2 box of these labels whose centre is
    there (never a new box). -> [box or None, ...]  None list when there is no board frame."""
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


def pot_ref_dev(maps):
    d = ref_region_dev(maps, "ir", POT_REGION, POT_REF_CH)
    if d is None or not POT_EITHER:
        return d
    gx0, gy0, gx1, gy1 = POT_REGION
    return min(d, ref_region_dev(maps, "ir", (REF_GX - gx1, REF_GY - gy1, REF_GX - gx0, REF_GY - gy0), POT_REF_CH))


def front_marks(marks, missing):
    """Ultrasonic front drawing: one EXISTING box per transducer (green = mesh there, red = missing); no grille box
    on the pin header or crystal (smaller than a transducer). Never makes a new box. The boxes always agree with the
    verdict: a missing verdict shows at least one red transducer (the weaker one), an OK verdict shows none."""
    rect = STATE.get("ref_rect")
    if rect is not None:
        L = max(rect[1])
        sb, tx = side_boxes(DETS_ALL, "us_front", {"grille", "cap"}, sides=((0.12, 0.38), (0.62, 0.88))), grille_tex_sides()
        if sb is not None and tx is not None and any(sb):
            ok = [True, True]
            if missing:
                if all(t < GRILLE_TEX_OK for t in tx):      # no mesh texture on either side: both missing
                    ok = [False, False]
                else:                                       # the side OWLv2 sees as a white disc / weaker grille
                    ok[min(range(2), key=lambda i: (0 if sb[i] and sb[i]["label"] == "cap" else 1,
                                                    sb[i]["score"] if sb[i] else 0.0))] = False
            new = [dict(b, part="grille", ok=o, ng="grille", score=round(b["score"], 2)) for b, o in zip(sb, ok) if b]
            marks = new + [m for m in marks if m.get("part") != "grille" and all(iou(m["box"], b["box"]) < 0.3 for b in sb if b)]
        marks = [m for m in marks if m.get("part") != "grille" or
                 max(m["box"][2] - m["box"][0], m["box"][3] - m["box"][1]) >= 0.18 * L]
    gm = [m for m in marks if m.get("part") == "grille"]
    if not missing:
        for m in gm:
            m["ok"] = True
    elif gm and all(m.get("ok", True) for m in gm):
        def _weak(m):                                  # a white disc (cap) box first, else the lowest grille score
            return (0 if m.get("label") == "cap" else 1, m.get("score", 0.0))
        min(gm, key=_weak)["ok"] = False
    return marks


def layout_type(D, image):
    """-> (closest type by box layout, margin to the 2nd) or (None, 0)."""
    box = STATE.get("card_box") or (0, 0, image.shape[1], image.shape[0])
    rect = STATE.get("ref_rect") or _ref_board_rect(image, box)
    if rect is None or max(rect[1]) < 0.30 * max(box[2] - box[0], box[3] - box[1]):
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
    o = sorted(sims, key=lambda t: -sims[t])
    return o[0], sims[o[0]] - sims[o[1]]


def ref_combine(mode, owl_missing, ref_dev, z):
    """Join the OWLv2 answer with the reference answer for one part. -> (missing, text)"""
    if mode == "owl" or ref_dev is None:
        return owl_missing, ""
    ref_missing = ref_dev >= z
    txt = f" ref {ref_dev:.2f}"
    if mode == "ref":
        return ref_missing, txt
    if mode == "and":
        return owl_missing and ref_missing, txt
    return owl_missing or ref_missing, txt


def card_crop(image):
    """The square crop OWLv2 sees (same rule as the crop bank): (x0, y0, x1, y1) or None for the whole picture."""
    if CROP_SCALE is None or STATE.get("card_full"):
        return None
    h, w = image.shape[:2]
    x0, y0, x1, y1 = STATE["card_box"]
    side = int(min(max(w, h), CROP_SCALE * max(x1 - x0, y1 - y0)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0 = int(min(max(0, cx - side / 2), max(0, w - side)))
    Y0 = int(min(max(0, cy - side / 2), max(0, h - side)))
    return X0, Y0, min(w, X0 + side), min(h, Y0 + side)


def front_eyes(D, image):
    """The two transducer eyes. Line idea: along the board's long axis the two eyes sit about half a board apart at
    the same distance from the axis; round OWLv2 boxes of an eye's size that fit that line are taken (both found ->
    surer). One found -> the other is its mirror along the line through the board centre (a forced box).
    -> ([(cx, cy, r), (cx, cy, r)], number found by OWLv2) or None"""
    box = STATE.get("card_box") or (0, 0, image.shape[1], image.shape[0])
    rect = STATE.get("ref_rect") or _ref_board_rect(image, box)
    if rect is None or max(rect[1]) < 0.30 * max(box[2] - box[0], box[3] - box[1]):
        return None
    (cx, cy), (w, h), a = rect
    if w < h:
        w, h, a = h, w, a + 90
    t = np.deg2rad(a)
    u = np.array([np.cos(t), np.sin(t)]); v = np.array([-u[1], u[0]]); c0 = np.array([cx, cy])
    cand = []
    for d in D:
        if d["label"] not in ("grille", "cap", "silver", "usfront"):
            continue
        x0, y0, x1, y1 = d["box"]; bw, bh = x1 - x0, y1 - y0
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
    to_xy = lambda pu, pv, r: (float(c0[0] + pu * w * u[0] + pv * w * v[0]), float(c0[1] + pu * w * u[1] + pv * w * v[1]), float(r))
    if best is not None:
        return [to_xy(e[1], e[2], e[3]) for e in best], 2
    one = [e for e in cand if 0.15 <= abs(e[1]) <= 0.38]
    if not one:
        return None
    e = max(one, key=lambda e: e[0])
    return [to_xy(e[1], e[2], e[3]), to_xy(-e[1], e[2], e[3])], 1


def eye_bright(image, eye):
    """Eye centre brightness / the brightest of its white ring (brightest channel: works under any lamp colour)."""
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
    """The eye check on the ultrasonic front; always draws a square box on BOTH eyes (green = mesh, red = white disc)."""
    fe = front_eyes(DETS_ALL, image)
    if fe is None:
        return verdict, why, marks
    eyes, nfound = fe
    br = [eye_bright(image, e) for e in eyes]
    if any(b is None for b in br):
        return verdict, why, marks
    em = max(br) >= EYE_BRIGHT_NG
    cur = verdict == "grille"
    miss = em if EYE_MODE == "eye" else (cur or em) if EYE_MODE == "or" else (cur and em)
    if verdict is not None:
        verdict = "grille" if miss else "OK"
    why += f" eyes {br[0]:.2f}/{br[1]:.2f}({nfound})"
    ok = [b < EYE_BRIGHT_NG for b in br] if miss else [True, True]
    if miss and all(ok):
        ok[int(np.argmax(br))] = False
    sq = [dict(label="eye", score=round(1.0 - b, 2), box=[int(e[0] - e[2]), int(e[1] - e[2]), int(e[0] + e[2]), int(e[1] + e[2])],
               part="grille", ok=o, ng="grille") for e, b, o in zip(eyes, br, ok)]
    marks = sq + [m for m in marks if m.get("part") != "grille"]
    return verdict, why, marks


def _plus(s, t):
    T = np.ones((s, s), np.float32); m = s // 2
    T[m - t // 2:m + t // 2 + 1, 3:s - 3] = -1
    T[3:s - 3, m - t // 2:m + t // 2 + 1] = -1
    return (T - T.mean()) / T.std()


def pot_cross(image):
    """How well a white '+' (the trimpot's slot) shows near its spot on the straightened IR board (None = no board).
    Brightest channel / its own 90th percentile, so the lamp colour cancels out."""
    rect, pose = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get("ir")
    if rect is None or pose is None:
        return None
    c = cv2.resize(_ref_warp(image, rect, *pose), (320, 160), interpolation=cv2.INTER_AREA)
    g = c.max(2).astype(np.float32)
    g /= np.percentile(g, 90) + 1
    x0, y0, x1, y1 = POT_CROSS_WIN
    p = g[y0:y1, x0:x1]
    return max(float(cv2.matchTemplate(p, _plus(s, t), cv2.TM_CCOEFF_NORMED).max()) for s in (15, 19, 23) for t in (3, 5))


def parts_short_side(boxes, u_max, v_half):
    """Boxes in the band through the middle of either short side of the board frame (None = no frame)."""
    rect = STATE.get("ref_rect")
    if rect is None:
        return None
    out = []
    for d in boxes:
        u, v, _ = board_uv(d["box"], rect, (False, False))
        if min(u, 1 - u) <= u_max and abs(v - 0.5) <= v_half:
            out.append(d)
    return out


def straighten_matrix(image):
    """2x3 matrix that turns the picture about the card so the board's long side is horizontal and the card sits in
    the middle (made smaller only if it would not fit). None = no board frame found (picture left as it is)."""
    h, w = image.shape[:2]
    box = STATE.get("card_box") or (0, 0, w, h)
    rect = _ref_board_rect(image, box)
    if rect is None or max(rect[1]) < 0.30 * max(box[2] - box[0], box[3] - box[1]):
        return None
    (cx, cy), (rw, rh), a = rect
    if rw < rh:
        a += 90
    a = (a + 90) % 180 - 90                         # the smallest turn that lays the long side flat
    x0, y0, x1, y1 = box
    bx, by = (x0 + x1) / 2, (y0 + y1) / 2
    M = cv2.getRotationMatrix2D((bx, by), a, 1.0)
    pts = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], np.float64) @ M.T
    ew, eh = np.ptp(pts[:, 0]), np.ptp(pts[:, 1])
    sc = min(1.0, 0.98 * w / max(ew, 1), 0.98 * h / max(eh, 1))
    M = cv2.getRotationMatrix2D((bx, by), a, sc)
    M[0, 2] += w / 2 - bx
    M[1, 2] += h / 2 - by
    return M


def unturn_boxes(detections, M, shape):
    """OWLv2 boxes from the turned picture back onto the real picture (the box around the turned-back corners)."""
    Mi = cv2.invertAffineTransform(M)
    h, w = shape[:2]
    out = []
    for d in detections:
        x0, y0, x1, y1 = d["box"]
        p = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], np.float64) @ Mi.T
        out.append(dict(d, box=[float(max(0, p[:, 0].min())), float(max(0, p[:, 1].min())),
                                float(min(w, p[:, 0].max())), float(min(h, p[:, 1].max()))]))
    return out


def irled_end(image):
    """10th-percentile brightness at the IR LED's end of the straightened IR board (None = no board)."""
    rect, pose = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get("ir")
    if rect is None or pose is None:
        return None
    c = cv2.resize(_ref_warp(image, rect, *pose), (320, 160), interpolation=cv2.INTER_AREA)
    g = c.max(2).astype(np.float32)
    g /= np.percentile(g[20:140, 40:260], 90) + 1
    return float(np.percentile(g[70:135, 275:320], 10))


def board_crop_box(image):
    """(x0, y0, x1, y1) around the board frame plus BOARD_CROP x its length on every side, or None."""
    if BOARD_CROP is None:
        return None
    h, w = image.shape[:2]
    box = STATE.get("card_box") or (0, 0, w, h)
    rect = _ref_board_rect(image, box)
    if rect is None or max(rect[1]) < 0.30 * max(box[2] - box[0], box[3] - box[1]):
        return None
    pts = cv2.boxPoints(rect)
    m = BOARD_CROP * max(rect[1])
    x0, y0 = int(max(0, pts[:, 0].min() - m)), int(max(0, pts[:, 1].min() - m))
    x1, y1 = int(min(w, pts[:, 0].max() + m)), int(min(h, pts[:, 1].max() + m))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None
    return x0, y0, x1, y1


def aspect_fix(t):
    """The board type checked against the board's side lengths (the user's idea): charger ~square, ultrasonic ~1.7,
    IR ~2.8. Returns the type to use."""
    rect = STATE.get("ref_rect")
    if ASPECT_TYPE is None or rect is None:
        return t
    a = max(rect[1]) / max(1.0, min(rect[1]))
    c_max, u_lo, u_hi, i_min = ASPECT_TYPE
    group = ("charger",) if a <= c_max else ("us_front", "us_back") if u_lo <= a <= u_hi else ("ir",) if a >= i_min else None
    STATE["aspect"] = round(a, 2)
    if group is None or t in group:
        return t
    maps = (STATE.get("ref") or (None, 0.0, {}))[2]
    return min(group, key=lambda k: float(maps[k].mean()) if k in maps else 9.0)


BOARD_PARTS = ("grille", "cap", "chip", "pot", "potw", "usb", "socket", "photo", "cled")


def board_only(P):
    """Keep only part boxes inside the board frame (plus BOARD_ONLY margin): an 'error' found off the board is not one."""
    rect = STATE.get("ref_rect")
    if BOARD_ONLY is None or rect is None:
        return P
    m = BOARD_ONLY
    out = {}
    for k, boxes in P.items():
        if k not in BOARD_PARTS:
            out[k] = boxes
            continue
        keep = []
        for d in boxes:
            u, v, _ = board_uv(d["box"], rect, (False, False))
            if -m <= u <= 1 + m and -m <= v <= 1 + m:
                keep.append(d)
        out[k] = keep
    return out


def irled_pair(D):
    """(top box found, bottom box found) at the LED end of the straightened IR board, from EXISTING OWLv2 boxes of any
    label (OWLv2 fires on the black LED under many words). None = no board frame."""
    rect, pose = STATE.get("ref_rect"), (STATE.get("ref_flip") or {}).get("ir")
    if rect is None or pose is None:
        return None
    u0, vb = IRLED_PAIR_ZONE
    top = bot = False
    for d in D:
        if d["score"] < IRLED_PAIR_S:
            continue
        u, v, w = board_uv(d["box"], rect, pose)
        if not (u0 <= u <= 1.2 and 0.05 <= w <= 0.35):
            continue
        if -0.1 <= v <= 0.45:
            top = True
        elif vb <= v <= 1.15:
            bot = True
    return top, bot


def usb_by_shape(P):
    """The OWLv2 USB box whose shape and size fit a real micro-USB port (the user's idea), or None."""
    rect = STATE.get("ref_rect")
    if USB_SHAPE is None or rect is None:
        return None
    smin, amax, w0, w1 = USB_SHAPE
    L = max(rect[1])
    for d in sorted(P.get("usb", []), key=lambda d: -d["score"]):
        x0, y0, x1, y1 = d["box"]
        bw, bh = x1 - x0, y1 - y0
        if d["score"] >= smin and max(bw, bh) / max(1.0, min(bw, bh)) <= amax and w0 <= max(bw, bh) / L <= w1:
            return d
    return None
