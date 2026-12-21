"""One-minute explainer of my_filter on one picture, rendered from the real script (every number is computed, none typed).
usage: python explain_clip.py SCRIPT_FOLDER SET FILE OUT.mp4|OUT.webm [WIDTH HEIGHT]   (.webm or .mov = transparent background, writes both)
Default size 1242x1000 (the grey box on the team's slide). Scenes: the picture -> OWLv2's candidates -> step 2 evidence
maps (shell, rough top, anomaly, round dark spots) -> step 3 each box checked against its threshold and plausibility
-> steps 4, 7, 8 -> the returned box against the answer."""
import json, math, os, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FOLDER, SET, FILE, OUT = sys.argv[1:5]
W, H = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (1242, 1000)
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
FPS = 30
FONT, FONT_B = "C:/Windows/Fonts/LeelawUI.ttf", "C:/Windows/Fonts/leelawdb.ttf"
import functools
fnt = functools.lru_cache(None)(lambda s, b=False: ImageFont.truetype(FONT_B if b else FONT, s))
BG, PANEL, INK, MUTED = (246, 247, 249), (232, 235, 240), (24, 30, 38), (98, 108, 122)      # light theme
ORANGE, GREEN, RED, GREY, BLUE = (222, 110, 20), (18, 150, 92), (214, 48, 48), (120, 128, 140), (60, 110, 220)
YELLOW = (255, 200, 40)                                  # the traced line on the picture

ns = {"np": np, "cv2": cv2}
exec(compile(open(os.path.join(FOLDER, "script.py"), encoding="utf-8").read(), "<script>", "exec"), ns)
ns["_STORE"] = {}
img = cv2.cvtColor(cv2.imread(f"{WORK}/{SET}/images/{FILE}"), cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]
tag_file = os.environ.get("EXPLAIN_CANDS", "cands_d927dfea3d.json")   # cands_d927dfea3d_16.json = the float16 run
_cands = json.load(open(f"{WORK}/analysis/{tag_file}"))
ds = [dict(d, box=list(d["box"])) for d in (_cands[SET] if SET in _cands else next(iter(_cands.values())))[FILE]]
PREC = "float16" if "_16" in tag_file else "float32"
answer = next(r for r in json.load(open(f"{WORK}/{SET}/labels.json"))["images"] if r["file"] == FILE)["boxes"]
part = ns["part_of"](ds[0]["label"])
ev = ns["_rule_evidence"](img, ds, part)
out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds])
short = lambda l: l[len(ns["part_of"](l)) + 1:]
TH = {"crack": "รอยแตก", "cut": "รอยตัด", "hole": "รูเจาะ", "print": "ตัวพิมพ์",
      "broken_small": "ปากบิ่นเล็ก", "broken_large": "ปากแตกใหญ่", "contamination": "ปนเปื้อน",
      "bent": "ขางอ", "color": "สีเปื้อน", "flip": "คว่ำ", "scratch": "รอยขีด"}
PART_TH = {"bottle": "ขวด", "hazelnut": "เฮเซลนัท", "metal_nut": "น็อต"}
nm = lambda c: TH.get(short(c), short(c))


def implausible_reason(d):
    """Which part of _rule_plausible turns box d down, in the same order (wording for the clip)."""
    c = d["label"]
    x1, y1, x2, y2 = d["box"]; area = (x2 - x1) * (y2 - y1) / (w * h)
    lo, hi = ns["SIZE_RANGE"].get(c, (ns["MIN_SIZE"], ns["MAX_SIZE"]))
    if not lo <= area <= hi:
        return f"กรอบเล็ก/ใหญ่เกินสำหรับ{nm(c)} ({area * 100:.1f}% ไม่อยู่ใน {lo * 100:.1f}–{hi * 100:.0f}%)"
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    r = float(np.hypot(cx / w - 0.5, cy / h - 0.5)); r_lo, r_hi = ns["RADIUS"].get(c, (0, 1))
    if not r_lo <= r <= r_hi:
        return f"ระยะจากกลางภาพ {r:.2f} ไม่อยู่ในช่วงที่{nm(c)}เกิดได้ ({r_lo:.2f}–{r_hi:.2f})"
    if ev["shell"] is not None and ev["shell"][min(h - 1, int(cy)), min(w - 1, int(cx))] == 0:
        return "จุดกลางกรอบอยู่บนพื้นหลัง ไม่ใช่บนเปลือก"
    if ev["cap"] is not None and c in ns["CAP_CLASSES"] and ns["box_mean"](ev["cap"], d["box"], w, h) > ns["CAP_MAX"]:
        return "กรอบอยู่บนขั้วผิวหยาบเป็นส่วนใหญ่"
    if c in ns["ANOM_MIN"] and ev["anomaly"] is not None and ns["box_anomaly"](ev["anomaly"], d["box"], w, h) < ns["ANOM_MIN"][c]:
        return "ตรงนั้นไม่ผิดปกติเลย"
    if c == "hazelnut_crack":
        return "ไม่มีเนื้อในสีมืดหรือรอยแยกมืดในกรอบ"
    if c == "hazelnut_hole":
        return "ไม่มีจุดมืดทรงกลมในกรอบ"
    if c == "bottle_broken_large":
        return f"วงแก้วสีส้มขาดแค่ {ev['amber'][0]:.0f}° (< {ns['BL_AMBER_MIN_DEG']:.1f}°): คอขวดไม่ได้แตก"
    if c == "bottle_contamination":
        return "ช่องในขวดเรียบและสมมาตร: เป็นเงาสะท้อนก้นขวด ไม่ใช่สิ่งปนเปื้อน"
    return "ตำแหน่งหรือพื้นผิวใต้กรอบไม่ใช่จุดเสีย"


def why(d):
    """The first check a box fails, in my_filter's order, as (ok, reason)."""
    c = d["label"]
    if c in ns["OPENCV_CLASSES"]:
        return False, ("น็อตคว่ำตัดสินด้วย OpenCV ในขั้น 1 (ภาพนี้ไม่คว่ำ)" if c == "metal_nut_flip" else "แบบนี้ให้ OpenCV หา (ขั้น 4)")
    need = ns["_rule_need"](d, ev, w, h)
    if d["score"] < need:
        return False, f"คะแนน {d['score']:.3f} < เกณฑ์ {need:.3f}"
    if not ns["_rule_plausible"](d, ev, w, h):
        return False, implausible_reason(d)
    bits = [f"คะแนน {d['score']:.3f} ≥ เกณฑ์ {need:.3f}"]
    if part == "hazelnut":
        bits += ["อยู่บนเปลือก", "ไม่อยู่บนขั้วผิวหยาบ"]
    else:
        bits.append(f"ขนาดและระยะจากกลางภาพเข้ากับ{nm(c)}")
    if c == "hazelnut_hole":
        bits.append("มีจุดมืดทรงกลมในกรอบ")
    return True, " · ".join(bits)


ranked = sorted(ds, key=lambda d: -d["score"])
CHART_N = 16                                            # bars in the score chart
SHORT = os.environ.get("EXPLAIN_SHORT") == "1"            # 24-second cut for the 3-minute video
DARK = os.environ.get("EXPLAIN_DARK") == "1"              # .mp4 with the cards on the opening's dark backdrop
checks = [(d, *why(d)) for d in ranked[:6]]
if SHORT:                                                 # the top boxes up to the first one kept, 2 to 3 of them
    first_ok = next((i_ for i_, ch in enumerate(checks) if ch[1]), 2)
    checks = checks[:max(2, min(4 if float(os.environ.get('EXPLAIN_SECS', 22)) > 30 else 3, first_ok + 1))]
kept_box = out[0]["box"] if out else None
iou_ans = max((ns["iou"](kept_box, a["box"]) for a in answer), default=0) if kept_box else 0

# evidence maps at picture size, coloured for display
def colour(mask, col):
    m = (cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0)[..., None]
    base = (img * 0.35).astype(np.uint8)
    return np.where(m, (0.45 * img + 0.55 * np.array(col)).astype(np.uint8), base)


def heat(m):
    m = cv2.resize(m.astype(np.float32), (w, h))
    m = np.clip(m / (np.percentile(m, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(m, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


amber_ring = None
if part == "hazelnut":
    spots = ns["cached"](ns["hole_spots"], img, ns["HOLE_SPOT_DELTA"])
    spot_img = (img * 0.45).astype(np.uint8).copy()
    for sp in spots:
        cv2.circle(spot_img, (int(sp[0]), int(sp[1])), int(max(6, sp[2])), (255, 90, 90), max(3, w // 200))
    MAPS = [("เปลือก (shell_mask)", colour(ev["shell"], GREEN)),
            ("ขั้วผิวหยาบ (cap_mask): กรอบบนนี้ไม่นับ", colour(ev["cap"], BLUE) if ev["cap"] is not None else img),
            ("ความผิดปกติ (ต่างจากผิวรอบๆ)", heat(ev["anomaly"])),
            (f"จุดมืดทรงกลม {len(spots)} จุด (หลักฐานรูเจาะ)", spot_img)]
elif part == "bottle":
    s_, c_, R_, pol = ns["cached"](ns["_bottle_polar_lab"], img, 384)
    pol_ = np.clip(pol, 0, 255).astype(np.uint8); pol_[pol_.sum(-1) == 0] = (255, 128, 128)   # outside the picture: white
    unwrap = cv2.cvtColor(pol_, cv2.COLOR_LAB2RGB).transpose(1, 0, 2)   # radius down, angle across
    unwrap = cv2.resize(unwrap, (w, h), interpolation=cv2.INTER_LINEAR)
    for y_ in range(0, h, max(1, h // 8)):
        cv2.line(unwrap, (0, y_), (w, y_), (255, 255, 255), 1)
    dev = ns["cached"](ns["_bottle_polar"], img, 384)[3].T                  # deviation from each ring's median, unwrapped
    anom = ev["anomaly"] if ev["anomaly"] is not None else ns["cached"](ns["bottle_anomaly"], img, 384)
    ring_img = (img * 0.45).astype(np.uint8).copy()
    if ev["amber"] is not None:
        gap_deg, gap_mask, s_a, c_a = ev["amber"]
        cx_, cy_ = c_a[0] / s_a, c_a[1] / s_a
        r_in, r_out = [b * 384 / s_a for b in ns["AMBER_R_BAND"]]
        rm, th_ = int((r_in + r_out) / 2), max(4, int(r_out - r_in))
        over = ring_img.copy()
        cv2.circle(over, (int(cx_), int(cy_)), rm, (240, 160, 40), th_)
        for b_ in np.flatnonzero(gap_mask):                                # angle bins where the amber glass is missing
            a_ = math.radians(b_ * 0.5)
            cv2.circle(over, (int(cx_ + rm * math.cos(a_)), int(cy_ + rm * math.sin(a_))), th_ // 2 + 4, (230, 50, 50), -1)
        ring_img = cv2.addWeighted(ring_img, 0.35, over, 0.65, 0)
        amber_ring = (cx_, cy_, rm, gap_deg)
    gap_txt = f"ขาด {ev['amber'][0]:.0f}°" if ev["amber"] is not None else "ไม่ได้ใช้"
    MAPS = [("คลี่ขวดเป็นพิกัดเชิงขั้ว: แนวนอน = มุม 0–360°, แนวตั้ง = รัศมี", unwrap),
            ("ทุกวงควรเหมือนกันทุกมุม: ความต่างจากค่ากลางของวง (ภาพคลี่)", heat(cv2.resize(dev, (w, h)))),
            ("ม้วนกลับเป็นภาพ: ความผิดปกติ (สว่าง = ต่างจากวงเดียวกัน)", heat(anom)),
            (f"วงแก้วสีส้มรอบปาก ({gap_txt}; แดง = ช่วงที่ขาด)", ring_img)]
elif part == "metal_nut":
    nut_m, nut_b = ns["object_mask"](img)
    anom_n = ev["anomaly"] if ev["anomaly"] is not None else ns["cached"](ns["_anomaly256"], img, "metal_nut", ns["ANOM_MASK_R"]["metal_nut"])
    rot_img = cv2.resize(np.rot90(img).copy(), (w, h))
    MAPS = [("เงาน็อตจาก Otsu (object_mask)", colour(nut_m > 0, GREEN)),
            ("ตัวเองที่หมุน 90° ไว้เทียบ", rot_img),
            ("ส่วนที่ไม่เหมือนตัวเองที่หมุน = ผิดปกติ", heat(anom_n))]
else:
    MAPS = [("ความผิดปกติ (ต่างจากผิวรอบๆ)", heat(ev["anomaly"]))] if ev["anomaly"] is not None else [("ภาพต้นฉบับ", img)]

PIC = H - 200                                           # picture side on screen
PX, PY = 24, 140
k = PIC / max(w, h)


def pic_layer(arr):
    return Image.fromarray(arr).resize((int(w * k), int(h * k)), Image.LANCZOS)


def box_xy(b):
    return [PX + b[0] * k, PY + b[1] * k, PX + b[2] * k, PY + b[3] * k]


def dashed(d, b, col, wd=3, dash=12):
    x1, y1, x2, y2 = b
    for ax, ay, bx, by in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        L = math.hypot(bx - ax, by - ay); n = max(1, int(L // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=col, width=wd)


def mark(d, x, y, ok, size, col):
    """Draw a tick or a cross (the UI font has no glyphs for them)."""
    wd = max(3, size // 7)
    if ok:
        d.line([(x, y + size * 0.55), (x + size * 0.38, y + size * 0.9), (x + size, y + size * 0.15)], fill=col, width=wd)
    else:
        d.line([(x + size * 0.1, y + size * 0.15), (x + size * 0.9, y + size * 0.95)], fill=col, width=wd)
        d.line([(x + size * 0.9, y + size * 0.15), (x + size * 0.1, y + size * 0.95)], fill=col, width=wd)


def wrap(text, font, width, d):
    """Split text into lines that fit width: at spaces first, then inside long Thai runs that have no spaces."""
    lines, cur = [], ""
    for wd in text.split(" "):
        t = (cur + " " + wd).strip()
        if d.textlength(t, font=font) <= width:
            cur = t; continue
        if cur:
            lines.append(cur); cur = ""
        for ch in wd:
            mark_ = 0x0E31 == ord(ch) or 0x0E34 <= ord(ch) <= 0x0E3A or 0x0E47 <= ord(ch) <= 0x0E4E   # Thai vowel/tone mark
            if d.textlength(cur + ch, font=font) > width and cur and not mark_:
                lines.append(cur); cur = ""
            cur += ch
    return lines + [cur]


def ease_s(t):
    t = max(0.0, min(1.0, t)); return 0.5 - 0.5 * math.cos(math.pi * t)


# the short cut is shown for a few seconds per step, so nothing fades or grows in: it is there or not
ease = (lambda t: 1.0 if t > 0 else 0.0) if SHORT else ease_s


SCENES = [("intro", 4), ("cands", 6), ("evidence", 10), ("check", 18), ("later", 14), ("result", 8)]
if SHORT:
    SCENES = [("cands", 2.5), ("evidence", 4), ("check", 7), ("later", 4.5), ("result", 4)]
    _k = float(os.environ.get("EXPLAIN_SECS", 22)) / 22                  # stretch the short cut to EXPLAIN_SECS seconds
    SCENES = [(n_, sec * _k) for n_, sec in SCENES]
    _later = os.environ.get("EXPLAIN_LATER")                              # seconds for the later steps, the rest scaled
    if _later:
        rest = sum(sec for n_, sec in SCENES if n_ != "later")
        _tot = sum(sec for _, sec in SCENES)
        SCENES = [(n_, float(_later) if n_ == "later" else sec * (_tot - float(_later)) / rest) for n_, sec in SCENES]
starts, t = {}, 0
for name, sec in SCENES:
    starts[name] = (t, t + int(sec * FPS)); t += int(sec * FPS)
TOTAL = t
def step3(detections):
    """by_class after step 3, exactly as my_filter builds it."""
    by = {}
    for d in sorted(detections, key=lambda d: -d["score"]):
        c = d["label"]
        if c in ns["OPENCV_CLASSES"] or d["score"] < ns["_rule_need"](d, ev, w, h) or not ns["_rule_plausible"](d, ev, w, h):
            continue
        kept = by.setdefault(c, [])
        if len(kept) < ns["TOP_K"].get(c, 1) and not any(ns["iou"](d["box"], k["box"]) > ns["DUP_IOU"] for k in kept):
            kept.append(d)
    return by


flat = lambda by: [d for v in by.values() for d in v]
after3 = step3(ds)
after7 = {k: list(v) for k, v in after3.items()}
if part == "hazelnut":
    ns["_rule_hole_suppresses_crack"](after7, ds, ev)
after71 = {k: list(v) for k, v in after7.items()}
if part == "hazelnut":
    ns["_rule_hole_hairline_rescue"](after71, ds, ev, w, h)
removed7 = [d for d in flat(after3) if d not in flat(after7)]
added71 = [d for d in flat(after71) if d not in flat(after7)]
spot_list = ns["cached"](ns["hole_spots"], img, ns["HOLE_SPOT_DELTA"]) if part == "hazelnut" else []
hair = None
if added71:
    cap_params = ns["CAP_PARAMS"] if ns["CAP_CLASSES"] else None
    bh = ns["cached"](ns["_hole_bh_map"], img, ns["HOLE_BH_K"], ns["HOLE_BH_HIGH"], ns["HOLE_BH_LOW"], cap_params)
    ext = ns["cached"](ns["hole_crack_ext_bbox"], img, ns["HOLE_SPOT_DELTA"], ns["HOLE_BH_K"], ns["HOLE_BH_HIGH"], ns["HOLE_BH_LOW"],
                       ns["HOLE_EXT_MIN_PX"], cap_params)
    hair = {"mask": bh[2] if bh is not None else None, "ext": [e[-1] for e in ext if e[-1] is not None]}
pr = ns["cached"](ns["_print"], img, ns["PRINT_WHITE"]) if part == "hazelnut" else None
lab = lambda d: f"{TH.get(short(d['label']), short(d['label']))} {d['score']:.3f}"
STAGE = {}                                              # key -> (boxes before, boxes after) for the generic drawing
if part == "hazelnut":
    EVENTS = [("p4", "ขั้น 4  หาตัวพิมพ์ (พิกเซลขาวบนเปลือก): " + ("พบ" if pr is not None else "ไม่พบ"))]
    if removed7:
        EVENTS.append(("s7", "ขั้น 7  รูเจาะที่ชัด (มีจุดมืดกลม) ตัดกรอบรอยแตก: ตัด " + ", ".join(lab(d) for d in removed7)))
    else:
        EVENTS.append(("s7", "ขั้น 7  รูเจาะที่ชัด ตัดกรอบรอยแตก ที่ซ้อนกัน: ไม่มีรอยแตกให้ตัด"))
    if added71:
        EVENTS.append(("s71", "ขั้น 7.1  ไม่เหลือกรอบ: ลากรอยแตกเส้นผมจากจุดรูเจาะ (black-hat ความละเอียดจริง) แล้วเลือกกรอบรูเจาะของ OWLv2 ที่ทับบริเวณนั้นมากสุด: " + ", ".join(lab(d) for d in added71)))
    final_by = after71
else:                                                   # replay my_filter's later rules one by one on copies
    cur_by = {k_: list(v) for k_, v in after3.items()}
    EVENTS = []

    def stage(key, text, fn):
        global cur_by
        before = flat(cur_by)
        nxt = {k_: list(v) for k_, v in cur_by.items()}
        res = fn(nxt)
        nxt = res if isinstance(res, dict) else nxt
        after = flat(nxt)
        gone = [d for d in before if d not in after]; new = [d for d in after if d not in before]
        what = ("ตัด " + ", ".join(lab(d) for d in gone) if gone else "") + (("; " if gone else "") + "เพิ่ม " + ", ".join(lab(d) for d in new) if new else "")
        EVENTS.append((key, f"{text}: {what or 'ไม่เปลี่ยน'}"))
        STAGE[key] = (before, after)
        cur_by = nxt

    if part == "metal_nut":
        stage("n_cont", "ขั้น 3.5  กรอบรอยขีดใหญ่ที่ครอบกรอบย่อยตั้งแต่ 2 กรอบ ตัดกรอบแม่ ใช้กรอบย่อยแทน",
              lambda b: ns["_rule_drop_containers"](b, ds, ev, w, h))
        stage("n_stain", "ขั้น 4.5  กู้สีเปื้อนจากคราบหมึกที่ไม่สมมาตร", lambda b: ns["_rule_stain_rescue"](b, ds, ev))
        stage("n_bent", "ขั้น 5  ขางอต้องมีหลักฐานจากรูปทรงน็อต", lambda b: ns["_rule_bent_evidence"](b, ds, ev))
    if part == "bottle":
        stage("b_sh", "ขั้น 6  เส้นสว่างพาดไหล่ขวด ตัดสินกรอบปนเปื้อน/บิ่นที่ทับกัน", lambda b: ns["_rule_shoulder_bridge"](b, ev, w, h))
    stage("b_arb", "ขั้น 6  กรอบต่างแบบที่ทับกัน เก็บอันคะแนนสูงกว่า", lambda b: ns["_rule_arbitrate"](b, part))
    if part == "bottle":
        gap = f" (ขาด {ev['amber'][0]:.0f}° ต้อง ≥ {ns['SHATTER_AMBER_DEG']:.1f}° และมีกรอบแตกใหญ่)" if ev["amber"] is not None else ""
        stage("b_amb", "ขั้น 6  วงแก้วสีส้มขาดกว้าง ตัดเศษกรอบปลายรอยแตก" + gap, lambda b: ns["_rule_amber_prune"](b, ev))

        def fallbacks(b):
            for f_ in ("_rule_wide_lip_crescent", "_rule_polar_fallback", "_rule_liquid_bore", "_rule_lip_fracture_fallback"):
                ns[f_](b, ds, ev, w, h)
        stage("b_fb", "ขั้น 6  ขวดที่ยังไม่เหลือกรอบ: กู้ด้วยหลักฐานเชิงขั้ว (ปากบิ่นเสี้ยว, ยอดตามมุม, ช่องในขวด, ขอบปากร้าว)"
              + (" ไม่ต้องใช้เพราะมีกรอบแล้ว" if flat(cur_by) else ""), fallbacks)

    def yield_(b):
        for weak, strong in ns["YIELD_TO"].items():
            if weak in b and any(b.get(s) for s in strong):
                del b[weak]
    stage("b_y", "ขั้น 7  แบบที่ทักผิดบ่อย ยอมให้แบบที่แม่นในภาพเดียวกัน", yield_)
    if part == "metal_nut":
        stage("n_line", "ขั้น 7.5  รอยขีดที่มั่นใจ รับรองกรอบที่สองในแนวเดียวกัน", lambda b: ns["_rule_scratch_line"](b, ds, ev, w, h))
        stage("n_ext", "ขั้น 7.7  น็อตที่ไม่เหลือกรอบ กู้ขางอที่ยื่นออกนอกเงา", lambda b: ns["_rule_bent_exterior_fallback"](b, ds, ev, w, h))
    final_by = cur_by
fin = [(d, ns["_rule_finish"](d, ds, w, h)) for d in flat(final_by)]
swapped = [(a, b) for a, b in fin if b["box"] != a["box"]]
EVENTS.append(("s8", ("ขั้น 8  ส่งคืนกรอบที่เหลือ" if os.environ.get("EXPLAIN_SHORT") == "1" else "ขั้น 8  ส่งคืนกรอบของ OWLv2 ตามพิกัดเดิม (ไม่ขยาย ไม่เฉลี่ย)") +
               (": เปลี่ยนเป็นกรอบ OWLv2 ที่คลุมจุดเสียกว่า" if swapped else "")))
after71 = final_by if part != "hazelnut" else after71
overflow = []
EV_SHORT = {"p4": "ตัวพิมพ์", "s7": "รูตัดแตก", "s71": "เส้นผม", "s8": "ส่งคืน", "b_sh": "ไหล่ขวด", "b_arb": "ทับกัน",
            "b_amb": "วงส้ม", "b_fb": "กู้กรอบ", "b_y": "ยอมให้", "n_cont": "กรอบแม่", "n_stain": "คราบหมึก",
            "n_bent": "ขางอ", "n_line": "แนวเดียวกัน", "n_ext": "ขายื่น"}
EV_WEIGHT = {"n_line": 5, "s71": 3}
PAIR = None
if part == "metal_nut" and "n_line" in STAGE and STAGE["n_line"][0] != STAGE["n_line"][1] and not STAGE["n_line"][0]:
    # replay _rule_scratch_pair step by step to get the parent box, the two children, the line and its support
    _cs = sorted((d for d in ds if d["label"] == "metal_nut_scratch"), key=lambda d: -d["score"])
    _area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def _contain(p_, c_):
        iw = min(p_[2], c_[2]) - max(p_[0], c_[0]); ih = min(p_[3], c_[3]) - max(p_[1], c_[1]); ca = _area(c_)
        return (iw * ih / ca) if (iw > 0 and ih > 0 and ca > 0) else 0.0
    _am = ev["anomaly"] if ev["anomaly"] is not None else ns["cached"](ns["_anomaly256"], img, "metal_nut", ns["ANOM_MASK_R"]["metal_nut"])
    _s, _m, _E = ns["cached"](ns["_band_map"], img, 512)
    for _p in _cs:
        if PAIR or _p["score"] < ns["LINE_PAIR_CONT_LO"]:
            break
        if _area(_p["box"]) / (w * h) < ns["CONT_AREA"] or not ns["_rule_plausible"](_p, ev, w, h):
            continue
        _pa = ns["box_anomaly"](_am, _p["box"], w, h)
        if _pa < ns["LINE_PAIR_CONT_ANOM"]:
            continue
        _kids = [c_ for c_ in _cs if c_["score"] >= ns["LINE_PAIR_LO"] and _area(c_["box"]) < ns["CONT_CHILD_AREA"] * _area(_p["box"])
                 and _contain(_p["box"], c_["box"]) >= ns["CONT_CONTAIN"] and ns["_rule_plausible"](c_, ev, w, h)
                 and ns["box_anomaly"](_am, c_["box"], w, h) >= _pa]
        for i_ in range(len(_kids)):
            for j_ in range(i_ + 1, len(_kids)):
                c1, c2 = _kids[i_], _kids[j_]
                if PAIR or ns["iou"](c1["box"], c2["box"]) >= ns["CONT_DISJOINT_IOU"]:
                    continue
                for seed, other in ((c1, c2), (c2, c1)):
                    ln = ns["band_line"](_E, _m, seed["box"], _s, ns["LINE_BAND_T"], ns["LINE_MIN_PX"])
                    if ln is None:
                        continue
                    if ns["LINE_REFINE"]:
                        ln = ns["band_refine"](_E, _m, ln, ns["LINE_BAND_T"], ns["LINE_REFINE"])
                    s1 = ns["line_support"](_E, _m, ln, seed["box"], _s, ns["LINE_BAND_T"])
                    s2 = ns["line_support"](_E, _m, ln, other["box"], _s, ns["LINE_BAND_T"])
                    if s1 is not None and s2 is not None and s1 >= ns["LINE_PAIR_SUP"] and s2 >= ns["LINE_PAIR_SUP"]:
                        PAIR = {"parent": _p, "kids": _kids, "seed": seed, "other": other, "line": ln, "s": _s,
                                "s1": s1, "s2": s2, "band": (_E > ns["LINE_BAND_T"]) & _m}
                        break
    if PAIR:
        EVENTS = [(k_, ("ขั้น 7.5  ไม่เหลือกรอบหลังขั้น 3 จึงหารอยขีดคู่ที่อยู่ในกรอบแม่เดียวกันและเรียงแนวเดียวกัน" if k_ == "n_line" else t_))
                  for k_, t_ in EVENTS]
EV_COUNT = {k_: len(v[1]) for k_, v in STAGE.items()}
EV_COUNT.update({"s8": len(out)})
if SHORT:                                                 # only the rules that changed something, then step 8
    kept_ev = [e for e in EVENTS if e[0] == "s8" or (e[0] in STAGE and STAGE[e[0]][0] != STAGE[e[0]][1])
               or (e[0] == "s7" and removed7) or (e[0] == "s71" and added71) or (e[0] == "p4" and pr is not None)]
    quiet = [EV_SHORT.get(e[0], e[0]) for e in EVENTS if e not in kept_ev]
    if quiet:                                             # the rules that changed nothing, named in one line
        EVENTS = [("skip", "กฎที่เหลือ (" + ", ".join(quiet) + ") ไม่เปลี่ยนกรอบไหน")] + kept_ev
        EV_SHORT["skip"] = "กฎอื่น"
        first_stage = next((e[0] for e in kept_ev if e[0] in STAGE), None)
        EV_COUNT["skip"] = (len(flat(after7)) if part == "hazelnut"
                            else len(STAGE[first_stage][0]) if first_stage else len(flat(final_by)))
    else:
        EVENTS = kept_ev
if part == "hazelnut":
    EV_COUNT.update({"p4": len(flat(after3)) + (1 if pr is not None else 0), "s7": len(flat(after7)), "s71": len(flat(after71))})


def note_y(y, scene, limit=None):
    if y > (PY + PIC - 8 if limit is None else limit):
        overflow.append((scene, int(y)))


base_pic = pic_layer(img)
dim_pic = pic_layer((img * 0.45).astype(np.uint8))
map_pics = [(cap, pic_layer(arr)) for cap, arr in MAPS]
example = PART_TH.get(part, part) + (nm(answer[0]["label"]) if answer else "ปกติ")
STEP_TITLE = {"intro": f"ตัวอย่าง: {example}", "cands": "ขั้น 0  OWLv2 เสนอกรอบ", "evidence": "ขั้น 2  หลักฐานจากภาพ (OpenCV)",
              "check": "ขั้น 3  ไล่กรอบจากคะแนนสูงไปต่ำ", "later": ("ขั้น 4–8" if part == "hazelnut" else "ขั้น 6–8") + "  กฎที่เหลือ",
              "result": "ผลลัพธ์"}
CLEAR = OUT.lower().endswith((".webm", ".mov"))          # transparent background: only the picture, panel and title card are opaque
def mark_partial(d, x, y, ok, size, col, prog):
    """A tick or cross drawn up to `prog` (0..1) of its strokes, so it looks hand-drawn."""
    wd = max(3, size // 7)
    if ok:
        pts = [(x, y + size * 0.55), (x + size * 0.38, y + size * 0.9), (x + size, y + size * 0.15)]
        segs = [(pts[0], pts[1], 0.35), (pts[1], pts[2], 0.65)]
    else:
        segs = [((x + size * 0.1, y + size * 0.15), (x + size * 0.9, y + size * 0.95), 0.5),
                ((x + size * 0.9, y + size * 0.15), (x + size * 0.1, y + size * 0.95), 0.5)]
    done = 0.0
    for a, b, part_ in segs:
        u = max(0.0, min(1.0, (prog - done) / part_)); done += part_
        if u > 0:
            d.line([a, (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)], fill=col, width=wd)


def spotlight(base, b, strength):
    """Darken the picture outside box b (screen coords) by `strength` (0..1), with a soft edge."""
    if strength <= 0:
        return base
    m = Image.new("L", base.size, 0); md = ImageDraw.Draw(m)
    pad = 18
    md.rounded_rectangle([b[0] - PX - pad, b[1] - PY - pad, b[2] - PX + pad, b[3] - PY + pad], 14, fill=255)
    m = m.filter(ImageFilter.GaussianBlur(12))
    dark = Image.blend(base, Image.new("RGB", base.size, (0, 0, 0)), 0.62 * strength)
    return Image.composite(base, dark, m)


def inset(c, b_img, b_scr, alpha):
    """Magnified copy of the box region in a corner of the picture, joined to the box by two lines."""
    if alpha <= 0:
        return
    x1, y1, x2, y2 = b_img
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.85
    crop = Image.fromarray(img).crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((250, 250), Image.LANCZOS)
    right_side = b_scr[2] < PX + PIC - 290
    ox = PX + PIC - 258 - 16 if right_side else PX + 16
    oy = PY + 16 if b_scr[1] > PY + 300 else PY + PIC - 258 - 16
    frame = Image.new("RGB", (258, 258), ORANGE); frame.paste(crop, (4, 4))
    d = ImageDraw.Draw(c)
    near_x = ox if right_side else ox + 258
    box_x = b_scr[2] if right_side else b_scr[0]
    d.line([(near_x, oy), (box_x, b_scr[1])], fill=ORANGE, width=2)
    d.line([(near_x, oy + 258), (box_x, b_scr[3])], fill=ORANGE, width=2)
    c.paste(frame, (int(ox), int(oy)), Image.new("L", frame.size, int(255 * alpha)))


def pulse_ring(d, b, k_, col):
    """An outline that grows outwards and fades, k_ in 0..1."""
    g = 6 + 26 * k_
    d.rectangle([b[0] - g, b[1] - g, b[2] + g, b[3] + g], outline=col + (int(255 * (1 - k_)),), width=4)


def side_lines(c, items, sf, x, y, width, start=0, stagger=7, size=30):
    """Side-panel lines that slide in from the right and fade up one after another."""
    d = ImageDraw.Draw(c, "RGBA")
    for n, (text, col) in enumerate(items):
        u = ease((sf - start - n * stagger) / 12)
        dx = int(40 * (1 - u))
        for ln in wrap(text, fnt(size), width - 16, d):
            if u > 0:
                d.text((x + 6 + dx, y), ln, font=fnt(size), fill=col + (int(255 * u),))
            y += int(size * 1.36)
        y += 12
    return y


# ---- panel graphics -------------------------------------------------------------------------------------------------
CLASS_COL = {}
for c_ in sorted({d["label"] for d in ds}):
    CLASS_COL[c_] = [BLUE, ORANGE, (140, 90, 200), (20, 150, 160), (190, 120, 40)][len(CLASS_COL) % 5]
need_of = {id(d): ns["_rule_need"](d, ev, w, h) if d["label"] not in ns["OPENCV_CLASSES"] else None for d in ds}
n_score = sum(1 for d in ds if need_of[id(d)] is not None and d["score"] >= need_of[id(d)])
n_plaus = sum(1 for d in ds if need_of[id(d)] is not None and d["score"] >= need_of[id(d)] and ns["_rule_plausible"](d, ev, w, h))
PIPE = [("cands", "0", "OWLv2 เสนอ"), ("evidence", "2", "หลักฐาน"), ("check", "3", "คัดกรอบ"),
        ("later", "4–8" if part == "hazelnut" else "6–8", "กฎที่เหลือ"), ("result", "8", "ส่งคืน")]


def pipeline(d, scene, sf):
    """Strip of my_filter's stages at the bottom of the panel; the current one is filled orange, finished ones green."""
    if SHORT:                                             # the short cut sits in the pitch video, which keeps the screen plain
        return PY + PIC - 20
    y0, y1 = PY + PIC - 92, PY + PIC - 18
    n = len(PIPE); gap = 30; cw = (RW - (n - 1) * gap) / n
    order = [p[0] for p in PIPE]
    cur = order.index(scene) if scene in order else -1
    for i_, (sc, num, txt) in enumerate(PIPE):
        x0 = RX + i_ * (cw + gap)
        u = ease((sf - 4 * i_) / 10) if scene == "intro" else 1
        if u <= 0:
            continue
        if i_ == cur:
            fill, ink, ol = ORANGE, (255, 255, 255), ORANGE
        elif i_ < cur:
            fill, ink, ol = (222, 242, 232), GREEN, GREEN
        else:
            fill, ink, ol = (244, 246, 249), MUTED, (190, 196, 206)
        lift = -6 * math.sin(sf / 5) if i_ == cur else 0
        d.rounded_rectangle([x0, y0 + lift, x0 + cw, y1 + lift], 12, fill=fill + (int(255 * u),), outline=ol + (int(255 * u),), width=3)
        d.text((x0 + cw / 2, y0 + 22 + lift), f"ขั้น {num}", font=fnt(20, True), fill=ink + (int(255 * u),), anchor="mm")
        d.text((x0 + cw / 2, y0 + 50 + lift), txt, font=fnt(22, i_ == cur), fill=ink + (int(255 * u),), anchor="mm")
        if i_ < n - 1:
            ax = x0 + cw + 7; ay = (y0 + y1) / 2
            d.polygon([(ax, ay - 9), (ax, ay + 9), (ax + 15, ay)], fill=(ORANGE if i_ < cur else (190, 196, 206)) + (int(255 * u),))
    return y0 - 20                                       # graphics must end above this


def gauge(d, x, y, wd, label, value, lo, hi, vmax, fmt, ok, u, ranged=False, note=""):
    """One labelled bar: the track from 0 to vmax, the allowed range (or the threshold) marked, the value grown in by u."""
    col = GREEN if ok else RED
    d.text((x, y), label, font=fnt(22, True), fill=INK + (int(255 * min(1, u * 2)),))
    d.text((x + wd, y), fmt(value) + (f"  {note}" if note else ""), font=fnt(22, True), fill=col + (int(255 * min(1, u * 2)),), anchor="ra")
    ty = y + 36; th = 18
    d.rounded_rectangle([x, ty, x + wd, ty + th], 9, fill=(214, 219, 226))
    pos = lambda v: x + wd * max(0.0, min(1.0, v / vmax))
    if ranged:
        d.rounded_rectangle([pos(lo), ty - 4, pos(min(hi, vmax)), ty + th + 4], 6, fill=GREEN + (70,), outline=GREEN, width=2)
        mx = pos(value) * u + x * (1 - u)
        d.ellipse([mx - 13, ty + th / 2 - 13, mx + 13, ty + th / 2 + 13], fill=col, outline=(255, 255, 255), width=3)
    else:
        d.rounded_rectangle([x, ty, max(x + 4, x + (pos(value) - x) * u), ty + th], 9, fill=col)
        tx = pos(lo)
        d.line([(tx, ty - 10), (tx, ty + th + 10)], fill=INK, width=4)
        d.text((tx, ty + th + 12), f"เกณฑ์ {fmt(lo)}", font=fnt(18), fill=INK, anchor="ma")


def zoom_card(c, b_img, x, y, size, col, alpha):
    """Magnified copy of a box region inside the panel."""
    if alpha <= 0:
        return
    x1, y1, x2, y2 = b_img
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.62
    crop = Image.fromarray(img).crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((size - 8, size - 8), Image.LANCZOS)
    frame = Image.new("RGB", (size, size), col); frame.paste(crop, (4, 4))
    c.paste(frame, (int(x), int(y)), Image.new("L", frame.size, int(255 * alpha)))


def donut(d, cx, cy, r, deg, need, u):
    """Ring gauge: the missing arc of the amber glass against the angle the rule needs."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(240, 160, 40), width=18)
    d.arc([cx - r, cy - r, cx + r, cy + r], -90, -90 + deg * u, fill=RED, width=18)
    a_ = math.radians(-90 + need)
    d.line([(cx + (r - 22) * math.cos(a_), cy + (r - 22) * math.sin(a_)), (cx + (r + 22) * math.cos(a_), cy + (r + 22) * math.sin(a_))],
           fill=INK, width=5)
    d.text((cx, cy - 12), f"{deg * u:.0f}°", font=fnt(34, True), fill=RED, anchor="mm")
    d.text((cx, cy + 22), f"ต้อง ≥ {need:.1f}°", font=fnt(18), fill=INK, anchor="mm")


if CLEAR:                                               # VP9 .webm (browsers, Canva) and ProRes 4444 .mov (video editors), both with alpha
    stem = os.path.splitext(OUT)[0]
    enc = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "28", "-auto-alt-ref", "0", "-row-mt", "1", stem + ".webm",
           "-c:v", "prores_ks", "-profile:v", "4444", "-qscale:v", "9", "-pix_fmt", "yuva444p10le", "-vendor", "apl0", stem + ".mov"]
else:
    enc = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", OUT]
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-"] + enc, stdin=subprocess.PIPE)
CARDS = Image.new("L", (W, H), 0); _cd = ImageDraw.Draw(CARDS)
_cd.rounded_rectangle([12, 12, W - 12, PY - 14], 16, fill=255)                      # title card
_cd.rectangle([PX, PY, PX + PIC, PY + PIC], fill=255)                              # picture
_cd.rounded_rectangle([PX + PIC + 16, PY, W - 18, PY + PIC], 14, fill=255)         # side panel
CARDS = np.asarray(CARDS)
SNAP = os.environ.get("EXPLAIN_SNAP")                    # folder: save one PNG per second for checking
RX = PX + PIC + 26; RW = W - RX - 24
for fr in range(TOTAL):
    scene = next(n for n, (a, b) in starts.items() if a <= fr < b)
    a0, a1 = starts[scene]; t = (fr - a0) / (a1 - a0); sf = fr - a0
    c = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(c, "RGBA")
    note_ = (" · ภาพหมุน/กลับด้าน" if "rot" in SET else "") + (" · float16" if PREC == "float16" else "")
    d.text((28, 26), f"my_filter · {example}{note_}" if SHORT else "my_filter(image, detections)", font=fnt(40, True), fill=INK)
    tu = ease(sf / 10)                                       # the step title slides in at each scene change
    d.text((28 - int(30 * (1 - tu)), 82), STEP_TITLE[scene], font=fnt(32, True), fill=ORANGE + (int(255 * tu),))
    if not SHORT:
        d.text((W - 28, 40), f"{FILE} · {part}", font=fnt(24), fill=MUTED, anchor="ra")
    d.rounded_rectangle([RX - 10, PY, W - 18, PY + PIC], 14, fill=PANEL)
    if scene == "intro":
        z = 1.0 + 0.05 * ease(t)                             # gentle push in on the picture
        big = base_pic.resize((int(PIC * z), int(PIC * z)), Image.LANCZOS)
        off = (big.width - PIC) // 2
        pic = big.crop((off, off, off + PIC, off + PIC))
        c.paste(pic, (PX, PY), Image.new("L", pic.size, int(255 * ease(sf / 15))))
        gy = side_lines(c, [("ภาพหนึ่งภาพ + กรอบที่ OWLv2 เสนอ เข้ามาใน my_filter", INK), ("ทุกกรอบที่ส่งคืนต้องเป็นกรอบของ OWLv2 ตามพิกัดเดิม", ORANGE),
                            ("OpenCV ใช้แค่ตัดสินใจว่าเก็บกรอบไหน", MUTED)], sf, RX, PY + 18, RW, start=12, stagger=14)
        d = ImageDraw.Draw(c, "RGBA")
        g_bot = pipeline(d, scene, sf)
        note_y(gy, scene, g_bot - 330)
        # funnel: OWLv2's boxes drop in at the top, one box comes out at the bottom
        fx, fy0, fy1 = RX + RW / 2, g_bot - 300, g_bot - 70
        top_w, neck = 420, 70
        d.polygon([(fx - top_w / 2, fy0 + 60), (fx + top_w / 2, fy0 + 60), (fx + neck / 2, fy1 - 60), (fx - neck / 2, fy1 - 60)],
                  fill=(214, 219, 226), outline=MUTED)
        d.text((fx, fy0 + 120), "my_filter", font=fnt(30, True), fill=INK, anchor="mm")
        d.text((fx - top_w / 2 - 20, fy0 + 70), f"OWLv2\n{len(ds)} กรอบ", font=fnt(24, True), fill=MUTED, anchor="ra", align="right")
        for n_ in range(len(ds)):                                 # boxes rain into the funnel, one after another
            u_ = ((sf - 20 - n_ * 5) % 70) / 70 if sf > 20 + n_ * 5 else -1
            if u_ < 0:
                continue
            bx_ = fx + (((n_ * 37) % 11) - 5) * 34 * (1 - u_)
            by_ = fy0 + 10 + u_ * (fy1 - fy0 - 80)
            sz_ = 34 * (1 - 0.6 * u_)
            d.rectangle([bx_ - sz_ / 2, by_ - sz_ / 2 * 0.75, bx_ + sz_ / 2, by_ + sz_ / 2 * 0.75],
                        outline=CLASS_COL[ds[n_]["label"]] + (int(255 * (1 - u_ * 0.8)),), width=3)
        pop = ease((sf - 40) / 15)
        if pop > 0:
            oy_ = fy1 - 40 + 30 * pop
            d.rectangle([fx - 32, oy_ - 22, fx + 32, oy_ + 22], outline=GREEN, width=5)
            d.text((fx + 50, oy_), f"{len(out)} กรอบที่เป็นจุดเสียจริง", font=fnt(24, True), fill=GREEN + (int(255 * pop),), anchor="lm")
    elif scene == "cands":
        c.paste(Image.blend(base_pic, dim_pic, ease(sf / 20)), (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        per = max(1.0, (a1 - a0 - (30 if SHORT else 60)) / len(ranked))
        shown = 0
        for j, dd in enumerate(ranked):
            u = (sf - 10 - j * per) / 8
            if u <= 0:
                continue
            shown += 1
            sc = 1 + 0.5 * (1 - ease(u))                     # each box pops in slightly large and settles
            x1, y1, x2, y2 = box_xy(dd["box"]); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            hw, hh = (x2 - x1) / 2 * sc, (y2 - y1) / 2 * sc
            d.rectangle([cx - hw, cy - hh, cx + hw, cy + hh], outline=(255, 255, 255, int(110 + 120 * (1 - ease(u)))), width=2)
        counts = {}
        for dd in ds:
            counts[short(dd["label"])] = counts.get(short(dd["label"]), 0) + 1
        d.text((RX + 6, PY + 18), f"OWLv2 เสนอ {shown}/{len(ds)} กรอบ", font=fnt(36, True), fill=INK)
        gy = side_lines(c, [("  ·  ".join(f"{TH.get(k_, k_)} {v}" for k_, v in counts.items()) + " กรอบ", MUTED),
                            ("ส่วนใหญ่เป็นกรอบผิด งานของ my_filter คือคัดให้เหลือแต่ของจริง", ORANGE)], sf, RX, PY + 80, RW, start=30, stagger=10, size=28)
        d = ImageDraw.Draw(c, "RGBA")
        g_bot = pipeline(d, scene, sf)
        # score of every candidate as a bar, the threshold that box must reach as a black tick
        top_ = gy + 8
        d.text((RX + 6, top_), "คะแนนของแต่ละกรอบ", font=fnt(22, True), fill=INK)
        d.line([(RX + 300, top_ + 14), (RX + 300, top_ + 34)], fill=INK, width=4)
        d.text((RX + 312, top_ + 10), "= เกณฑ์ที่กรอบนั้นต้องถึง", font=fnt(20), fill=INK)
        row = min(34, (g_bot - top_ - 44) / len(ranked[:CHART_N]))
        vmax = max(max(dd["score"] for dd in ds), max((v for v in need_of.values() if v is not None), default=0)) * 1.08
        bx0, bx1 = RX + 190, RX + RW - 90
        for j, dd in enumerate(ranked[:CHART_N]):
            u = ease((sf - 10 - j * per) / 10)
            if u <= 0:
                continue
            yy = top_ + 44 + j * row
            col_ = CLASS_COL[dd["label"]]
            d.text((RX + 180, yy + row / 2), nm(dd["label"]), font=fnt(int(min(22, row * 0.7))), fill=col_ + (int(255 * u),), anchor="rm")
            d.rounded_rectangle([bx0, yy + 4, bx0 + max(4, (bx1 - bx0) * dd["score"] / vmax * u), yy + row - 4], 5, fill=col_ + (int(220 * u),))
            d.text((bx0 + (bx1 - bx0) * dd["score"] / vmax * u + 8, yy + row / 2), f"{dd['score']:.3f}", font=fnt(int(min(20, row * 0.62))),
                   fill=INK + (int(255 * u),), anchor="lm")
            nd = need_of[id(dd)]
            if nd is not None:
                tx = bx0 + (bx1 - bx0) * nd / vmax
                d.line([(tx, yy + 1), (tx, yy + row - 1)], fill=INK + (int(255 * u),), width=4)
    elif scene == "evidence":
        i = min(len(map_pics) - 1, int(t * len(map_pics)))
        u = t * len(map_pics) - i
        cap, pic = map_pics[i]
        prev = map_pics[i - 1][1] if i > 0 else base_pic
        wipe = int(PIC * ease(u / 0.3))                      # the new map wipes in from the left
        frame = prev.copy(); frame.paste(pic.crop((0, 0, max(1, wipe), PIC)), (0, 0))
        c.paste(frame, (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        if 0 < wipe < PIC:
            d.line([(PX + wipe, PY), (PX + wipe, PY + PIC)], fill=ORANGE, width=4)
        y = PY + 18
        for j, (cp, _) in enumerate(map_pics):
            active = j == i
            lines = wrap(f"{j + 1}. {cp}", fnt(28, active), RW - 30, d)
            if active:
                bar = ease(u / 0.2)
                d.rounded_rectangle([RX - 2, y - 6, RX - 2 + (RW - 4) * bar, y + 38 * len(lines) + 2], 8, fill=ORANGE + (45,))
                d.rectangle([RX - 2, y - 6, RX + 4, y + 38 * len(lines) + 2], fill=ORANGE)
            for ln in lines:
                d.text((RX + 14, y), ln, font=fnt(28, active), fill=INK if active else MUTED); y += 38
            y += 14
        d.text((RX + 6, y + 4), "คำนวณครั้งเดียวต่อภาพ ใช้ตัดสินทุกกรอบในขั้นต่อไป", font=fnt(24), fill=ORANGE)
        g_bot = pipeline(d, scene, sf)
        # every map as a card: the current one lifted and outlined, finished ones ticked
        nm_ = len(map_pics); gap_ = 18
        ts = int(min((RW - (nm_ - 1) * gap_) / nm_, g_bot - y - 70))
        ty0 = g_bot - ts - 10
        note_y(y + 40, scene, ty0 - 20)
        for j, (_, pj) in enumerate(map_pics):
            if j > i:
                continue
            uj = ease((sf - j * (a1 - a0) / nm_) / 12)
            tx0 = RX + (RW - (nm_ * ts + (nm_ - 1) * gap_)) / 2 + j * (ts + gap_)
            lift = -14 * uj if j == i else 0
            th_ = pj.resize((ts, ts), Image.BILINEAR)
            c.paste(th_, (int(tx0), int(ty0 + lift + 20 * (1 - uj))), Image.new("L", th_.size, int(255 * uj)))
            d = ImageDraw.Draw(c, "RGBA")
            d.rectangle([tx0 - 3, ty0 + lift - 3, tx0 + ts + 3, ty0 + lift + ts + 3], outline=(ORANGE if j == i else GREEN) + (int(255 * uj),), width=5 if j == i else 3)
            d.ellipse([tx0 - 16, ty0 + lift - 16, tx0 + 20, ty0 + lift + 20], fill=(ORANGE if j == i else GREEN))
            d.text((tx0 + 2, ty0 + lift + 2), str(j + 1), font=fnt(22, True), fill=(255, 255, 255), anchor="mm")
    elif scene == "check":
        per = (a1 - a0) / len(checks)
        cur = min(len(checks) - 1, int(sf / per))
        cf = sf - cur * per                                  # frame inside the current box's slot
        dd, ok, reason = checks[cur]
        b = box_xy(dd["box"])
        col = GREEN if ok else RED
        fade_out = 0 if ok else ease((cf - per + 14) / 12)
        c.paste(spotlight(base_pic, b, ease(cf / 12) * (1 - fade_out)), (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        for dj, okj, _ in checks[:cur]:                      # earlier kept boxes stay, earlier rejected ones are gone
            if okj:
                d.rectangle(box_xy(dj["box"]), outline=GREEN, width=3)
        d.rectangle(b, outline=col + (int(255 * (1 - fade_out)),), width=5)
        if cf < 40:
            pulse_ring(d, b, (cf % 20) / 20, col)
        d = ImageDraw.Draw(c, "RGBA")
        g_bot = pipeline(d, scene, sf)
        # bottom of the panel: the box magnified, and the three measurements step 3 checks, against what is allowed
        zs = 300; zy = g_bot - zs
        za = ease((cf - 6) / 10) * (1 - fade_out)
        zoom_card(c, dd["box"], RX + 6, zy, zs, col, za)
        d = ImageDraw.Draw(c, "RGBA")
        if za > 0:
            d.line([(b[2], b[1]), (RX + 6, zy)], fill=col + (int(160 * za),), width=2)
            d.line([(b[2], b[3]), (RX + 6, zy + zs)], fill=col + (int(160 * za),), width=2)
        gx_, gw_ = RX + zs + 40, RW - zs - 60
        nd = need_of[id(dd)] or 0.0
        x1_, y1_, x2_, y2_ = dd["box"]; area_ = (x2_ - x1_) * (y2_ - y1_) / (w * h)
        lo_, hi_ = ns["SIZE_RANGE"].get(dd["label"], (ns["MIN_SIZE"], ns["MAX_SIZE"]))
        r_ = float(np.hypot((x1_ + x2_) / 2 / w - 0.5, (y1_ + y2_) / 2 / h - 0.5)); rlo, rhi = ns["RADIUS"].get(dd["label"], (0, 1))
        ok_s = dd["score"] >= nd
        gauge(d, gx_, zy + 4, gw_, "คะแนน", dd["score"], nd, None, max(dd["score"], nd) * 1.35, lambda v: f"{v:.3f}", ok_s,
              ease((cf - 10) / 14))
        gauge(d, gx_, zy + 112, gw_, "ขนาดกรอบ (% ของภาพ)", area_ * 100, lo_ * 100, hi_ * 100, min(100, max(hi_ * 140, area_ * 115)), lambda v: f"{v:.1f}%",
              lo_ <= area_ <= hi_, ease((cf - 20) / 14), ranged=True)
        gauge(d, gx_, zy + 210, gw_, "ระยะจากกลางภาพ", r_, rlo, rhi, 0.71, lambda v: f"{v:.2f}", rlo <= r_ <= rhi,
              ease((cf - 30) / 14), ranged=True)
        y = PY + 18
        for j, (dj, okj, rj) in enumerate(checks[:cur + 1]):
            cj = GREEN if okj else RED
            sz = 30 if j == cur else 22
            prog = ease((cf - 14) / 16) if j == cur else 1
            mark_partial(d, RX + 6, y + 6, okj, sz, cj if (j == cur or okj) else MUTED, prog)
            head = f"{TH.get(short(dj['label']), short(dj['label']))}  {dj['score']:.3f}"
            d.text((RX + 18 + sz, y), head, font=fnt(34 if j == cur else 26, True), fill=cj if (j == cur or okj) else MUTED)
            y += 48 if j == cur else 36
            if j == cur:
                ru = ease((cf - 22) / 12)
                for ln in wrap(rj, fnt(27), RW - 30, d):
                    d.text((RX + 26 + int(30 * (1 - ru)), y), ln, font=fnt(27), fill=INK + (int(255 * ru),)); y += 36
                y += 8
            note_y(y, scene, zy - 10)
    elif scene == "later":
        n_ev = len(EVENTS)
        wts = [EV_WEIGHT.get(e[0], 1) for e in EVENTS]       # a traced rule gets more time than a one-line one
        bounds = [sum(wts[:i]) / sum(wts) * (a1 - a0) for i in range(n_ev + 1)]
        act = max(i for i in range(n_ev) if bounds[i] <= sf)
        ef = sf - bounds[act]                                    # frame inside the current event
        ev_len = bounds[act + 1] - bounds[act]
        key = EVENTS[act][0]
        pic = dim_pic.copy()
        if key == "s71" and hair and hair["mask"] is not None:   # the traced hairline cracks spread out from the hole
            m = cv2.resize(hair["mask"].astype(np.uint8) * 255, (pic.width, pic.height), interpolation=cv2.INTER_NEAREST)
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
            keep = np.zeros_like(m)                             # only the cracks inside the traced hole region
            for b_ext in hair["ext"]:
                x1_, y1_, x2_, y2_ = [int(round(v * k)) for v in b_ext]
                keep[max(0, y1_):y2_, max(0, x1_):x2_] = 1
            m = m * keep
            grow = ease_s(ef / 30)
            if spot_list:
                cxs, cys = spot_list[0][0] * k, spot_list[0][1] * k
                yy, xx = np.mgrid[:pic.height, :pic.width]
                m = np.where(np.hypot(xx - cxs, yy - cys) <= grow * pic.width, m, 0).astype(np.uint8)
            col_layer = Image.new("RGB", pic.size, ORANGE)
            pic = Image.composite(col_layer, pic, Image.fromarray(m))
        c.paste(pic, (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        if key == "s7":
            for sp in spot_list[:1]:                            # the round dark spot that proves the hole
                r_ = max(10, sp[2] * k) * (1 + 0.15 * math.sin(sf / 4))
                cx_, cy_ = PX + sp[0] * k, PY + sp[1] * k
                d.ellipse([cx_ - r_, cy_ - r_, cx_ + r_, cy_ + r_], outline=GREEN, width=4)
            for dd in removed7:                                 # the crack box flashes red and fades away
                fade = ease((ef - 25) / 25)
                d.rectangle(box_xy(dd["box"]), outline=RED + (int(255 * (1 - fade)),), width=5)
                if fade < 1 and int(ef / 4) % 2 == 0:
                    d.rectangle(box_xy(dd["box"]), fill=RED + (int(50 * (1 - fade)),))
            for dd in flat(after7):
                d.rectangle(box_xy(dd["box"]), outline=GREEN, width=4)
        elif key == "s71":
            for b_ext in (hair["ext"] if hair else []):          # region of hole + cracks, then the OWLv2 box that fits it
                if ef > 30:
                    dashed(d, box_xy(b_ext), ORANGE, 3)
            for dd in added71:
                if ef > 55:
                    b = box_xy(dd["box"]); d.rectangle(b, outline=GREEN, width=5)
                    pulse_ring(d, b, ((ef - 55) % 20) / 20, GREEN)
        elif key == "n_line" and PAIR:                       # the scratch-pair trace, phase by phase
            ph = ef / max(1.0, ev_len)
            sp_ = PAIR["s"]; mu, nv, wd, _ = PAIR["line"]
            if ph >= 0.2:                                        # the smooth band (the scratch) found by the band map
                bm = cv2.resize(PAIR["band"].astype(np.uint8) * 255, (pic.width, pic.height), interpolation=cv2.INTER_NEAREST)
                layer = Image.new("RGBA", pic.size, (90, 200, 255, 0))
                layer.putalpha(Image.fromarray((bm * 0.55).astype(np.uint8)))
                c.paste(layer, (PX, PY), layer)
                d = ImageDraw.Draw(c, "RGBA")
            dashed(d, box_xy(PAIR["parent"]["box"]), ORANGE, 4)
            for kd in PAIR["kids"]:
                d.rectangle(box_xy(kd["box"]), outline=(200, 205, 214, 200), width=2)
            sb = box_xy(PAIR["seed"]["box"]); ob = box_xy(PAIR["other"]["box"])
            if ph >= 0.2:
                d.rectangle(sb, outline=GREEN, width=5)
            if ph >= 0.4:                                        # the PCA line of the band, drawn out from the first box
                dv = np.array([-nv[1], nv[0]])
                c0 = np.array([mu[0], mu[1]])
                grow = ease_s((ph - 0.4) / 0.3) * 600
                pts = []
                for sign in (-1, 1):
                    for side in (-1, 1):
                        q_ = c0 + sign * grow * dv + side * wd / 2 * nv
                        pts.append((PX + q_[0] / sp_ * k, PY + q_[1] / sp_ * k))
                strip = [(x_ - PX, y_ - PY) for x_, y_ in (pts[0], pts[1], pts[3], pts[2])]
                a_ = c0 - grow * dv; b_ = c0 + grow * dv
                lay = Image.new("RGBA", pic.size, (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
                ld.polygon(strip, fill=YELLOW + (70,), outline=YELLOW)
                ld.line([(a_[0] / sp_ * k, a_[1] / sp_ * k), (b_[0] / sp_ * k, b_[1] / sp_ * k)], fill=YELLOW, width=3)
                c.paste(lay, (PX, PY), lay)
                d = ImageDraw.Draw(c, "RGBA")
            if ph >= 0.72:
                d.rectangle(ob, outline=GREEN, width=5)
                pulse_ring(d, ob, ((ef % 18) / 18), GREEN)
            # sub-steps in the panel, each with the number the rule used
            sub = [(0.0, f"กรอบแม่ คะแนน {PAIR['parent']['score']:.3f} ครอบกรอบรอยขีดย่อย {len(PAIR['kids'])} กรอบ"),
                   (0.2, f"หาแถบเรียบ (รอยขีด) ในกรอบย่อย {PAIR['seed']['score']:.3f}: แถบเรียบ {PAIR['s1']:.2f} ของแนว"),
                   (0.4, "ลากแนวเส้นของแถบด้วย PCA ออกไปทั้งสองทาง"),
                   (0.72, f"แนวเส้นตกกรอบย่อย {PAIR['other']['score']:.3f}: แถบเรียบ {PAIR['s2']:.2f} ≥ {ns['LINE_PAIR_SUP']:.2f}"),
                   (0.86, "รับกรอบรอยขีดทั้งคู่")]
            sy = PY + 240
            for t0_, txt in sub:
                if ph >= t0_:
                    on_ = t0_ == max(t_ for t_, _ in sub if ph >= t_)
                    col_ = GREEN if t0_ == 0.86 else (INK if on_ else MUTED)
                    for ln_ in wrap(txt, fnt(25, on_), RW - 60, d):
                        d.text((RX + 44, sy), ln_, font=fnt(25, on_), fill=col_); sy += 34
                    sy += 8
            note_y(sy, scene, PY + PIC - 200)
        elif key in STAGE:
            before, after = STAGE[key]
            if key == "b_amb" and amber_ring:                    # the amber glass ring, its missing arc in red
                cx_, cy_, rm, _ = amber_ring
                r_ = rm * k * (1 + 0.02 * math.sin(sf / 4))
                d.ellipse([PX + cx_ * k - r_, PY + cy_ * k - r_, PX + cx_ * k + r_, PY + cy_ * k + r_], outline=ORANGE + (200,), width=3)
            for dd in before:
                if dd not in after:                             # removed boxes flash red and fade away
                    fade = ease((ef - 25) / 25)
                    d.rectangle(box_xy(dd["box"]), outline=RED + (int(255 * (1 - fade)),), width=5)
            for dd in after:
                b = box_xy(dd["box"]); d.rectangle(b, outline=GREEN, width=4)
                if dd not in before or ef < 36:
                    pulse_ring(d, b, (ef % 18) / 18, GREEN)
        else:
            for dd in flat(after71 if key == "s8" else (after3 if key == "p4" else after7)):
                b = box_xy(dd["box"]); d.rectangle(b, outline=GREEN, width=4)
                if key == "s8":
                    pulse_ring(d, b, (ef % 18) / 18, GREEN)
        g_bot = pipeline(d, scene, sf)
        # track of how many boxes are left after each rule; the current rule lifted
        nodes = [("หลังขั้น 3", len(flat(after3)))] + [(EV_SHORT.get(k_, k_), EV_COUNT[k_]) for k_, _ in EVENTS]
        trk_y = g_bot - 70; nn = len(nodes); sp_ = (RW - 80) / (nn - 1)
        d.line([(RX + 40, trk_y), (RX + 40 + sp_ * (act + 1), trk_y)], fill=ORANGE, width=6)
        d.line([(RX + 40 + sp_ * (act + 1), trk_y), (RX + 40 + sp_ * (nn - 1), trk_y)], fill=(200, 205, 214), width=6)
        for q, (lbl, cnt) in enumerate(nodes):
            nx = RX + 40 + sp_ * q
            on = q == act + 1
            rr = 34 if on else 26
            fillc = ORANGE if on else (GREEN if q <= act else (226, 230, 236))
            d.ellipse([nx - rr, trk_y - rr, nx + rr, trk_y + rr], fill=fillc, outline=(255, 255, 255), width=3)
            d.text((nx, trk_y), str(cnt) if q <= act + 1 else "?", font=fnt(30 if on else 24, True),
                   fill=(255, 255, 255) if q <= act + 1 else MUTED, anchor="mm")
            d.text((nx, trk_y + rr + 8), lbl, font=fnt(19, on), fill=INK if on else MUTED, anchor="ma")
        d.text((RX + 40, trk_y - 76), "จำนวนกรอบที่เหลือหลังแต่ละกฎ", font=fnt(22, True), fill=INK)
        g_top = trk_y - 86
        if key == "b_amb" and amber_ring:
            g_top -= 200
            donut(d, RX + RW - 130, g_top + 100, 82, amber_ring[3], ns["SHATTER_AMBER_DEG"], ease(ef / 25))
            d.text((RX + RW - 240, g_top + 100), "วงแก้วสีส้มขาด", font=fnt(24, True), fill=INK, anchor="rm")
        y = PY + 18
        for j_, (_, text) in enumerate(EVENTS):
            if j_ > act:
                break
            on = j_ == act
            if on:                                               # an arrow points at the step being explained
                ax = RX + 2 + 4 * math.sin(sf / 3)
                d.polygon([(ax, y + 8), (ax, y + 32), (ax + 16, y + 20)], fill=ORANGE)
            fnt_ = fnt(28, on) if on else fnt(23)
            for ln in wrap(text, fnt_, RW - 34, d):
                d.text((RX + 26, y), ln, font=fnt_, fill=INK if on else MUTED); y += 38 if on else 31
            y += 12
        note_y(y, scene, g_top)
    else:
        c.paste(base_pic, (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        draw_u = ease(sf / 30)                                # the dashed answer box draws itself round its edge
        for a in answer:
            bx = box_xy(a["box"])
            perim = [(bx[0], bx[1], bx[2], bx[1]), (bx[2], bx[1], bx[2], bx[3]), (bx[2], bx[3], bx[0], bx[3]), (bx[0], bx[3], bx[0], bx[1])]
            for k_, (ax, ay, bx2, by2) in enumerate(perim):
                u = max(0.0, min(1.0, draw_u * 4 - k_))
                if u > 0:
                    dashed(d, [ax, ay, ax + (bx2 - ax) * u, ay + (by2 - ay) * u], GREEN, 4)
        if kept_box:
            b = box_xy(kept_box)
            d.rectangle(b, outline=ORANGE, width=5)
            pulse_ring(d, b, (sf % 24) / 24, ORANGE)
        iou_now = iou_ans if SHORT else iou_ans * ease((sf - 30) / 30)
        head = f"ส่งคืน {len(out)} กรอบ: " + ", ".join(f"{TH.get(short(o['label']), short(o['label']))} {o['score']:.3f}" for o in out)
        d.text((RX + 6, PY + 18), head, font=fnt(32, True), fill=INK)
        d.text((RX + 6, PY + 76), "ส้ม = กรอบที่ my_filter ส่งคืน", font=fnt(27), fill=ORANGE)
        d.text((RX + 6, PY + 116), "เส้นประเขียว = เฉลย", font=fnt(27), fill=GREEN)
        ok_iou = iou_ans >= 0.3
        d.text((RX + 6, PY + 176), f"IoU {iou_now:.2f}", font=fnt(64, True), fill=(GREEN if ok_iou else RED) if (SHORT or sf > 60) else INK)
        mark_partial(d, RX + 280, PY + 190, ok_iou, 56, GREEN if ok_iou else RED, 1.0 if SHORT else ease((sf - 60) / 18))
        d.text((RX + 6, PY + 266), "≥ 0.3 = นับว่าถูก", font=fnt(26), fill=MUTED)
        g_bot = pipeline(d, scene, sf)
        # IoU as a picture: the overlap of the two boxes over the area they cover together
        if kept_box and answer:
            A = max(answer, key=lambda a: ns["iou"](kept_box, a["box"]))["box"]; B = kept_box
            ux0, uy0, ux1, uy1 = min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])
            bw_, bh_ = 380, 200; ox_, oy_ = RX + RW - bw_ - 30, PY + 78
            sc_ = min(bw_ / (ux1 - ux0), bh_ / (uy1 - uy0))
            ox_ += (bw_ - (ux1 - ux0) * sc_) / 2
            mp = lambda bb: [ox_ + (bb[0] - ux0) * sc_, oy_ + (bb[1] - uy0) * sc_, ox_ + (bb[2] - ux0) * sc_, oy_ + (bb[3] - uy0) * sc_]
            ua = 1.0 if SHORT else ease((sf - 20) / 20)
            if ua > 0:
                pa, pb = mp(A), mp(B)
                d.rectangle(pa, fill=GREEN + (int(50 * ua),)); d.rectangle(pb, fill=ORANGE + (int(50 * ua),))
                ix = [max(pa[0], pb[0]), max(pa[1], pb[1]), min(pa[2], pb[2]), min(pa[3], pb[3])]
                if ix[2] > ix[0] and ix[3] > ix[1]:
                    d.rectangle(ix, fill=(120, 110, 30, int(150 * (1.0 if SHORT else ease((sf - 40) / 15)))))
                dashed(d, pa, GREEN, 4); d.rectangle(pb, outline=ORANGE, width=4)
                d.text((RX + RW - 30 - bw_ / 2, oy_ + bh_ + 14), "พื้นที่ทับกัน ÷ พื้นที่รวมของสองกรอบ", font=fnt(22), fill=INK + (int(255 * ua),), anchor="ma")
        # funnel: how many boxes survive each part of the filter
        steps_ = [("OWLv2 เสนอ", len(ds), MUTED), ("ผ่านเกณฑ์คะแนน", n_score, BLUE), ("ผ่านขนาด/ตำแหน่ง/พื้นผิว", n_plaus, ORANGE),
                  ("ส่งคืน (หลังกฎขั้น 4–8)" if len(out) > n_plaus else "ส่งคืน", len(out), GREEN)]
        fy_ = PY + 340
        d.text((RX + 6, fy_), "จำนวนกรอบที่เหลือ", font=fnt(24, True), fill=INK)
        fy_ += 40; fh_ = min(80, (g_bot - fy_) / len(steps_))
        for q, (lbl, cnt, colq) in enumerate(steps_):
            uq = 1.0 if SHORT else ease((sf - 70 - q * 12) / 14)
            if uq <= 0:
                continue
            bw = (RW - 380) * max(0.03, cnt / max(1, len(ds))) * uq
            yq = fy_ + q * fh_
            d.text((RX + 300, yq + fh_ / 2), lbl, font=fnt(24, q == 3), fill=INK + (int(255 * uq),), anchor="rm")
            d.rounded_rectangle([RX + 316, yq + 8, RX + 316 + bw, yq + fh_ - 8], 8, fill=colq + (int(230 * uq),))
            d.text((RX + 328 + bw, yq + fh_ / 2), str(cnt), font=fnt(30, True), fill=colq + (int(255 * uq),), anchor="lm")
    d = ImageDraw.Draw(c)
    if not SHORT:
        d.rectangle([28, H - 30, 28 + (W - 56) * fr / TOTAL, H - 24], fill=ORANGE)
    arr = np.asarray(c)
    if CLEAR or DARK:                                   # opaque: title card, picture, panel, and anything drawn outside them
        alpha = np.maximum(CARDS, np.where(np.abs(arr.astype(np.int16) - BG).sum(-1) > 6, 255, 0).astype(np.uint8))
        if DARK:
            a_ = alpha[..., None].astype(np.float32) / 255
            arr = (arr * a_ + np.array([8, 10, 14], np.float32) * (1 - a_)).astype(np.uint8)
            alpha = np.full((H, W), 255, np.uint8)
    else:
        alpha = np.full((H, W), 255, np.uint8)
    frame_ = np.dstack([arr, alpha])
    if SNAP and fr % FPS == 0:
        Image.fromarray(frame_, "RGBA").save(f"{SNAP}/f{fr // FPS:02d}.png")
    proc.stdin.write(frame_.tobytes())
proc.stdin.close(); proc.wait()
print("TEXT OVERFLOW:", sorted(set(overflow))[:5] if overflow else "none")
print(f"wrote {OUT}: {W}x{H}, {TOTAL / FPS:.0f} s; kept {[(o['label'], round(o['score'], 3)) for o in out]}, IoU {iou_ans:.2f}")
