"""Build a v4 try: base script.py + ref_block.py + REFS (refs.json) + hooks in board_type / usb check.
    python make_script.py BASE_FOLDER OUT_FOLDER [NAME=VALUE ...]     settings overrides, e.g. REF_TYPE_MODE='"ref"'
"""
import json, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
base, out = sys.argv[1], sys.argv[2]
over = dict(a.split("=", 1) for a in sys.argv[3:])
os.makedirs(out, exist_ok=True)
prompts = open(os.path.join(base, "prompts.txt"), encoding="utf-8").read()
if "POT_RATIO_OK" in " ".join(sys.argv[3:]) and "[pads]" not in prompts:
    prompts = prompts.rstrip() + "\n\n[pads]                    # always on the IR board: the trimpot score is taken relative to it\nrows of white solder pads\n"
open(os.path.join(out, "prompts.txt"), "w", encoding="utf-8").write(prompts)
s = open(os.path.join(base, "script.py"), encoding="utf-8").read()
refs = json.load(open(os.path.join(HERE, "refs.json")))
refs = {t: {"mean": v["mean"], "spread": v["spread"]} for t, v in refs.items()}
block = open(os.path.join(HERE, "ref_block.py"), encoding="utf-8").read()
block += "\nREFS = " + json.dumps(refs, separators=(",", ":")) + "\n"
_lay = json.load(open(os.path.join(HERE, "regions", "layout_tmpl.json")))
block += "LAYOUT = " + json.dumps(_lay, separators=(",", ":")) + "\n"
for k, v in over.items():
    def _sub(m, v=v):
        return f"{m.group(1)}{v}{m.group(3) or ''}"
    block, n = re.subn(rf"^({k} = )(.+?)(\s+#.*)?$", _sub, block, count=1, flags=re.M)
    assert n == 1, f"setting {k} not found"
# insert the block before board_type
i = s.index("def board_type(P, D, pictures):")
s = s[:i] + block + "\n\n" + s[i:]
# board type hook (camera mode): OWLv2 rules first, then the reference may overrule
s = s.replace('''    if top(D, "silver") >= CAM_SILVER or top(D, "usfront") >= CAM_USFRONT or nth(P["grille"], 1) >= CAM_GRILLE \\
            or nth(P["cap"], 1) >= CAM_CAP:
        return "us_front"
    if top(D, "potw") >= CAM_POTW or nth(P["pot"], 1) >= CAM_POT:
        return "ir"
    if nth(P["chip"], 2) >= CAM_CHIP2:
        return "us_back"
    return "charger"''', '''    owl = _owl_type_camera(P, D)
    if REF_TYPE_MODE == "owl":
        return owl
    rt, margin, maps = STATE.get("ref") or (None, 0.0, {})
    if rt is None:
        return owl
    if REF_TYPE_MODE == "ref" or (REF_TYPE_MODE == "margin" and rt != owl and margin >= REF_TYPE_MARGIN):
        return rt
    return owl


def _owl_type_camera(P, D):
    if top(D, "silver") >= CAM_SILVER or top(D, "usfront") >= CAM_USFRONT or nth(P["grille"], 1) >= CAM_GRILLE \\
            or nth(P["cap"], 1) >= CAM_CAP:
        return "us_front"
    if top(D, "potw") >= CAM_POTW or nth(P["pot"], 1) >= CAM_POT:
        return "ir"
    if nth(P["chip"], 2) >= CAM_CHIP2:
        return "us_back"
    return "charger"''')
assert "_owl_type_camera" in s, "board_type hook not applied"
s = s.replace('''def board_type(P, D, pictures):''', '''def board_type(P, D, pictures):
    t = _board_type(P, D, pictures)
    if LAYOUT_MARGIN is not None and STATE.get("image") is not None:
        lt, lm = layout_type(D, STATE["image"])
        STATE["layout"] = (lt, round(lm, 2))
        if lt is not None and lt != t and lm >= LAYOUT_MARGIN:
            t = lt
    return aspect_fix(t)


def _board_type(P, D, pictures):''', 1)
old = '''        if top(D, "socket") >= PIC_SOCKET:
            return "charger"
        return "us_back"'''
assert old in s, "pictures board type not found"
s = s.replace(old, '''        return _ref_pic(_pic_type(P, D))
    owl = _owl_type_camera(P, D)''', 1)
s = s.replace('''def _board_type(P, D, pictures):
    if pictures:
        if top(D, "silver") >= PIC_SILVER:
            return "us_front"
        if top(D, "photo") >= PIC_PHOTO or top(D, "potw") >= PIC_POTW:
            return "ir"
        return _ref_pic(_pic_type(P, D))
    owl = _owl_type_camera(P, D)
    owl = _owl_type_camera(P, D)''', '''def _board_type(P, D, pictures):
    if pictures:
        return _ref_pic(_pic_type(P, D))
    owl = _owl_type_camera(P, D)''')
s = s.replace('''def _owl_type_camera(P, D):''', '''def _pic_type(P, D):
    if top(D, "silver") >= PIC_SILVER:
        return "us_front"
    if top(D, "photo") >= PIC_PHOTO or top(D, "potw") >= PIC_POTW:
        return "ir"
    if top(D, "socket") >= PIC_SOCKET:
        return "charger"
    return "us_back"


def _ref_pic(t):
    rt, margin, maps = STATE.get("ref") or (None, 0.0, {})
    if REF_PIC_MARGIN is not None and rt is not None and rt != t and margin >= REF_PIC_MARGIN:
        return rt
    return t


def _owl_type_camera(P, D):''')
assert "_ref_pic(_pic_type" in s
# compute the reference match once per picture (camera mode only), before board_type
s = s.replace('''    kind = board_type(P, detections, pictures)''', '''    STATE["image"] = image
    STATE["ref"] = None if (pictures and REF_PIC_MARGIN is None) or REF_TYPE_MODE == USB_REF_MODE == IRLED_REF_MODE == POT_REF_MODE == IC_POS_MODE == GRILLE_POS_MODE == GRILLE_REF_MODE == "owl" and not GRILLE_VOTE and not USB_POS else ref_match(image)
    P = board_only(P)
    kind = board_type(P, detections, pictures)''')
# micro USB (charger): OWLv2 box score joined with the reference USB region
old = '''        usb = nth(P["usb"], 1)
        why = f"usb {usb:.2f}"
        if usb < (PIC_USB_OK if pictures else CAM_USB_OK):
            verdict = "usb"'''
assert old in s, "charger branch not found"
s = s.replace(old, '''        usbs = P["usb"]
        if not pictures and USB_POS:
            _g = parts_at(usbs, "charger", lambda u, v: USB_UV[0] <= u <= USB_UV[1] and USB_UV[2] <= v <= USB_UV[3])
            usbs = usbs if _g is None else _g
        if not pictures and USB_SHORT is not None:
            _g = parts_short_side(P["usb"], *USB_SHORT)
            usbs = usbs if _g is None else _g
        usb = nth(usbs, 1)
        why = f"usb {usb:.2f}"
        missing = usb < (PIC_USB_OK if pictures else CAM_USB_OK)
        if not pictures:
            _maps = (STATE.get("ref") or (None, 0.0, {}))[2]
            missing, _t = ref_combine(USB_REF_MODE, missing, ref_region_dev(_maps, "charger", USB_REGION, USB_REF_CH), USB_REF_Z)
            why += _t
            _ub = usb_by_shape(P)
            if _ub is not None:
                missing, why = False, why + f" usb shape {_ub['score']:.2f}"
        if missing:
            verdict = "usb"''')
# black IR LED (IR board, camera): photo-geometry answer joined with the reference IR LED region
old = '''            missing = (not pot_ok) or (not ir_ok)'''
assert old in s, "IR branch not found"
s = s.replace(old, '''            _maps = (STATE.get("ref") or (None, 0.0, {}))[2]
            _pm, _tp = ref_combine(POT_REF_MODE, not pot_ok, pot_ref_dev(_maps), POT_REF_Z)
            pot_ok, why = not _pm, why + (" pot" + _tp if _tp else "")
            if POT_CROSS_MODE != "off":
                _c = pot_cross(image)
                if _c is not None:
                    _cm = _c < POT_CROSS_OK
                    _m = _cm if POT_CROSS_MODE == "cross" else (_cm or not pot_ok) if POT_CROSS_MODE == "or" else (_cm and not pot_ok)
                    pot_ok, why = not _m, why + f" cross {_c:.2f}"
            _v, _z = irled_ref_value(_maps)
            _miss, _t = ref_combine(IRLED_REF_MODE, not ir_ok, _v, _z)
            ir_ok, why = not _miss, why + _t
            _ir_ref_miss = not ir_ok
            if IRLED_END_MODE != "off":
                _e = irled_end(image)
                if _e is not None:
                    _em = _e >= IRLED_END_NG
                    _m = _em if IRLED_END_MODE == "end" else (_em or not ir_ok) if IRLED_END_MODE == "or" else (_em and not ir_ok)
                    ir_ok, why = not _m, why + f" end {_e:.2f}"
            if IRLED_PAIR_MODE != "off":
                _pr = irled_pair(DETS_ALL)
                if _pr is not None:
                    _pm2 = not _pr[1]
                    if IRLED_PAIR_MODE == "vote":
                        _e3 = irled_end(image)
                        _em3 = (_e3 >= IRLED_END_NG) if _e3 is not None else _ir_ref_miss
                        _m = (int(_ir_ref_miss) + int(_em3) + int(_pm2)) >= 2
                    else:
                        _m = _pm2 if IRLED_PAIR_MODE == "pair" else (_pm2 or not ir_ok) if IRLED_PAIR_MODE == "or" else (_pm2 and not ir_ok)
                    ir_ok, why = not _m, why + f" pair {int(_pr[0])}{int(_pr[1])}"
            missing = (not pot_ok) or (not ir_ok)''')
old = '''            marks = mark(P["usb"], 1, "usb", True, "usb")'''
assert old in s, "usb mark not found"
s = s.replace(old, '''            marks = mark(usbs, 1, "usb", True, "usb")''')
# IC (ultrasonic back, camera): 3rd chip box joined with "a chip box at an end of the board"
old = '''            why, missing = f"chip3 {c3:.2f}", c3 < CAM_CHIP3_OK'''
assert old in s, "us_back branch not found"
s = s.replace(old, old + '''
            if IC_POS_MODE != "owl":
                _g = parts_at([d for d in P["chip"] if IC_W[0] * max(STATE["ref_rect"][1]) <= max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) <= IC_W[1] * max(STATE["ref_rect"][1])] if STATE.get("ref_rect") else P["chip"],
                              "us_back", lambda u, v: (-0.02 <= u <= IC_UV[0] or IC_UV[1] <= u <= 1.02) and IC_UV[2] <= v <= IC_UV[3])
                if _g is not None:
                    _e = nth(_g, 1)
                    _pm = _e < IC_END_OK
                    why += f" end chip {_e:.2f}"
                    missing = _pm if IC_POS_MODE == "pos" else (missing and _pm) if IC_POS_MODE == "and" else (missing or _pm)''')
# ultrasonic front (camera): a grille box on each transducer, by place on the board; both boxes drawn
old = '''            missing, why, marks = check_grille_camera(image, P, STATE["card_box"])'''
assert old in s, "front branch not found"
s = s.replace(old, old + '''
            if GRILLE_VOTE:
                _maps = (STATE.get("ref") or (None, 0.0, {}))[2]
                _rd, _tx = grille_ref_dev(_maps), grille_tex()
                if _rd is not None and _tx is not None:
                    missing = (int(missing) + int(_rd >= GRILLE_REF_Z) + int(_tx < GRILLE_TEX_OK)) >= 2
                    why += f" ref {_rd:.2f} tex {_tx:.2f}"
            if GRILLE_REF_MODE != "owl":
                _maps = (STATE.get("ref") or (None, 0.0, {}))[2]
                missing, _t = ref_combine(GRILLE_REF_MODE, missing, grille_ref_dev(_maps), GRILLE_REF_Z)
                why += _t
            if GRILLE_POS_MODE != "owl":
                _sd = grille_sides(P)
                if _sd is not None:
                    _sc = [g["score"] if g else 0.0 for g in _sd]
                    _pm = min(_sc) < GRILLE_SIDE_OK
                    why += f" sides {_sc[0]:.2f}/{_sc[1]:.2f}"
                    missing = _pm if GRILLE_POS_MODE == "pos" else (missing and _pm) if GRILLE_POS_MODE == "and" else (missing or _pm)
                    marks = [dict(g, part="grille", ok=g["score"] >= GRILLE_SIDE_OK, ng="grille") for g in _sd if g] + \\
                        [m for m in marks if all(iou(m["box"], g["box"]) < 0.5 for g in _sd if g)]''')
# trimpot as a ratio to an always-there part (lamp-proof)
old = '''    pot_ok = pot_box is not None'''
assert old in s, "pot_ok line not found"
s = s.replace(old, old + '''
    if POT_RATIO_OK is not None:
        _ps = max([d["score"] for d in P["pot"] if (d["box"][2] - d["box"][0]) < 0.35 * max(1, card_box[2] - card_box[0]
                   if card_box else rgb.shape[1])] + [0.0])
        _ratio = _ps / max(top(DETS_ALL, POT_RATIO_LABEL), 0.05)
        pot_ok, pot_score = _ratio >= POT_RATIO_OK, round(_ratio, 2)
        if pot_ok and pot_box is None and P["pot"]:
            pot_box = P["pot"][0]["box"]''')
old = '''    P = {k: parts_in_card(detections, k) for k in MAX_PART}'''
assert old in s
s = s.replace(old, old + '''
    global DETS_ALL
    DETS_ALL = detections''')
# my_draw: top-right corner, the 5 best OWLv2 boxes, ranked (every box, not one per label)
i = s.index("def my_draw(")
j = s.index("    return img", i)
s = s[:j] + '''    ranked = sorted(((d["label"], d["score"]) for d in globals().get("DETS_ALL") or []), key=lambda kv: -kv[1])
    W = img.shape[1]
    for k, (lab, sc) in enumerate(ranked[:5]):
        text = f"{k + 1}. {lab} {sc:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        _label(img, text, W - tw - 10, 22 + k * (th + 8), (255, 255, 255))
''' + s[j:]
# (2) micro USB missing: mark the EXISTING OWLv2 box that sits where the port should be (no new box is made)
old = '''        if missing:
            verdict = "usb"'''
assert old in s
s = s.replace(old, old + '''
            if not pictures:
                _sb = side_boxes(DETS_ALL, "charger", set(MAX_PART) | {"socket", "photo", "usfront"},
                                 sides=((USB_UV[0], USB_UV[1]),), vrange=(USB_UV[2], USB_UV[3]), max_w=0.45, min_w=0.0)
                if _sb and _sb[0] is not None:
                    marks = [dict(_sb[0], part="usb place", ok=False, ng="usb")]''')
# (3) ultrasonic front: one box per transducer (existing OWLv2 boxes), each coloured by its own side's state
old = '''            if GRILLE_REF_MODE != "owl":'''
assert old in s
s = s.replace(old, '''            _sb = side_boxes(DETS_ALL, "us_front", {"grille", "cap", "silver"})
            _tx = grille_tex_sides()
            if _sb is not None and _tx is not None and any(_sb):
                _side_ok = [t >= GRILLE_TEX_OK for t in _tx]
                if missing and all(_side_ok):
                    _side_ok[int(np.argmin(_tx))] = False   # the verdict says missing: show the weaker side
                if not missing:
                    _side_ok = [True, True]
                _new = [dict(b, part="grille", ok=ok, ng="grille", score=round(b["score"], 2)) for b, ok in zip(_sb, _side_ok) if b]
                marks = _new + [m for m in marks if all(iou(m["box"], b["box"]) < 0.3 for b in _sb if b)
                                and m.get("part") != "grille"]
            _r = STATE.get("ref_rect")
            if _r is not None:                              # no grille box on the pin header / crystal
                _L = max(_r[1])
                marks = [m for m in marks if m.get("part") != "grille" or
                         max(m["box"][2] - m["box"][0], m["box"][3] - m["box"][1]) >= 0.18 * _L]
''' + old)
old = '''    if not steady(STATE["card_box"]):'''
assert s.count(old) == 1
s = s.replace(old, '''    if kind == "us_front":
        marks = front_marks(marks, verdict == "grille")
        if EYE_MODE != "off":
            verdict, why, marks = eye_check(image, verdict, why, marks)
''' + old)
old = '''def my_filter(image, detections):
    if STATE["card_box"] is None:                     # my_preprocess did not run (should not happen)
        my_preprocess(image)'''
assert old in s, "my_filter start not found"
s = s.replace(old, old + '''
    if STATE.get("rotM") is not None:                 # OWLv2 saw the turned picture: boxes back onto the real one
        detections = unturn_boxes(detections, STATE["rotM"], image.shape)''')
# OWLv2 on the card crop (my_preprocess returns the crop and its offset; the app moves the boxes back)
old = '''    STATE["card_box"], STATE["card_full"] = c["box"], c["full"]
    return image'''
assert old in s, "my_preprocess not found"
s = s.replace(old, '''    STATE["card_box"], STATE["card_full"] = c["box"], c["full"]
    STATE["rotM"] = straighten_matrix(image) if ROT_MODE else None
    if STATE["rotM"] is not None:
        h, w = image.shape[:2]
        return cv2.warpAffine(image, STATE["rotM"], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cb = board_crop_box(image) or card_crop(image)
    if cb is None:
        return image
    x0, y0, x1, y1 = cb
    return image[y0:y1, x0:x1].copy(), x0, y0''')
open(os.path.join(out, "script.py"), "w", encoding="utf-8").write(s)
print("wrote", out, len(s), "chars")
