"""README picture: the final script (dino/final) on cached OWLv2 boxes, drawn with its own my_draw.

    python make_examples.py OUT.jpg

Real photos come from dino/real/, coloured-light scenes are made again from their scene number (synth.py is
deterministic per --seed and k). Only pictures the final script gets fully right are picked: one per board type and
light, so the grid shows what the app showed on site."""
import json, os, sys, types
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DINO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(DINO, "v3")); sys.path.insert(0, os.path.join(DINO, "synth"))
import loop, synth
from validate_consts import WANT, TYPE, COL

FINAL = os.path.join(DINO, "final")
classes, negs = loop.parse_prompts(open(os.path.join(FINAL, "prompts.txt"), encoding="utf-8").read())
code = compile(open(os.path.join(FINAL, "script.py"), encoding="utf-8").read(), "script.py", "exec")
bank = loop.load_bank()
cards = synth.load_cards(os.path.join(DINO, "synth", "cards"))


def picture(st, name):
    if st == "real":
        p = os.path.join(DINO, "real", name + ".jpg")
        return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) if os.path.exists(p) else None
    if st in ("synth", "holdout"):
        img, _, meta = synth.scene(int(name.split("_s")[1]), 2569, cards)
        return img if meta["card"] == name[:2] else None
    return None


def run(rgb, rec):
    m = types.ModuleType("script"); m.__dict__["print"] = lambda *a, **k: None
    exec(code, m.__dict__)
    m.my_preprocess(rgb.copy())
    found = m.my_filter(rgb, [dict(d, box=list(d["box"])) for d in loop.app_detections(rec, classes, negs)])
    cmds = m.my_control(found, {}) or []
    return m.my_draw(rgb, found, {}), cmds


# (set, board type, OK or NG) slots to fill, in grid order
SLOTS = [("real", "us_front", "NG"), ("synth", "us_front", "OK"), ("real", "us_back", "NG"), ("synth", "us_back", "OK"),
         ("synth", "ir", "NG"), ("real", "ir", "OK"), ("synth", "charger", "NG"), ("real", "charger", "OK")]
picked, used = {}, set()
rng = np.random.default_rng(13)
recs = [r for r in bank.values() if r["set"] in ("real", "synth")
        and max([d[0] for d in r["dets"].get("a human face", [])] + [0.0]) < loop.FACE_SKIP
        and max([d[0] for d in r["dets"].get("a human hand", [])] + [0.0]) < 0.25]
rng.shuffle(recs)
lights_seen = set()
for r in recs:
    want = WANT[r["card"]]; slot = (r["set"], TYPE[r["card"]], "OK" if want == "OK" else "NG")
    if slot not in SLOTS or slot in picked or r["card"] in used:
        continue
    rgb = picture(r["set"], r["name"])
    if rgb is None:
        continue
    if r["set"] == "synth":                       # one picture per light colour where possible
        meta = synth.scene(int(r["name"].split("_s")[1]), 2569, cards)[2]
        if meta.get("light") in lights_seen or meta.get("light") == "none":
            continue
    drawn, cmds = run(rgb, r)
    if ("LED R 0" in cmds) != (want == "OK") or COL[want] not in cmds:
        continue
    if r["set"] == "synth":
        lights_seen.add(meta.get("light"))
        if len(lights_seen) == 3:
            lights_seen.clear()
    picked[slot] = cv2.resize(drawn, (640, 480)); used.add(r["card"])
    print(slot, r["name"], cmds, flush=True)
    if len(picked) == len(SLOTS):
        break

tiles = [picked.get(s, np.zeros((480, 640, 3), np.uint8)) for s in SLOTS]
grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4)])
cv2.imwrite(sys.argv[1], cv2.cvtColor(cv2.resize(grid, (1600, 600)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("missing:", [s for s in SLOTS if s not in picked])
