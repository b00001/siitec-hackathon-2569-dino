"""Where OWLv2's part boxes sit as fractions of the turned-straight board (u along, v across), per board type.
OK boards give the true place of each part; NG boards show where the wrong boxes land. -> regions/part_pos.npz"""
import os, sys, types, json, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "v3"))
import loop
from progress import Bar
m = types.ModuleType("s"); exec(open(os.path.join(HERE, "try", "pos_probe", "script.py"), encoding="utf-8").read(), m.__dict__)
classes, negs = loop.parse_prompts(open(os.path.join(HERE, "try", "pos_probe", "prompts.txt"), encoding="utf-8").read())
bank = loop.load_bank()
todo = [(k, v) for k, v in sorted(bank.items()) if k[0] in ("practice", "real", "synth", "holdout")]
rows = []
bar = Bar("partpos", len(todo))
for i, ((st, name), rec) in enumerate(todo, 1):
    bar.step(i)
    rgb = cv2.cvtColor(cv2.imread(os.path.join(loop.LOOPSET, st, name + ".jpg")), cv2.COLOR_BGR2RGB)
    c = m.find_card(rgb); m.STATE["card_box"] = c["box"]
    rt, mg, maps = m.ref_match(rgb)
    if not maps:
        continue
    t = loop.TYPE[rec["card"]]; rect, flip = m.STATE["ref_rect"], m.STATE["ref_flip"][t]
    for d in loop.app_detections(rec, classes, negs):
        u, v, w = m.board_uv(d["box"], rect, flip)
        rows.append((st, rec["card"], t, d["label"], d["score"], u, v, w, name, rt))
json.dump(rows, open(os.path.join(HERE, "regions", "part_pos.json"), "w"))
print("rows", len(rows))
