"""Board type from the LAYOUT of OWLv2 boxes: every box's label, place (folded: distance from the board centre along /
across, so any turn of the board gives the same numbers) and size, as fractions of the board frame + the board aspect.
Templates per type from OK boards only. -> regions/layout.json (features per picture)"""
import os, sys, types, json, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "v3"))
import loop
from progress import Bar
m = types.ModuleType("s"); exec(open(os.path.join(HERE, "try", "s_mf30", "script.py"), encoding="utf-8").read(), m.__dict__)
classes, negs = loop.parse_prompts(open(os.path.join(HERE, "try", "s_mf30", "prompts.txt"), encoding="utf-8").read())
LABELS = list(classes)
bank = loop.load_bank()
todo = [(k, v) for k, v in sorted(bank.items()) if k[0] in ("practice", "cap", "real", "synth", "uneven", "holdout")]
out = []
bar = Bar("layout", len(todo))
for i, ((st, name), rec) in enumerate(todo, 1):
    bar.step(i)
    rgb = cv2.cvtColor(cv2.imread(os.path.join(loop.LOOPSET, st, name + ".jpg")), cv2.COLOR_BGR2RGB)
    c = m.find_card(rgb); box = c["box"] or (0, 0, rgb.shape[1], rgb.shape[0])
    rect = m._ref_board_rect(rgb, box)
    if rect is None or max(rect[1]) < 0.30 * max(box[2] - box[0], box[3] - box[1]):
        continue
    feats = []
    for d in loop.app_detections(rec, classes, negs):
        u, v, w = m.board_uv(d["box"], rect, (False, False))
        feats.append((d["label"], round(d["score"], 3), round(abs(u - 0.5), 3), round(abs(v - 0.5), 3), round(w, 3)))
    out.append({"set": st, "name": name, "card": rec["card"], "asp": max(rect[1]) / max(1, min(rect[1])), "boxes": feats})
json.dump({"labels": LABELS, "rows": out}, open(os.path.join(HERE, "regions", "layout.json"), "w"))
print(len(out))
