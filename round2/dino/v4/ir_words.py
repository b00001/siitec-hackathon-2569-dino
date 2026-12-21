"""IR boards: for every OWLv2 wording in the bank, the best box at the black-LED end / trimpot place (fractions of the
board frame, pose from the IR reference). -> regions/ir_words.json"""
import os, sys, types, json, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "v3"))
import loop
from progress import Bar
m = types.ModuleType("s"); exec(open(os.path.join(HERE, "try", "s_t15", "script.py"), encoding="utf-8").read(), m.__dict__)
bank = loop.load_bank()
todo = [(k, v) for k, v in sorted(bank.items()) if v["card"] in ("03", "08", "13", "20") and k[0] in ("practice", "cap", "real", "synth", "uneven", "holdout")]
out = []
bar = Bar("irwords", len(todo))
for i, ((st, name), rec) in enumerate(todo, 1):
    bar.step(i)
    rgb = cv2.cvtColor(cv2.imread(os.path.join(loop.LOOPSET, st, name + ".jpg")), cv2.COLOR_BGR2RGB)
    c = m.find_card(rgb); m.STATE["card_box"] = c["box"]
    rt, mg, maps = m.ref_match(rgb)
    if not maps: continue
    rect, pose = m.STATE["ref_rect"], m.STATE["ref_flip"]["ir"]
    f = m.STATE["ref_feats"]["ir"]
    boxes = {w: [(b[0], *m.board_uv(b[1:], rect, pose)) for b in L] for w, L in rec["dets"].items()}
    out.append({"set": st, "name": name, "card": rec["card"], "boxes": boxes, "lum": f[0].tolist()})
json.dump(out, open(os.path.join(HERE, "regions", "ir_words.json"), "w"))
print(len(out))
