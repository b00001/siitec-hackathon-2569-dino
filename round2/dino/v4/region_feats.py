"""Raw cell numbers (best 180-degree turn against the IR reference) of IR pictures -> regions/ir_feats.npz"""
import os, sys, types, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "v3"))
import loop
from progress import Bar
m = types.ModuleType("s"); exec(open(os.path.join(HERE, "try", "s_u14", "script.py"), encoding="utf-8").read(), m.__dict__)
mu, sp = (np.array(m.REFS["ir"][k], np.float32) for k in ("mean", "spread"))
items = [(st, f[:-4], os.path.join(loop.LOOPSET, st, f)) for st in ("practice", "real", "synth", "uneven", "holdout")
         for f in sorted(os.listdir(os.path.join(loop.LOOPSET, st))) if f[:2] in ("03", "08", "13", "20")]
out = {"set": [], "card": [], "f": []}
bar = Bar("irfeats", len(items))
for k, (st, name, p) in enumerate(items, 1):
    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB); c = m.find_card(rgb)
    r = m._ref_board_rect(rgb, c["box"] or (0, 0, rgb.shape[1], rgb.shape[0])); bar.step(k)
    if r is None: continue
    fs = [m._ref_features(cv2.resize(m._ref_warp(rgb, r, f), m.REF_SIZE, interpolation=cv2.INTER_AREA)) for f in (False, True)]
    f = min(fs, key=lambda f: float((np.abs(f - mu) / sp).mean()))
    out["set"].append(st); out["card"].append(name[:2]); out["f"].append(f)
np.savez(os.path.join(HERE, "regions", "ir_feats.npz"), **{k: np.array(v) for k, v in out.items()})
