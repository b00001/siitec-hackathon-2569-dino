"""US front: fine-texture energy inside the two transducers on the turned-straight board (no OWLv2 boxes, no colour).
-> regions/grille_tex.npz : per picture the texture of the left and right transducer for several centre/radius guesses"""
import os, sys, types, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "v3"))
import loop
from progress import Bar
m = types.ModuleType("s"); exec(open(os.path.join(HERE, "try", "s_er12", "script.py"), encoding="utf-8").read(), m.__dict__)
FRONT = ["05", "06", "07", "10", "12", "14", "16", "18"]
items = [(st, f[:-4]) for st in ("practice", "cap", "real", "synth", "uneven", "holdout")
         for f in sorted(os.listdir(os.path.join(loop.LOOPSET, st))) if f[:2] in FRONT and f.endswith(".jpg")]
CU = [0.22, 0.25, 0.28]; CV = [0.55, 0.62, 0.70]; RR = [0.07, 0.09, 0.11]
out = {"set": [], "card": [], "tex": [], "canon": []}
bar = Bar("gtex", len(items))
for k, (st, name) in enumerate(items, 1):
    bar.step(k)
    rgb = cv2.cvtColor(cv2.imread(os.path.join(loop.LOOPSET, st, name + ".jpg")), cv2.COLOR_BGR2RGB)
    c = m.find_card(rgb); m.STATE["card_box"] = c["box"]
    rt, mg, maps = m.ref_match(rgb)
    if not maps: continue
    flip, turn = m.STATE["ref_flip"]["us_front"]
    can = cv2.resize(m._ref_warp(rgb, m.STATE["ref_rect"], flip, turn), (320, 160), interpolation=cv2.INTER_AREA)
    g = can.max(2).astype(np.float32); g = (g - g.mean()) / (g.std() + 1e-3)
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 0.7), cv2.CV_32F))
    base = float(lap.mean()) + 1e-3
    yy, xx = np.mgrid[0:160, 0:320]
    t = np.zeros((len(CU), len(CV), len(RR), 2), np.float32)
    for a, cu in enumerate(CU):
        for b, cv_ in enumerate(CV):
            for r_, rr in enumerate(RR):
                for s, u in enumerate((cu, 1 - cu)):
                    msk = (xx - u * 320) ** 2 + ((yy - cv_ * 160) * 2) ** 2 <= (rr * 320) ** 2   # y squashed x2 in 320x160
                    t[a, b, r_, s] = lap[msk].mean() / base
    out["set"].append(st); out["card"].append(name[:2]); out["tex"].append(t)
    out["canon"].append(cv2.resize(can, (160, 80)))
np.savez(os.path.join(HERE, "regions", "grille_tex.npz"), **{k: np.array(v) for k, v in out.items()})
