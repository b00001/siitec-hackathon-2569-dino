"""Replay scripts on OWLv2 boxes already found by validate4.py (out/dets.jsonl), with the pictures here:
    python replay_dets.py DETS.jsonl PICTURE_DIR FOLDER [FOLDER ...]      -> per-card points (0-4) and the mean per card"""
import json, os, sys, types, collections, cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v3"))
from progress import Bar
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_consts import WANT, TYPE, COL
dets = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
pdir, folders = sys.argv[2], sys.argv[3:]
dets = [d for d in dets if d["set"] == "synth" and os.path.exists(os.path.join(pdir, d["name"] + ".jpg"))]
codes = {f: compile(open(os.path.join(f, "script.py"), encoding="utf-8").read(), f, "exec") for f in folders}
pts = {f: collections.defaultdict(list) for f in folders}
bar = Bar("replay", len(dets))
for k, d in enumerate(dets, 1):
    img = cv2.cvtColor(cv2.imread(os.path.join(pdir, d["name"] + ".jpg")), cv2.COLOR_BGR2RGB)
    card = d["name"][:2]; want = WANT[card]
    for f, c in codes.items():
        m = types.ModuleType("script"); m.__dict__["print"] = lambda *x, **kw: None; exec(c, m.__dict__)
        m.my_preprocess(img.copy())
        cm = m.my_control(m.my_filter(img, [dict(x, box=list(x["box"])) for x in d["dets"]]), {})
        pts[f][card].append(2 * ((("LED R 0" in cm) == (want == "OK")) + (COL[want] in cm)))
    bar.step(k)
cards = sorted({d["name"][:2] for d in dets})
print("card   " + "  ".join(f"{os.path.basename(f)[:8]:>8s}" for f in folders))
for c in cards:
    print(f"{c}     " + "  ".join(f"{np.mean(pts[f][c]):8.2f}" for f in folders))
print("MEAN   " + "  ".join(f"{np.mean([np.mean(pts[f][c]) for c in cards]):8.3f}" for f in folders))
