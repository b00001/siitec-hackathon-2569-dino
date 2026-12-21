"""Deviation maps (per cell) of every charger / IR picture against its own type's reference, computed exactly as the
script does at run time (find_card -> ref_match). Saves regions/maps.npz. Card numbers are used only as labels here."""
import os, sys, types, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v3"))
import loop
from progress import Bar
m = types.ModuleType("s")
exec(open(os.path.join(HERE, "try", "s_er12", "script.py"), encoding="utf-8").read(), m.__dict__)
want = {"all": [f"{i:02d}" for i in range(1, 21)]}
items = []
for st in ("practice", "cap", "real", "synth", "uneven", "holdout"):
    d = os.path.join(loop.LOOPSET, st)
    for f in sorted(os.listdir(d)):
        if f.endswith(".jpg") and any(f[:2] in v for v in want.values()):
            items.append((st, f[:-4], os.path.join(d, f)))
out = {"set": [], "name": [], "card": [], "charger": [], "ir": [], "us_back": [], "us_front": [], "rt": []}
bar = Bar("maps", len(items))
for k, (st, name, p) in enumerate(items, 1):
    rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    c = m.find_card(rgb)
    m.STATE["card_box"] = c["box"]
    rt, mg, maps = m.ref_match(rgb)
    bar.step(k)
    if not maps:
        continue
    out["set"].append(st); out["name"].append(name); out["card"].append(name[:2]); out["rt"].append(rt or "")
    [out[t].append(maps[t]) for t in ("charger", "ir", "us_back", "us_front")]

np.savez(os.path.join(HERE, "regions", "maps_all.npz"), **{k: np.array(v) for k, v in out.items()})
print("saved", len(out["set"]))
