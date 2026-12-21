"""Search a small rectangle of cells (inside the area where the part physically sits) whose mean deviation separates
OK boards from boards with that part missing. Fit on practice+real+synth, check on holdout+uneven."""
import numpy as np, itertools
d = np.load("regions/maps.npz"); S, C = d["set"], d["card"]
NOTURN = True
fit = np.isin(S, ["practice", "real", "synth"]); test = np.isin(S, ["holdout", "uneven"])
def auc(o, n):
    o = np.sort(o); return float(np.mean([(np.searchsorted(o, x, 'left') + np.searchsorted(o, x, 'right')) / 2 / len(o) for x in n]))
def val(Z, r):
    x0, y0, x1, y1 = r
    a = Z[:, y0:y1, x0:x1].mean((1, 2)); b = Z[:, 8 - y1:8 - y0, 16 - x1:16 - x0].mean((1, 2))
    return a if NOTURN else np.minimum(a, b)
for name, t, ok, ng, area in [("USB", "charger", ["04", "11"], ["09", "15", "17", "19"], (0, 0, 5, 8)),
                              ("IR LED", "ir", ["08", "13"], ["03"], (10, 2, 16, 8))]:
    for ch, chn in [((0, 1, 2), "all"), ((0,), "lum"), ((1,), "edge"), ((2,), "grad")]:
        Z = d[t][:, list(ch)].mean(1)
        best = []
        ax0, ay0, ax1, ay1 = area
        for x0, x1 in itertools.combinations(range(ax0, ax1 + 1), 2):
            for y0, y1 in itertools.combinations(range(ay0, ay1 + 1), 2):
                if (x1 - x0) * (y1 - y0) > 12: continue
                v = val(Z, (x0, y0, x1, y1))
                f = auc(v[fit & np.isin(C, ok)], v[fit & np.isin(C, ng)])
                best.append((f, (x0, y0, x1, y1), v))
        best.sort(key=lambda b: -b[0])
        for f, r, v in best[:3]:
            o, n = v[test & np.isin(C, ok)], v[test & np.isin(C, ng)]
            ofit = v[fit & np.isin(C, ok)]
            print(f"{name:6s} {chn:4s} region {r}  fit AUC {f:.3f}  test AUC {auc(o, n):.3f} (n {len(o)}/{len(n)})  OK fit p95 {np.percentile(ofit,95):.2f} max {ofit.max():.2f}  NG test med {np.median(n):.2f}")
