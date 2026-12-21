"""Reference number sets from OK boards (colour-free).

Every board is aligned to a standard frame (align.py: rotated straight, long side across, same size), split into a
GX x GY grid, and each cell gets 3 numbers that do not depend on the lamp colour:
  lum  - brightness of the cell relative to the whole board (z-score of the brightest channel)
  edge - share of edge pixels (Canny on the normalised board)
  grad - mean gradient strength (normalised)
Per board TYPE (never per card number) the OK boards give a mean and a spread per cell -> refs.json.
A test board is compared cell by cell: |value - mean| / spread. 180-degree turns: the closer orientation is used.

    python refs.py build      (OK boards of the loop set: practice + real + lamp scenes)
    python refs.py eval       (how far OK and NG boards are from the reference, per type and per part region)
"""
import json, os, sys, types
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "v3"))
import align

GX, GY = 16, 8
SIZE = (320, 160)
TYPE = {**{c: "us_front" for c in ["05", "06", "07", "10", "12", "14", "16", "18"]}, "01": "us_back", "02": "us_back",
        **{c: "ir" for c in ["03", "08", "13", "20"]}, **{c: "charger" for c in ["04", "09", "11", "15", "17", "19"]}}
OK_CARDS = {"02", "04", "05", "08", "11", "13", "14", "16"}


def features(canon):
    g = canon.max(2).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-3)                      # colour / exposure free
    g8 = np.clip(g * 40 + 128, 0, 255).astype(np.uint8)
    e = cv2.Canny(cv2.GaussianBlur(g8, (0, 0), 1.0), 40, 110) > 0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    H, W = g.shape
    f = np.zeros((3, GY, GX), np.float32)
    for j in range(GY):
        for i in range(GX):
            sl = (slice(j * H // GY, (j + 1) * H // GY), slice(i * W // GX, (i + 1) * W // GX))
            f[0, j, i] = g[sl].mean(); f[1, j, i] = e[sl].mean(); f[2, j, i] = mag[sl].mean()
    return f


def board_features(rgb, box):
    r = align.board_rect(rgb, box)
    if r is None:
        return None, None
    out = []
    for flip in (False, True):
        c = cv2.resize(align.warp(rgb, r, flip), SIZE, interpolation=cv2.INTER_AREA)
        out.append(features(c))
    asp = max(r[1]) / max(1.0, min(r[1]))
    return out, asp


def card_box(rgb):
    m = types.ModuleType("s"); exec(open(os.path.join(HERE, "..", "v3", "base_r2", "script.py"), encoding="utf-8").read(), m.__dict__)
    c = m.find_card(rgb)
    return None if c["full"] else c["box"]


def pictures():
    import loop
    for st in ("practice", "real", "synth"):
        d = os.path.join(loop.LOOPSET, st)
        for f in sorted(os.listdir(d)):
            if f.endswith(".jpg"):
                yield st, f[:-4], os.path.join(d, f)


def build():
    _m = types.ModuleType("s"); exec(open(os.path.join(HERE, "..", "v3", "base_r2", "script.py"), encoding="utf-8").read(), _m.__dict__)
    per = {t: [] for t in set(TYPE.values())}
    asp = {t: [] for t in per}
    for st, name, path in pictures():
        if name[:2] not in OK_CARDS:
            continue
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        c = _m.find_card(rgb)
        fs, a = board_features(rgb, None if c["full"] else c["box"])
        if fs is None:
            continue
        t = TYPE[name[:2]]
        per[t].append(fs); asp[t].append(a)
    refs = {}
    for t, lst in per.items():
        mean = np.mean([fs[0] for fs in lst[:1]], axis=0)       # seed with the first board, then align the rest
        for _ in range(3):
            pick = [min(fs, key=lambda f: np.abs(f - mean).mean()) for fs in lst]
            mean = np.median(pick, axis=0)
        spread = np.percentile(np.abs(np.array(pick) - mean), 80, axis=0) + 0.05
        refs[t] = {"n": len(lst), "aspect": [float(np.percentile(asp[t], 10)), float(np.median(asp[t])), float(np.percentile(asp[t], 90))],
                   "mean": np.round(mean, 3).tolist(), "spread": np.round(spread, 3).tolist()}
        print(f"{t:9s} OK boards {len(lst):4d}  aspect p10/median/p90 {refs[t]['aspect'][0]:.2f}/{refs[t]['aspect'][1]:.2f}/{refs[t]['aspect'][2]:.2f}")
    json.dump(refs, open(os.path.join(HERE, "refs.json"), "w"))
    print("saved refs.json:", sum(np.size(r["mean"]) * 2 for r in refs.values()), "numbers")


if __name__ == "__main__":
    build() if sys.argv[1:] == ["build"] else None


def eval_refs(limit_synth=300):
    refs = json.load(open(os.path.join(HERE, "refs.json")))
    R = {t: (np.array(v["mean"]), np.array(v["spread"])) for t, v in refs.items()}
    _m = types.ModuleType("s"); exec(open(os.path.join(HERE, "..", "v3", "base_r2", "script.py"), encoding="utf-8").read(), _m.__dict__)
    rows, n_syn = [], 0
    for st, name, path in pictures():
        if st == "synth":
            n_syn += 1
            if n_syn > limit_synth:
                continue
        rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        c = _m.find_card(rgb)
        fs, asp = board_features(rgb, None if c["full"] else c["box"])
        if fs is None:
            continue
        d = {}
        for t, (mu, sp) in R.items():
            z = [np.abs(f - mu) / sp for f in fs]
            d[t] = min(z, key=lambda zz: zz.mean())
        best = min(d, key=lambda t: d[t].mean())
        zt = d[TYPE[name[:2]]]                                   # deviation map against the RIGHT type
        zz = zt.mean(0)                                          # GY x GX
        blk = cv2.blur(zz.astype(np.float32), (3, 3))            # 3x3-cell regions
        rows.append({"set": st, "card": name[:2], "type": TYPE[name[:2]], "pred": best, "dev": float(blk.max()),
                     "ok": name[:2] in OK_CARDS})
    for st in ("practice", "real", "synth"):
        rs = [r for r in rows if r["set"] == st]
        if not rs:
            continue
        acc = np.mean([r["pred"] == r["type"] for r in rs])
        print(f"{st:8s} board type by nearest reference: {100 * acc:.0f}%  (n={len(rs)})")
        for t in ("us_front", "us_back", "ir", "charger"):
            ok = [r["dev"] for r in rs if r["type"] == t and r["ok"]]; ng = [r["dev"] for r in rs if r["type"] == t and not r["ok"]]
            if ok and ng:
                auc = np.mean([(b > a) + 0.5 * (a == b) for a in ok for b in ng])
                print(f"    {t:9s} OK vs NG by biggest region deviation: AUC {auc:.2f}  (OK med {np.median(ok):.2f}, NG med {np.median(ng):.2f}, n {len(ok)}/{len(ng)})")


if __name__ == "__main__" and sys.argv[1:] == ["eval"]:
    eval_refs()
