"""v3 loop, CPU part (this PC): replay a script.py + prompts.txt on the loop set from the cached OWLv2 bank and score
the lights against the answer key (the card number in the file name: used ONLY here to score, never by script.py).

    python loop.py score FOLDER [--holdout] [--report FILE.md]     FOLDER holds script.py + prompts.txt
    python loop.py missing FOLDER                                   wordings in FOLDER/prompts.txt not in the bank yet

Score: practice must be 20/20 (else the try is rejected). Main number = mean points per card (0-4), averaged per card
first (so every card counts the same) over real photos and lamp scenes: 0.5 * real + 0.5 * lamp.
"""
import argparse, collections, glob, json, os, re, sys, types
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOOPSET = r"C:\Users\zcban\AppData\Local\Temp\claude\s\637100773228\scratchpad\loopset"
BANK = os.path.join(HERE, "runs", "bank")
DETECT_MIN, MAX_DETECTIONS, PER_CLASS = 0.05, 50, 20          # siitec_app / siitec_io values
WANT = {**{c: "OK" for c in ["02", "04", "05", "08", "11", "13", "14", "16"]},
        **{c: "grille" for c in ["06", "07", "10", "12", "18"]}, "01": "ic", "03": "pot_ir", "20": "pot_ir",
        **{c: "usb" for c in ["09", "15", "17", "19"]}}
TYPE = {**{c: "us_front" for c in ["05", "06", "07", "10", "12", "14", "16", "18"]}, "01": "us_back", "02": "us_back",
        **{c: "ir" for c in ["03", "08", "13", "20"]}, **{c: "charger" for c in ["04", "09", "11", "15", "17", "19"]}}
COL = {"OK": "RGB 0 255 0", "grille": "RGB 255 0 0", "ic": "RGB 0 0 255", "pot_ir": "RGB 255 255 0", "usb": "RGB 255 0 255"}


def parse_prompts(text):
    """{label: [wording, ...]} and negatives, like siitec_app.parse_prompts."""
    classes, negs, cur = {}, [], None
    for raw in text.split("\n"):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"\[\s*([A-Za-z0-9_][A-Za-z0-9_ -]*?)\s*\]", line)
        if m:
            cur = m.group(1); classes.setdefault(cur, []); continue
        if line.startswith("-"):
            negs.append(line[1:].strip()); continue
        classes.setdefault(cur if cur is not None else line, []).append(line)
    return {k: v for k, v in classes.items() if v}, negs


def load_bank():
    bank = {}
    tag = os.environ.get("LOOP_BANK", "")          # "K" = OWLv2 on the card crop (bankK_*), else the full-frame banks
    files = glob.glob(os.path.join(BANK, f"bank{tag}_*.jsonl")) if tag else \
        [f for f in glob.glob(os.path.join(BANK, "*.jsonl")) if not os.path.basename(f).startswith(("bankK_", "bankR_", "bankB_"))]
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            bank.setdefault((r["set"], r["name"]), {"set": r["set"], "name": r["name"], "card": r["card"], "dets": {}})
            bank[(r["set"], r["name"])]["dets"].update(r["dets"])
    return bank


def nms(boxes, thr=0.3):
    boxes = sorted(boxes, key=lambda b: -b[0]); keep = []
    for b in boxes:
        ok = True
        for k in keep:
            w = min(b[3], k[3]) - max(b[1], k[1]); h = min(b[4], k[4]) - max(b[2], k[2])
            if w > 0 and h > 0:
                i = w * h; u = (b[3] - b[1]) * (b[4] - b[2]) + (k[3] - k[1]) * (k[4] - k[2]) - i
                if i / max(u, 1e-6) > thr:
                    ok = False; break
        if ok:
            keep.append(b)
    return keep


def _iou(a, b):
    w = min(a[3], b[3]) - max(a[1], b[1]); h = min(a[4], b[4]) - max(a[2], b[2])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / max((a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - i, 1e-6)


def app_detections(rec, classes, negs=()):
    """What owl.find would give for these labels (each label: best wording per spot, NMS 0.3, top 20; then the
    50 best overall). Negatives ("- wording"): a spot where a negative wording scores higher is dropped; OWLv2 gives
    every wording the same boxes per spot, so "same spot" = a negative box overlapping >= 0.7."""
    neg_boxes = [b for w in negs for b in rec["dets"].get(w, [])]
    out = []
    for label, words in classes.items():
        boxes = [b for w in words for b in rec["dets"].get(w, [])]
        if neg_boxes:
            boxes = [b for b in boxes if not any(n[0] > b[0] and _iou(b, n) >= 0.7 for n in neg_boxes)]
        for s, x1, y1, x2, y2 in nms(boxes)[:PER_CLASS]:
            if s > DETECT_MIN:
                out.append({"label": label, "score": s, "box": [x1, y1, x2, y2]})
    out.sort(key=lambda d: -d["score"])
    return out[:MAX_DETECTIONS]


FACE_SKIP = 0.30      # captures where OWLv2 sees "a human face" this strongly are left out (never scored, never shown)


def run_script(folder, bank, sets, show=0):
    classes, negs = parse_prompts(open(os.path.join(folder, "prompts.txt"), encoding="utf-8").read())
    have = {w for r in bank.values() for w in r["dets"]}
    missing = sorted(({w for ws in classes.values() for w in ws} | set(negs)) - have)
    code = compile(open(os.path.join(folder, "script.py"), encoding="utf-8").read(), "script.py", "exec")
    res = []
    from progress import Bar
    todo = [(k, v) for k, v in sorted(bank.items()) if k[0] in sets and
            max([d[0] for d in v["dets"].get("a human face", [])] + [0.0]) < FACE_SKIP]   # no pictures of people
    bar = Bar("score " + os.path.basename(os.path.normpath(folder)), len(todo), every=0.1, stream=sys.stderr)
    for n_done, ((st, name), rec) in enumerate(todo, 1):
        bar.step(n_done)
        rgb = cv2.cvtColor(cv2.imread(os.path.join(LOOPSET, st, name + ".jpg")), cv2.COLOR_BGR2RGB)
        m = types.ModuleType("script"); m.__dict__["print"] = lambda *a, **k: None
        try:
            exec(code, m.__dict__)
            seen = m.my_preprocess(rgb.copy())
            if not os.environ.get("LOOP_BANK") and (isinstance(seen, tuple) or (hasattr(seen, "shape") and seen.shape != rgb.shape)):
                raise RuntimeError("my_preprocess must return the picture unchanged in size (the bank is full frames)")
            found = m.my_filter(rgb, [dict(d, box=list(d["box"])) for d in app_detections(rec, classes, negs)])
            cmds = m.my_control(found, {}) or []
            err = None
        except Exception as e:
            cmds, err = [], f"{type(e).__name__}: {e}"
        card = rec["card"]; want = WANT[card]
        red = ("LED R 0" in cmds) == (want == "OK") and any(c.startswith("LED R") for c in cmds)
        rgbok = COL[want] in cmds
        st_ = getattr(m, "STATE", {}) if not err else {}
        res.append({"set": st, "name": name, "card": card, "want": want, "red": red, "rgb": rgbok,
                    "kind": st_.get("kind"), "verdict": st_.get("verdict"), "why": st_.get("why"), "err": err})
    return res, missing


def summarize(res):
    by = collections.defaultdict(list)
    for r in res:
        by[(r["set"], r["card"])].append(2 * (r["red"] + r["rgb"]))
    sets = sorted({r["set"] for r in res})
    out = {}
    for st in sets:
        cards = {c: np.mean(v) for (s, c), v in by.items() if s == st}
        out[st] = {"cards": cards, "mean": float(np.mean(list(cards.values()))) if cards else 0.0,
                   "pictures_right": sum(r["red"] and r["rgb"] for r in res if r["set"] == st),
                   "n": sum(r["set"] == st for r in res)}
    return out


def report(res, summ, folder):
    L = [f"# Loop report: {folder}", ""]
    for st, s in summ.items():
        L.append(f"- {st}: mean {s['mean']:.2f}/4 per card, pictures fully right {s['pictures_right']}/{s['n']}")
    main = 0.5 * summ.get("real", {"mean": 0})["mean"] + 0.5 * summ.get("synth", {"mean": 0})["mean"]
    L += ["", f"MAIN SCORE (0.5 real + 0.5 lamp) = {main:.3f}"]
    if "uneven" in summ:
        mu = (summ["real"]["mean"] + summ["synth"]["mean"] + summ["uneven"]["mean"]) / 3
        L += [f"MAIN_U (real + lamp + uneven light) / 3 = {mu:.3f}"]
    L += [""]
    L.append("| card | want | practice | real cam | real | lamp | uneven | most common wrong decisions (board type -> verdict) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in sorted(WANT):
        f = lambda st: f"{summ[st]['cards'][c]:.2f}" if st in summ and c in summ[st]["cards"] else "-"
        wrong = collections.Counter(f"{r['kind']}->{r['verdict']}" for r in res if r["card"] == c and not (r["red"] and r["rgb"]))
        L.append(f"| {c} | {TYPE[c]} {WANT[c]} | {f('practice')} | {f('cap')} | {f('real')} | {f('synth')} | {f('uneven')} | "
                 + ", ".join(f"{k} x{v}" for k, v in wrong.most_common(3)) + " |")
    errs = [r for r in res if r["err"]]
    if errs:
        L += ["", f"ERRORS in {len(errs)} pictures, e.g. {errs[0]['name']}: {errs[0]['err']}"]
    L += ["", "Wrong examples (set name: board type -> verdict | why):"]
    seen = collections.Counter()
    for r in res:
        if not (r["red"] and r["rgb"]) and seen[(r["set"], r["card"])] < 3:
            seen[(r["set"], r["card"])] += 1
            L.append(f"- {r['set']} {r['name']} (want {TYPE[r['card']]} {r['want']}): {r['kind']} -> {r['verdict']} | {r['why']}")
    return "\n".join(L), main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "missing"])
    ap.add_argument("folder")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    bank = load_bank()
    if a.cmd == "missing":
        classes, _ = parse_prompts(open(os.path.join(a.folder, "prompts.txt"), encoding="utf-8").read())
        have = {w for r in bank.values() for w in r["dets"]}
        print(json.dumps(sorted({w for ws in classes.values() for w in ws} - have), ensure_ascii=False))
        return
    sets = ("practice", "holdout") if a.holdout else ("practice", "cap", "real", "synth", "uneven")
    res, missing = run_script(a.folder, bank, sets)
    if missing:
        print("NOT IN BANK (run bank.py for these first):", missing)
    summ = summarize(res)
    text, main = report(res, summ, a.folder)
    prac = summ.get("practice", {"pictures_right": 0, "n": 20})
    ok = prac["pictures_right"] == prac["n"] == 20
    text += f"\n\nPRACTICE 20/20: {'yes' if ok else 'NO - rejected'}\n"
    if a.report:
        open(a.report, "w", encoding="utf-8").write(text)
    head = [l for l in text.splitlines() if l.startswith("- ") and "/4 per card" in l]
    mu = None
    if "uneven" in summ and "real" in summ:
        mu = (summ["real"]["mean"] + summ["synth"]["mean"] + summ["uneven"]["mean"]) / 3
    yl = {k: 100.0 * summ[k]["pictures_right"] / max(1, summ[k]["n"]) for k in ("cap", "real", "synth", "uneven") if k in summ}
    pool = [k for k in ("cap", "real", "synth", "uneven") if k in summ]
    yall = 100.0 * sum(summ[k]["pictures_right"] for k in pool) / max(1, sum(summ[k]["n"] for k in pool))
    ytxt = "YIELD " + "  ".join(f"{ {'cap': 'realcam', 'synth': 'lamp'}.get(k, k)} {v:.1f}%" for k, v in yl.items()) + f"  ALL {yall:.1f}%"
    print("\n".join(head)); print(ytxt); print(f"MAIN {main:.3f}" + (f"  MAIN_U {mu:.3f}" if mu is not None else "") + f"  practice20 {'yes' if ok else 'NO'}")
    json.dump({"yield": yl, "yield_all": yall, "main": main, "main_u": mu, "practice_ok": ok, "summary": {k: {"mean": v["mean"], "right": v["pictures_right"], "n": v["n"]}
               for k, v in summ.items()}}, open(os.path.join(a.folder, "score.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
