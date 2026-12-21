"""On F1: run a prompts.txt + script.py exactly as the round-2 app does (my_preprocess -> owl.find with
DETECT_MIN / MAX_DETECTIONS -> my_filter -> my_control) over the stored pictures, and score the lights.

    python validate.py [--synth-limit N]
pictures:  round2-data\\synth (8000 lamp scenes, meta.jsonl)  +  round2-data\\real (index.csv)
out/dets.jsonl     every picture's OWLv2 boxes (for offline tuning without a GPU)
out/results.jsonl  per picture: board type found, decision, lights, right/wrong
out/summary.txt    by set / light / strength / board type / card
out/sheet_wrong.jpg  some wrong pictures with the decision written on them
"""
import argparse, collections, csv, json, os, time, types
import cv2
import numpy as np

DATA = r"C:\Users\siitec\siitec\round2-data"
SYNTH = os.path.join(DATA, "synth")
WANT = {**{c: "OK" for c in ["02", "04", "05", "08", "11", "13", "14", "16"]},
        **{c: "grille" for c in ["06", "07", "10", "12", "18"]}, "01": "ic", "03": "pot_ir", "20": "pot_ir",
        **{c: "usb" for c in ["09", "15", "17", "19"]}}
TYPE = {**{c: "us_front" for c in ["05", "06", "07", "10", "12", "14", "16", "18"]}, "01": "us_back", "02": "us_back",
        **{c: "ir" for c in ["03", "08", "13", "20"]}, **{c: "charger" for c in ["04", "09", "11", "15", "17", "19"]}}
COL = {"OK": "RGB 0 255 0", "grille": "RGB 255 0 0", "ic": "RGB 0 0 255", "pot_ir": "RGB 255 255 0", "usb": "RGB 255 0 255"}


def items(limit, practice=None, only_practice=False, exclude=(), offset=0, no_real=False):
    out = []
    if practice:
        for f in sorted(os.listdir(practice)):
            if f.endswith(".jpg"):
                out.append({"set": "practice", "name": f[:-4], "card": f[:2], "path": os.path.join(practice, f),
                            "light": "none", "strength": 0, "kind": "card"})
        if only_practice:
            return out
    for l in open(os.path.join(SYNTH, "meta.jsonl"), encoding="utf-8"):
        m = json.loads(l)
        out.append({"set": "synth", "name": m["name"], "card": m["card"], "path": os.path.join(SYNTH, m["name"] + ".jpg"),
                    "light": m["light"], "strength": m["strength"], "kind": "card"})
    out = sorted((d for d in out if d["name"] not in exclude), key=lambda d: d["name"][3:])
    out = [d for d in out if d["set"] != "synth"] + [d for d in out if d["set"] == "synth"][offset:offset + limit if limit else None]
    if no_real:
        return out
    if not os.path.exists(os.path.join(DATA, "real", "index.csv")):
        return out
    for r in csv.DictReader(open(os.path.join(DATA, "real", "index.csv"), encoding="utf-8")):
        if r["name"][:2] in WANT and r.get("kind") != "face":
            out.append({"set": "real", "name": os.path.splitext(r["file"])[0], "card": r["name"][:2],
                        "path": os.path.join(DATA, "real", r["file"]), "light": "real", "strength": -1, "kind": r["kind"]})
    return out


def bucket(s):
    return "real" if s < 0 else "none" if s == 0 else "<1.5" if s < 1.5 else "1.5-4" if s < 4 else "4-8" if s < 8 else "8+"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth-limit", type=int, default=0)
    ap.add_argument("--practice", default=None, help="folder of the 20 practice pictures")
    ap.add_argument("--only-practice", action="store_true")
    ap.add_argument("--exclude", default=None, help="file of synth names not to use (pictures used for tuning)")
    ap.add_argument("--synth-offset", type=int, default=0)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--synth-dir", default=None, help="folder of synth scenes + meta.jsonl (default round2-data\\synth)")
    ap.add_argument("--compare", nargs="*", default=[], help="other folders (script.py) run on the same OWLv2 boxes")
    a = ap.parse_args()
    global SYNTH
    if a.synth_dir:
        SYNTH = a.synth_dir
    excl = set(open(a.exclude, encoding="utf-8").read().split()) if a.exclude else set()
    others = [(d, compile(open(os.path.join(d, "script.py"), encoding="utf-8").read(), d, "exec")) for d in a.compare]
    cstats = {d: collections.defaultdict(lambda: [0, 0, 0, 0]) for d, _ in others}
    from siitec_app import parse_prompts, DETECT_MIN, MAX_DETECTIONS
    import siitec_io as sio
    os.makedirs("out", exist_ok=True)
    prompts, errs = parse_prompts(open("prompts.txt", encoding="utf-8").read())
    print("prompts", dict(prompts), "errors", errs, flush=True)
    code = compile(open("script.py", encoding="utf-8").read(), "script.py", "exec")
    owl = sio.load_owl()
    its = items(a.synth_limit, a.practice, a.only_practice, excl, a.synth_offset, a.no_real)
    print(f"{len(its)} pictures", flush=True)
    stats = collections.defaultdict(lambda: [0, 0, 0, 0])
    wrong, t0 = [], time.time()
    with open("out/dets.jsonl", "w", encoding="utf-8") as fd, open("out/results.jsonl", "w", encoding="utf-8") as fr:
        for i, it in enumerate(its, 1):
            img = cv2.cvtColor(cv2.imread(it["path"]), cv2.COLOR_BGR2RGB)
            m = types.ModuleType("script"); m.__dict__["print"] = lambda *x, **k: None
            exec(code, m.__dict__)
            seen, off = m.my_preprocess(img.copy()), None
            if isinstance(seen, tuple):
                seen, off = seen[0], (seen[1], seen[2])
            dets = owl.find(seen, prompts, prompts.negatives, threshold=DETECT_MIN)[:MAX_DETECTIONS]
            if off:
                for d in dets:
                    x1, y1, x2, y2 = d["box"]; d["box"] = [x1 + off[0], y1 + off[1], x2 + off[0], y2 + off[1]]
            fd.write(json.dumps({"set": it["set"], "name": it["name"], "dets": dets}) + "\n")
            found = m.my_filter(img, [dict(d, box=list(d["box"])) for d in dets])
            cmds = m.my_control(found, {})
            want = WANT[it["card"]]
            red, rgb = ("LED R 0" in cmds) == (want == "OK"), COL[want] in cmds
            kind_ok = m.STATE.get("kind") == TYPE[it["card"]]
            fr.write(json.dumps({**{k: it[k] for k in ("set", "name", "card", "light", "strength", "kind")},
                                 "type": m.STATE.get("kind"), "verdict": m.STATE.get("verdict"), "why": m.STATE.get("why"),
                                 "cmds": cmds, "red_ok": red, "rgb_ok": rgb, "type_ok": kind_ok}) + "\n")
            keys = [it["set"], f"{it['set']} light {it['light']}", f"{it['set']} strength {bucket(it['strength'])}",
                    f"{it['set']} type {TYPE[it['card']]}", f"{it['set']} card {it['card']}"]
            if it["set"] == "real":
                keys.append(f"real {it['kind']}")
            for k in keys:
                s = stats[k]; s[0] += 1; s[1] += red; s[2] += rgb; s[3] += kind_ok
            for d, c2 in others:
                m2 = types.ModuleType("script"); m2.__dict__["print"] = lambda *x, **k: None
                exec(c2, m2.__dict__); m2.my_preprocess(img.copy())
                cm2 = m2.my_control(m2.my_filter(img, [dict(x, box=list(x["box"])) for x in dets]), {})
                r1, r2 = ("LED R 0" in cm2) == (want == "OK"), COL[want] in cm2
                for k in keys:
                    s2 = cstats[d][k]; s2[0] += 1; s2[1] += r1; s2[2] += r2; s2[3] += m2.STATE.get("kind") == TYPE[it["card"]]
            if it["set"] == "practice":
                print(("ok   " if red and rgb else "WRONG"), it["name"], m.STATE.get("mode"), m.STATE.get("kind"), "->",
                      m.STATE.get("verdict"), "|", m.STATE.get("why"), flush=True)
            if not (red and rgb) and len(wrong) < 400:
                wrong.append((it, m.STATE.get("kind"), m.STATE.get("verdict"), want))
            if i % max(1, len(its) // 50) == 0 or i == len(its):
                el = time.time() - t0; fill = int(24 * i / len(its))
                print(f"[validate] {'#' * fill}{'.' * (24 - fill)} {100 * i / len(its):5.1f}%  {i}/{len(its)}  "
                      f"elapsed {el / 60:.1f} min  ETA {el / i * (len(its) - i) / 60:.1f} min  {el / i * 1000:.0f} ms/picture", flush=True)
    lines = [f"{'':34s} {'n':>5s} {'red':>6s} {'RGB':>6s} {'type':>6s} {'pts/4':>6s}"]
    for k in sorted(stats):
        n, r1, r2, r3 = stats[k]
        lines.append(f"{k:34s} {n:5d} {100*r1/n:5.1f}% {100*r2/n:5.1f}% {100*r3/n:5.1f}% {2*(r1+r2)/n:6.2f}")
    for d, st in cstats.items():
        lines.append(f"--- same OWLv2 boxes, script of {d}:")
        for k in sorted(st):
            n, r1, r2, r3 = st[k]
            if k.count(" ") <= 2 and ("card" in k or k in ("real", "synth", "practice")):
                lines.append(f"{k:34s} {n:5d} {100*r1/n:5.1f}% {100*r2/n:5.1f}% {100*r3/n:5.1f}% {2*(r1+r2)/n:6.2f}")
    s = "\n".join(lines)
    open("out/summary.txt", "w", encoding="utf-8").write(s)
    print(s, flush=True)
    rng = np.random.default_rng(0)
    pick = [wrong[i] for i in rng.choice(len(wrong), size=min(24, len(wrong)), replace=False)] if wrong else []
    tiles = []
    for it, kind, verdict, want in pick:
        t = cv2.resize(cv2.imread(it["path"]), (320, 240))
        for y, txt in ((18, f"{it['name']} {it['light']}"), (38, f"{kind} -> {verdict} (want {want})")):
            cv2.putText(t, txt, (5, y), 0, 0.5, (0, 0, 0), 3); cv2.putText(t, txt, (5, y), 0, 0.5, (0, 0, 255), 1)
        tiles.append(t)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite("out/sheet_wrong.jpg", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    print("done", flush=True)


if __name__ == "__main__":
    main()
