"""Replay saved OWLv2 boxes (sweep.jsonl, raw variant) through a script.py the way the app does
(my_preprocess -> my_filter -> my_control) and score the lights per picture set, board type and card.

    python eval_offline.py runs/sweep1.jsonl script.py prompts.txt [--synth-dir DIR]
Pictures: practice = ../../organizer/pictures, real = ../real, synth = --synth-dir (made again with synth.py seed 991).
"""
import argparse, collections, json, os, re, types
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
WANT = {**{c: "OK" for c in ["02", "04", "05", "08", "11", "13", "14", "16"]},
        **{c: "grille" for c in ["06", "07", "10", "12", "18"]}, "01": "ic", "03": "pot_ir", "20": "pot_ir",
        **{c: "usb" for c in ["09", "15", "17", "19"]}}
TYPE = {**{c: "us_front" for c in ["05", "06", "07", "10", "12", "14", "16", "18"]}, "01": "us_back", "02": "us_back",
        **{c: "ir" for c in ["03", "08", "13", "20"]}, **{c: "charger" for c in ["04", "09", "11", "15", "17", "19"]}}
COL = {"OK": "RGB 0 255 0", "grille": "RGB 255 0 0", "ic": "RGB 0 0 255", "pot_ir": "RGB 255 255 0", "usb": "RGB 255 0 255"}


def labels_from(prompts_txt):
    """wording -> [label] as parse_prompts would group them (headings only; comments stripped)."""
    m, cur = {}, None
    for line in open(prompts_txt, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        h = re.fullmatch(r"\[\s*(.+?)\s*\]", line)
        if h:
            cur = h.group(1)
        elif not line.startswith("-"):
            m.setdefault(line, []).append(cur or line)
    return m


def picture(rec, synth_dir):
    if rec["set"] == "practice":
        return os.path.join(HERE, "..", "..", "organizer", "pictures", rec["name"] + ".jpg")
    if rec["set"] == "real":
        return os.path.join(HERE, "..", "real", rec["name"] + ".jpg")
    return os.path.join(synth_dir, rec["name"] + ".jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep"); ap.add_argument("script"); ap.add_argument("prompts")
    ap.add_argument("--synth-dir", default=r"C:\Users\zcban\AppData\Local\Temp\claude\s\637100773228\scratchpad\sw991")
    ap.add_argument("--show-wrong", type=int, default=0)
    ap.add_argument("--extra", nargs="*", default=[], help="more sweep files: their boxes are added to the same pictures")
    a = ap.parse_args()
    lab = labels_from(a.prompts)
    lines = open(a.sweep, encoding="utf-8").read().splitlines()
    recs = [json.loads(l) for l in lines[1:]]
    recs = [r for r in recs if r["variant"] == "raw"]
    for x in a.extra:
        more = {(r["set"], r["name"]): r for r in map(json.loads, open(x, encoding="utf-8").read().splitlines()[1:])
                if r["variant"] == "raw"}
        for r in recs:
            r["dets"].update(more.get((r["set"], r["name"]), {}).get("dets", {}))
    code = compile(open(a.script, encoding="utf-8").read(), "script.py", "exec")
    stats = collections.defaultdict(lambda: [0, 0, 0, 0])
    wrong = []
    for r in recs:
        p = picture(r, a.synth_dir)
        if not os.path.exists(p):
            continue
        rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        dets = []
        for word, boxes in r["dets"].items():
            for L in lab.get(word, []):
                dets += [{"label": L, "score": s, "box": [x1, y1, x2, y2]} for s, x1, y1, x2, y2 in boxes]
        # the app: per label one box per spot (the best word); keep that simple here: all boxes, best first
        dets.sort(key=lambda d: -d["score"]); dets = dets[:50]
        m = types.ModuleType("script"); m.__dict__["print"] = lambda *x, **k: None
        exec(code, m.__dict__)
        out = m.my_preprocess(rgb.copy())
        found = m.my_filter(rgb, [dict(d, box=list(d["box"])) for d in dets])
        cmds = m.my_control(found, {})
        want = WANT[r["card"]]
        red = ("LED R 0" in cmds) == (want == "OK")
        rgbok = COL[want] in cmds
        kind_ok = m.STATE["kind"] == TYPE[r["card"]]
        sub = r["set"] if r["set"] != "synth" else ("synth-lamp" if r["light"] != "none" else "synth-plain")
        for key in (sub, f"{sub}/{TYPE[r['card']]}", f"card {r['card']}"):
            s = stats[key]; s[0] += 1; s[1] += red; s[2] += rgbok; s[3] += kind_ok
        if not (red and rgbok):
            wrong.append((r["set"], r["name"], m.STATE["kind"], m.STATE["why"], m.STATE["verdict"], want))
    print(f"{'':22s} {'n':>4s} {'red':>6s} {'RGB':>6s} {'type':>6s} {'pts/4':>6s}")
    for k in sorted(stats, key=lambda k: (k.startswith("card"), k)):
        n, a1, b1, c1 = stats[k]
        print(f"{k:22s} {n:4d} {100*a1/n:5.0f}% {100*b1/n:5.0f}% {100*c1/n:5.0f}% {2*(a1+b1)/n:6.2f}")
    for w in wrong[:a.show_wrong]:
        print("  wrong:", *w)


if __name__ == "__main__":
    main()
