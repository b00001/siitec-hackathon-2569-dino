"""One bridge job on a friend GPU: make this worker's share of synthetic scenes, run OWLv2 on them exactly as the
round-2 app does, replay script.py on every scene, and leave only small results in out/ (the pictures stay here and
can be made again anywhere from the seed: synth.py --only K).

    python run_synth_job.py --count 8000 --index 0 --of 2
out/dets.json      {scene name: OWLv2 detections}
out/meta.jsonl     scene parameters (card, light, strength, ...)
out/results.jsonl  per scene: board kind found, verdict, commands, right/wrong
out/summary.txt    accuracy by light colour / strength / card
out/sheet_*.jpg    sample pictures with the verdict written on them
"""
import argparse, collections, glob, json, os, subprocess, sys, time, types
import cv2
import numpy as np

EXPECT = {"OK": ["02", "04", "05", "08", "11", "13", "14", "16"], "grille": ["06", "07", "10", "12", "18"],
          "ic": ["01"], "pot_ir": ["03", "20"], "usb": ["09", "15", "17", "19"]}
WANT = {n: k for k, ns in EXPECT.items() for n in ns}
COL = {"OK": "RGB 0 255 0", "grille": "RGB 255 0 0", "ic": "RGB 0 0 255", "pot_ir": "RGB 255 255 0", "usb": "RGB 255 0 255"}


def owl_pass(scenes, prompts_path, names=None):
    from siitec_app import parse_prompts, DETECT_MIN, MAX_DETECTIONS
    import siitec_io as sio
    prompts, errs = parse_prompts(open(prompts_path, encoding="utf-8").read())
    owl = sio.load_owl()
    print("OWLv2 on", owl.device, flush=True)
    files = sorted(f for f in glob.glob(os.path.join(scenes, "*.jpg")) if names is None or os.path.basename(f)[:-4] in names)
    dets, t0 = {}, time.time()
    for i, f in enumerate(files, 1):
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        dets[os.path.basename(f)[:-4]] = owl.find(img, prompts, prompts.negatives, threshold=DETECT_MIN)[:MAX_DETECTIONS]
        if i % 250 == 0 or i == len(files):
            print(f"OWLv2 {i}/{len(files)}  {(time.time() - t0) / i * 1000:.0f} ms/picture", flush=True)
    return dets


def replay(scenes, dets, script_path):
    src = open(script_path, encoding="utf-8").read()
    code = compile(src, "script.py", "exec")
    res = {}
    for name, d in dets.items():
        m = types.ModuleType("script"); exec(code, m.__dict__)
        m.print = lambda *a, **k: None
        img = cv2.cvtColor(cv2.imread(os.path.join(scenes, name + ".jpg")), cv2.COLOR_BGR2RGB)
        found = m.my_filter(img, [dict(x, box=list(x["box"])) for x in d])
        cmds = m.my_control(found, {})
        want = WANT[name[:2]]
        red_ok = ("LED R 0" in cmds) == (want == "OK")
        rgb_ok = COL[want] in cmds
        res[name] = {"kind": m.STATE.get("kind"), "verdict": m.STATE.get("verdict"), "why": m.STATE.get("why"),
                     "cmds": cmds, "want": want, "red_ok": red_ok, "rgb_ok": rgb_ok}
    return res


def summary(meta, res):
    lines = []
    def table(title, key):
        g = collections.defaultdict(lambda: [0, 0, 0])
        for name, r in res.items():
            k = key(meta[name])
            g[k][0] += 1; g[k][1] += r["red_ok"]; g[k][2] += r["rgb_ok"]
        lines.append(f"\n{title}")
        lines.append(f"{'':14s} {'n':>5s} {'red ok':>8s} {'RGB ok':>8s} {'points/4':>9s}")
        for k in sorted(g):
            n, a, b = g[k]
            lines.append(f"{str(k):14s} {n:5d} {100 * a / n:7.1f}% {100 * b / n:7.1f}% {2 * (a + b) / n:9.2f}")
    def bucket(s):
        return "none" if s == 0 else ("<1.5" if s < 1.5 else ("1.5-4" if s < 4 else ("4-8" if s < 8 else "8+")))
    table("by light colour", lambda m: m["light"])
    table("by lamp strength", lambda m: bucket(m["strength"]))
    table("by card", lambda m: m["card"])
    table("by metering", lambda m: m.get("metering", "-"))
    n = len(res); a = sum(r["red_ok"] for r in res.values()); b = sum(r["rgb_ok"] for r in res.values())
    lines.insert(0, f"{n} scenes: red ok {100 * a / n:.1f}%  RGB ok {100 * b / n:.1f}%  "
                    f"avg points per card {2 * (a + b) / n:.2f}/4")
    return "\n".join(lines)


def sheets(scenes, meta, res, out, per=24):
    names = sorted(res)
    rng = np.random.default_rng(0)
    groups = {"wrong": [n for n in names if not (res[n]["red_ok"] and res[n]["rgb_ok"])],
              "all": names}
    for g, ns in groups.items():
        if not ns:
            continue
        pick = list(rng.choice(ns, size=min(per, len(ns)), replace=False))
        tiles = []
        for n in pick:
            t = cv2.resize(cv2.imread(os.path.join(scenes, n + ".jpg")), (320, 240))
            m, r = meta[n], res[n]
            ok = r["red_ok"] and r["rgb_ok"]
            l1 = f"{n} {m['light']} {m['strength']}"
            l2 = f"{r['kind']} {r['verdict']} (want {r['want']})"
            for y, s in ((18, l1), (38, l2)):
                cv2.putText(t, s, (5, y), 0, 0.5, (0, 0, 0), 3)
                cv2.putText(t, s, (5, y), 0, 0.5, (0, 255, 0) if ok else (0, 0, 255), 1)
            tiles.append(t)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(os.path.join(out, f"sheet_{g}.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=8000)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2569)
    ap.add_argument("--scenes", default=r"C:\Users\siitec\siitec\round2-data\scenes",
                    help="where the pictures are kept on the friend PC (outside the job folder, which gets cleaned)")
    a = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    scenes = a.scenes
    os.makedirs(scenes, exist_ok=True)
    t = time.time()
    subprocess.run([sys.executable, "synth.py", "--count", str(a.count), "--index", str(a.index), "--of", str(a.of),
                    "--seed", str(a.seed), "--out", scenes], check=True)
    print(f"scenes made in {time.time() - t:.0f} s", flush=True)
    meta = {}
    for l in open(os.path.join(scenes, "meta.jsonl"), encoding="utf-8"):
        m = json.loads(l)
        if m["k"] % a.of == a.index:                     # this worker's scenes only (the folder may hold more)
            meta[m["name"]] = m
    dets = owl_pass(scenes, "prompts.txt", set(meta))
    json.dump(dets, open("out/dets.json", "w"))
    res = replay(scenes, dets, "script.py")
    with open("out/results.jsonl", "w", encoding="utf-8") as f:
        for n in sorted(res):
            f.write(json.dumps(dict(res[n], name=n)) + "\n")
    with open("out/meta.jsonl", "w", encoding="utf-8") as f:
        for n in sorted(meta):
            f.write(json.dumps(meta[n]) + "\n")
    s = summary(meta, res)
    open("out/summary.txt", "w", encoding="utf-8").write(s)
    print(s, flush=True)
    sheets(scenes, meta, res, "out")
    print("done", flush=True)


if __name__ == "__main__":
    main()
