"""v3 loop, GPU part (F1 / F2). Two jobs:

    python bank.py install                      copy the job folder's loopset\\ into round2-data\\loopset (once per PC)
    python bank.py run --index I --of N         OWLv2 on every loop picture (this worker's share), every wording in
                                                words.json as its own label (= one prompts.txt heading each)
out/bank_I.jsonl   {"set", "name", "card", "dets": {wording: [[score, x1, y1, x2, y2], ... up to 20]}} per picture
Wordings already in a cache are skipped by the caller (it only sends new ones), so a run costs only what is new.
"""
import argparse, json, os, shutil, sys, time
import cv2

DST = r"C:\Users\siitec\siitec\round2-data\loopset"
SETS = ("practice", "real", "synth", "holdout", "uneven")


def install():
    n = 0
    for s in [x for x in SETS if os.path.isdir(os.path.join("loopset", x))]:
        os.makedirs(os.path.join(DST, s), exist_ok=True)
        for f in os.listdir(os.path.join("loopset", s)):
            shutil.copy2(os.path.join("loopset", s, f), os.path.join(DST, s, f))
            n += 1
    print("installed", n, "files into", DST)


def pictures(sets=SETS):
    out = []
    for s in sets:
        d = os.path.join(DST, s)
        for f in sorted(os.listdir(d)):
            if f.endswith(".jpg"):
                out.append((s, f[:-4], os.path.join(d, f)))
    return out


def run(a):
    import siitec_io as sio
    words = json.load(open(a.words, encoding="utf-8"))
    classes = {w: [w] for w in words}
    owl = sio.load_owl()
    allp = pictures(a.sets.split(",") if a.sets else SETS)
    parts = [int(x) for x in a.parts.split(",")] if a.parts else [a.index]
    pics = [p for i, p in enumerate(allp) if i % a.of in parts]
    from progress import Bar
    bar = Bar(a.label, len(pics))
    os.makedirs("out", exist_ok=True)
    t0 = time.time()
    with open(f"out/bank{a.tag}_{a.parts or a.index}.jsonl".replace(",", "-"), "w", encoding="utf-8") as fo:
        for i, (s, name, path) in enumerate(pics, 1):
            rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            by = {}
            for d in owl.find(rgb, classes, [], threshold=0.05, per_class=20):
                by.setdefault(d["label"], []).append([d["score"], *d["box"]])
            fo.write(json.dumps({"set": s, "name": name, "card": name[:2], "dets": by}) + "\n")
            bar.step(i, f"{(time.time() - t0) / i:.2f} s/picture")
    print("done", len(words), "wordings", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["install", "run"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--parts", default=None, help="comma list of part numbers this worker takes (faster PC = more parts)")
    ap.add_argument("--label", default="bank")
    ap.add_argument("--words", default="words.json")
    ap.add_argument("--sets", default=None, help="comma list of loop sets (default: all)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    install() if a.cmd == "install" else run(a)
