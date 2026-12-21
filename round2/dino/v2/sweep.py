"""Prompt sweep on a friend GPU: many wordings per part, each scored on its own (every wording is its own label, as
prompts.txt would make it), on three picture sets x three my_preprocess variants.

sets:      practice  = organizer pictures (20)
           real      = F1 captures in round2-data\\real (index.csv: name -> card, kind card/hand/face)
           synth     = lamp scenes made here with synth.py (--synth N, seed 991; kept in the job folder only)
variants:  raw | crop (card found, cut out) | crop_wb (cut out + paper made white)

out/sweep.jsonl  one line per picture x variant: {set, name, card, variant, light, strength, kind, card_box,
                 dets: {prompt: [[score, x1, y1, x2, y2], ...top 5]}}   boxes in the full frame
"""
import argparse, csv, glob, json, os, subprocess, sys, time
import cv2
import numpy as np

import cardfind as cf

PROMPTS = {
    "grille": ["a round metal mesh", "a speaker grille", "a metal mesh cylinder", "an ultrasonic transducer",
               "a round silver sensor", "a circular metal grid", "a silver mesh circle", "an eye of an ultrasonic sensor"],
    "cap":    ["a white plastic disc", "a flat white circle", "a white round cap"],          # what a missing grille shows
    "chip":   ["a black integrated circuit chip", "a black IC chip with pins", "a black rectangular chip",
               "a surface mount IC", "a black microchip with legs", "an SOIC chip", "a black chip with many legs"],
    "pot":    ["a blue square trimmer potentiometer", "a blue trimpot", "a blue square with a white cross",
               "a blue adjustable resistor", "a small blue box with a screw", "a potentiometer"],
    "irled":  ["an infrared LED", "a black LED", "a black dome LED", "a dark photodiode", "a black round sensor"],
    "clrled": ["a clear LED bulb", "a transparent LED", "a clear plastic LED"],
    "usb":    ["a micro USB port", "a silver metal USB connector", "a USB socket", "a silver rectangular port",
               "a charging port", "a metal connector port"],
    "board":  ["a circuit board", "a blue circuit board", "a printed circuit board"],
}


def load_sets(a):
    items = []
    for f in sorted(glob.glob(os.path.join(a.practice, "*.jpg"))):
        n = os.path.basename(f)[:-4]
        items.append({"set": "practice", "name": n, "card": n[:2], "path": f, "light": "none", "strength": 0, "kind": "card"})
    idx = os.path.join(a.real, "index.csv")
    if os.path.exists(idx):
        for r in csv.DictReader(open(idx, encoding="utf-8")):
            if r.get("kind") == "face" or not r["name"][:2].isdigit():
                continue
            items.append({"set": "real", "name": r["name"][:-4] + ("" if r["file"] == r["name"] else "_" + r["size"]),
                          "card": r["name"][:2], "path": os.path.join(a.real, r["file"]),
                          "light": "real", "strength": -1, "kind": r["kind"]})
    if a.synth > 0:
        out = "synth_scenes"
        subprocess.run([sys.executable, "synth.py", "--count", str(a.synth), "--seed", "991", "--out", out], check=True)
        for l in open(os.path.join(out, "meta.jsonl"), encoding="utf-8"):
            m = json.loads(l)
            items.append({"set": "synth", "name": m["name"], "card": m["card"], "path": os.path.join(out, m["name"] + ".jpg"),
                          "light": m["light"], "strength": m["strength"], "kind": "card"})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", default="pictures")
    ap.add_argument("--real", default=r"C:\Users\siitec\siitec\round2-data\real")
    ap.add_argument("--synth", type=int, default=400)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--prompts", default=None, help="json file {group: [wording, ...]} instead of PROMPTS")
    ap.add_argument("--variants", default="raw,crop,crop_wb")
    a = ap.parse_args()
    import siitec_io as sio
    os.makedirs("out", exist_ok=True)
    items = load_sets(a)
    print({s: sum(i["set"] == s for i in items) for s in ("practice", "real", "synth")}, flush=True)
    prompts = json.load(open(a.prompts, encoding="utf-8")) if a.prompts else PROMPTS
    words = [w for ws in prompts.values() for w in ws]
    classes = {w: [w] for w in words}
    owl = sio.load_owl()
    t0, n = time.time(), 0
    with open("out/sweep.jsonl", "w", encoding="utf-8") as fo:
        json.dump({"prompts": prompts}, fo); fo.write("\n")
        for it in items:
            rgb = cv2.cvtColor(cv2.imread(it["path"]), cv2.COLOR_BGR2RGB)
            card = cf.find_card(rgb)
            for variant in a.variants.split(","):
                seen, x0, y0 = cf.preprocess(rgb, variant)
                dets = owl.find(seen, classes, [], threshold=0.05, per_class=a.top)
                by = {}
                for d in dets:
                    x1, y1, x2, y2 = d["box"]
                    by.setdefault(d["label"], []).append([d["score"], x1 + x0, y1 + y0, x2 + x0, y2 + y0])
                rec = {k: it[k] for k in ("set", "name", "card", "light", "strength", "kind")}
                rec.update(variant=variant, card_box=list(card["box"]), card_full=card["full"],
                           frame=[rgb.shape[1], rgb.shape[0]], dets=by)
                fo.write(json.dumps(rec) + "\n")
                n += 1
            if n % 150 == 0:
                print(f"{n}/{len(items) * len(a.variants.split(','))} passes  {(time.time() - t0) / n * 1000:.0f} ms/pass", flush=True)
    print("done", n, "passes", flush=True)


if __name__ == "__main__":
    main()
