"""On F1: copy the real test pictures from C:\\siitec_capture\\captures into round2-data\\real (one folder, apart from
the synthetic ones in round2-data\\synth). OWLv2 scores "a human hand" / "a human face" go in real\\index.csv (column
kind = card / hand / face) instead of sub-folders. Originals stay where they are. Safe to run again: pictures already
copied (same name, same size) are skipped. Also flattens the old real\\card, real\\hand, real\\face sub-folders.
"""
import csv, glob, os, shutil
import cv2
import numpy as np

SRC = r"C:\siitec_capture\captures"
DST = r"C:\Users\siitec\siitec\round2-data\real"
HAND, FACE = 0.25, 0.30


def flatten():
    """Move real\\card|hand|face\\* up into real\\ and fix the paths in index.csv (layout before 12 Dec 14:20)."""
    moved = {}
    for k in ("card", "hand", "face"):
        sub = os.path.join(DST, k)
        if not os.path.isdir(sub):
            continue
        for f in sorted(os.listdir(sub)):
            dst = os.path.join(DST, f)
            if os.path.exists(dst):
                stem, ext = os.path.splitext(f)
                dst = os.path.join(DST, f"{stem}_{k}{ext}")
            shutil.move(os.path.join(sub, f), dst)
            moved[os.path.join(k, f)] = os.path.basename(dst)
        os.rmdir(sub)
    idx = os.path.join(DST, "index.csv")
    if moved and os.path.exists(idx):
        rows = list(csv.DictReader(open(idx, encoding="utf-8")))
        for r in rows:
            r["file"] = moved.get(r["file"], r["file"])
        with open(idx, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["name", "size", "kind", "file", "hand", "face"]); w.writeheader(); w.writerows(rows)
    if moved:
        print(f"flattened {len(moved)} pictures into {DST}", flush=True)


def main():
    import siitec_io as sio
    os.makedirs("out", exist_ok=True)
    os.makedirs(DST, exist_ok=True)
    flatten()
    done = {}
    idx_path = os.path.join(DST, "index.csv")
    if os.path.exists(idx_path):
        for r in csv.DictReader(open(idx_path, encoding="utf-8")):
            done[(r["name"], r["size"])] = r
    owl = sio.load_owl()
    rows = list(done.values())
    files = sorted(glob.glob(os.path.join(SRC, "*.jpg")))
    new = 0
    for f in files:
        name, size = os.path.basename(f), str(os.path.getsize(f))
        if (name, size) in done:
            continue
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        best = {"a human hand": 0.0, "a human face": 0.0}
        for d in owl.detect(img, list(best), threshold=0.05):
            best[d["label"]] = max(best[d["label"]], d["score"])
        kind = "face" if best["a human face"] >= FACE else ("hand" if best["a human hand"] >= HAND else "card")
        # same name in two batches (a card shot again): keep both
        dst = os.path.join(DST, name)
        if os.path.exists(dst):
            stem, ext = os.path.splitext(name)
            dst = os.path.join(DST, f"{stem}_{size}{ext}")
        shutil.copy2(f, dst)
        rows.append({"name": name, "size": size, "kind": kind, "file": os.path.relpath(dst, DST),
                     "hand": f"{best['a human hand']:.3f}", "face": f"{best['a human face']:.3f}"})
        new += 1
    with open(idx_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["name", "size", "kind", "file", "hand", "face"]); w.writeheader(); w.writerows(rows)
    shutil.copy2(idx_path, "out/real_index.csv")
    count = {k: sum(r["kind"] == k for r in rows) for k in ("card", "hand", "face")}
    print(f"{len(files)} pictures in {SRC}, {new} newly sorted -> {count}", flush=True)
    for k in ("hand", "face"):
        rs = [r for r in rows if r["kind"] == k][-24:]
        if not rs:
            continue
        tiles = []
        for r in rs:
            t = cv2.resize(cv2.imread(os.path.join(DST, r["file"])), (240, 180))
            s = f"{r['name']} h{float(r['hand']):.2f} f{float(r['face']):.2f}"
            cv2.putText(t, s, (4, 16), 0, 0.45, (0, 0, 0), 3); cv2.putText(t, s, (4, 16), 0, 0.45, (255, 255, 255), 1)
            tiles.append(t)
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(f"out/sheet_{k}.jpg", np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))


if __name__ == "__main__":
    main()
