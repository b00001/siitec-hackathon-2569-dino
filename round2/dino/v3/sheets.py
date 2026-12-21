"""Picture sheets of the WRONG decisions of a version, drawn the way the app shows them (my_draw: part boxes,
board type, verdict), grouped by what went wrong, for Hydrogen to look at.

    python sheets.py FOLDER [--per 12]      ->  FOLDER/visual/<group>.jpg + FOLDER/visual/index.md
"""
import argparse, collections, os, sys, types
import cv2, numpy as np
import loop

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--per", type=int, default=12)
    a = ap.parse_args()
    bank = loop.load_bank()
    res, _ = loop.run_script(a.folder, bank, ("real", "synth", "uneven"))
    classes, negs = loop.parse_prompts(open(os.path.join(a.folder, "prompts.txt"), encoding="utf-8").read())
    code = compile(open(os.path.join(a.folder, "script.py"), encoding="utf-8").read(), "script.py", "exec")
    groups = collections.defaultdict(list)
    for r in res:
        if not (r["red"] and r["rgb"]):
            groups[f"{loop.TYPE[r['card']]}_{r['want']}__got_{r['kind']}_{r['verdict']}"].append(r)
    out = os.path.join(a.folder, "visual"); os.makedirs(out, exist_ok=True)
    idx = ["# Wrong decisions, drawn like the app (left: camera picture, right: my_draw)", ""]
    rng = np.random.default_rng(0)
    for g, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        pick = [rs[i] for i in rng.choice(len(rs), size=min(a.per, len(rs)), replace=False)]
        tiles = []
        for r in pick:
            rgb = cv2.cvtColor(cv2.imread(os.path.join(loop.LOOPSET, r["set"], r["name"] + ".jpg")), cv2.COLOR_BGR2RGB)
            m = types.ModuleType("s"); m.__dict__["print"] = lambda *x, **k: None; exec(code, m.__dict__)
            m.my_preprocess(rgb.copy())
            found = m.my_filter(rgb, [dict(d, box=list(d["box"])) for d in loop.app_detections(bank[(r["set"], r["name"])], classes, negs)])
            m.my_control(found, {})
            drawn = m.my_draw(rgb, found, [])
            t = np.hstack([cv2.resize(rgb, (320, 240)), cv2.resize(drawn, (320, 240))])
            txt = f"{r['set']} {r['name']} want {r['want']} | {r['why']}"[:95]
            cv2.putText(t, txt, (4, 234), 0, 0.38, (0, 0, 0), 3); cv2.putText(t, txt, (4, 234), 0, 0.38, (255, 255, 255), 1)
            tiles.append(cv2.cvtColor(t, cv2.COLOR_RGB2BGR))
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(os.path.join(out, g + ".jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        idx.append(f"- {g}.jpg : {len(rs)} wrong pictures (sets: {dict(collections.Counter(r['set'] for r in rs))})")
    open(os.path.join(out, "index.md"), "w", encoding="utf-8").write("\n".join(idx) + "\n")
    print("\n".join(idx))

if __name__ == "__main__":
    main()
