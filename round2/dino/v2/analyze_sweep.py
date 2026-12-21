"""Which wording finds each part best? Reads out/sweep.jsonl from sweep.py.

For each part a per-picture score is taken from part-sized boxes inside the card (not whole-board boxes):
  grille  2nd best grille box      (OK front cards have 2 grilles, NG front cards 1)
  cap     best box, higher on NG   (the white disc a missing grille leaves)
  chip    3rd best chip box        (back: 02 has 3 ICs, 01 has 2)
  pot     best box                 (IR: 20 has none)
  irled   best box                 (IR: 03 has no black LED)
  clrled  best box                 (IR: every card has the clear LED: a sanity check only)
  usb     best box                 (charger: 09 15 17 19 have none)
AUC = chance that a picture WITH the part scores higher than one WITHOUT (1 = perfect, 0.5 = useless).

    python analyze_sweep.py sweep.jsonl [--top 4]
"""
import argparse, collections, json

FRONT_OK, FRONT_NG = {"05", "14", "16"}, {"06", "07", "10", "12", "18"}
GROUPS = {   # part: (cards that have it, cards that miss it, rank of the box used)
    "grille": (FRONT_OK, FRONT_NG, 2),
    "cap":    (FRONT_NG, FRONT_OK, 1),          # the cap is "present" on the NG cards
    "chip":   ({"02"}, {"01"}, 3),
    "pot":    ({"03", "08", "13"}, {"20"}, 1),
    "irled":  ({"08", "13", "20"}, {"03"}, 1),
    "usb":    ({"04", "11"}, {"09", "15", "17", "19"}, 1),
}
MAX_PART = {"grille": 0.30, "cap": 0.30, "chip": 0.12, "pot": 0.10, "irled": 0.10, "clrled": 0.10, "usb": 0.12}


def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def part_score(rec, prompt, part, rank):
    x0, y0, x1, y1 = rec["card_box"]
    carea = max(1, (x1 - x0) * (y1 - y0))
    s = []
    for sc, a, b, c, d in rec["dets"].get(prompt, []):
        cx, cy = (a + c) / 2, (b + d) / 2
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        if (c - a) * (d - b) / carea > MAX_PART.get(part, 0.3):
            continue
        s.append(sc)
    s.sort(reverse=True)
    return s[rank - 1] if len(s) >= rank else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--top", type=int, default=4)
    a = ap.parse_args()
    lines = open(a.path, encoding="utf-8").read().splitlines()
    prompts = json.loads(lines[0])["prompts"]
    recs = [json.loads(l) for l in lines[1:]]
    sets = ["practice", "real", "synth", "synth_lamp"]
    res = []
    for part, (have, miss, rank) in GROUPS.items():
        for prompt in prompts[part]:
            for variant in ("raw", "crop", "crop_wb"):
                row = {"part": part, "prompt": prompt, "variant": variant}
                for st in sets:
                    rs = [r for r in recs if r["variant"] == variant and
                          (r["set"] == st or (st == "synth_lamp" and r["set"] == "synth" and r["light"] != "none"))]
                    pos = [part_score(r, prompt, part, rank) for r in rs if r["card"] in have]
                    neg = [part_score(r, prompt, part, rank) for r in rs if r["card"] in miss]
                    row[st] = auc(pos, neg)
                    row[st + "_n"] = (len(pos), len(neg))
                vals = [row[s] for s in ("real", "synth_lamp", "practice") if row[s] is not None]
                row["mean"] = sum(vals) / len(vals) if vals else 0
                res.append(row)
    print(f"{'part':7s} {'variant':8s} {'practice':>8s} {'real':>6s} {'synth':>6s} {'lamp':>6s} {'mean':>6s}  prompt")
    for part in GROUPS:
        rows = sorted([r for r in res if r["part"] == part], key=lambda r: -r["mean"])[:a.top]
        n = rows[0]
        print(f"--- {part}: pictures with/without  practice {n['practice_n']}  real {n['real_n']}  lamp {n['synth_lamp_n']}")
        for r in rows:
            f = lambda v: "   -  " if v is None else f"{v:6.2f}"
            print(f"{part:7s} {r['variant']:8s} {f(r['practice']):>8s} {f(r['real'])} {f(r['synth'])} {f(r['synth_lamp'])} {r['mean']:6.2f}  {r['prompt']}")
    # which variant helps overall
    print("\nvariant (mean AUC over every part x prompt):")
    for v in ("raw", "crop", "crop_wb"):
        vs = [r["mean"] for r in res if r["variant"] == v]
        print(f"  {v:8s} {sum(vs) / len(vs):.3f}")
    json.dump(res, open(a.path.replace(".jsonl", "_auc.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
