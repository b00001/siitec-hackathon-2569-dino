"""Old word vs new word on the same pictures: OWLv2's best box for each prompt, from the saved picture embeddings
(cache.pt / cache_rot.pt, made by embed.py), so no picture is run through the model again.
For each pair it lists the pictures of that defect where the new word's best box lands on the answer (IoU >= 0.5)
and the old word's best box does not (IoU < 0.3), most clear-cut first, and writes them to a JSON the talk overlay reads.
usage: python prompt_compare.py OUT.json"""
import json, os, sys
import torch
from transformers import Owlv2ForObjectDetection, Owlv2Processor

WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
OUT = sys.argv[1]
# (key, defect, old word, new word, sets to look in)
PAIRS = [("cut", "hazelnut_cut", "cut on a hazelnut", "a cut mark", ["siitec_round1_train"]),
         ("crack", "hazelnut_crack", "a broken nut shell", "a hole in a shell", ["siitec_round1_rot", "siitec_round1_train"]),
         ("scratch", "metal_nut_scratch", "scratch marks on metal", "a rubbed mark on metal", ["siitec_round1_rot", "siitec_round1_train"]),
         ]
# set C: the same bent nut in the training set and rotated; "a crooked tab" (tuned on the training set) against "a deformed tab"
BENT = ("metal_nut_bent", "a crooked tab", "a deformed tab")
# shipped prompts, for the gallery of found defects
SHIPPED = {"hazelnut_cut": "a cut mark", "bottle_broken_large": "a shattered bottle neck", "metal_nut_scratch": "a rubbed mark on metal",
           "hazelnut_hole": "a drilled hole", "bottle_contamination": "a foreign object", "metal_nut_color": "a stain"}
CACHE = {"siitec_round1_train": "cache.pt", "siitec_round1_rot": "cache_rot.pt"}

proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").eval()


@torch.no_grad()
def text(p):
    t = proc(text=[p], return_tensors="pt", padding="max_length", truncation=True, max_length=16)
    f = model.owlv2.get_text_features(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
    f = getattr(f, "pooler_output", f)
    return (f / (f.norm(dim=-1, keepdim=True) + 1e-6))[0]


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def best(cache, n, q):
    """OWLv2's best box for prompt embedding q in picture n: (score, box)"""
    s = ((cache["emb"][n].float() @ q + cache["shift"][n].float()) * cache["scale"][n].float()).sigmoid()
    p = int(s.argmax())
    return float(s[p]), [round(float(x), 1) for x in cache["boxes"][n][p]]


res = {"pairs": {}, "gallery": []}
loaded = {}
for set_, f in CACHE.items():
    loaded[set_] = (torch.load(f"{WORK}/{f}", map_location="cpu", weights_only=False),
                    json.load(open(f"{WORK}/{set_}/labels.json"))["images"])
for key, cls, old, new, sets in PAIRS:
    qo, qn = text(old), text(new)
    rows = []
    for set_ in sets:
        cache, recs = loaded[set_]
        for n, r in enumerate(recs):
            ans = [b["box"] for b in r["boxes"] if b["label"] == cls]
            if not ans:
                continue
            so, bo = best(cache, n, qo); sn, bn = best(cache, n, qn)
            io, in_ = max(iou(bo, a) for a in ans), max(iou(bn, a) for a in ans)
            rows.append(dict(set=set_, file=r["file"], answer=ans, old=dict(score=round(so, 4), box=bo, iou=round(io, 2)),
                             new=dict(score=round(sn, 4), box=bn, iou=round(in_, 2))))
    clear = sorted((x for x in rows if x["new"]["iou"] >= 0.5 and x["old"]["iou"] < 0.3), key=lambda x: (-x["new"]["iou"], x["old"]["iou"]))
    hit = lambda side: sum(x[side]["iou"] >= 0.3 for x in rows)
    res["pairs"][key] = dict(defect=cls, old=old, new=new, pictures=len(rows), old_hits=hit("old"), new_hits=hit("new"), clear=clear[:8])
    print(f"{key}: {old!r} best box on the answer {hit('old')}/{len(rows)} · {new!r} {hit('new')}/{len(rows)} · clear cases {len(clear)}")
    for x in clear[:4]:
        print("   ", x["set"][14:], x["file"], "old", x["old"]["score"], x["old"]["iou"], "new", x["new"]["score"], x["new"]["iou"])
cache, recs = loaded["siitec_round1_train"]
for cls, p in SHIPPED.items():
    q = text(p)
    cands = []
    for n, r in enumerate(recs):
        ans = [b["box"] for b in r["boxes"] if b["label"] == cls]
        if len(ans) == 1:
            s, b = best(cache, n, q)
            if iou(b, ans[0]) >= 0.6:
                cands.append((s, r["file"], b, ans))
    if not cands:
        continue
    s, f, b, ans = max(cands)
    res["gallery"].append(dict(defect=cls, prompt=p, file=f, score=round(s, 4), box=b, answer=ans))
cls, cr, de = BENT
qc, qd = text(cr), text(de)
(ct, rt), (cr_, rr) = loaded["siitec_round1_train"], loaded["siitec_round1_rot"]
rot_ix = {r["file"]: n for n, r in enumerate(rr)}
rows = []
for n, r in enumerate(rt):
    ans_t = [b["box"] for b in r["boxes"] if b["label"] == cls]
    if not ans_t or r["file"] not in rot_ix:
        continue
    m = rot_ix[r["file"]]; ans_r = [b["box"] for b in rr[m]["boxes"] if b["label"] == cls]
    row = dict(file=r["file"], transform=rr[m].get("transform", ""), answer_train=ans_t, answer_rot=ans_r)
    for nm, q in (("crooked", qc), ("deformed", qd)):
        st, bt = best(ct, n, q); sr, br = best(cr_, m, q)
        row[nm] = dict(train=dict(score=round(st, 4), box=bt, iou=round(max(iou(bt, a) for a in ans_t), 2)),
                       rot=dict(score=round(sr, 4), box=br, iou=round(max(iou(br, a) for a in ans_r), 2)))
    rows.append(row)
# the crooked-tab score falls more under rotation than the deformed-tab score, with both boxes on the answer
key = lambda x: (x["crooked"]["rot"]["score"] / x["crooked"]["train"]["score"]) - (x["deformed"]["rot"]["score"] / x["deformed"]["train"]["score"])
rows.sort(key=key)
res["bent_rot"] = dict(defect=cls, old=de, new=cr, rows=rows)
for x in rows[:6]:
    print("bent", x["file"], x["transform"], "crooked", x["crooked"]["train"]["score"], "->", x["crooked"]["rot"]["score"], x["crooked"]["rot"]["iou"],
          "| deformed", x["deformed"]["train"]["score"], "->", x["deformed"]["rot"]["score"], x["deformed"]["rot"]["iou"])
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
