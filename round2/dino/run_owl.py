"""Run OWLv2 exactly as the round-2 app does (owl.find, DETECT_MIN, MAX_DETECTIONS) on every practice picture
and save the raw detections, so prompts/thresholds/script can be tuned offline."""
import glob, json, os, time
import cv2
from siitec_app import parse_prompts, DETECT_MIN, MAX_DETECTIONS
import siitec_io as sio

os.makedirs("out", exist_ok=True)
prompts, errs = parse_prompts(open("prompts.txt", encoding="utf-8").read())
print("prompt errors:", errs, flush=True)
owl = sio.load_owl()
print("device:", owl.device, flush=True)
res = {}
files = sorted(glob.glob("pictures/*.jpg"))
for i, f in enumerate(files, 1):
    img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
    t = time.time()
    dets = owl.find(img, prompts, prompts.negatives, threshold=DETECT_MIN)[:MAX_DETECTIONS]
    name = os.path.basename(f)[:-4]
    res[name] = dets
    best = {}
    for d in dets:
        best[d["label"]] = max(best.get(d["label"], 0), d["score"])
    print(f"[{i}/{len(files)}] {name} {len(dets)} boxes {int((time.time()-t)*1000)} ms best={best}", flush=True)
json.dump(res, open("out/dets.json", "w"), indent=1)
print("saved out/dets.json", flush=True)
