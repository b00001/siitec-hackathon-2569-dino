"""One-file gallery of a picture set with a folder's kept boxes and the answer boxes, for reading on a phone.
usage: python var_gallery.py SET_FOLDER CANDS32.json CANDS16.json SCRIPT_FOLDER OUT.html [VERSION_LABEL]
A set without picture variants (the organizers' training set, the one Colab scores) is grouped by part instead.
Every picture is embedded as a small JPEG; boxes are drawn in SVG over it (fp32 and fp16 results, switchable)."""
import base64, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.environ.get("SIITEC_ORG", "C:/Users/zcban/siitec-org"))
import siitec_owl as so

folder, c32f, c16f, sfolder, out_path = sys.argv[1:6]
d = json.load(open(os.path.join(folder, "labels.json")))
set_name = os.path.basename(folder.rstrip("/\\"))
pick = lambda j: j[set_name] if set_name in j else next(iter(j.values()))
cands = {"fp32": pick(json.load(open(c32f))), "fp16": pick(json.load(open(c16f)))}
VARIANTS = any("variant" in r for r in d["images"])
group = lambda r: r["variant"].split("+")[0] if VARIANTS else r["category"]
ns = {"np": np, "cv2": cv2}
exec(compile(open(os.path.join(sfolder, "script.py"), encoding="utf-8").read(), "<script>", "exec"), ns)
ns["_STORE"] = {}
version = sys.argv[6] if len(sys.argv) > 6 else open(os.path.join(sfolder, "script.py"), encoding="utf-8").read().splitlines()[1].split(":")[0].split("(")[0].strip()


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


short = lambda l: l.split("_", 1)[1]
pics, found = [], {"fp32": [], "fp16": []}
for r in d["images"]:
    bgr = cv2.imread(os.path.join(folder, "images", r["file"]))
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    k = 360 / max(W, H)
    th = cv2.resize(bgr, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
    jpg = base64.b64encode(cv2.imencode(".jpg", th, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()).decode()
    gt = [{"l": short(g["label"]), "b": [round(v * k, 1) for v in g["box"]]} for g in r["boxes"]]
    rec = {"f": r["file"], "cat": r["category"], "v": r.get("variant", ""), "g": group(r), "w": th.shape[1], "h": th.shape[0], "img": jpg, "gt": gt}
    for mode in ("fp32", "fp16"):
        ds = cands[mode].get(r["file"], [])
        out = ns["my_filter"](img, [dict(x, box=list(x["box"])) for x in ds])
        found[mode].append(out)
        kept, miss = [], 0
        for x in out:
            hit = any(g["label"] == x["label"] and iou(x["box"], g["box"]) >= 0.3 for g in r["boxes"])
            kept.append({"l": short(x["label"]), "s": round(x["score"], 3), "b": [round(v * k, 1) for v in x["box"]], "ok": hit})
        for g in r["boxes"]:
            miss += not any(x["label"] == g["label"] and iou(x["box"], g["box"]) >= 0.3 for x in out)
        rec[mode] = {"k": kept, "miss": miss, "fa": sum(not x["ok"] for x in kept)}
    pics.append(rec)
score = {m: round(so.evaluate(d["images"], found[m], d["classes"])[0], 4) for m in found}
by_var = {}
for m in found:
    groups = {}
    for r, o in zip(d["images"], found[m]):
        groups.setdefault(group(r), ([], []))
        groups[group(r)][0].append(r)
        groups[group(r)][1].append(o)
    by_var[m] = {g: round(so.evaluate(rs, os_, d["classes"])[0], 3) for g, (rs, os_) in sorted(groups.items())}
DESC = ("ภาพชุดฝึกที่ปรับแสง คอนทราสต์ JPEG เบลอ ย่อ และหมุน/กลับด้าน ใช้ทดสอบเท่านั้น ไม่เคยใช้ปรับค่าใดๆ แตะภาพเพื่อดูขนาดใหญ่และรายละเอียด"
        if VARIANTS else "ชุดฝึกของผู้จัด ชุดเดียวกับที่ Colab ให้คะแนน · fp16 คือแบบที่ Colab (T4) รัน · แตะภาพเพื่อดูขนาดใหญ่และรายละเอียด")
data = {"version": version, "set": set_name, "score": score, "byVar": by_var, "pics": pics, "desc": DESC,
        "groupLabel": "การปรับภาพ" if VARIANTS else "ชิ้นงาน"}

TEMPLATE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "var_gallery_page.html"), encoding="utf-8").read()
page = TEMPLATE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
open(out_path, "w", encoding="utf-8", newline="").write(page)
print(f"wrote {out_path}: {os.path.getsize(out_path) / 1e6:.2f} MB, {len(pics)} pictures, score {score}")
