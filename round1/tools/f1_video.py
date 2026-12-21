"""Animated F1 history video (MP4, 1920x1080, 30 fps) from f1_by_version.csv: train, rot and CV lines grow version by
version, a caption names what each version changed, and the y axis zooms in once the scores pass 0.7.
usage: python f1_video.py F1_BY_VERSION.csv OUT.mp4      (needs Pillow and ffmpeg on PATH)"""
import csv, math, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

CSV, OUT = sys.argv[1], sys.argv[2]
W, H, FPS = 1920, 1080, 30
FONT = "C:/Windows/Fonts/LeelawUI.ttf"
FONT_B = "C:/Windows/Fonts/leelawdb.ttf"
f = lambda size, bold=False: ImageFont.truetype(FONT_B if bold else FONT, size)
BG, GRID, INK, MUTED = (16, 20, 26), (40, 48, 58), (232, 236, 240), (140, 152, 166)
SERIES = [("train", "ชุดฝึก", (255, 159, 67)), ("rot", "ชุดหมุน/กลับด้าน", (84, 160, 255)), ("cv", "CV (ภาพที่ไม่เคยเห็น)", (46, 204, 140))]

rows = [r for r in csv.DictReader(open(CSV, encoding="utf-8-sig")) if "cleanup" not in r["version"]]   # same scores as v3
num = lambda v: float(v) if v not in ("", None) else None
data = [{"name": r["version"].replace("ตั้งต้น (ร่างของผู้จัด)", "ร่างตั้งต้น"), "change": r["key_change"],
         **{k: num(r[k]) for k, _, _ in SERIES}} for r in rows]
N = len(data)
L, R, T, B = 150, 190, 215, 300                       # plot margins
PW, PH = W - L - R, H - T - B
xs = [L + PW * i / (N - 1) for i in range(N)]
ZOOM_AT = next(i for i, d in enumerate(data) if d["name"].startswith("DINO-VII"))


def ease(t):
    t = max(0.0, min(1.0, t)); return 0.5 - 0.5 * math.cos(math.pi * t)


def y_range(t_ver):                                    # 0-1 at first, eases to 0.70-1.00 around DINO-VII
    z = ease((t_ver - (ZOOM_AT - 1.2)) / 1.2)
    return 0.0 + 0.70 * z, 1.0


def ypix(v, lo, hi):
    return T + PH * (1 - (v - lo) / (hi - lo))


def frame(t_ver, outro):
    img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
    lo, hi = y_range(t_ver)
    d.text((L, 48), "DINO: F1 เฉลี่ย 11 แบบ จากร่างตั้งต้นถึง DINO-VIII v3", font=f(46, True), fill=INK)
    d.text((L, 112), "SIITec Hackathon 2569 รอบคัดเลือก · OWLv2 + Python/NumPy/OpenCV · ทุกกรอบจาก OWLv2", font=f(26), fill=MUTED)
    step = 0.1 if hi - lo > 0.5 else 0.05
    v = math.ceil(lo / step) * step
    while v <= hi + 1e-9:
        y = ypix(v, lo, hi); d.line([(L, y), (W - R, y)], fill=GRID, width=1)
        d.text((L - 20, y), f"{v:.2f}", font=f(24), fill=MUTED, anchor="rm"); v += step
    if lo > 0.5:
        y = ypix(0.94, lo, hi)
        for x0 in range(L, W - R, 28):
            d.line([(x0, y), (min(x0 + 16, W - R), y)], fill=(255, 107, 107), width=2)
        d.text((L + 12, y - 8), "เป้า 0.94", font=f(24, True), fill=(255, 107, 107), anchor="lb")
    shown = min(N - 1, int(t_ver))
    for i in range(shown + 1):
        a = INK if i == shown else MUTED
        name = data[i]["name"].replace("DINO-", "D-").replace(" cleanup", "c")
        d.text((xs[i], T + PH + 18), name, font=f(19 if i != shown else 22, i == shown), fill=a, anchor="mt")
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay); tips = []
    for key, label, col in SERIES:
        pts = [(i, data[i][key]) for i in range(N) if data[i][key] is not None and i <= t_ver]
        path = []
        for j, (i, v) in enumerate(pts):
            path.append((xs[i], ypix(v, lo, hi)))
            if j + 1 < len(pts) and pts[j + 1][0] > t_ver:
                break
        frac = t_ver - int(t_ver)
        nxt = next(((i, v) for i, v in [(i, data[i][key]) for i in range(N)] if i == int(t_ver) + 1 and v is not None), None)
        if nxt and path and pts and pts[-1][0] == int(t_ver):
            x0, y0 = path[-1]; x1, y1 = xs[nxt[0]], ypix(nxt[1], lo, hi)
            path.append((x0 + (x1 - x0) * ease(frac), y0 + (y1 - y0) * ease(frac)))
        if len(path) > 1:
            ld.line(path, fill=col, width=6, joint="curve")
        for (i, v) in pts:
            if i <= int(t_ver):
                cx, cy = xs[i], ypix(v, lo, hi); ld.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=col)
        if path:
            tx, ty = path[-1]
            val = pts[-1][1] if not (nxt and pts[-1][0] == int(t_ver)) else pts[-1][1] + (nxt[1] - pts[-1][1]) * ease(frac)
            tips.append([tx, ty, val, col])
    clip = Image.new("L", (W, H), 0); ImageDraw.Draw(clip).rectangle([L - 10, T - 12, W - R + 10, T + PH + 12], fill=255)
    img.paste(lay, (0, 0), Image.composite(lay.getchannel("A"), Image.new("L", (W, H), 0), clip))
    tips = [t for t in tips if T - 12 <= t[1] <= T + PH + 12]
    tips.sort(key=lambda t: t[1])
    for k in range(1, len(tips)):                    # keep value labels at least 34 px apart
        tips[k][1] = max(tips[k][1], tips[k - 1][1] + 34)
    for tx, ty, val, col in tips:
        d.text((min(tx + 14, W - R + 18), ty), f"{val:.4f}", font=f(26, True), fill=col, anchor="lm")
    lx = L
    for key, label, col in SERIES:
        d.rounded_rectangle([lx, 168, lx + 28, 180], 3, fill=col)
        d.text((lx + 38, 174), label, font=f(24), fill=INK, anchor="lm"); lx += 60 + d.textlength(label, font=f(24))
    cur = data[shown]
    box_t = H - 175
    d.rounded_rectangle([L, box_t, W - R, H - 40], 16, fill=(26, 32, 40))
    d.text((L + 28, box_t + 22), cur["name"], font=f(40, True), fill=INK)
    vals = "   ".join(f"{lab.split(' ')[0]} {cur[k]:.4f}" for k, lab, _ in SERIES if cur[k] is not None)
    d.text((W - R - 28, box_t + 30), vals, font=f(28), fill=MUTED, anchor="ra")
    msg = "ร่างของผู้จัด: ทักผิดเกือบทุกกรอบ" if shown == 0 else cur["change"]
    if outro:
        msg = "ผ่าน 0.94 ทุกชุด · CV 0.9046 · กรอบที่ไม่ใช่ OWLv2 = 0 · ตรวจกติกาครบ 3 ข้อ"
    d.text((L + 28, box_t + 86), msg[:95], font=f(30), fill=INK)
    return img


frames_per_version, hold_end = 30, 4 * FPS
total = int((N - 1) * frames_per_version + FPS + hold_end)
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags",
                         "+faststart", OUT], stdin=subprocess.PIPE)
for k in range(total):
    t = max(0.0, (k - FPS) / frames_per_version)          # one second still on the draft first
    t = min(t, N - 1)
    proc.stdin.write(frame(t, k >= total - hold_end).tobytes())
proc.stdin.close(); proc.wait()
print(f"wrote {OUT}: {total} frames, {total / FPS:.1f} s")
