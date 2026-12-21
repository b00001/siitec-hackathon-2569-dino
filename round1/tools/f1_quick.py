"""Short F1 clip: one orange line (train F1) shoots from the starting draft to DINO-VIII v3 in 3 seconds, fast at
first and slowing at the end, on a fixed 0.000-1.000 axis. The last point is the Colab score (0.946).
usage: python f1_quick.py F1_BY_VERSION.csv OUT.mp4 [LAST_SCORE]      (needs Pillow and ffmpeg)"""
import csv, math, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

CSV, OUT = sys.argv[1], sys.argv[2]
LAST = float(sys.argv[3]) if len(sys.argv) > 3 else 0.946
W, H, FPS, DRAW_S, HOLD_S = 1920, 1080, 30, 3.0, 2.0
f = lambda s, b=False: ImageFont.truetype("C:/Windows/Fonts/" + ("leelawdb.ttf" if b else "LeelawUI.ttf"), s)
BG, GRID, MUTED, ORANGE = (16, 20, 26), (52, 61, 73), (222, 228, 236), (255, 159, 67)

rows = [r for r in csv.DictReader(open(CSV, encoding="utf-8-sig")) if "cleanup" not in r["version"]]
names = [r["version"].replace("ตั้งต้น (ร่างของผู้จัด)", "v0").replace("v7 / v7_clean", "v7").replace("DINO-", "D-")
         for r in rows]
vals = [float(r["train"]) for r in rows]
vals[-1] = LAST                                         # DINO-VIII v3 as scored on Colab
N = len(vals)
L, R, T, B = 170, 150, 60, 190
PW, PH = W - L - R, H - T - B
pts = [(L + PW * i / (N - 1), T + PH * (1 - v)) for i, v in enumerate(vals)]
seg = [math.dist(pts[i], pts[i + 1]) for i in range(N - 1)]
total_len = sum(seg)


def base():
    img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
    for k in range(11):
        v = k / 10; y = T + PH * (1 - v)
        d.line([(L, y), (W - R, y)], fill=GRID, width=1)
        d.text((L - 20, y), f"{v:.3f}", font=f(34, True), fill=MUTED, anchor="rm")
    for i, ((x, _), n) in enumerate(zip(pts, names)):          # two staggered rows so the larger labels fit
        y = T + PH + 22 + (44 if i % 2 else 0)
        d.line([(x, T + PH), (x, y - 4)], fill=GRID, width=2)
        d.text((x, y), n, font=f(30, True), fill=MUTED, anchor="mt")
    return img


BASE = base()
frames = int((DRAW_S + HOLD_S) * FPS)
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for k in range(frames):
    t = min(1.0, k / (DRAW_S * FPS))
    p = 1 - (1 - t) ** 3                                # fast at first, slow at the end
    reach = p * total_len
    img = BASE.copy(); d = ImageDraw.Draw(img)
    path, acc, tip_v = [pts[0]], 0.0, vals[0]
    for i, s in enumerate(seg):
        if acc + s <= reach:
            path.append(pts[i + 1]); acc += s; tip_v = vals[i + 1]
        else:
            u = (reach - acc) / s if s else 0
            path.append((pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u))
            tip_v = vals[i] + (vals[i + 1] - vals[i]) * u
            break
    if len(path) > 1:
        d.line(path, fill=ORANGE, width=7, joint="curve")
    tx, ty = path[-1]
    d.ellipse([tx - 10, ty - 10, tx + 10, ty + 10], fill=ORANGE)
    d.text((tx + 18, ty), f"{tip_v:.3f}", font=f(44, True), fill=ORANGE, anchor="lm")
    proc.stdin.write(img.tobytes())
proc.stdin.close(); proc.wait()
print(f"wrote {OUT}: {frames} frames, {frames / FPS:.1f} s, last {LAST}")
