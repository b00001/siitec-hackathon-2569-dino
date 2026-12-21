"""Joins the three talk clips into one video (white shirt, black shirt, yellow collar), adds a closing section on where
OWLv2 could be used next (silent, narrated later) and the AI-use card.
Between parts: the Game of Life wipe from the opening clip (flash_fade.py): a band of pixel blocks tilted 30 degrees
sweeps left to right; inside it live cells follow Conway's rules (new cells seeded at the front, thinning behind) and
show the picture recoloured (HSV as RGB, or channels swapped); ahead of the band is the old part, behind it the new one.
Between two talk clips the wipe runs over the last frame of one and the first frame of the next (0.88 s of silence);
into the closing section and the AI card it runs over their first frames.
Closing section: OWLv2 (google/owlv2-base-patch16-ensemble) run on one frame of each speaker's raw clip with
everyday prompts; boxes and scores in round1/data/talk/owl_rooms.json (best box per prompt).
In front: the opening clip (flash_fade.py, ends on the DINO-VIII v3 title and the team name) fitted so the whole video
is TALK_TOTAL seconds (default 179 = 2:59): its first 8 s (the wall of pictures building up) play faster or slower, the
title and the team name at normal speed; then the same wipe into the first speaker.
The intro gets its sound from intro_sound.py (bed, riser into the title hit, glitch, glint on the team name, whoosh
over the wipe into the first speaker).
Loudness: each speaker is brought to -16 LUFS plus TALK_LOUD (per speaker, LU; default 0,0,2: the third a little louder)
with a two-pass loudnorm (talk_audio.norm_filter, written by Gemini Neon).
usage: python talk_join.py OUT.mp4 INTRO.mp4 CLIP1 CLIP2 CLIP3"""
import json, math, os, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np
for _dll in (os.environ.get("TALK_FRIBIDI_DIR"), "C:/Program Files/Webots/msys64/mingw64/bin"):
    if _dll and os.path.exists(os.path.join(_dll, "libfribidi-0.dll")):
        os.add_dll_directory(_dll); os.environ["PATH"] = _dll + os.pathsep + os.environ["PATH"]
        break
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

OUT, INTRO, CLIPS = sys.argv[1], sys.argv[2], sys.argv[3:6]
TOTAL = float(os.environ.get("TALK_TOTAL", "179"))
INTRO_FAST = 8.0                                           # the intro's title starts dimming the wall at 8.27 s
sys.path.insert(0, str(Path(__file__).resolve().parent))
from talk_audio import norm_filter
import intro_sound
LOUD = [float(x) for x in os.environ.get("TALK_LOUD", "0,0,2").split(",")]
ROOT = Path(__file__).resolve().parents[2]
HOME = os.environ.get("TALK_HOME", str(Path.home()))
W, H, FPS = 1280, 720, 25
TR = 22                                                    # wipe length in frames
END_S, AI_S = 10.0, 8.5                                    # closing section, AI card (seconds)
LAYOUT = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
_FC = {}


def fnt(s, b=False, m=False):
    key = (s, b, m)
    if key not in _FC:
        path = "C:/Windows/Fonts/consola.ttf" if m else ("C:/Windows/Fonts/LeelaUIb.ttf" if b else "C:/Windows/Fonts/LeelawUI.ttf")
        _FC[key] = ImageFont.truetype(path, s, layout_engine=LAYOUT)
    return _FC[key]


BG, WIN_BG, BAR = (17, 19, 23), (30, 32, 37), (46, 48, 54)
INK, MUTED = (232, 234, 238), (150, 156, 166)
GREEN, YELLOW, CYAN, PINK, ORANGE = (46, 214, 140), (255, 184, 48), (90, 200, 250), (255, 92, 190), (255, 150, 60)
ease = lambda x: 1 - (1 - min(1.0, max(0.0, x))) ** 3
clamp = lambda x: min(1.0, max(0.0, x))


def back_out(x):
    x = clamp(x); c = 1.7
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


# ---- Game of Life wipe ------------------------------------------------------------------------------------------------
BS = 16
GW, GH = W // BS, H // BS
SLANT = math.tan(math.radians(30))                         # the band leans 30 degrees from vertical, as in the opening
gy_, gx_ = np.mgrid[:GH, :GW]
U = gx_ + (GH - 1 - gy_) * SLANT                           # position along the sweep, constant along a slanted line
U_MAX, BAND = float(U.max()), 24.0
KIND = np.random.default_rng(4).integers(0, 2, (GH, GW)).astype(bool)
SWITCH = np.random.default_rng(7).uniform(0.25, 0.8, (GH, GW))   # where inside the band each block turns to the new part
up = lambda m: np.repeat(np.repeat(m, BS, 0), BS, 1)
KIND_UP = up(KIND)


def life_step(g):
    p = np.pad(g, 1).astype(np.uint8)
    n = sum(p[1 + dy:1 + dy + GH, 1 + dx:1 + dx + GW] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    return (n == 3) | (g & (n == 2))


class Wipe:
    def __init__(self, seed):
        self.g = np.zeros((GH, GW), bool)
        self.rng = np.random.default_rng(seed)

    def frame(self, a, b, i):
        """frame i (0..TR-1) of the wipe from picture a to picture b (H x W x 3 uint8)"""
        front = (i + 1) / TR * (U_MAX + BAND * 1.2)
        behind = front - U                                 # 0 at the front of the band, grows towards its back
        inb = (behind >= 0) & (behind < BAND)
        seed = self.rng.random((GH, GW)) < np.where(inb, 0.62 - 0.5 * behind / BAND, 0.0)
        self.g = (life_step(self.g) | seed) & (behind >= 0) & (behind < BAND * 1.15)
        base = np.where(up(behind > SWITCH * BAND)[..., None], b, a)
        hsv, swap = cv2.cvtColor(base, cv2.COLOR_RGB2HSV), base[..., [2, 0, 1]]
        live = up(self.g)
        out = base.copy()
        out[live & KIND_UP] = hsv[live & KIND_UP]
        out[live & ~KIND_UP] = swap[live & ~KIND_UP]
        return out


# ---- pieces drawn here ------------------------------------------------------------------------------------------------
def window(lay, x0, y0, w, h, title, u=1.0):
    """macOS window with shadow at (x0, y0), w x h including the 30 px title bar; u = how far it has popped in"""
    a = int(255 * u)
    dy = int(18 * (1 - ease(u)))
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([x0 + 4, y0 + 10 + dy, x0 + w + 4, y0 + h + 14 + dy], 12, fill=(0, 0, 0, int(140 * u)))
    lay.alpha_composite(sh.filter(ImageFilter.GaussianBlur(10)))
    d = ImageDraw.Draw(lay, "RGBA")
    d.rounded_rectangle([x0, y0 + dy, x0 + w, y0 + h + dy], 12, fill=WIN_BG + (a,), outline=(70, 73, 80, a))
    d.rounded_rectangle([x0, y0 + dy, x0 + w, y0 + 30 + dy], 12, fill=BAR + (a,))
    d.rectangle([x0, y0 + 18 + dy, x0 + w, y0 + 30 + dy], fill=BAR + (a,))
    for k, c in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
        d.ellipse([x0 + 12 + k * 20, y0 + 9 + dy, x0 + 24 + k * 20, y0 + 21 + dy], fill=c + (a,))
    d.text((x0 + w / 2, y0 + 15 + dy), title, font=fnt(15, True), fill=(220, 224, 230, a), anchor="mm")
    return dy


def grab(src, t):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", src, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-"], capture_output=True).stdout
    return Image.frombytes("RGB", (W, H), raw)


def last_frame(src):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.5", "-i", src, "-vf", f"scale={W}:{H}", "-update", "1",
                        f"{td}/last.png"], check=True)
        return np.asarray(Image.open(f"{td}/last.png").convert("RGB")).copy()


ROOMS = json.load(open(ROOT / "round1" / "data" / "talk" / "owl_rooms.json", encoding="utf-8"))
WHO = ["white", "black", "yellow"]
PW, PH = 392, 221
ROOM_PIC = {w: grab(f"{HOME}/{ROOMS[w]['source']}", ROOMS[w]["time"]).resize((PW, PH), Image.LANCZOS) for w in WHO}
PROMPT_COL = [GREEN, CYAN]


def closing(t):
    """the closing section at t seconds: OWLv2 finds whatever it is asked for in the speakers' own rooms"""
    lay = Image.new("RGBA", (W, H), BG + (255,))
    d = ImageDraw.Draw(lay, "RGBA")
    u = ease((t - 0.3) / 0.6)
    d.text((W / 2, 70 - 10 * (1 - u)), "การนำไปใช้ต่อ", font=fnt(46, True), fill=INK + (int(255 * u),), anchor="mm")
    u = ease((t - 0.6) / 0.6)
    d.text((W / 2, 122), "พิมพ์คำว่าอยากหาอะไร OWLv2 ก็หากรอบให้ได้เลย โดยไม่ต้องเทรนใหม่", font=fnt(22), fill=MUTED + (int(255 * u),), anchor="mm")
    for n, who in enumerate(WHO):
        x0, y0 = 40 + n * (PW + 22), 168
        u = clamp((t - 0.9 - 0.2 * n) / 0.3)
        if u <= 0:
            continue
        dy = window(lay, x0, y0, PW, PH + 30, f"OWLv2 · คลิปที่ {n + 1}", u)
        pic = ROOM_PIC[who].convert("RGBA")
        if u < 1:
            pic.putalpha(int(255 * u))
        lay.alpha_composite(pic, (x0, y0 + 30 + dy))
        d = ImageDraw.Draw(lay, "RGBA")
        k = PW / ROOMS[who]["width"]
        for r, f in enumerate(ROOMS[who]["found"]):
            ts = 1.9 + (r * 3 + n) * 0.95                      # one prompt at a time, window by window
            col = PROMPT_COL[r]
            cy = y0 + PH + 30 + 34 + r * 48
            if t >= 0.9 + 0.2 * n + 0.2:                       # the prompt row under the window
                d.rounded_rectangle([x0, cy - 19, x0 + PW, cy + 19], 9, fill=(26, 28, 33), outline=(col if t >= ts else (70, 73, 80)) + (255,))
                typed = f["prompt"][:int(len(f["prompt"]) * clamp((t - ts) / 0.45))] if t >= ts else ""
                caret = "_" if ts <= t < ts + 0.6 and int(t * 4) % 2 == 0 else ""
                d.text((x0 + 14, cy), "คำค้น", font=fnt(15), fill=MUTED, anchor="lm")
                d.text((x0 + 70, cy), typed + caret, font=fnt(20, m=True), fill=INK, anchor="lm")
            tb = t - ts - 0.5
            if tb >= 0:                                        # the box OWLv2 gave, popping out from its centre
                s = back_out(tb / 0.35)
                b = [max(0.0, f["box"][0] * k), max(0.0, f["box"][1] * k), min(PW - 1.0, f["box"][2] * k), min(PH - 1.0, f["box"][3] * k)]
                cx, cyb, hw, hh = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2 * s, (b[3] - b[1]) / 2 * s
                X, Y = x0, y0 + 30 + dy
                d.rectangle([X + cx - hw, Y + cyb - hh, X + cx + hw, Y + cyb + hh], outline=col, width=3)
                sc = f["score"] * clamp(tb / 0.4)
                lab = f"{f['prompt']} {sc:.2f}"
                lw = d.textlength(lab, font=fnt(14, True)) + 10
                lx = min(X + b[0], X + PW - lw)
                ly = Y + b[1] - 20 if b[1] > 22 else Y + b[3] + 2
                if s > 0.9:
                    d.rectangle([lx, ly, lx + lw, ly + 19], fill=col)
                    d.text((lx + 5, ly + 9), lab, font=fnt(14, True), fill=(12, 14, 18), anchor="lm")
                d.text((x0 + PW - 12, cy), f"{sc:.2f}", font=fnt(18, True), fill=col, anchor="rm")
    u = ease((t - 8.0) / 0.6)
    if u > 0:
        d = ImageDraw.Draw(lay, "RGBA")
        d.text((W / 2, 668), "ตรวจจับสิ่งต่างๆ ได้ แค่เปลี่ยนคำค้น", font=fnt(30, True), fill=YELLOW + (int(255 * u),), anchor="mm")
    return np.asarray(lay.convert("RGB"))


AI_LINES = [  # (segments of (text, colour, mono)), gap before the line
    ([("ในงานนี้ผู้เข้าร่วมแข่งขันได้ใช้งาน AI ในการช่วยปรับแก้และต่อเติมแนวคิด", INK, False)], 0),
    ([("ที่มาจากผู้เข้าร่วมแข่งขันเอง", INK, False)], 0),
    ([("ผู้เข้าร่วมแข่งขันได้ตรวจสอบโค้ดที่เกิดจาก Generative AI และบันทึกประวัติการแก้ไขไว้ที่", INK, False)], 20),
    ([("https://github.com/b00001/SIITecHA_diNOO", CYAN, True)], 0),
    ([("โดยใช้เวอร์ชันล่าสุดคือ ", INK, False), ("dino_viii", GREEN, True), (" และมีคะแนน ", INK, False), ("0.946", GREEN, False),
      (" บน Google Colab", INK, False)], 0),
    ([("ในการใช้งานเพื่อการหาค่าเกณฑ์ที่เหมาะสม มีการใช้ ", INK, False), ("Loop Engineering", YELLOW, False)], 20),
    ([("เข้ามาช่วยเพื่อทุ่นแรงในการตรวจสอบค่าเอง", INK, False)], 0),
]


def ai_card(t):
    lay = Image.new("RGBA", (W, H), BG + (255,))
    u = ease((t - 0.3) / 0.6)
    ImageDraw.Draw(lay, "RGBA").text((W / 2, 72 - 10 * (1 - u)), "บทบาทของ AI", font=fnt(46, True), fill=INK + (int(255 * u),), anchor="mm")
    x0, y0, w, h = 110, 128, W - 220, 520
    u = clamp((t - 0.7) / 0.3)
    if u > 0:
        dy = window(lay, x0, y0, w, h, "ai_role.md", u)
        d = ImageDraw.Draw(lay, "RGBA")
        y = y0 + 30 + 52 + dy
        for n, (segs, gap) in enumerate(AI_LINES):
            y += gap
            q = ease((t - 1.0 - n * 0.22) / 0.4)
            if q > 0:
                x = x0 + 44
                for txt, col, m in segs:
                    f = fnt(23, m=m) if not m else fnt(22, m=True)
                    d.text((x + 14 * (1 - q), y), txt, font=f, fill=col + (int(255 * q),), anchor="lm")
                    x += d.textlength(txt, font=f)
                assert x < x0 + w - 30, segs                # every line fits the window
            y += 58
    return np.asarray(lay.convert("RGB"))


# ---- assemble ------------------------------------------------------------------------------------------------------------
def encode(path, frames, n, audio=None):
    """n frames from frames(i); audio: (wav, start seconds) or silence"""
    ain = ["-ss", f"{audio[1]:.3f}", "-i", audio[0]] if audio else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            *ain, "-map", "0:v", "-map", "1:a", "-t", f"{n / FPS:.3f}",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac", "-b:a", "160k", path], stdin=subprocess.PIPE)
    for i in range(n):
        enc.stdin.write(np.ascontiguousarray(frames(i)).tobytes())
    enc.stdin.close(); enc.wait()


def duration(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p],
                                capture_output=True, text=True).stdout)


def fit_intro(src, out, length, wav=None):
    """src at 1280x720 25 fps, silent, exactly length seconds: the part before INTRO_FAST re-timed, the rest as it is
    (if even the rest is too long, the whole clip is re-timed; if there is time over, the last frame holds)"""
    d = duration(src)
    rest = d - INTRO_FAST
    speed, fast = 1.0, INTRO_FAST
    if length >= d:
        vf = f"[0:v]fps={FPS},scale={W}:{H},setsar=1,tpad=stop_mode=clone:stop_duration={length - d:.3f}[v]"
    elif length > rest + 1.0:
        f_ = speed = (length - rest) / INTRO_FAST
        vf = (f"[0:v]trim=0:{INTRO_FAST},setpts=(PTS-STARTPTS)*{f_:.5f}[a];[0:v]trim={INTRO_FAST},setpts=PTS-STARTPTS[b];"
              f"[a][b]concat=n=2:v=1,fps={FPS},scale={W}:{H},setsar=1[v]")
    else:
        vf = f"[0:v]setpts=PTS*{length / d:.5f},fps={FPS},scale={W}:{H},setsar=1[v]"
        speed, fast = length / d, d
    n = int(round(length * FPS))
    info = intro_sound.render(wav, n / FPS, TR / FPS, speed, fast)
    print(f"intro sound: title hit at {info['title']:.2f} s, team name at {info['swap']:.2f} s, {info['lufs']:.1f} LUFS")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-i", wav, "-filter_complex", vf,
                    "-map", "[v]", "-map", "1:a", "-frames:v", str(n), "-t", f"{n / FPS:.3f}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "18", "-c:a", "aac", "-b:a", "160k", out], check=True)
    return n / FPS


if __name__ == "__main__":
    snap = os.environ.get("TALK_SNAP")
    with tempfile.TemporaryDirectory() as td:
        talk = sum(duration(c) for c in CLIPS)
        intro_len = TOTAL - (talk + 3 * TR / FPS + END_S + AI_S)
        intro_len = fit_intro(INTRO, f"{td}/intro.mp4", intro_len, f"{td}/intro.wav")
        print(f"speech {talk:.2f} s · intro fitted to {intro_len:.2f} s (from {duration(INTRO):.2f} s)")
        a, b = last_frame(f"{td}/intro.mp4"), np.asarray(grab(CLIPS[0], 0))
        wp = Wipe(20)
        encode(f"{td}/wipe_in.mp4", lambda i: wp.frame(a, b, i), TR, audio=(f"{td}/intro.wav", intro_len))
        parts = [f"{td}/intro.mp4", f"{td}/wipe_in.mp4"]
        for n, clip in enumerate(CLIPS):
            parts.append(clip)
            nxt = None
            if n + 1 < len(CLIPS):                         # talk to talk: last frame of one, first frame of the next
                a, b = last_frame(clip), np.asarray(grab(CLIPS[n + 1], 0))
                wp = Wipe(n)
                p = f"{td}/wipe{n}.mp4"; encode(p, lambda i: wp.frame(a, b, i), TR); parts.append(p)
        a = last_frame(CLIPS[-1]); wp = Wipe(10)
        ne = int(END_S * FPS)
        p = f"{td}/closing.mp4"; encode(p, lambda i: wp.frame(a, closing(i / FPS), i) if i < TR else closing(i / FPS), ne); parts.append(p)
        a = closing((ne - 1) / FPS); wp = Wipe(11)
        na = int(AI_S * FPS)

        def ai_frame(i):
            f = wp.frame(a, ai_card(i / FPS), i) if i < TR else ai_card(i / FPS)
            fade = clamp((na - 1 - i) / 15)                # last 0.6 s fades to black
            return (f * fade).astype(np.uint8) if fade < 1 else f
        p = f"{td}/ai.mp4"; encode(p, ai_frame, na); parts.append(p)
        if snap:
            for nm, f in (("closing_3", closing(3.0)), ("closing_9", closing(9.0)), ("ai_8", ai_card(8.0))):
                Image.fromarray(f).save(f"{snap}/{nm}.jpg", quality=88)
            a, b, wp = last_frame(CLIPS[0]), np.asarray(grab(CLIPS[1], 0)), Wipe(0)
            for i in range(TR):                            # the cells evolve frame by frame, so step through them all
                f = wp.frame(a, b, i)
                if i in (5, 11, 16):
                    Image.fromarray(f).save(f"{snap}/wipe_{i}.jpg", quality=88)
        cmd = ["ffmpeg", "-y", "-v", "error"]
        for p in parts:
            cmd += ["-i", p]
        norm = {c: norm_filter(c, target=-16.0 + LOUD[n]) + "," for n, c in enumerate(CLIPS)}  # the three speakers recorded at different levels: same loudness
        for c in CLIPS:
            print("loudness:", os.path.basename(c), norm[c])
        fl = "".join(f"[{i}:v]fps={FPS},scale={W}:{H},setsar=1,format=yuv420p[v{i}];"
                     f"[{i}:a]{norm.get(parts[i], '')}aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{i}];"
                     for i in range(len(parts)))
        fl += "".join(f"[v{i}][a{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=1[v][a]"
        subprocess.run(cmd + ["-filter_complex", fl, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                              "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", OUT], check=True)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", OUT], capture_output=True, text=True).stdout)
    print(f"text layout: {'raqm (Thai shaped)' if LAYOUT == ImageFont.Layout.RAQM else 'basic'}")
    print(f"wrote {OUT}: {dur:.2f} s (target {TOTAL:.0f} s, {'under' if dur <= 180 else 'OVER'} 3 minutes)")
    assert dur <= 180
