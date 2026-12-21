"""Sound for the opening clip (flash_fade.py) as talk_join.py fits it: a soft bed under the wall of pictures, a riser
that ends on the DINO-VIII v3 title, a hit and a glitch as the title's glitch sweep starts, a glint when the team name
takes its place, and a fast whoosh over the Game of Life wipe into the first speaker. The sounds are the synthesized
library in story-studio/assets/sfx (scripts/make_fx.py there: no samples, no licences).
Event times follow the intro's frames (TITLE, SWAP at 30 fps in flash_fade.py) through talk_join's re-timing: the
first `fast` seconds of the intro play `speed` times as long, the rest as they are.
usage (from talk_join.py): render(out_wav, intro_len, wipe_len, speed, fast)"""
import os, subprocess
import numpy as np

SFX = os.environ.get("TALK_SFX", os.path.join(os.path.expanduser("~"), "story-studio", "assets", "sfx"))
SR = 48000
TITLE, SWAP, SRC_FPS = 268, 328, 30                         # flash_fade.py: the title appears, the team name replaces it
LUFS = -19.0                                                # a little under the speakers (-16), it is a backdrop


def load(name):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{SFX}/{name}.wav", "-ar", str(SR), "-ac", "2", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def render(out_wav, intro_len, wipe_len, speed, fast):
    """speed: how much longer the intro's first `fast` seconds play (talk_join's re-timing)"""
    out_t = lambda src_s: src_s * speed if src_s < fast else fast * speed + (src_s - fast)
    t_title, t_swap = out_t(TITLE / SRC_FPS), out_t(SWAP / SRC_FPS)
    total = intro_len + wipe_len
    mix = np.zeros((int(round(total * SR)), 2), np.float32)

    def put(name, at, vol, fade_out=0.0):
        s = load(name) * vol
        if at < 0:                                          # starts before the video: keep only its end
            s = s[int(-at * SR):]; at = 0.0
        i = int(at * SR)
        s = s[:max(0, len(mix) - i)]
        if fade_out:
            n = min(len(s), int(fade_out * SR)); s[len(s) - n:] *= np.linspace(1, 0, n)[:, None]
        mix[i:i + len(s)] += s

    bed = load("bed-glow")[:len(mix)] * 0.22                 # soft bed, in over 0.5 s and out with the wipe
    n_in, n_out = int(0.5 * SR), int((wipe_len + 0.3) * SR)
    bed[:n_in] *= np.linspace(0, 1, n_in)[:, None]
    bed[len(bed) - n_out:] *= np.linspace(1, 0, n_out)[:, None]
    mix[:len(bed)] += bed
    put("riser", t_title - 4.0, 0.45)                       # the riser's 4 s end on the title
    put("hit", t_title, 0.7)
    put("glitch", t_title + 0.05, 0.35)                     # the glitch sweep starts with the title
    put("glint", t_swap, 0.45)
    put("whoosh-fast", intro_len - 0.05, 0.5)               # across the wipe into the first speaker
    tmp = out_wav + ".raw.wav"
    _write(tmp, mix)
    # level the whole thing to LUFS with a single gain (no dynamics): measure, then scale
    st = subprocess.run(["ffmpeg", "-hide_banner", "-i", tmp, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    summ = st[st.rindex("Summary"):]
    i_ = float(summ.split("I:")[1].split("LUFS")[0]); tp = float(summ.split("Peak:")[1].split("dBFS")[0])
    g = min(LUFS - i_, -1.5 - tp)                           # never past -1.5 dBTP
    _write(out_wav, mix * 10 ** (g / 20))
    os.remove(tmp)
    return dict(title=t_title, swap=t_swap, lufs=i_ + g, gain_db=g)


def _write(path, x):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm)
