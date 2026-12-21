#!/usr/bin/env python3
"""Audio processing utilities for a 3-speaker Thai talk video.

Subcommands:
    python talk_audio.py deadair IN OUT.json
    python talk_audio.py cut IN KEEP.json OUT.mov
    python talk_audio.py measure IN [IN ...]
    python talk_audio.py filter IN [--target -16.0] [--tp -1.5]
    python talk_audio.py check
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


WORK_DIR = Path(__file__).resolve().parent
SPEAKER1_PATH = Path(r"C:\Users\zcban\story-studio\output\i8TJ-d7g_edited.mp4")
SPEAKER2_PATH = Path(r"C:\Users\zcban\story-studio\output\4LJfVzuD_edited.mp4")
SPEAKER3_RAW_PATH = WORK_DIR / "clip3_raw.mov"

DEFAULT_FPS = 25
MIN_PAUSE_SEC = 0.35
PAD_SIDE_SEC = 0.12
EDGE_PAD_SEC = 0.10
MIN_SPEECH_BURST_SEC = 0.08
FADE_SEC = 0.010


def _run(cmd: list[str], capture_binary: bool = False) -> subprocess.CompletedProcess:
    """Run a subprocess command and raise a descriptive error on failure."""
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=not capture_binary,
        encoding=None if capture_binary else "utf-8",
        errors=None if capture_binary else "replace",
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace") if capture_binary else res.stderr
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{err}")
    return res


def probe_media(path: str | Path) -> dict[str, Any]:
    """Return duration and stream metadata via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = _run(cmd)
    data = json.loads(res.stdout)
    fmt_dur = float(data["format"]["duration"])
    v_dur = None
    a_dur = None
    a_sr = 48000
    a_ch = 2
    for st in data.get("streams", []):
        ctype = st.get("codec_type")
        if ctype == "video" and v_dur is None:
            if "duration" in st:
                v_dur = float(st["duration"])
        elif ctype == "audio" and a_dur is None:
            if "duration" in st:
                a_dur = float(st["duration"])
            if "sample_rate" in st:
                a_sr = int(st["sample_rate"])
            if "channels" in st:
                a_ch = int(st["channels"])
    return {
        "duration": fmt_dur,
        "video_duration": v_dur if v_dur is not None else fmt_dur,
        "audio_duration": a_dur if a_dur is not None else fmt_dur,
        "sample_rate": a_sr,
        "channels": a_ch,
    }


def _decode_analysis_audio(path: str | Path, sr: int = 16000) -> np.ndarray:
    """Decode highpass-filtered mono float32 PCM for speech/pause detection."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-af",
        "highpass=f=120",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    res = _run(cmd, capture_binary=True)
    return np.frombuffer(res.stdout, dtype=np.float32).astype(np.float64)


def detect_speech_mask(
    path: str | Path,
    sr: int = 16000,
    hop_sec: float = 0.01,
    win_sec: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Detect speech frames using an adaptive RMS threshold relative to clip levels.

    Returns (speech_mask, db_frames, stats) where frame i covers
    [i * hop_sec, i * hop_sec + win_sec].
    """
    x = _decode_analysis_audio(path, sr=sr)
    hop = int(round(sr * hop_sec))
    win = int(round(sr * win_sec))
    if len(x) < win:
        return np.ones(1, dtype=bool), np.array([-100.0]), {
            "speech_db": -100.0,
            "noise_db": -100.0,
            "thresh_db": -100.0,
            "hop_sec": hop_sec,
            "win_sec": win_sec,
        }

    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)

    speech_db = float(np.percentile(db, 90))
    noise_db = float(np.percentile(db, 10))
    # Threshold relative to this clip's speech level, lifted safely above its room noise floor
    # while never exceeding speech_db - 10 dB (so clips with little silence still work).
    thresh_db = min(speech_db - 10.0, max(speech_db - 14.0, noise_db + 6.0))
    active = db >= thresh_db

    min_burst_frames = int(round(MIN_SPEECH_BURST_SEC / hop_sec))
    near_gap_frames = int(round(0.12 / hop_sec))

    # Extract contiguous runs of active frames.
    runs: list[tuple[int, int]] = []
    n = len(active)
    i = 0
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1

    # Real speech segments are >= 0.08 s; short bursts < 0.08 s inside a pause
    # (breaths, clicks, lip smacks) are ignored unless immediately adjacent to real speech
    # (e.g. a stop consonant burst right after closure).
    real_runs = [r for r in runs if (r[1] - r[0]) >= min_burst_frames]
    speech = np.zeros(n, dtype=bool)
    for a, b in real_runs:
        speech[a:b] = True

    for a, b in runs:
        if (b - a) < min_burst_frames:
            near_real = any(
                (0 <= a - rb <= near_gap_frames) or (0 <= ra - b <= near_gap_frames)
                for ra, rb in real_runs
            )
            if near_real and float(np.max(db[a:b])) >= thresh_db + 2.0:
                speech[a:b] = True

    return speech, db, {
        "speech_db": speech_db,
        "noise_db": noise_db,
        "thresh_db": thresh_db,
        "hop_sec": hop_sec,
        "win_sec": win_sec,
    }


def find_deadair(
    in_path: str | Path,
    fps: int = DEFAULT_FPS,
) -> tuple[dict[str, Any], np.ndarray, dict[str, float]]:
    """Compute keep segments that shorten pauses > 0.35 s and trim edge silence."""
    meta = probe_media(in_path)
    source_duration = meta["duration"]
    usable_duration = min(meta["video_duration"], meta["audio_duration"])
    max_frame = int(math.floor(usable_duration * fps + 1e-9))

    speech, _db, stats = detect_speech_mask(in_path)
    hop = stats["hop_sec"]
    win = stats["win_sec"]
    n = len(speech)

    if not np.any(speech):
        end_s = round(max_frame / fps, 4)
        result = {
            "fps": fps,
            "keep": [[0.0, end_s]],
            "source_duration": round(source_duration, 4),
            "out_duration": end_s,
            "removed": round(source_duration - end_s, 4),
        }
        return result, speech, stats

    # Collect silent runs (pauses) from speech mask.
    # Conservative boundaries accounting for analysis window width:
    # - speech ending at frame pi-1 extends up to (pi - 1)*hop + win
    # - speech starting at frame pj starts at pj*hop
    pauses: list[tuple[float, float, bool, bool]] = []
    i = 0
    while i < n:
        if not speech[i]:
            j = i
            while j < n and not speech[j]:
                j += 1
            is_leading = i == 0
            is_trailing = j == n
            p_start = 0.0 if is_leading else (i - 1) * hop + win
            p_end = source_duration if is_trailing else j * hop
            if p_end > p_start:
                pauses.append((p_start, p_end, is_leading, is_trailing))
            i = j
        else:
            i += 1

    # Determine leading start frame and trailing end frame.
    first_frame = 0
    last_frame = max_frame
    internal_cuts: list[tuple[int, int]] = []

    for p_start, p_end, is_leading, is_trailing in pauses:
        dur = p_end - p_start
        if is_leading:
            if dur > EDGE_PAD_SEC:
                target = max(0.0, p_end - EDGE_PAD_SEC)
                # Ensure snapped frame remains strictly inside leading silence.
                f = min(int(round(target * fps)), int(math.floor((p_end - 0.04) * fps)))
                first_frame = max(0, f)
        elif is_trailing:
            if dur > EDGE_PAD_SEC:
                target = min(usable_duration, p_start + EDGE_PAD_SEC)
                # Ensure snapped frame remains strictly inside trailing silence.
                f = max(int(round(target * fps)), int(math.ceil((p_start + 0.04) * fps)))
                last_frame = min(max_frame, f)
        else:
            if dur > MIN_PAUSE_SEC:
                # Keep ~0.12 s on each side of the cut so the pause becomes ~0.24-0.25 s.
                cut_l = int(round((p_start + PAD_SIDE_SEC) * fps))
                cut_r = int(round((p_end - PAD_SIDE_SEC) * fps))
                # Guarantee neither cut boundary can ever encroach on detected speech.
                min_safe_l = int(math.ceil((p_start + 0.08) * fps))
                max_safe_r = int(math.floor((p_end - 0.08) * fps))
                cut_l = max(cut_l, min_safe_l)
                cut_r = min(cut_r, max_safe_r)
                if cut_r > cut_l:
                    internal_cuts.append((cut_l, cut_r))

    # Build ascending keep frame intervals from [first_frame, last_frame] minus internal_cuts.
    keep_frames: list[tuple[int, int]] = []
    cur = first_frame
    for cut_l, cut_r in sorted(internal_cuts):
        cl = max(cur, min(cut_l, last_frame))
        cr = max(cl, min(cut_r, last_frame))
        if cl > cur:
            keep_frames.append((cur, cl))
        cur = max(cur, cr)
    if last_frame > cur:
        keep_frames.append((cur, last_frame))

    # Merge any touching intervals (defensive) and convert to rounded source seconds.
    merged: list[tuple[int, int]] = []
    for a, b in keep_frames:
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    keep = [[round(a / fps, 4), round(b / fps, 4)] for a, b in merged]
    out_duration = round(sum(b - a for a, b in merged) / fps, 4)
    removed = round(source_duration - out_duration, 4)

    result = {
        "fps": fps,
        "keep": keep,
        "source_duration": round(source_duration, 4),
        "out_duration": out_duration,
        "removed": removed,
    }
    return result, speech, stats


def verify_boundaries_outside_speech(
    keep_data: dict[str, Any],
    speech: np.ndarray,
    stats: dict[str, float],
) -> tuple[bool, float, list[str]]:
    """Verify no interior or trimmed keep boundary falls inside detected speech."""
    hop = stats["hop_sec"]
    win = stats["win_sec"]
    n = len(speech)
    source_dur = float(keep_data["source_duration"])
    keep = keep_data["keep"]
    issues: list[str] = []
    min_dist = float("inf")

    speech_idx = np.flatnonzero(speech)
    if len(speech_idx) == 0:
        return True, float("inf"), []

    for idx, (s, e) in enumerate(keep):
        # Check start boundary unless it is the untouched start of the source clip.
        if s > 0.0:
            # Frame i covers [i*hop, i*hop + win]; check if s lies inside any speech frame.
            lo = max(0, int(math.floor((s - win) / hop)) + 1)
            hi = min(n - 1, int(math.floor(s / hop)))
            if lo <= hi and np.any(speech[lo : hi + 1]):
                issues.append(f"keep[{idx}] start={s:.2f}s falls inside detected speech")
            # Compute distance to nearest speech interval.
            d = min(
                abs(s - (int(k) * hop + win)) if int(k) * hop + win <= s else (
                    abs(int(k) * hop - s) if int(k) * hop >= s else 0.0
                )
                for k in (
                    speech_idx[np.searchsorted(speech_idx, max(0, min(n - 1, int(s / hop)))) - 1]
                    if np.searchsorted(speech_idx, max(0, min(n - 1, int(s / hop)))) > 0
                    else speech_idx[0],
                    speech_idx[min(len(speech_idx) - 1, np.searchsorted(speech_idx, max(0, min(n - 1, int(s / hop)))))],
                )
            )
            min_dist = min(min_dist, d)

        # Check end boundary unless it is at the end of the source clip.
        if e < source_dur - 0.05:
            lo = max(0, int(math.floor((e - win) / hop)) + 1)
            hi = min(n - 1, int(math.floor(e / hop)))
            if lo <= hi and np.any(speech[lo : hi + 1]):
                issues.append(f"keep[{idx}] end={e:.2f}s falls inside detected speech")
            pos = np.searchsorted(speech_idx, max(0, min(n - 1, int(e / hop))))
            cands = []
            if pos > 0:
                cands.append(speech_idx[pos - 1])
            if pos < len(speech_idx):
                cands.append(speech_idx[pos])
            d = min(
                abs(e - (int(k) * hop + win)) if int(k) * hop + win <= e else (
                    abs(int(k) * hop - e) if int(k) * hop >= e else 0.0
                )
                for k in cands
            )
            min_dist = min(min_dist, d)

    return len(issues) == 0, min_dist, issues


def cut_media(in_path: str | Path, keep_json_path: str | Path, out_path: str | Path) -> None:
    """Render IN keeping only KEEP.json segments with 10 ms audio fades at joins."""
    with open(keep_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    fps = int(data.get("fps", DEFAULT_FPS))
    keep: list[list[float]] = data["keep"]
    if not keep:
        raise ValueError("KEEP.json contains no keep segments")

    sr = 48000
    samples_per_frame = sr // fps  # 1920 for 48 kHz @ 25 fps
    n = len(keep)

    # Convert to exact frame indices so video and audio segment lengths match identically.
    seg_frames = [(int(round(s * fps)), int(round(e * fps))) for s, e in keep]
    source_dur = float(data.get("source_duration", 0.0))

    fc_parts: list[str] = []
    # Normalize video to CFR 25 fps 1280x720 before splitting so frame counts are exact.
    v_split_labels = "".join(f"[vs{i}]" for i in range(n))
    fc_parts.append(
        f"[0:v]fps={fps},"
        f"scale=1280:720:force_original_aspect_ratio=decrease,"
        f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
        f"split={n}{v_split_labels}"
    )

    # Normalize audio to 48 kHz stereo float before splitting for click-free fades.
    a_split_labels = "".join(f"[as{i}]" for i in range(n))
    fc_parts.append(
        f"[0:a]aresample={sr}:async=1:first_pts=0,"
        f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"asplit={n}{a_split_labels}"
    )

    concat_inputs: list[str] = []
    fade_samples_target = int(round(FADE_SEC * sr))  # 480 samples = 10 ms

    for i, (f0, f1) in enumerate(seg_frames):
        nf = f1 - f0
        if nf <= 0:
            continue
        s0 = f0 * samples_per_frame
        s1 = f1 * samples_per_frame
        ns = s1 - s0

        fc_parts.append(f"[vs{i}]trim=start_frame={f0}:end_frame={f1},setpts=PTS-STARTPTS[v{i}]")

        a_chain = [f"atrim=start_sample={s0}:end_sample={s1}", "asetpts=PTS-STARTPTS"]
        fade_ns = min(fade_samples_target, ns // 2)
        if fade_ns > 0:
            # 10 ms fade-in at every join (and at trimmed clip start).
            if i > 0 or f0 > 0:
                a_chain.append(f"afade=t=in:ss=0:ns={fade_ns}")
            # 10 ms fade-out at every join (and at trimmed clip end).
            if i < n - 1 or (source_dur > 0 and (f1 / fps) < source_dur - 0.04):
                a_chain.append(f"afade=t=out:ss={ns - fade_ns}:ns={fade_ns}")
        fc_parts.append(f"[as{i}]{','.join(a_chain)}[a{i}]")
        concat_inputs.append(f"[v{i}][a{i}]")

    actual_n = len(concat_inputs)
    fc_parts.append(f"{''.join(concat_inputs)}concat=n={actual_n}:v=1:a=1[vout][aout]")
    filter_complex = ";".join(fc_parts)

    out_path = Path(out_path)
    script_file: Path | None = None
    try:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(in_path)]
        if len(filter_complex) > 12000:
            script_file = out_path.parent / f".{out_path.stem}_fc.txt"
            script_file.write_text(filter_complex, encoding="utf-8")
            cmd.extend(["-filter_complex_script", str(script_file)])
        else:
            cmd.extend(["-filter_complex", filter_complex])

        cmd.extend([
            "-map", "[vout]",
            "-map", "[aout]",
            "-c:v", "libx264",
            "-crf", "16",
            "-pix_fmt", "yuv420p",
            "-r", str(fps),
            "-c:a", "pcm_s16le",
            "-ar", str(sr),
            "-ac", "2",
            str(out_path),
        ])
        _run(cmd)
    finally:
        if script_file is not None and script_file.exists():
            script_file.unlink()


def _parse_loudnorm_json(stderr_text: str) -> dict[str, str]:
    """Extract the JSON block emitted by ffmpeg loudnorm print_format=json."""
    matches = list(re.finditer(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, re.DOTALL))
    if not matches:
        raise RuntimeError(f"Could not parse loudnorm JSON from ffmpeg output:\n{stderr_text}")
    return json.loads(matches[-1].group(0))


def measure_loudness(
    path: str | Path,
    pre_filter: str | None = None,
    target: float = -16.0,
    tp: float = -1.5,
    lra: float = 11.0,
) -> dict[str, Any]:
    """Measure integrated loudness (LUFS), LRA (LU), true peak (dBTP), and threshold."""
    ln = f"loudnorm=I={target}:TP={tp}:LRA={lra}:print_format=json"
    af = f"{pre_filter},{ln}" if pre_filter else ln
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(path),
        "-vn",
        "-af",
        af,
        "-f",
        "null",
        "-",
    ]
    res = _run(cmd)
    raw = _parse_loudnorm_json(res.stderr)
    return {
        "input_i": float(raw["input_i"]),
        "input_tp": float(raw["input_tp"]),
        "input_lra": float(raw["input_lra"]),
        "input_thresh": float(raw["input_thresh"]),
        "target_offset": float(raw["target_offset"]),
        "raw": raw,
    }


def _make_alimiter(limit_db: float) -> str:
    """Build a gentle lookahead alimiter filter string for a target ceiling in dBFS.

    Handles ceilings below alimiter's 0.0625 (-24 dB) limit floor via level_in.
    """
    if limit_db >= -23.5:
        limit_lin = max(0.0625, min(1.0, 10.0 ** (limit_db / 20.0)))
        return f"alimiter=limit={limit_lin:.4f}:attack=5:release=50:asc=1:level=0"

    # Very quiet input: boost into limiter with level_in so limit stays within [0.0625, 1.0].
    ceiling_db = -12.0
    pre_gain_db = ceiling_db - limit_db
    level_in = min(64.0, 10.0 ** (pre_gain_db / 20.0))
    limit_lin = 10.0 ** (ceiling_db / 20.0)
    return (
        f"alimiter=level_in={level_in:.4f}:limit={limit_lin:.4f}:"
        f"attack=5:release=50:asc=1:level=0"
    )


def norm_filter(path: str | Path, target: float = -16.0, tp: float = -1.5) -> str:
    """Return an ffmpeg audio filter string: highpass=f=80 + optional alimiter + 2-pass linear loudnorm.

    If linear loudnorm cannot reach `target` without exceeding `tp`, inserts a gentle
    lookahead `alimiter` before loudnorm and re-measures so loudnorm stays linear.
    """
    lra = 11.0
    pre_filters = ["highpass=f=80"]
    m = measure_loudness(path, pre_filter=",".join(pre_filters), target=target, tp=tp, lra=lra)

    # Ensure LRA target does not force dynamic mode on wide-LRA material.
    if m["input_lra"] > lra - 1.0:
        lra = min(50.0, round(m["input_lra"] + 2.0, 1))
        m = measure_loudness(path, pre_filter=",".join(pre_filters), target=target, tp=tp, lra=lra)

    needed_gain = target - m["input_i"]
    projected_tp = m["input_tp"] + needed_gain

    # If linear gain would push true peak above tp, insert a gentle alimiter before loudnorm
    # and iteratively verify that post-limiter headroom allows pure linear mode.
    if projected_tp > tp - 0.15:
        limit_db = tp - needed_gain - 0.6
        for _ in range(4):
            lim = _make_alimiter(limit_db)
            pre_filters = ["highpass=f=80", lim]
            m = measure_loudness(
                path, pre_filter=",".join(pre_filters), target=target, tp=tp, lra=lra
            )
            needed_gain = target - m["input_i"]
            projected_tp = m["input_tp"] + needed_gain
            if projected_tp <= tp - 0.15:
                break
            overshoot = projected_tp - (tp - 0.35)
            limit_db -= max(0.5, overshoot + 0.3)

    raw = m["raw"]
    ln_pass2 = (
        f"loudnorm=I={target}:TP={tp}:LRA={lra}"
        f":measured_I={raw['input_i']}"
        f":measured_TP={raw['input_tp']}"
        f":measured_LRA={raw['input_lra']}"
        f":measured_thresh={raw['input_thresh']}"
        f":offset={raw['target_offset']}"
        f":linear=true"
    )
    return ",".join(pre_filters + [ln_pass2])


def apply_norm_to_wav(in_path: str | Path, af: str, out_wav: str | Path) -> None:
    """Render audio of IN through filter string `af` to 48 kHz pcm_s16le WAV."""
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(in_path),
        "-vn",
        "-af",
        af,
        "-c:a",
        "pcm_s16le",
        "-ar",
        "48000",
        str(out_wav),
    ]
    _run(cmd)


def cmd_deadair(args: argparse.Namespace) -> int:
    result, speech, stats = find_deadair(args.input, fps=DEFAULT_FPS)
    out_path = Path(args.output)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    ok, min_dist, issues = verify_boundaries_outside_speech(result, speech, stats)
    print(
        f"deadair: {Path(args.input).name} -> {out_path.name} | "
        f"segments={len(result['keep'])} src={result['source_duration']:.2f}s "
        f"out={result['out_duration']:.2f}s removed={result['removed']:.2f}s "
        f"(thresh={stats['thresh_db']:.1f} dB, min_cut_to_speech={min_dist:.3f}s)"
    )
    if not ok:
        for msg in issues:
            print(f"WARNING: {msg}", file=sys.stderr)
        return 1
    return 0


def cmd_cut(args: argparse.Namespace) -> int:
    cut_media(args.input, args.keep, args.output)
    with open(args.keep, "r", encoding="utf-8") as f:
        keep_data = json.load(f)
    expected = sum(e - s for s, e in keep_data["keep"])
    actual = probe_media(args.output)["duration"]
    diff = abs(actual - expected)
    print(
        f"cut: {Path(args.output).name} | expected={expected:.4f}s "
        f"actual={actual:.4f}s diff={diff:.4f}s"
    )
    return 0


def cmd_measure(args: argparse.Namespace) -> int:
    print(f"{'File':<32} {'I (LUFS)':>10} {'LRA (LU)':>10} {'TP (dBTP)':>11}")
    print("-" * 66)
    for p in args.inputs:
        m = measure_loudness(p)
        print(
            f"{Path(p).name:<32} {m['input_i']:>10.2f} {m['input_lra']:>10.2f} {m['input_tp']:>11.2f}"
        )
    return 0


def cmd_filter(args: argparse.Namespace) -> int:
    print(norm_filter(args.input, target=args.target, tp=args.tp))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    keep_json = WORK_DIR / "clip3_keep.json"
    clip3_cut = WORK_DIR / "clip3_cut.mov"

    # 1. Dead-air detection and cut on clip3_raw.mov
    keep_data, speech, stats = find_deadair(SPEAKER3_RAW_PATH, fps=DEFAULT_FPS)
    keep_json.write_text(json.dumps(keep_data, indent=2) + "\n", encoding="utf-8")
    cut_media(SPEAKER3_RAW_PATH, keep_json, clip3_cut)

    sum_keep = sum(e - s for s, e in keep_data["keep"])
    cut_meta = probe_media(clip3_cut)
    cut_dur = cut_meta["duration"]
    dur_diff = abs(cut_dur - sum_keep)
    speech_ok, min_dist, speech_issues = verify_boundaries_outside_speech(
        keep_data, speech, stats
    )

    print("=== Speaker 3 Dead-Air Removal ===")
    print(f"Source duration : {keep_data['source_duration']:.2f} s")
    print(f"Keep segments   : {len(keep_data['keep'])}")
    print(f"Sum(keep)       : {sum_keep:.4f} s")
    print(f"clip3_cut.mov   : {cut_dur:.4f} s (diff={dur_diff:.4f} s, limit=0.0400 s)")
    print(f"Removed dead air: {keep_data['removed']:.2f} s")
    print(
        f"Speech boundary : {'PASS' if speech_ok else 'FAIL'} "
        f"(min distance from cut to speech = {min_dist:.3f} s, thresh={stats['thresh_db']:.1f} dB)"
    )
    for msg in speech_issues:
        print(f"  ISSUE: {msg}")
    print()

    # 2. Normalize all three speakers to WAV and re-measure
    speakers = [
        ("speaker1", SPEAKER1_PATH, WORK_DIR / f"{SPEAKER1_PATH.stem}_norm.wav"),
        ("speaker2", SPEAKER2_PATH, WORK_DIR / f"{SPEAKER2_PATH.stem}_norm.wav"),
        ("speaker3", clip3_cut, WORK_DIR / f"{clip3_cut.stem}_norm.wav"),
    ]

    rows: list[dict[str, Any]] = []
    all_ok = (dur_diff <= 0.04) and speech_ok

    for label, src, out_wav in speakers:
        in_m = measure_loudness(src)
        flt = norm_filter(src, target=-16.0, tp=-1.5)
        apply_norm_to_wav(src, flt, out_wav)
        out_m = measure_loudness(out_wav)
        lufs_ok = abs(out_m["input_i"] - (-16.0)) <= 0.5
        tp_ok = out_m["input_tp"] <= -1.0
        ok = lufs_ok and tp_ok
        all_ok = all_ok and ok
        rows.append({
            "label": label,
            "src": src.name,
            "out": out_wav.name,
            "in_i": in_m["input_i"],
            "in_lra": in_m["input_lra"],
            "in_tp": in_m["input_tp"],
            "out_i": out_m["input_i"],
            "out_lra": out_m["input_lra"],
            "out_tp": out_m["input_tp"],
            "limiter": "alimiter" in flt,
            "ok": ok,
            "filter": flt,
        })

    print("=== Loudness Normalization Check ===")
    hdr = (
        f"{'Speaker':<10} {'Input File':<24} {'In LUFS':>8} {'In TP':>7} "
        f"{'Out LUFS':>9} {'Out LRA':>8} {'Out TP':>8} {'Lim':>4} {'Status':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['label']:<10} {r['src']:<24} {r['in_i']:>8.2f} {r['in_tp']:>7.2f} "
            f"{r['out_i']:>9.2f} {r['out_lra']:>8.2f} {r['out_tp']:>8.2f} "
            f"{'yes' if r['limiter'] else 'no':>4} {'PASS' if r['ok'] else 'FAIL':>7}"
        )

    print()
    print("Filters:")
    for r in rows:
        print(f"  {r['label']}: {r['filter']}")

    print()
    print(f"OVERALL ACCEPTANCE: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="3-speaker Thai talk audio toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_da = sub.add_parser("deadair", help="Detect dead air and write keep JSON")
    p_da.add_argument("input", help="Input media file")
    p_da.add_argument("output", help="Output JSON file")
    p_da.set_defaults(func=cmd_deadair)

    p_cut = sub.add_parser("cut", help="Render media keeping segments from JSON")
    p_cut.add_argument("input", help="Input media file")
    p_cut.add_argument("keep", help="Keep JSON file from deadair")
    p_cut.add_argument("output", help="Output .mov file")
    p_cut.set_defaults(func=cmd_cut)

    p_meas = sub.add_parser("measure", help="Measure integrated loudness, LRA, and true peak")
    p_meas.add_argument("inputs", nargs="+", help="Input media file(s)")
    p_meas.set_defaults(func=cmd_measure)

    p_flt = sub.add_parser("filter", help="Print two-pass loudnorm filter string")
    p_flt.add_argument("input", help="Input media file")
    p_flt.add_argument("--target", type=float, default=-16.0, help="Target LUFS (default -16.0)")
    p_flt.add_argument("--tp", type=float, default=-1.5, help="Max true peak dBTP (default -1.5)")
    p_flt.set_defaults(func=cmd_filter)

    p_chk = sub.add_parser("check", help="Run full pipeline and verify acceptance criteria")
    p_chk.set_defaults(func=cmd_check)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
