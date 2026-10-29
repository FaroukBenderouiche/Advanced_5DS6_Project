#!/usr/bin/env python3
"""
Tricep Extension Form-Correction Agent (rule-based, no ML model needed)
------------------------------------------------------------------------
Real-tool pipeline (not LLM text generation):
  1. YOLO-Pose keypoint extraction (real CV model)                -> coach.extract_keypoints
  2. Deterministic elbow-angle trigonometry per frame              -> coach.compute_signals
  3. Deterministic rep segmentation (peak detection, scipy)        -> coach.segment_reps
  4. Deterministic rule check per rep: ROM thresholds              -> this file
  5. Real video rendering: red/green skeleton overlay (OpenCV)     -> this file
  6. Real offline TTS synthesis for flagged reps (pyttsx3)         -> this file
  7. Real audio/video mux (ffmpeg) to attach the voice track       -> this file

Usage (run from the project folder that contains coach.py):
    python tricep_form_agent.py triceps.mp4
    python tricep_form_agent.py triceps.mp4 --weights yolo11m-pose.pt --no-cache
    python tricep_form_agent.py triceps.mp4 --out my_output_folder

Requires: coach.py and exercise_classifier.py in the same folder (same repo
you already have), plus: pip install pyttsx3
ffmpeg must be installed and on PATH (ffmpeg.org/download.html, or
`winget install ffmpeg` / `choco install ffmpeg` on Windows).
"""
import sys, subprocess, json, argparse, shutil
from pathlib import Path

import numpy as np
import cv2

# make sure coach.py (same folder as this script) is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))
from coach import compute_signals, segment_reps, SKELETON, KP_CONF_MIN, extract_keypoints

STRIDE = 2  # keypoint sampling stride used for extraction

# ---- deterministic form rules for overhead tricep extension (cable rope) ----
ROM_MIN          = 75.0   # degrees; below this the rep is judged "too shallow"
VMIN_MAX_DEG     = 88.0   # elbow must flex below this angle (deep enough) at the bottom
VMAX_MIN_DEG     = 145.0  # elbow must extend above this angle (near-lockout) at the top

VOICE_TEXT = {
    "short_rom":           "Go through the full range",
    "not_deep_enough":     "Lower the rope more, go deeper",
    "not_full_extension":  "Extend your arms fully at the top",
}


def judge_rep(r):
    reasons = []
    if r["rom"] < ROM_MIN:
        reasons.append("short_rom")
    if r["vmin"] > VMIN_MAX_DEG:
        reasons.append("not_deep_enough")
    if r["vmax"] < VMAX_MIN_DEG:
        reasons.append("not_full_extension")
    return (len(reasons) == 0), reasons


def main():
    ap = argparse.ArgumentParser(description="Rule-based tricep extension form checker")
    ap.add_argument("video", help="path to the input video (e.g. triceps.mp4)")
    ap.add_argument("--weights", default="yolo11m-pose.pt", help="YOLO pose weights")
    ap.add_argument("--out", default=None, help="output folder (default: same folder as video)")
    ap.add_argument("--no-cache", action="store_true", help="recompute keypoints even if a cache exists")
    args = ap.parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        sys.exit(f"Video not found: {video_path}")

    out_dir = Path(args.out).resolve() if args.out else video_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    kp_cache = out_dir / f"{stem}.kp_{Path(args.weights).stem}.npz"
    video_silent = out_dir / f"{stem}_coach_silent.mp4"
    video_final = out_dir / f"{stem}_coach.mp4"
    report_json = out_dir / f"{stem}_coach.json"

    # --- 1. keypoints (cached) ---
    if kp_cache.exists() and not args.no_cache:
        z = np.load(kp_cache)
        kp, eff_fps = z["kp"], float(z["eff_fps"])
        print(f"[agent] using cached keypoints: {kp_cache.name}")
    else:
        kp, eff_fps, raw_fps = extract_keypoints(str(video_path), weights=args.weights, stride=STRIDE)
        np.savez_compressed(kp_cache, kp=kp, eff_fps=eff_fps, raw_fps=raw_fps)
        print(f"[agent] extracted {len(kp)} frames, saved cache: {kp_cache.name}")

    if len(kp) < 15:
        sys.exit("Too few frames with a detected person.")

    # --- 2. angle signals + rep segmentation (deterministic, scipy) ---
    S, meta = compute_signals(kp)
    reps = segment_reps(S["elbow"], eff_fps)

    # --- 3. rule-based judgment per rep (the "real agent" step) ---
    rep_eval = []
    for i, r in enumerate(reps):
        ok, reasons = judge_rep(r)
        rep_eval.append(dict(idx=i, start=r["start"], end=r["end"], rom=round(r["rom"], 1),
                              vmin=round(r["vmin"], 1), vmax=round(r["vmax"], 1),
                              ok=ok, reasons=reasons))
        tag = "GOOD" if ok else f"BAD {reasons}"
        print(f"Rep {i + 1:2d}: ROM={r['rom']:.0f} vmin={r['vmin']:.0f} vmax={r['vmax']:.0f} -> {tag}")

    n_good = sum(e["ok"] for e in rep_eval)
    print(f"\n{n_good}/{len(rep_eval)} reps with correct form (rule-based, deterministic).")

    frame_color = ["neutral"] * len(kp)
    frame_reason = [None] * len(kp)
    for e in rep_eval:
        col = "green" if e["ok"] else "red"
        for f in range(e["start"], min(e["end"] + 1, len(kp))):
            frame_color[f] = col
            frame_reason[f] = e["reasons"][0] if e["reasons"] else None

    # find the real source video fps for timing voice events correctly
    cap0 = cv2.VideoCapture(str(video_path))
    raw_fps = cap0.get(cv2.CAP_PROP_FPS) or 25.0
    cap0.release()

    voice_events = []
    for e in rep_eval:
        if not e["ok"]:
            t = (e["start"] * STRIDE) / raw_fps
            voice_events.append((t, VOICE_TEXT[e["reasons"][0]]))

    with open(report_json, "w") as f:
        json.dump(dict(exercise="tricep", reps=rep_eval, n_reps=len(rep_eval), n_good=n_good,
                        voice_events=[(round(t, 2), txt) for t, txt in voice_events]), f, indent=2)
    print("Saved report:", report_json)

    # --- 4. render video: green/red skeleton overlay ---
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or raw_fps
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(video_silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    fs = max(0.6, H / 1100); th = max(2, int(round(fs * 3)))

    COLORS = {"green": (60, 200, 60), "red": (0, 0, 255), "neutral": (0, 200, 255)}
    LABELS = {"green": "GOOD FORM", "red": "FIX FORM", "neutral": "..."}

    total_frames_video = len(kp) * STRIDE  # upper bound; loop stops when video ends
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k = min(idx // STRIDE, len(kp) - 1)
        pts = kp[k]
        color = COLORS[frame_color[k]]
        label = LABELS[frame_color[k]]

        for a, b in SKELETON:
            if pts[a, 2] > KP_CONF_MIN and pts[b, 2] > KP_CONF_MIN:
                cv2.line(frame, tuple(int(v) for v in pts[a, :2]), tuple(int(v) for v in pts[b, :2]), color, th)
        for j in range(17):
            if pts[j, 2] > KP_CONF_MIN:
                cv2.circle(frame, tuple(int(v) for v in pts[j, :2]), th + 2, color, -1)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (W, int(100 * fs)), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        cv2.putText(frame, "TRICEP EXTENSION - Rule-Based Form Agent", (12, int(34 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (255, 255, 255), th - 1)
        cv2.putText(frame, label, (12, int(72 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, color, th)
        elbow_now = S["elbow"][k] if k < len(S["elbow"]) else float("nan")
        cv2.putText(frame, f"Elbow angle: {elbow_now:.0f} deg", (W - int(360 * fs), int(34 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, (255, 255, 255), th - 1)
        if frame_reason[k]:
            cv2.putText(frame, VOICE_TEXT[frame_reason[k]], (12, H - int(20 * fs)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (0, 0, 255), th)

        out.write(frame)
        idx += 1
    cap.release(); out.release()
    print("Saved silent annotated video:", video_silent)

    # --- 5. voice: synthesize + mux with ffmpeg ---
    if shutil.which("ffmpeg") is None:
        print("[agent] WARNING: ffmpeg not found on PATH - skipping voice mux.")
        print("        Install it (winget install ffmpeg) and re-run, or use the silent video as-is.")
        shutil.copy(video_silent, video_final)
        print("Saved final video (no voice):", video_final)
        return

    try:
        import pyttsx3
    except ImportError:
        print("[agent] pyttsx3 not installed (pip install pyttsx3) - skipping voice mux.")
        shutil.copy(video_silent, video_final)
        print("Saved final video (no voice):", video_final)
        return

    engine = pyttsx3.init()
    engine.setProperty("rate", 165)
    clip_paths = []
    for i, (t, text) in enumerate(voice_events):
        p = out_dir / f"{stem}_voice_{i}.mp3"
        engine.save_to_file(text, str(p))
        clip_paths.append((t, p, text))
    engine.runAndWait()

    video_duration = total_frames_video / raw_fps  # upper bound for -t

    if clip_paths:
        inputs = []
        filters = []
        for i, (t, p, text) in enumerate(clip_paths):
            inputs += ["-i", str(p)]
            delay_ms = int(t * 1000)
            filters.append(f"[{i + 1}:a]adelay={delay_ms}|{delay_ms}[a{i}]")
        amix_inputs = "".join(f"[a{i}]" for i in range(len(clip_paths)))
        filter_complex = (
            ";".join(filters)
            + f";{amix_inputs}amix=inputs={len(clip_paths)}:duration=longest:dropout_transition=0[amixed]"
            + ";[amixed]apad[aout]"
        )
        cmd = ["ffmpeg", "-y", "-i", str(video_silent)] + inputs + [
            "-filter_complex", filter_complex, "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-t", f"{video_duration:.2f}", str(video_final)
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        print("Saved final video with voice:", video_final)
    else:
        shutil.copy(video_silent, video_final)
        print("No voice events; saved final video (no corrections needed):", video_final)


if __name__ == "__main__":
    main()
