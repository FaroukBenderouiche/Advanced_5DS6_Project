#!/usr/bin/env python
"""
AI gym coach - analyse a video with YOLO-Pose + the trained form model.

Usage (from the folder that contains the 'artifacts' folder):
    python coach.py squat.mp4 --exercise squat --view side
    python coach.py clip.mp4 --exercise push_up --view side --show

Outputs:
    <video>_coach.mp4   annotated video (skeleton, live rep counter, score, feedback)
    <video>_coach.json  score, per-rep range of motion, feedback

The trained model knows these exercises only:
    abs, back, bicep_curl, push_up, shoulder, squat, tricep
"""
import argparse, json, math, sys, textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy.signal import savgol_filter, find_peaks

# --- these must match the training notebook ---------------------------------
FRAME_STRIDE = 2
IMGSZ = 640
KP_CONF_MIN = 0.30
DEFAULT_WEIGHTS = "yolo11m-pose.pt"      # the notebook trained on keypoints from this model

SIDES = {"L": dict(sh=5, el=7, wr=9, hip=11, kn=13, an=15),
         "R": dict(sh=6, el=8, wr=10, hip=12, kn=14, an=16)}
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]

MESSAGES = {   # feature: (message if LOWER than good reps, message if HIGHER)
    "rep_rom_mean":  ("Range of motion is shorter than good reps. Go through the full range.", "Range of motion is unusually large. Avoid overextending."),
    "rep_vmin_mean": ("You go deeper / more flexed than typical.", "You are not reaching the fully flexed (bottom) position."),
    "rep_vmax_mean": ("You are not fully extending at the top/start of the rep.", "Over-extension compared with good reps."),
    "trunk_tilt_mean": ("Torso is more upright than typical.", "Excessive torso lean. Brace your core and stay tall."),
    "trunk_tilt_std":  ("", "Your torso moves a lot during the reps: avoid swinging / using momentum."),
    "rep_dur_mean":  ("Reps are too fast. Control the tempo.", "Reps are slower than typical."),
    "ecc_con_ratio": ("The lowering phase is too quick. Control the way down.", "Lowering phase is much slower than lifting."),
    "rep_rom_cv":    ("", "Range of motion is inconsistent between reps."),
    "rom_drop":      ("", "Range of motion drops in the second half of the set (fatigue)."),
    "asym_elbow_mean": ("", "Left and right arms are uneven."),
    "asym_knee_mean":  ("", "Left and right legs are uneven."),
    "body_line_mean":  ("Hips are sagging or piking. Keep a straight body line.", ""),
}

# Voice feedback messages (shorter for TTS)
VOICE_MESSAGES = {
    "rep_rom_mean":  ("Go through full range", "Avoid overextending"),
    "rep_vmin_mean": ("Going too deep", "Reach bottom position"),
    "rep_vmax_mean": ("Extend fully at top", "Overextending"),
    "trunk_tilt_mean": ("Stay upright", "Brace your core"),
    "trunk_tilt_std":  ("", "Stop swinging"),
    "rep_dur_mean":  ("Slow down", "Good tempo"),
    "ecc_con_ratio": ("Control the way down", "Lowering too slow"),
    "rep_rom_cv":    ("", "Keep range consistent"),
    "rom_drop":      ("", "Fatigue detected"),
    "asym_elbow_mean": ("", "Arms uneven"),
    "asym_knee_mean":  ("", "Legs uneven"),
    "body_line_mean":  ("Keep body straight", ""),
}

# Body parts to highlight in red for each issue
BODY_PART_ISSUES = {
    "rep_rom_mean": ["elbow", "wrist"],
    "rep_vmin_mean": ["elbow", "wrist"],
    "rep_vmax_mean": ["elbow", "wrist"],
    "trunk_tilt_mean": ["shoulder", "hip"],
    "trunk_tilt_std": ["shoulder", "hip"],
    "rep_dur_mean": ["elbow"],
    "ecc_con_ratio": ["elbow"],
    "asym_elbow_mean": ["elbow"],
    "asym_knee_mean": ["knee"],
    "body_line_mean": ["shoulder", "hip", "ankle"],
}


# =============================== keypoints ===================================
def pick_person(res, prev_center):
    if res.boxes is None or len(res.boxes) == 0:
        return None
    xyxy = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    centers = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2], 1)
    score = area * conf
    if prev_center is not None:
        d = np.linalg.norm(centers - prev_center, axis=1)
        near = d < 0.25 * math.hypot(*res.orig_shape[::-1])
        if near.any():
            score = np.where(near, score, 0)
    return int(score.argmax())


def extract_keypoints(video_path, weights=DEFAULT_WEIGHTS, stride=FRAME_STRIDE):
    import cv2
    from ultralytics import YOLO
    from device import select_device
    _, device = select_device()
    print(f"[coach] YOLO weights: {weights} | device: {device}")
    yolo = YOLO(weights)
    yolo.to(device)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {video_path}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames, idx, prev = [], 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            r = yolo.predict(frame, imgsz=IMGSZ, device=device, verbose=False)[0]
            k = pick_person(r, prev)
            if k is None or r.keypoints is None:
                frames.append(np.zeros((17, 3), np.float32))
            else:
                xy = r.keypoints.xy[k].cpu().numpy()
                cf = r.keypoints.conf[k].cpu().numpy()[:, None]
                frames.append(np.hstack([xy, cf]).astype(np.float32))
                b = r.boxes.xyxy[k].cpu().numpy()
                prev = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        idx += 1
        if total and idx % 60 == 0:
            print(f"\r[coach] extracting keypoints {idx}/{total}", end="", flush=True)
    cap.release()
    print()
    kp = np.stack(frames) if frames else np.zeros((0, 17, 3), np.float32)
    return kp, vfps / stride, vfps


# ============================ angles + features ==============================
def clean_keypoints(kp, conf_min=KP_CONF_MIN):
    T = len(kp)
    xy = kp[..., :2].astype(np.float64).copy()
    conf = kp[..., 2]
    for j in range(17):
        ok = conf[:, j] >= conf_min
        if ok.sum() < max(5, 0.15 * T):
            xy[:, j] = np.nan
            continue
        t = np.arange(T)
        for c in range(2):
            xy[~ok, j, c] = np.interp(t[~ok], t[ok], xy[ok, j, c])
        win = min(11, T if T % 2 else T - 1)
        if win >= 5:
            for c in range(2):
                xy[:, j, c] = savgol_filter(xy[:, j, c], win, 2)
    return xy, conf


def ang(a, b, c):
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(-1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def vert_angle(a, b):
    v = b - a
    return np.degrees(np.arctan2(np.abs(v[..., 0]), np.abs(v[..., 1]) + 1e-8))


def compute_signals(kp):
    xy, conf = clean_keypoints(kp)
    cL = conf[:, list(SIDES["L"].values())].mean()
    cR = conf[:, list(SIDES["R"].values())].mean()
    near = "L" if cL >= cR else "R"
    P = lambda s, n: xy[:, SIDES[s][n]]
    sh, el, wr, hip, kn, an = (P(near, n) for n in ["sh", "el", "wr", "hip", "kn", "an"])
    S = {}
    S["elbow"] = ang(sh, el, wr)
    S["shoulder"] = ang(hip, sh, el)
    S["hip"] = ang(sh, hip, kn)
    S["knee"] = ang(hip, kn, an)
    S["body_line"] = ang(sh, hip, an)
    S["trunk_tilt"] = vert_angle(hip, sh)
    mid_sh = np.nanmean(xy[:, [5, 6]], axis=1)
    mid_hip = np.nanmean(xy[:, [11, 12]], axis=1)
    v = mid_sh - mid_hip
    S["lateral_tilt"] = np.degrees(np.arctan2(v[:, 0], -v[:, 1]))
    torso = np.linalg.norm(sh - hip, axis=1) + 1e-6
    S["wrist_rel"] = (sh[:, 1] - wr[:, 1]) / torso
    S["wrist_hip"] = (hip[:, 1] - wr[:, 1]) / torso
    both = min(cL, cR) > 0.5
    for name, (a, b, c) in {"asym_elbow": ("sh", "el", "wr"), "asym_knee": ("hip", "kn", "an")}.items():
        if both:
            aL = ang(P("L", a), P("L", b), P("L", c))
            aR = ang(P("R", a), P("R", b), P("R", c))
            S[name] = np.abs(aL - aR)
        else:
            S[name] = np.zeros(len(xy))
    meta = dict(near=near, conf_near=float(max(cL, cR)), both_sides=bool(both))
    return S, meta


def segment_reps(sig, fps, min_period_s=0.7):
    x = np.nan_to_num(sig, nan=np.nanmedian(sig) if np.isfinite(sig).any() else 0.0)
    if len(x) < 10:
        return []
    win = max(5, int(fps * 0.25) | 1)
    s = savgol_filter(x, min(win, len(x) - (1 - len(x) % 2)), 2) if len(x) > win else x
    spread = np.percentile(s, 95) - np.percentile(s, 5)
    if spread < 1e-3:
        return []
    prom = max(0.30 * spread, 1e-3)
    dist = max(1, int(min_period_s * fps))
    peaks, _ = find_peaks(s, prominence=prom, distance=dist)
    bounds = list(zip(peaks[:-1], peaks[1:])) if len(peaks) >= 2 else [(0, len(s) - 1)]
    reps = []
    for a, b in bounds:
        seg = s[a:b + 1]
        if len(seg) < 3:
            continue
        tr = a + int(seg.argmin())
        reps.append(dict(start=int(a), end=int(b), trough=int(tr), rom=float(seg.max() - seg.min()),
                         vmin=float(seg.min()), vmax=float(seg.max()), dur=(b - a) / fps,
                         ecc=max(tr - a, 1) / fps, con=max(b - tr, 1) / fps))
    return reps


def _stats(prefix, v, f):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        v = np.zeros(1)
    f[f"{prefix}_mean"] = v.mean(); f[f"{prefix}_std"] = v.std()
    f[f"{prefix}_min"] = v.min();   f[f"{prefix}_max"] = v.max()


def clip_features(S, fps, primary):
    f = {}
    for k, v in S.items():
        vv = v[np.isfinite(v)]
        if len(vv) < 5:
            vv = np.zeros(5)
        f[f"{k}_mean"] = vv.mean(); f[f"{k}_std"] = vv.std()
        f[f"{k}_p5"] = np.percentile(vv, 5); f[f"{k}_p95"] = np.percentile(vv, 95)
        f[f"{k}_range"] = f[f"{k}_p95"] - f[f"{k}_p5"]
    reps = segment_reps(S[primary], fps)
    f["n_reps"] = len(reps)
    keys = ["elbow", "shoulder", "hip", "knee", "trunk_tilt", "body_line", "wrist_hip"]
    if reps:
        for key in ["rom", "vmin", "vmax", "dur"]:
            _stats(f"rep_{key}", [r[key] for r in reps], f)
        f["ecc_con_ratio"] = float(np.mean([r["ecc"] / r["con"] for r in reps]))
        f["rep_rom_cv"] = f["rep_rom_std"] / (f["rep_rom_mean"] + 1e-6)
        h = len(reps) // 2
        f["rom_drop"] = (np.mean([r["rom"] for r in reps[:h]]) - np.mean([r["rom"] for r in reps[h:]])) if h >= 1 else 0.0
        for k in keys:
            f[f"reprom_{k}"] = np.mean([np.ptp(np.nan_to_num(S[k][r["start"]:r["end"] + 1])) for r in reps])
    else:
        for key in ["rom", "vmin", "vmax", "dur"]:
            _stats(f"rep_{key}", [0], f)
        f.update(ecc_con_ratio=1.0, rep_rom_cv=0.0, rom_drop=0.0)
        for k in keys:
            f[f"reprom_{k}"] = 0.0
    return f, reps


# ============================ scoring + feedback =============================
def get_voice_feedback(issues, ref_ex, row, z_thr=1.5):
    """Generate short voice feedback messages for TTS."""
    if not issues:
        return "Good form"
    
    voice_msgs = []
    for col in issues[:2]:  # Limit to top 2 issues for voice
        if col not in ref_ex or col not in row:
            continue
        med, mad = ref_ex[col]
        z = (row[col] - med) / mad
        low, high = VOICE_MESSAGES.get(col, ("", ""))
        if z < -z_thr and low:
            voice_msgs.append(low)
        elif z > z_thr and high:
            voice_msgs.append(high)
    
    return ". ".join(voice_msgs) if voice_msgs else "Good form"


def explain(row, ref_ex, z_thr=1.5, top=3):
    out = []
    issues = []  # Track which features have issues for highlighting
    for col, (low, high) in MESSAGES.items():
        if col not in ref_ex or col not in row:
            continue
        med, mad = ref_ex[col]
        z = (row[col] - med) / mad
        if z < -z_thr and low:
            out.append((abs(z), low))
            issues.append(col)
        if z > z_thr and high:
            out.append((abs(z), high))
            issues.append(col)
    return [m for _, m in sorted(out, reverse=True)[:top]], issues


def analyze(kp, eff_fps, art, exercise, view):
    """kp: (T,17,3) YOLO keypoints -> result dict, plus signals and reps for drawing."""
    if len(kp) < 15:
        sys.exit("Too few frames with a detected person.")
    S, meta = compute_signals(kp)
    f, reps = clip_features(S, eff_fps, art["primary"][exercise])
    # the model was trained with these two extra columns, they must be filled in
    f.update(near_conf=meta["conf_near"], both_sides=int(meta["both_sides"]))
    x = pd.Series(0.0, index=art["columns"])
    for c in art["num_cols"]:
        if c in f:
            x[c] = f[c]
    if f"ex_{exercise}" in x.index:
        x[f"ex_{exercise}"] = 1.0
    if f"view_{view}" in x.index:
        x[f"view_{view}"] = 1.0
    try:
        p_good = float(art["model"].predict_proba(x.to_frame().T)[:, 1][0])
    except AttributeError as e:
        import sklearn
        sys.exit(f"\nThe saved model was built with a different scikit-learn version than yours ({sklearn.__version__}).\n"
                 f"Error: {e}\n"
                 "Fix: in the Colab notebook run   import sklearn; print(sklearn.__version__)   and then here run\n"
                 "     pip install scikit-learn==<that version>\n"
                 "(your keypoints were saved, so re-running will skip the slow YOLO step).")

    ref_ex = art["ref"].get(exercise, {})
    ref_rom = ref_ex.get("rep_rom_mean", (None,))[0]
    rom_score = float(min(1.0, f["rep_rom_mean"] / ref_rom)) if ref_rom else 1.0
    w_cls, w_rom = art["weights"]
    score = 100 * (w_cls * p_good + w_rom * rom_score)
    feedback, issues = explain(pd.Series(f), ref_ex)
    result = dict(
        exercise=exercise, view=view, score=round(score, 1), p_good=round(p_good, 3),
        rom_score=round(rom_score, 3), n_reps=len(reps),
        feedback=feedback or ["Form looks consistent with good reps."],
        issues=issues,  # Track which features have issues
        voice_feedback=get_voice_feedback(issues, ref_ex, pd.Series(f)),
        reps=[dict(rep=i + 1, rom_deg=round(r["rom"], 1), min_deg=round(r["vmin"], 1),
                   max_deg=round(r["vmax"], 1), seconds=round(r["dur"], 2)) for i, r in enumerate(reps)],
        pose_quality=dict(near_side=meta["near"], near_side_confidence=round(meta["conf_near"], 3),
                          both_sides_visible=meta["both_sides"]),
    )
    return result, S, reps


# ================================ rendering ==================================
def get_body_part_indices(part_name, near_side):
    """Map body part names to keypoint indices based on near side."""
    side_idx = SIDES[near_side]
    mapping = {
        "shoulder": side_idx["sh"],
        "elbow": side_idx["el"],
        "wrist": side_idx["wr"],
        "hip": side_idx["hip"],
        "knee": side_idx["kn"],
        "ankle": side_idx["an"],
    }
    return mapping.get(part_name, None)


def render(video_in, video_out, kp, stride, result, S, reps, primary, show=False, enable_voice=False, correction_video=None):
    import cv2
    cap = cv2.VideoCapture(str(video_in))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    fs = max(0.5, H / 1100)                 # font scale follows the video size
    th = max(1, int(round(fs * 2)))
    sc = result["score"]
    col = (80, 200, 80) if sc >= 70 else ((0, 165, 255) if sc >= 50 else (60, 60, 230))
    wrap_w = max(18, int(W / (22 * fs)))
    fb_lines = [ln for m in result["feedback"] for ln in textwrap.wrap("- " + m, wrap_w)]
    
    # Get body parts to highlight in red based on issues
    issues = result.get("issues", [])
    red_parts = set()
    for issue in issues:
        if issue in BODY_PART_ISSUES:
            red_parts.update(BODY_PART_ISSUES[issue])
    
    # Initialize TTS if enabled
    tts_engine = None
    if enable_voice:
        try:
            import pyttsx3
            tts_engine = pyttsx3.init()
            tts_engine.setProperty('rate', 150)  # Slower speech rate
        except ImportError:
            print("Warning: pyttsx3 not installed. Voice feedback disabled.")
            enable_voice = False
    
    last_voice_time = 0
    voice_interval = 2.0  # Seconds between voice messages
    
    # Initialize correction video if provided
    cap_corr = None
    if correction_video and Path(correction_video).exists():
        cap_corr = cv2.VideoCapture(str(correction_video))
        print(f"[coach] Loaded correction video: {correction_video}")
    
    if show:
        scale = min(1.0, 900 / H)
        cv2.namedWindow("coach", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("coach", int(W * scale), int(H * scale))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k = min(idx // stride, len(kp) - 1)
        pts = kp[k]
        
        # Determine near side from keypoints confidence
        cL = pts[list(SIDES["L"].values()), 2].mean()
        cR = pts[list(SIDES["R"].values()), 2].mean()
        near = "L" if cL >= cR else "R"
        
        # Draw skeleton with red highlighting for problematic parts
        for a, b in SKELETON:
            if pts[a, 2] > KP_CONF_MIN and pts[b, 2] > KP_CONF_MIN:
                # Check if either endpoint is a problematic body part
                line_color = (255, 160, 0)  # Default orange
                line_thickness = th + 1
                
                # Map keypoint indices to body part names
                part_names = {}
                for part_name in red_parts:
                    idx_part = get_body_part_indices(part_name, near)
                    if idx_part is not None and (a == idx_part or b == idx_part):
                        line_color = (0, 0, 255)  # Red for problematic
                        line_thickness = th + 3
                
                cv2.line(frame, tuple(int(v) for v in pts[a, :2]), tuple(int(v) for v in pts[b, :2]), 
                        line_color, line_thickness)
        
        for j in range(17):
            if pts[j, 2] > KP_CONF_MIN:
                # Check if this keypoint is a problematic body part
                circle_color = (0, 255, 255)  # Default yellow
                circle_radius = th + 2
                
                for part_name in red_parts:
                    idx_part = get_body_part_indices(part_name, near)
                    if idx_part is not None and j == idx_part:
                        circle_color = (0, 0, 255)  # Red for problematic
                        circle_radius = th + 4
                
                cv2.circle(frame, tuple(int(v) for v in pts[j, :2]), circle_radius, circle_color, -1)

        done = sum(1 for r in reps if r["end"] <= k)
        live_ang = S[primary][k] if k < len(S[primary]) else float("nan")
        unit = "" if primary in ("wrist_rel", "wrist_hip") else " deg"

        # top panel
        ph = int(150 * fs) + int(32 * fs) * 0
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (W, ph), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        cv2.putText(frame, f"{result['exercise'].upper()} ({result['view']})", (12, int(34 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9, (255, 255, 255), th)
        cv2.putText(frame, f"Form score: {sc:.0f}/100", (12, int(72 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, col, th + 1)
        cv2.putText(frame, f"Reps: {done}/{result['n_reps']}   {primary}: {live_ang:.0f}{unit}", (12, int(110 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (0, 255, 255), th)
        
        # Voice feedback indicator
        if enable_voice and result.get("voice_feedback"):
            current_time = idx / fps
            if current_time - last_voice_time > voice_interval and sc < 70:
                voice_msg = result["voice_feedback"]
                cv2.putText(frame, f"VOICE: {voice_msg}", (12, int(140 * fs)),
                            cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, (255, 255, 0), th)
                if tts_engine:
                    tts_engine.say(voice_msg)
                    tts_engine.runAndWait()
                last_voice_time = current_time
        
        # Correction video overlay (picture-in-picture)
        if cap_corr and sc < 70:
            ok_corr, frame_corr = cap_corr.read()
            if ok_corr:
                # Resize correction video to small corner overlay
                corr_w, corr_h = int(W * 0.3), int(H * 0.3)
                frame_corr = cv2.resize(frame_corr, (corr_w, corr_h))
                # Position in top-right corner
                x_offset = W - corr_w - 10
                y_offset = ph + 10
                # Add border and label
                cv2.rectangle(frame, (x_offset - 2, y_offset - 2), (x_offset + corr_w + 2, y_offset + corr_h + 25), (0, 255, 0), 2)
                frame[y_offset:y_offset + corr_h, x_offset:x_offset + corr_w] = frame_corr
                cv2.putText(frame, "CORRECT FORM", (x_offset, y_offset + corr_h + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, fs * 0.5, (0, 255, 0), max(1, th - 1))
        
        # feedback at the bottom
        if fb_lines:
            lh = int(30 * fs)
            bh = lh * len(fb_lines) + int(16 * fs)
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, H - bh), (W, H), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
            for i, ln in enumerate(fb_lines):
                cv2.putText(frame, ln, (12, H - bh + int(26 * fs) + i * lh),
                            cv2.FONT_HERSHEY_SIMPLEX, fs * 0.65, (255, 255, 255), max(1, th - 1))
        out.write(frame)
        if show:
            cv2.imshow("coach", frame)
            if cv2.waitKey(1) == 27:
                break
        idx += 1
    cap.release(); out.release()
    if cap_corr:
        cap_corr.release()
    if show:
        cv2.destroyAllWindows()
    if tts_engine:
        tts_engine.stop()


# =================================== main ====================================
def load_artifacts(path):
    try:
        art = joblib.load(path)
    except Exception as e:
        import sklearn
        sys.exit(f"Could not load {path}: {e}\n"
                 f"Your local scikit-learn is {sklearn.__version__}. Install the version used in Colab "
                 f"(run `import sklearn; print(sklearn.__version__)` there) with pip install scikit-learn==<version>.")
    for k in ("model", "columns", "num_cols", "ref", "primary", "weights"):
        if k not in art:
            sys.exit(f"{path} is missing '{k}'. Was it saved by the training notebook?")
    return art


def main():
    ap = argparse.ArgumentParser(description="AI gym coach (YOLO-Pose + trained form model)")
    ap.add_argument("video")
    ap.add_argument("--exercise", required=True)
    ap.add_argument("--view", default="side", choices=["front", "side", "diagonal", "unknown"])
    ap.add_argument("--artifacts", default="artifacts/form_model.joblib")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--out", default=None, help="output video path (default: <video>_coach.mp4)")
    ap.add_argument("--no-cache", action="store_true", help="recompute keypoints even if a cache file exists")
    ap.add_argument("--show", action="store_true", help="also play the annotated video in a window (Esc to stop)")
    ap.add_argument("--voice", action="store_true", help="enable voice feedback for corrections")
    ap.add_argument("--correction-video", default=None, help="path to correction video to display alongside")
    a = ap.parse_args()

    art = load_artifacts(a.artifacts)
    exercises = sorted(art["primary"].keys())
    if a.exercise not in exercises:
        sys.exit(f"Unknown exercise '{a.exercise}'. The model was trained on: {', '.join(exercises)}")

    vid = Path(a.video)
    cache = vid.with_name(vid.stem + f".kp_{Path(a.weights).stem}.npz")
    if cache.exists() and not a.no_cache:
        z = np.load(cache)
        kp, eff_fps = z["kp"], float(z["fps"])
        print(f"[coach] using cached keypoints: {cache.name} (use --no-cache to recompute)")
    else:
        kp, eff_fps, _ = extract_keypoints(a.video, a.weights)
        np.savez_compressed(cache, kp=kp, fps=eff_fps)
    result, S, reps = analyze(kp, eff_fps, art, a.exercise, a.view)

    out_video = Path(a.out) if a.out else vid.with_name(vid.stem + "_coach.mp4")
    out_json = out_video.with_suffix(".json")
    render(a.video, out_video, kp, FRAME_STRIDE, result, S, reps, art["primary"][a.exercise], a.show, a.voice, a.correction_video)
    out_json.write_text(json.dumps(result, indent=2))

    print("\n================ RESULT ================")
    print(f"Exercise: {result['exercise']} ({result['view']} view)")
    print(f"Form score: {result['score']}/100   (P(good form)={result['p_good']}, ROM score={result['rom_score']})")
    print(f"Reps detected: {result['n_reps']}")
    for r in result["reps"]:
        print(f"  rep {r['rep']}: ROM {r['rom_deg']} | min {r['min_deg']} | max {r['max_deg']} | {r['seconds']}s")
    print("Feedback:")
    for m in result["feedback"]:
        print("  -", m)
    if a.voice:
        print(f"Voice Feedback: {result.get('voice_feedback', 'N/A')}")
    print(f"\nSaved: {out_video}\n       {out_json}")


if __name__ == "__main__":
    main()