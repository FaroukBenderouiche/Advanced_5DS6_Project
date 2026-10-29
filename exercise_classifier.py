#!/usr/bin/env python3
"""
Classify which gym exercise is in a video.

Usage:
    python predict_exercise.py my_video.mp4
    python predict_exercise.py my_video.mp4 --model exercise_classifier.joblib
    python predict_exercise.py keypoints_file.npz        # test without YOLO (cached keypoints)

Install once:
    pip install ultralytics opencv-python scikit-learn scipy pandas numpy joblib
"""
import sys, math, argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
from scipy.signal import savgol_filter, find_peaks
warnings.filterwarnings("ignore")

KP_CONF_MIN = 0.30
FAST_IMGSZ, FAST_STRIDE, MAX_FRAMES, BATCH = 480, 3, 150, 16
yolo_fast = None

# ------------------------- features (identical to the training notebook) -------------------------
SIDES = {"L": dict(sh=5, el=7, wr=9,  hip=11, kn=13, an=15),
         "R": dict(sh=6, el=8, wr=10, hip=12, kn=14, an=16)}

def clean_keypoints(kp, conf_min=KP_CONF_MIN):
    T = len(kp)
    xy = kp[..., :2].astype(np.float64).copy(); conf = kp[..., 2]
    for j in range(17):
        ok = conf[:, j] >= conf_min
        if ok.sum() < max(5, 0.15 * T):
            xy[:, j] = np.nan; continue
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
    cL = conf[:, list(SIDES["L"].values())].mean(); cR = conf[:, list(SIDES["R"].values())].mean()
    near = "L" if cL >= cR else "R"
    P = lambda s, n: xy[:, SIDES[s][n]]
    sh, el, wr, hip, kn, an = (P(near, n) for n in ["sh", "el", "wr", "hip", "kn", "an"])
    S = {}
    S["elbow"] = ang(sh, el, wr);  S["shoulder"] = ang(hip, sh, el)
    S["hip"] = ang(sh, hip, kn);   S["knee"] = ang(hip, kn, an)
    S["body_line"] = ang(sh, hip, an);  S["trunk_tilt"] = vert_angle(hip, sh)
    mid_sh = np.nanmean(xy[:, [5, 6]], axis=1); mid_hip = np.nanmean(xy[:, [11, 12]], axis=1)
    v = mid_sh - mid_hip
    S["lateral_tilt"] = np.degrees(np.arctan2(v[:, 0], -v[:, 1]))
    torso = np.linalg.norm(sh - hip, axis=1) + 1e-6
    S["wrist_rel"] = (sh[:, 1] - wr[:, 1]) / torso
    S["wrist_hip"] = (hip[:, 1] - wr[:, 1]) / torso
    both = min(cL, cR) > 0.5
    for name, (a, b, c) in {"asym_elbow": ("sh", "el", "wr"), "asym_knee": ("hip", "kn", "an")}.items():
        if both:
            S[name] = np.abs(ang(P("L", a), P("L", b), P("L", c)) - ang(P("R", a), P("R", b), P("R", c)))
        else:
            S[name] = np.zeros(len(xy))
    return S

def segment_reps(sig, fps, min_period_s=0.7):
    x = np.nan_to_num(sig, nan=np.nanmedian(sig) if np.isfinite(sig).any() else 0.0)
    if len(x) < 10: return []
    win = max(5, int(fps * 0.25) | 1)
    s = savgol_filter(x, min(win, len(x) - (1 - len(x) % 2)), 2) if len(x) > win else x
    spread = np.percentile(s, 95) - np.percentile(s, 5)
    if spread < 1e-3: return []
    peaks, _ = find_peaks(s, prominence=max(0.30 * spread, 1e-3), distance=max(1, int(min_period_s * fps)))
    bounds = list(zip(peaks[:-1], peaks[1:])) if len(peaks) >= 2 else [(0, len(s) - 1)]
    reps = []
    for a, b in bounds:
        seg = s[a:b + 1]
        if len(seg) < 3: continue
        tr = a + int(seg.argmin())
        reps.append(dict(rom=float(seg.max() - seg.min()), dur=(b - a) / fps))
    return reps

def clip_features(S, fps):
    f = {}
    for k, v in S.items():
        vv = v[np.isfinite(v)]
        if len(vv) < 5: vv = np.zeros(5)
        f[f"{k}_mean"] = vv.mean(); f[f"{k}_std"] = vv.std()
        f[f"{k}_p5"] = np.percentile(vv, 5); f[f"{k}_p95"] = np.percentile(vv, 95)
        f[f"{k}_range"] = f[f"{k}_p95"] - f[f"{k}_p5"]
    primary = max(("elbow", "knee", "hip", "lateral_tilt", "shoulder"), key=lambda k: np.nanstd(S[k]))
    reps = segment_reps(S[primary], fps)
    f["n_reps"] = len(reps)
    f["rep_rom_mean"] = float(np.mean([r["rom"] for r in reps])) if reps else 0.0
    f["rep_dur_mean"] = float(np.mean([r["dur"] for r in reps])) if reps else 0.0
    f["reps_per_sec"] = len(reps) / max(len(S["elbow"]) / fps, 1e-3)
    return f

def norm_pose_features(kp):
    xy, conf = clean_keypoints(kp)
    xy = np.nan_to_num(xy, nan=0.0)
    hip = xy[:, [11, 12]].mean(1, keepdims=True); sh = xy[:, [5, 6]].mean(1, keepdims=True)
    torso = np.median(np.linalg.norm(sh - hip, axis=-1)) + 1e-6
    z = (xy - hip) / torso
    f = {}
    for j in range(17):
        for c, cn in enumerate("xy"):
            v = z[:, j, c]
            f[f"nz_{j}{cn}_mean"] = v.mean(); f[f"nz_{j}{cn}_std"] = v.std()
            f[f"nz_{j}{cn}_p5"] = np.percentile(v, 5); f[f"nz_{j}{cn}_p95"] = np.percentile(v, 95)
        vel = np.linalg.norm(np.diff(z[:, j], axis=0), axis=-1)
        f[f"vel_{j}"] = vel.mean() if len(vel) else 0.0
    f["torso_horizontal"] = float(np.mean(np.abs(sh[:, 0, 0] - hip[:, 0, 0]) > np.abs(sh[:, 0, 1] - hip[:, 0, 1])))
    return f

def exercise_features(kp, fps):
    f = clip_features(compute_signals(kp), fps)
    f.update(norm_pose_features(kp))
    return f



# ------------------------- YOLO keypoint extraction -------------------------
def load_yolo(weights):
    global yolo_fast, DEVICE, HALF
    from ultralytics import YOLO
    from device import select_device
    _, DEVICE = select_device()
    HALF = DEVICE != "cpu"
    yolo_fast = YOLO(weights)
    yolo_fast.to(DEVICE)

def pick_person(res, prev_center):
    if res.boxes is None or len(res.boxes) == 0: return None
    xyxy = res.boxes.xyxy.cpu().numpy(); conf = res.boxes.conf.cpu().numpy()
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    centers = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2], 1)
    score = area * conf
    if prev_center is not None:
        d = np.linalg.norm(centers - prev_center, axis=1)
        near = d < 0.25 * math.hypot(*res.orig_shape[::-1])
        if near.any(): score = np.where(near, score, 0)
    return int(score.argmax())

def extract_keypoints_fast(video_path):
    import cv2
    cap = cv2.VideoCapture(str(video_path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, prev, batch, idx = [], None, [], 0
    def flush():
        nonlocal prev, batch
        if not batch: return
        for r in yolo_fast.predict(batch, imgsz=FAST_IMGSZ, device=DEVICE, half=HALF, verbose=False):
            k = pick_person(r, prev)
            if k is None or r.keypoints is None:
                out.append(np.zeros((17, 3), np.float32))
            else:
                xy = r.keypoints.xy[k].cpu().numpy(); cf = r.keypoints.conf[k].cpu().numpy()[:, None]
                out.append(np.hstack([xy, cf]).astype(np.float32))
                b = r.boxes.xyxy[k].cpu().numpy(); prev = np.array([(b[0]+b[2])/2, (b[1]+b[3])/2])
        batch = []
    while len(out) + len(batch) < MAX_FRAMES:
        if idx % FAST_STRIDE == 0:
            ok, frame = cap.read()
            if not ok: break
            batch.append(frame)
            if len(batch) == BATCH: flush()
        else:
            if not cap.grab(): break
        idx += 1
    flush(); cap.release()
    return (np.stack(out)[:MAX_FRAMES] if out else np.zeros((0, 17, 3), np.float32)), fps / FAST_STRIDE

def classify_video(path, min_conf=0.5):
    kp, fps = extract_keypoints_fast(path)
    if len(kp) < 15: return dict(exercise="uncertain", note="video too short or no person found")
    return predict_from_keypoints(kp, fps, min_conf)



# ------------------------- main -------------------------
def main():
    ap = argparse.ArgumentParser(description="Classify the gym exercise in a video")
    ap.add_argument("video", help="video file (.mp4, ...) or cached keypoints (.npz)")
    ap.add_argument("--model", default="models/exercise_classifier.joblib", help="path to the trained .joblib")
    ap.add_argument("--weights", default="yolo11s-pose.pt", help="YOLO pose weights (yolo11m-pose.pt matches training best)")
    ap.add_argument("--min-conf", type=float, default=0.5, help="below this the answer is 'uncertain'")
    a = ap.parse_args()

    if not Path(a.video).exists(): sys.exit(f"File not found: {a.video}")
    if not Path(a.model).exists(): sys.exit(f"Model not found: {a.model}  (use --model /path/to/exercise_classifier.joblib)")

    if a.video.lower().endswith(".npz"):
        z = np.load(a.video); kp, fps = z["kp"], float(z["fps"])
    else:
        import cv2
        load_yolo(a.weights)
        print("Extracting pose from video ...")
        kp, fps = extract_keypoints_fast(a.video)

    if len(kp) < 15: sys.exit("Video too short or no person detected (need at least ~15 sampled frames).")
    found = float((kp[..., 2].mean(1) > 0.3).mean())
    if found < 0.5: print(f"Warning: person detected in only {found:.0%} of frames, result may be unreliable.")

    bundle = joblib.load(a.model)
    x = pd.DataFrame([exercise_features(kp, fps)]).reindex(columns=bundle["columns"])
    proba = bundle["model"].predict_proba(x)[0]
    classes = bundle["model"].classes_; order = proba.argsort()[::-1]

    top, conf = classes[order[0]], float(proba[order[0]])
    print("\n" + "=" * 40)
    print(f"Exercise : {top if conf >= a.min_conf else 'UNCERTAIN (best guess: ' + top + ')'}")
    print(f"Confidence: {conf:.1%}")
    print("Top 3    : " + ", ".join(f"{classes[i]} {proba[i]:.1%}" for i in order[:3]))
    print("=" * 40)

if __name__ == "__main__":
    main()