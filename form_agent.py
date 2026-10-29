#!/usr/bin/env python3
"""
Form-correction agent for several exercises (rule-based, no trained form model needed)
--------------------------------------------------------------------------------------
Real-tool pipeline (not LLM text generation):
  1. YOLO-Pose keypoints (real CV model), optionally on one half of a split-screen video
  2. Active-arm selection from wrist motion + visibility
  3. Deterministic angle / distance geometry per frame
  4. Deterministic rules (thresholds)  ->  green / red per frame, with a reason
  5. Red/green skeleton rendering (OpenCV) + short voice cue for each fault (pyttsx3 + ffmpeg)
  6. Verdict, and similar-exercise recommendation when the form is correct

Exercises : tricep (overhead extension), bicep_curl
Views     : side | front.  A video that changes view can be described with a list:
              --view side,front@8.4        (side from 0 s, front from 8.4 s)

Split-screen videos (correct form on top, wrong form at the bottom, as in many tutorials):
              --split-screen               each half is analysed independently

Usage (from the folder that contains coach.py and exercise_recommender.py):
    python form_agent.py bicepsCurl.mp4 --exercise bicep_curl --view side,front@8.4 --split-screen
    python form_agent.py triceps.mp4    --exercise tricep     --view side
    python form_agent.py triceps2.mp4   --exercise tricep     --view front
Requires: pip install pyttsx3     and ffmpeg on PATH.
"""
import sys, subprocess, json, argparse, shutil
from pathlib import Path

import numpy as np
import cv2
from scipy.signal import medfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coach import (clean_keypoints, ang, vert_angle, segment_reps, pick_person,
                   SIDES, SKELETON, KP_CONF_MIN)
from exercise_recommender import recommend

STRIDE = 2            # keypoint sampling stride
CORRECT_SHARE = 0.80  # form is "correct overall" when >= 80 % of reps/frames are green

# ------------------------------ rule thresholds ------------------------------
# tricep, side view (cable): range-of-motion per rep
TRI_ROM_MIN, TRI_VMIN_MAX, TRI_VMAX_MIN = 75.0, 88.0, 145.0
# tricep, front view: elbow-head offset (in shoulder widths) while the elbow is above the shoulder
TRI_FLARE = 0.55
# bicep curl, side view: how far the hip-shoulder-elbow angle rises above its resting value
# (elbow travelling forward) and how far the trunk tilts (momentum)
# measured on a labelled clip: correct 5-15 deg / 5 deg, wrong up to 46 deg / 8 deg
BIC_ELBOW_FWD, BIC_TRUNK = 20.0, 7.0
# bicep curl, front view: elbow-torso offset in shoulder widths (correct <= 0.22, wrong up to 0.51)
BIC_FLARE = 0.30
# bicep curl range-of-motion guards (NOT yet exercised by a failing example, standard values)
BIC_TOP_MAX, BIC_BOTTOM_MIN = 80.0, 150.0

PROFILES = {
    "tricep": dict(title="TRICEP EXTENSION", rec_key="tricep", rec_emphasis=["long_head"],
                   equipment={"side": "cable_rope", "front": "dumbbell"},
                   current={"cable_rope": "Overhead cable rope extension",
                            "dumbbell": "Single-arm dumbbell overhead extension"}),
    "bicep_curl": dict(title="BICEP CURL", rec_key="bicep_curl", rec_emphasis=["long_head"],
                       equipment={"side": "dumbbell", "front": "dumbbell"}, current={}),
}

VOICE_TEXT = {
    "short_rom":          "Go through the full range",
    "not_deep_enough":    "Lower the weight more, go deeper",
    "not_full_extension": "Extend your arm fully at the top",
    "elbow_flare":        "Keep your elbow close to your head",
    "elbow_forward":      "Keep your elbow by your side",
    "trunk_swing":        "Don't swing your back",
    "curl_flare":         "Keep your elbows close to your body",
    "short_curl":         "Curl all the way up",
    "not_lowered":        "Lower all the way down",
}
COLORS = {"green": (60, 200, 60), "red": (0, 0, 255), "neutral": (0, 200, 255)}
LABELS = {"green": "GOOD FORM", "red": "FIX FORM", "neutral": "..."}


# ------------------------------ keypoints ------------------------------
def extract_region(video, y0, y1, weights, stride):
    """YOLO-Pose on rows y0:y1 of every `stride`-th frame (same tracking logic as coach.py)."""
    import torch
    from ultralytics import YOLO
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[agent] YOLO {weights} on rows {y0}-{y1} | device: {device}")
    yolo = YOLO(weights)
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames, idx, prev = [], 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            r = yolo.predict(frame[y0:y1], imgsz=640, device=device, verbose=False)[0]
            k = pick_person(r, prev)
            if k is None or r.keypoints is None:
                frames.append(np.zeros((17, 3), np.float32))
            else:
                xy = r.keypoints.xy[k].cpu().numpy(); cf = r.keypoints.conf[k].cpu().numpy()[:, None]
                frames.append(np.hstack([xy, cf]).astype(np.float32))
                b = r.boxes.xyxy[k].cpu().numpy(); prev = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        idx += 1
        if total and idx % 60 == 0:
            print(f"\r[agent] extracting keypoints {idx}/{total}", end="", flush=True)
    cap.release(); print()
    return np.stack(frames) if frames else np.zeros((0, 17, 3), np.float32), vfps / stride, vfps


def detect_split_row(video):
    """Row where a top clip meets a bottom clip: the strongest horizontal edge near the middle."""
    cap = cv2.VideoCapture(str(video))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    acc, cnt = np.zeros(H - 1), 0
    for k in range(0, max(n, 1), max(1, n // 20)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(float)
        acc += np.abs(np.diff(g, axis=0)).mean(1); cnt += 1
    cap.release()
    lo, hi = int(H * 0.42), int(H * 0.58)
    return int(np.argmax(acc[lo:hi])) + lo


# ------------------------------ geometry ------------------------------
def pick_active_arm(kp):
    """Working arm = among the reliably visible arms (wrist+elbow conf >= 0.5 in >= 90 % of frames),
    the one whose wrist moves most vertically; fall back to the best mean confidence."""
    info = {}
    for s in ("L", "R"):
        P = SIDES[s]
        ok = (kp[:, P["wr"], 2] >= 0.5) & (kp[:, P["el"], 2] >= 0.5)
        info[s] = dict(visible=float(ok.mean()),
                       motion=float(np.std(kp[ok, P["wr"], 1])) if ok.sum() > 5 else 0.0,
                       conf=float(kp[:, [P["sh"], P["el"], P["wr"]], 2].mean()))
    eligible = [s for s in info if info[s]["visible"] >= 0.9]
    return (max(eligible, key=lambda s: info[s]["motion"]) if eligible
            else max(info, key=lambda s: info[s]["conf"])), info


def geometry(kp):
    side, info = pick_active_arm(kp)
    P = SIDES[side]
    xy, _ = clean_keypoints(kp)
    sh, el, wr, hip = (xy[:, P[k]] for k in ("sh", "el", "wr", "hip"))
    shw = np.linalg.norm(xy[:, 5] - xy[:, 6], axis=1) + 1e-6
    return dict(arm=side, info=info,
                elbow=ang(sh, el, wr), shoulder=ang(hip, sh, el), trunk=vert_angle(hip, sh),
                el_off=np.abs(el[:, 0] - sh[:, 0]) / shw,                    # elbow <-> shoulder
                head_off=np.abs(el[:, 0] - xy[:, 0, 0]) / shw,               # elbow <-> nose
                overhead=el[:, 1] < sh[:, 1],
                visible=kp[:, [P["sh"], P["el"], P["wr"]], 2].min(1) >= 0.3)


def _smooth(flags):
    return medfilt(np.asarray(flags).astype(int), 3).astype(bool)


# ------------------------------ rules ------------------------------
def analyze_scene(kp, fps, exercise, view):
    n = len(kp)
    g = geometry(kp)
    status, reason = ["neutral"] * n, [None] * n
    out = dict(arm=g["arm"], view=view, unit="frames")

    if exercise == "tricep" and view == "side":
        reps = segment_reps(g["elbow"], fps)
        rep_eval = []
        for i, r in enumerate(reps):
            rs = []
            if r["rom"] < TRI_ROM_MIN:   rs.append("short_rom")
            if r["vmin"] > TRI_VMIN_MAX: rs.append("not_deep_enough")
            if r["vmax"] < TRI_VMAX_MIN: rs.append("not_full_extension")
            rep_eval.append(dict(idx=i, start=r["start"], end=r["end"], rom=round(r["rom"], 1),
                                  vmin=round(r["vmin"], 1), vmax=round(r["vmax"], 1), ok=not rs, reasons=rs))
            for f in range(r["start"], min(r["end"] + 1, n)):
                status[f] = "green" if not rs else "red"
                reason[f] = rs[0] if rs else None
        good = sum(e["ok"] for e in rep_eval)
        out.update(unit="reps", ok=good, total=len(rep_eval), reps=rep_eval)
        hud = [f"Elbow angle: {g['elbow'][k]:.0f} deg" for k in range(n)]

    elif exercise == "tricep":                                   # front
        flare = _smooth(g["overhead"] & (g["head_off"] > TRI_FLARE)) & g["overhead"]
        for k in range(n):
            if g["overhead"][k]:
                status[k] = "red" if flare[k] else "green"
                reason[k] = "elbow_flare" if flare[k] else None
        tot = int(g["overhead"].sum())
        out.update(ok=tot - int(flare.sum()), total=tot)
        hud = [f"Elbow-head offset: {g['head_off'][k]:.2f}" for k in range(n)]

    else:                                                        # bicep_curl
        vis = g["visible"]
        if view == "side":
            sh_dev = g["shoulder"] - np.percentile(g["shoulder"], 10)
            tr_dev = g["trunk"] - np.percentile(g["trunk"], 10)
            r_fwd, r_trk = _smooth(sh_dev > BIC_ELBOW_FWD), _smooth(tr_dev > BIC_TRUNK)
            checks = [("elbow_forward", r_fwd), ("trunk_swing", r_trk)]
            hud = [f"Elbow drift: {sh_dev[k]:.0f} deg" for k in range(n)]
        else:
            checks = [("curl_flare", _smooth(g["el_off"] > BIC_FLARE))]
            hud = [f"Elbow offset: {g['el_off'][k]:.2f}" for k in range(n)]
        for k in range(n):
            if vis[k]:
                status[k] = "green"
        for name, flags in checks:
            for k in range(n):
                if vis[k] and flags[k] and reason[k] is None:
                    status[k], reason[k] = "red", name
        for r in segment_reps(g["elbow"], fps):                  # range-of-motion guards
            rs = "not_lowered" if r["vmax"] < BIC_BOTTOM_MIN else ("short_curl" if r["vmin"] > BIC_TOP_MAX else None)
            if rs:
                for f in range(r["start"], min(r["end"] + 1, n)):
                    if status[f] != "neutral" and reason[f] is None:
                        status[f], reason[f] = "red", rs
        evaluated = [k for k in range(n) if status[k] != "neutral"]
        out.update(ok=sum(status[k] == "green" for k in evaluated), total=len(evaluated))

    out.update(status=status, reason=reason, hud=hud)
    return out


def parse_views(spec, fps, n):
    """'side' or 'side,front@8.4' -> [(k0, k1, view)] on the sampled-frame axis."""
    parts, starts = spec.split(","), []
    for i, p in enumerate(parts):
        v, _, t = p.partition("@")
        if v not in ("side", "front"):
            sys.exit(f"Unknown view '{v}' (use side or front)")
        starts.append((int(round(float(t) * fps)) if t else 0, v))
    starts[0] = (0, starts[0][1])
    return [(k0, starts[i + 1][0] if i + 1 < len(starts) else n, v) for i, (k0, v) in enumerate(starts)]


def analyze_region(name, kp, fps, exercise, view_spec, equipment_arg):
    prof = PROFILES[exercise]
    n = len(kp)
    status, reason, hud, scenes = [], [], [], []
    ok = total = 0
    unit = None
    for k0, k1, view in parse_views(view_spec, fps, n):
        s = analyze_scene(kp[k0:k1], fps, exercise, view)
        status += s["status"]; reason += s["reason"]; hud += s["hud"]
        unit = unit or s["unit"]
        ok += s["ok"]; total += s["total"]
        scenes.append({k: v for k, v in s.items() if k not in ("status", "reason", "hud")} | dict(from_frame=k0, to_frame=k1))
        print(f"[{name}] {view:5s} frames {k0}-{k1}: active arm {s['arm']} | "
              f"{s['ok']}/{s['total']} {s['unit']} correct")
    share = ok / total if total else 0.0
    enough = total >= (3 if unit == "reps" else 15)
    correct = enough and share >= CORRECT_SHARE
    first_view = parse_views(view_spec, fps, n)[0][2]
    equipment = equipment_arg or prof["equipment"][first_view]
    recs_all = recommend(prof["rec_key"], equipment, prof["rec_emphasis"], prof["current"].get(equipment))
    recs = recs_all if correct else []
    if correct:
        print(f"[{name}] Verdict: form CORRECT ({share:.0%} good). Similar exercises to try next:")
        for i, r in enumerate(recs, 1):
            print(f"      {i}. {r['name']} ({r['equipment']}, {r['level']}) - {r['why']}")
    else:
        print(f"[{name}] Verdict: form NOT yet correct ({share:.0%} good, need {CORRECT_SHARE:.0%}) - "
              "no new exercise suggested, fix the form first.")
    return dict(name=name, status=status, reason=reason, hud=hud, kp=kp, recs=recs, recs_all=recs_all,
                share=share, correct=correct, unit=unit, scenes=scenes,
                report=dict(exercise=exercise, scenes=scenes, form_share=round(share, 3), unit=unit,
                            form_correct=correct, equipment=equipment, recommendations=recs_all))


def voice_cues(status, reason, raw_fps):
    ev, last = [], -99.0
    for k in range(len(status)):
        if status[k] == "red":
            t = (k * STRIDE) / raw_fps
            starts = (k == 0 or status[k - 1] != "red")
            if (starts and t - last >= 2.0) or (not starts and t - last >= 4.0):
                ev.append((t, VOICE_TEXT[reason[k]])); last = t
    return ev


FAULT_ADVICE = {
    "short_rom": "Range of motion too small", "not_deep_enough": "Arm not lowered deep enough",
    "not_full_extension": "Arm not fully extended at the top", "elbow_flare": "Elbow drifting away from the head",
    "elbow_forward": "Elbow drifting forward", "trunk_swing": "Body swinging (momentum)",
    "curl_flare": "Elbows flaring away from the body", "short_curl": "Curl not reaching the top",
    "not_lowered": "Arm not lowered fully",
}


def write_report(path, video, exercise, results, raw_fps):
    """Self-contained HTML report: verdict, faults with timestamps, similar exercises."""
    from html import escape as E
    from datetime import datetime
    title = PROFILES[exercise]["title"].title()
    parts = []
    for r in results:
        faults = {}
        for k, (st, why) in enumerate(zip(r["status"], r["reason"])):
            if st == "red" and why:
                f = faults.setdefault(why, [0, k * STRIDE / raw_fps, k * STRIDE / raw_fps])
                f[0] += 1; f[2] = k * STRIDE / raw_fps
        frows = "".join(
            f"<tr><td>{E(FAULT_ADVICE[w])}</td><td>{E(VOICE_TEXT[w])}</td><td>{v[1]:.1f}s - {v[2]:.1f}s</td>"
            f"<td>{v[0] * STRIDE / raw_fps:.1f}s</td></tr>" for w, v in sorted(faults.items(), key=lambda x: -x[1][0]))
        reps = ""
        for sc in r["scenes"]:
            for e in sc.get("reps", []):
                reps += (f"<tr><td>{e['idx'] + 1}</td><td>{e['rom']}</td><td>{e['vmin']}</td><td>{e['vmax']}</td>"
                         f"<td class={'ok' if e['ok'] else 'bad'}>{'OK' if e['ok'] else E(', '.join(VOICE_TEXT[x] for x in e['reasons']))}</td></tr>")
        views = ", ".join(f"{sc['view']} ({sc['ok']}/{sc['total']} {sc['unit']} good)" for sc in r["scenes"])
        cls, verdict = ("ok", "FORM CORRECT") if r["correct"] else ("bad", "FORM NEEDS WORK")
        recs = "".join(f"<tr><td>{i}</td><td><b>{E(x['name'])}</b></td><td>{E(x['equipment'].replace('_', ' '))}</td>"
                       f"<td>{E(x['level'])}</td><td>{E(x['why'])}</td></tr>" for i, x in enumerate(r["recs_all"], 1))
        note = ("You performed this exercise correctly - progress with these similar exercises:" if r["correct"] else
                "Fix the faults above first. These similar exercises are for after your form is correct:")
        parts.append(f"""<h2>Clip: {E(r['name'])}</h2>
<p class="{cls} big">{verdict} - {r['share']:.0%} good ({E(views)})</p>
<h3>Detected faults</h3>{('<table><tr><th>Fault</th><th>Voice instruction</th><th>When</th><th>Total time</th></tr>' + frows + '</table>') if frows else '<p class=ok>No fault detected.</p>'}
{('<h3>Repetitions</h3><table><tr><th>#</th><th>ROM (deg)</th><th>Min angle</th><th>Max angle</th><th>Result</th></tr>' + reps + '</table>') if reps else ''}
<h3>Similar exercises</h3><p>{note}</p>
<table><tr><th>#</th><th>Exercise</th><th>Equipment</th><th>Level</th><th>Why</th></tr>{recs}</table>""")
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(title)} report</title><style>
body{{font:15px system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;width:100%;margin:8px 0 16px}}th,td{{border:1px solid #ccc;padding:6px 8px;text-align:left}}
th{{background:#f0f0f0}}.ok{{color:#1a8f3a;font-weight:600}}.bad{{color:#d11;font-weight:600}}.big{{font-size:18px}}
.meta{{color:#666}}@media(prefers-color-scheme:dark){{body{{background:#161616;color:#eee}}th{{background:#2a2a2a}}td,th{{border-color:#444}}}}
</style><h1>{E(title)} - Form Analysis Report</h1>
<p class="meta">Video: {E(video)} - generated {datetime.now():%Y-%m-%d %H:%M} - deterministic agent (YOLO-Pose keypoints + geometric rules, no LLM)</p>
{''.join(parts)}
<p class="meta">Limits: rule thresholds were calibrated on a small number of clips; use as coaching guidance, not a medical assessment.</p></html>"""
    Path(path).write_text(html, encoding="utf-8")


# ------------------------------ main ------------------------------
def main():
    ap = argparse.ArgumentParser(description="Rule-based exercise form agent")
    ap.add_argument("video")
    ap.add_argument("--exercise", choices=sorted(PROFILES), required=True)
    ap.add_argument("--view", default="side", help="side | front | 'side,front@8.4' (view changes at 8.4 s)")
    ap.add_argument("--split-screen", action="store_true", help="analyse the top and bottom halves independently")
    ap.add_argument("--split-row", type=int, default=None, help="row where the halves meet (default: auto-detect)")
    ap.add_argument("--equipment", default=None)
    ap.add_argument("--weights", default="yolo11m-pose.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    video = Path(args.video).resolve()
    if not video.exists():
        sys.exit(f"Video not found: {video}")
    out_dir = Path(args.out).resolve() if args.out else video.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    video_silent, video_final = out_dir / f"{stem}_coach_silent.mp4", out_dir / f"{stem}_coach.mp4"
    report_json = out_dir / f"{stem}_coach.json"

    cap = cv2.VideoCapture(str(video))
    raw_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if args.split_screen:
        j = args.split_row if args.split_row is not None else detect_split_row(video)
        h = j - 10
        regions = [("top", 0, h), ("bottom", j + 2, min(H, j + 2 + h))]
        print(f"[agent] split-screen: boundary at row {j} -> top rows 0-{h}, bottom rows {j + 2}-{regions[1][2]}")
    else:
        regions = [("full", 0, H)]

    results = []
    for name, y0, y1 in regions:
        cache = out_dir / f"{stem}.{name}.kp_{Path(args.weights).stem}.npz"
        if cache.exists() and not args.no_cache:
            z = np.load(cache); kp, eff = z["kp"], float(z["eff_fps"])
            print(f"[agent] using cached keypoints: {cache.name}")
        else:
            kp, eff, _ = extract_region(video, y0, y1, args.weights, STRIDE)
            np.savez_compressed(cache, kp=kp, eff_fps=eff, raw_fps=raw_fps)
        if len(kp) < 15:
            sys.exit("Too few frames with a detected person.")
        res = analyze_region(name, kp, eff, args.exercise, args.view, args.equipment)
        res["y0"], res["y1"] = y0, y1
        results.append(res)

    n = min(len(r["kp"]) for r in results)
    total_dur = n * STRIDE / raw_fps
    card_t0 = max(0.0, total_dur - 4.5)

    # voice events from every region, merged in time order (no two cues closer than 2 s)
    events = []
    for r in results:
        events += voice_cues(r["status"], r["reason"], raw_fps)
        if r["recs"]:
            events.append((card_t0 + 0.3, "Great form. Next, try " + " or ".join(x["name"] for x in r["recs"][:2])))
    events.sort()
    voice_events = []
    for t, txt in events:
        if not voice_events or t - voice_events[-1][0] >= 2.0:
            voice_events.append((t, txt))

    report_json.write_text(json.dumps(dict(
        video=video.name, exercise=args.exercise, view=args.view, split_screen=args.split_screen,
        regions={r["name"]: r["report"] for r in results},
        voice_events=[(round(t, 2), txt) for t, txt in voice_events]), indent=2))
    print("Saved report:", report_json)
    report_html = out_dir / f"{stem}_report.html"
    write_report(report_html, video.name, args.exercise, results, raw_fps)
    print("Saved HTML report with similar exercises:", report_html)

    # --- render ---
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or raw_fps
    out = cv2.VideoWriter(str(video_silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    title = PROFILES[args.exercise]["title"] + " - Form Agent"
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        k = min(idx // STRIDE, n - 1)
        for r in results:
            reg = frame[r["y0"]:r["y1"]]
            h = reg.shape[0]
            fs = max(0.45, min(W, h) / 1000); th = max(1, int(round(fs * 2.5)))
            st = r["status"][k]; color = COLORS[st]; pts = r["kp"][k]
            for a, b in SKELETON:
                if pts[a, 2] > KP_CONF_MIN and pts[b, 2] > KP_CONF_MIN:
                    cv2.line(reg, tuple(int(v) for v in pts[a, :2]), tuple(int(v) for v in pts[b, :2]), color, th + 1)
            for jn in range(17):
                if pts[jn, 2] > KP_CONF_MIN:
                    cv2.circle(reg, tuple(int(v) for v in pts[jn, :2]), th + 2, color, -1)
            ov = reg.copy(); cv2.rectangle(ov, (0, 0), (W, int(125 * fs)), (0, 0, 0), -1)
            reg[:] = cv2.addWeighted(ov, 0.6, reg, 0.4, 0)
            cv2.putText(reg, title, (10, int(32 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (255, 255, 255), max(1, th - 1))
            cv2.putText(reg, LABELS[st], (10, int(75 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2, color, th)
            cv2.putText(reg, r["hud"][k], (10, int(108 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, (255, 255, 255), max(1, th - 1))
            if r["reason"][k]:
                cv2.putText(reg, VOICE_TEXT[r["reason"][k]], (10, h - int(24 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (0, 0, 255), th)
            if r["recs"] and idx / fps >= card_t0:
                lines = [("GREAT FORM - TRY NEXT:", COLORS["green"])] + \
                        [(f"{i}. {x['name']} ({x['equipment'].replace('_', ' ')})", (255, 255, 255)) for i, x in enumerate(r["recs"], 1)]
                lh = int(36 * fs); ph = lh * len(lines) + int(24 * fs)
                ov = reg.copy(); cv2.rectangle(ov, (0, h - ph), (W, h), (0, 0, 0), -1)
                reg[:] = cv2.addWeighted(ov, 0.72, reg, 0.28, 0)
                for i, (txt, col) in enumerate(lines):
                    cv2.putText(reg, txt, (10, h - ph + int(30 * fs) + i * lh), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, col, max(1, th - 1))
        if len(results) > 1:
            cv2.line(frame, (0, results[1]["y0"] - 1), (W, results[1]["y0"] - 1), (255, 255, 255), 1)
        out.write(frame)
        idx += 1
    cap.release(); out.release()
    print("Saved silent annotated video:", video_silent)

    # --- voice + mux ---
    def finish_without_voice(msg):
        print(msg); shutil.copy(video_silent, video_final)
        print("Saved final video (no voice):", video_final)

    if shutil.which("ffmpeg") is None:
        return finish_without_voice("[agent] ffmpeg not found on PATH - skipping voice.")
    try:
        import pyttsx3
    except ImportError:
        return finish_without_voice("[agent] pyttsx3 not installed (pip install pyttsx3) - skipping voice.")
    if not voice_events:
        shutil.copy(video_silent, video_final)
        return print("Nothing to say. Saved:", video_final)

    engine = pyttsx3.init(); engine.setProperty("rate", 165)

    def english_score(v):
        nm = v.name.lower(); langs = " ".join(str(x) for x in (getattr(v, "languages", []) or [])).lower()
        if any(w in nm for w in ("chinese", "mandarin", "cantonese", "french", "german", "spanish")):
            return 0
        if "en-us" in langs or "en_us" in langs or "en-gb" in langs or "(united states)" in nm or "english (" in nm:
            return 3
        return 2 if (nm.startswith("english") or " english" in nm or "en-" in nm) else 0
    best = max(engine.getProperty("voices"), key=english_score, default=None)
    if best is not None and english_score(best) > 0:
        engine.setProperty("voice", best.id); print(f"[agent] using voice: {best.name}")
    else:
        print("[agent] no English voice found, using the system default voice.")

    voice_id = best.id if (best is not None and english_score(best) > 0) else None
    try:
        engine.stop()
    except Exception:
        pass
    del engine

    # Each sentence is synthesized in its own process with a timeout, so a stuck audio driver
    # can never freeze the whole run (pyttsx3.runAndWait() can hang forever on some Windows PCs).
    helper = ("import sys,pyttsx3\n"
              "e=pyttsx3.init(); e.setProperty('rate',165)\n"
              "v=sys.argv[3]\n"
              "if v: e.setProperty('voice',v)\n"
              "e.save_to_file(sys.argv[1],sys.argv[2]); e.runAndWait()\n")
    wav_for = {}
    for text in dict.fromkeys(txt for _, txt in voice_events):
        p = out_dir / f"{stem}_voice_{len(wav_for)}.wav"
        p.unlink(missing_ok=True)
        try:
            subprocess.run([sys.executable, "-c", helper, text, str(p), voice_id or ""], timeout=30,
                           capture_output=True)
        except subprocess.TimeoutExpired:
            print(f"[agent] pyttsx3 timed out on: {text!r}")
        if (not p.exists() or p.stat().st_size == 0) and sys.platform == "win32":
            ps = ("Add-Type -AssemblyName System.Speech;"
                  "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                  f"$s.SetOutputToWaveFile('{p}');$s.Speak('{text.replace(chr(39), '')}');$s.Dispose()")
            try:
                subprocess.run(["powershell", "-NoProfile", "-Command", ps], timeout=30, capture_output=True)
                print(f"[agent] used Windows System.Speech fallback for: {text!r}")
            except subprocess.TimeoutExpired:
                print(f"[agent] System.Speech timed out on: {text!r}")
        wav_for[text] = p
    clips = [(t, wav_for[txt]) for t, txt in voice_events]
    if not all(p.exists() and p.stat().st_size > 0 for _, p in clips):
        return finish_without_voice("[agent] voice synthesis produced no audio - keeping the silent video.")

    inputs, filters = [], []
    for i, (t, p) in enumerate(clips):
        inputs += ["-i", str(p)]; d = int(t * 1000)
        filters.append(f"[{i + 1}:a]adelay={d}|{d}[a{i}]")
    mix = "".join(f"[a{i}]" for i in range(len(clips)))
    fc = ";".join(filters) + f";{mix}amix=inputs={len(clips)}:duration=longest:dropout_transition=0:normalize=0[am];[am]apad[aout]"
    cmd = ["ffmpeg", "-y", "-i", str(video_silent)] + inputs + ["-filter_complex", fc, "-map", "0:v", "-map", "[aout]",
           "-c:v", "copy", "-c:a", "aac", "-t", f"{total_dur:.2f}", str(video_final)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-800:]); return finish_without_voice("[agent] ffmpeg mux failed - kept the silent video.")
    print("Saved final video with voice:", video_final)


if __name__ == "__main__":
    main()