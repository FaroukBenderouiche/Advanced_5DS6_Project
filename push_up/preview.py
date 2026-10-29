"""OpenCV Push-Up preview with a right-side information panel."""

from __future__ import annotations

import textwrap
import cv2
import numpy as np

from coach import KP_CONF_MIN, SIDES, SKELETON

PANEL_WIDTH = 420
WINDOW_NAME = "Sportini - Push-Up"


def _fault(rep):
    faults = rep.get("faults", []) if rep else []
    rank = {"high": 3, "medium": 2, "low": 1}
    return max(faults, key=lambda x: (rank.get(x.get("severity", "low"), 0), abs(float(x.get("z_score", 0))))) if faults else None


def _wrap(panel, text, y, color, size=0.62):
    for line in textwrap.wrap(str(text), 29) or [""]:
        cv2.putText(panel, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
        y += 26
    return y


def _panel(frame, view, current, total, score, angle, rep):
    panel = np.full((frame.shape[0], PANEL_WIDTH, 3), (24, 27, 34), np.uint8)
    white, muted, accent = (238, 240, 245), (170, 178, 190), (0, 210, 255)
    fault = _fault(rep)
    problem = fault["problem"] if fault else ("GOOD FORM" if rep else "Waiting for first rep")
    correction = fault["recommendation"] if fault else ("Keep the same depth, tempo and body alignment." if rep else "Start the push-up with your body aligned.")
    severity = fault["severity"].upper() if fault else ""
    score_color = (80, 220, 120) if score >= 70 else (0, 165, 255) if score >= 50 else (70, 80, 235)
    y = 46
    for label, value, size in (("SPORTINI", "", 1.0), ("Exercise", "Push-Up", .82), ("View", view.title(), .76),
                               ("Rep", f"{current} / {total}", .9), ("Score", f"{score:.0f} / 100", .95)):
        cv2.putText(panel, label, (24, y), cv2.FONT_HERSHEY_SIMPLEX, size, accent if label == "SPORTINI" else muted, 2 if label in ("SPORTINI", "Score") else 1, cv2.LINE_AA)
        if value:
            y += 31
            cv2.putText(panel, value, (24, y), cv2.FONT_HERSHEY_SIMPLEX, size, score_color if label == "Score" else white, 2 if label in ("Rep", "Score") else 1, cv2.LINE_AA)
        y += 47 if label != "SPORTINI" else 32
    cv2.putText(panel, f"Elbow angle: {angle:.0f} deg", (24, y), cv2.FONT_HERSHEY_SIMPLEX, .58, accent, 1, cv2.LINE_AA)
    y += 48
    cv2.putText(panel, "Problem", (24, y), cv2.FONT_HERSHEY_SIMPLEX, .55, muted, 1, cv2.LINE_AA)
    y = _wrap(panel, problem, y + 29, white) + 15
    cv2.putText(panel, "Correction", (24, y), cv2.FONT_HERSHEY_SIMPLEX, .55, muted, 1, cv2.LINE_AA)
    y = _wrap(panel, correction, y + 29, white, .58) + 15
    if severity:
        cv2.putText(panel, "Severity", (24, y), cv2.FONT_HERSHEY_SIMPLEX, .55, muted, 1, cv2.LINE_AA)
        cv2.putText(panel, severity, (24, y + 31), cv2.FONT_HERSHEY_SIMPLEX, .82, (70, 80, 235) if severity == "HIGH" else (0, 165, 255), 2, cv2.LINE_AA)
    return np.hstack([frame, panel])


def _voice_panel(frame, view, update, angle, score):
    panel = np.full((frame.shape[0], PANEL_WIDTH, 3), (24, 27, 34), np.uint8)
    white, muted, accent = (238, 240, 245), (170, 178, 190), (0, 210, 255)
    y = 46
    for label, value in (
        ("SPORTINI", ""), ("Exercise", "Push-Up"), ("View", view.title()),
        ("Phase", update.phase), ("Rep", str(update.rep)),
        ("Current form", "Needs correction" if update.fault else "Good"),
    ):
        cv2.putText(panel, label, (24, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.82 if label != "SPORTINI" else 1.0,
                    accent if label == "SPORTINI" else muted, 2 if label == "SPORTINI" else 1,
                    cv2.LINE_AA)
        if value:
            y += 31
            cv2.putText(panel, value, (24, y), cv2.FONT_HERSHEY_SIMPLEX, .82,
                        white, 2 if label in ("Phase", "Rep") else 1, cv2.LINE_AA)
        y += 42 if label != "SPORTINI" else 32
    cv2.putText(panel, f"Elbow angle: {angle:.0f} deg", (24, y),
                cv2.FONT_HERSHEY_SIMPLEX, .58, accent, 1, cv2.LINE_AA)
    y += 52
    cv2.putText(panel, "VOICE FEEDBACK", (24, y), cv2.FONT_HERSHEY_SIMPLEX,
                .55, muted, 1, cv2.LINE_AA)
    _wrap(panel, getattr(update, "display", update.phrase) if update.fault else "—",
          y + 30, white, .65)
    return np.hstack([frame, panel])


def _skeleton(frame, points):
    for first, second in SKELETON:
        if points[first, 2] > KP_CONF_MIN and points[second, 2] > KP_CONF_MIN:
            cv2.line(frame, tuple(points[first, :2].astype(int)), tuple(points[second, :2].astype(int)), (255, 160, 0), 2, cv2.LINE_AA)
    for point in points:
        if point[2] > KP_CONF_MIN:
            cv2.circle(frame, tuple(point[:2].astype(int)), 4, (0, 255, 255), -1, cv2.LINE_AA)


def render_push_up(video_in, video_out, kp, stride, result, signals, reps, view, show=False):
    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for preview: {video_in}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width + PANEL_WIDTH, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create annotated video: {video_out}")
    paused, index = False, 0
    display_reps = result.get("reps", [])
    try:
        if show:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                sample = min(index // stride, len(kp) - 1)
                points = kp[sample]
                _skeleton(frame, points)
                angle = float(signals["elbow_angle"][sample])
                elbow = SIDES[result.get("pose_quality", {}).get("near_side", "L")]["el"]
                cv2.putText(frame, f"Elbow: {angle:.0f} deg", (int(points[elbow, 0]) + 10, int(points[elbow, 1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2, cv2.LINE_AA)
                completed = sum(rep["end"] <= sample for rep in reps)
                shown = display_reps[completed - 1] if completed and completed <= len(display_reps) else None
                canvas = _panel(
                    frame, view, min(completed + 1, len(display_reps)),
                    len(display_reps),
                    shown["score"] if shown else result.get("overall_score", 0),
                    angle, shown,
                )
                writer.write(canvas)
                if show:
                    cv2.imshow(WINDOW_NAME, canvas)
                index += 1
            if show:
                key = cv2.waitKey(max(1, round(1000 / fps)) if not paused else 30) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key == 32:
                    paused = not paused
            elif paused:
                break
    finally:
        cap.release()
        writer.release()
        if show:
            cv2.destroyWindow(WINDOW_NAME)


def render_push_up_voice(video_in, video_out, kp, stride, result, signals,
                         view, artifact, show=False):
    """Render a causal preview; only the current sampled keypoint is consumed."""
    from .voice import CausalPushUpCoach

    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for preview: {video_in}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width + PANEL_WIDTH, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create annotated video: {video_out}")
    coach = CausalPushUpCoach(
        signals, len(kp) / max((len(kp) - 1) * stride / fps, 1e-6),
        view, artifact, result.get("analysis_confidence", "low")
    )
    paused, index, last_sample = False, 0, -1
    update = type("Update", (), {"phase": "TOP", "rep": 0, "fault": None,
                                 "phrase": "", "quality_ok": False})()
    try:
        if show:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                sample = min(index // max(stride, 1), len(kp) - 1)
                if sample != last_sample:
                    update = coach.update(sample, index / fps)
                    last_sample = sample
                points = kp[sample]
                _skeleton(frame, points)
                angle = float(signals["elbow_angle"][sample])
                canvas = _voice_panel(frame, view, update, angle, result.get("overall_score", 0))
                writer.write(canvas)
                if show:
                    cv2.imshow(WINDOW_NAME, canvas)
                index += 1
            if show:
                key = cv2.waitKey(max(1, round(1000 / fps)) if not paused else 30) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key == 32:
                    paused = not paused
            elif paused:
                break
    finally:
        coach.close()
        cap.release()
        writer.release()
        if show:
            cv2.destroyWindow(WINDOW_NAME)
    for event in coach.events:
        print(
            f"[Voice] {event['fault']} confirmed at video time: {event['video_time']:.2f}s; "
            f"speech queued at monotonic: {event['queued_monotonic']:.3f}"
        )
    for started in coach.worker.started:
        print(
            f"[Voice] speech started for {started['phrase']!r}; "
            f"video time: {started['video_time']:.2f}s; "
            f"queue latency: {started['queue_latency_ms']:.1f} ms"
        )
