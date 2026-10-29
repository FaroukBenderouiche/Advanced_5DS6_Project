"""OpenCV preview and annotated-video renderer for bicep curl analysis."""

from __future__ import annotations

import textwrap

import cv2
import numpy as np

from coach import KP_CONF_MIN, SKELETON, SIDES


PANEL_WIDTH = 420
WINDOW_NAME = "Sportini - Bicep Curl"
GOOD_PROBLEM = "GOOD FORM"
GOOD_CORRECTION = "Keep the same range of motion and maintain control."


def _fit_frame(frame, max_height=900):
    height, width = frame.shape[:2]
    if height <= max_height:
        return frame
    scale = max_height / height
    return cv2.resize(frame, (int(width * scale), max_height))


def _draw_wrapped(panel, text, origin, max_chars, color, scale=0.65, thickness=1):
    x, y = origin
    lines = textwrap.wrap(str(text), width=max_chars) or [""]
    line_height = int(27 * scale / 0.65)
    for line in lines:
        cv2.putText(
            panel, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            scale, color, thickness, cv2.LINE_AA,
        )
        y += line_height
    return y


def _main_fault(rep):
    faults = rep.get("faults", [])
    if not faults:
        return None
    severity_rank = {"high": 3, "medium": 2, "low": 1}
    return max(
        faults,
        key=lambda fault: (
            severity_rank.get(fault.get("severity", "low"), 0),
            abs(float(fault.get("z_score", 0.0))),
        ),
    )


def _panel_text(rep, current_rep, total_reps, score):
    if rep is None:
        return {
            "problem": "Waiting for first rep",
            "correction": "Start the curl with your upper arm stable.",
            "severity": "",
            "score": score,
        }
    fault = _main_fault(rep)
    if fault is None:
        return {
            "problem": GOOD_PROBLEM,
            "correction": GOOD_CORRECTION,
            "severity": "",
            "score": rep["score"],
        }
    return {
        "problem": fault.get("problem", fault["type"].replace("_", " ")),
        "correction": fault.get("recommendation", ""),
        "severity": fault.get("severity", "").upper(),
        "score": rep["score"],
    }


def _draw_panel(frame, view, current_rep, total_reps, score, elbow_angle, rep):
    height = frame.shape[0]
    panel = np.full((height, PANEL_WIDTH, 3), (24, 27, 34), dtype=np.uint8)
    white = (238, 240, 245)
    muted = (170, 178, 190)
    accent = (0, 210, 255)
    score_color = (80, 220, 120) if score >= 70 else (0, 165, 255) if score >= 50 else (70, 80, 235)
    info = _panel_text(rep, current_rep, total_reps, score)

    y = 46
    cv2.putText(panel, "SPORTINI", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, accent, 2, cv2.LINE_AA)
    y += 48
    cv2.putText(panel, "Exercise", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, muted, 1, cv2.LINE_AA)
    y += 30
    cv2.putText(panel, "Bicep Curl", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.82, white, 2, cv2.LINE_AA)
    y += 45
    cv2.putText(panel, "View", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, muted, 1, cv2.LINE_AA)
    y += 28
    cv2.putText(panel, view.title(), (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.76, white, 1, cv2.LINE_AA)
    y += 48
    cv2.putText(panel, "Rep", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, muted, 1, cv2.LINE_AA)
    y += 31
    cv2.putText(panel, f"{current_rep} / {total_reps}", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, white, 2, cv2.LINE_AA)
    y += 48
    cv2.putText(panel, "Score", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, muted, 1, cv2.LINE_AA)
    y += 34
    cv2.putText(panel, f"{info['score']:.0f} / 100", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, score_color, 2, cv2.LINE_AA)
    y += 45
    cv2.putText(panel, f"Elbow angle: {elbow_angle:.0f} deg", (24, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, accent, 1, cv2.LINE_AA)
    y += 48
    cv2.putText(panel, "Problem", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, muted, 1, cv2.LINE_AA)
    y += 29
    y = _draw_wrapped(panel, info["problem"], (24, y), 29, white, 0.68, 1) + 15
    cv2.putText(panel, "Correction", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, muted, 1, cv2.LINE_AA)
    y += 29
    y = _draw_wrapped(panel, info["correction"], (24, y), 29, white, 0.62, 1) + 15
    if info["severity"]:
        cv2.putText(panel, "Severity", (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, muted, 1, cv2.LINE_AA)
        y += 31
        severity_color = (70, 80, 235) if info["severity"] == "HIGH" else (0, 165, 255)
        cv2.putText(panel, info["severity"], (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.82,
                    severity_color, 2, cv2.LINE_AA)
    return np.hstack([frame, panel])


def _draw_skeleton(frame, points):
    for first, second in SKELETON:
        if points[first, 2] > KP_CONF_MIN and points[second, 2] > KP_CONF_MIN:
            start = tuple(int(value) for value in points[first, :2])
            end = tuple(int(value) for value in points[second, :2])
            cv2.line(frame, start, end, (255, 160, 0), 2, cv2.LINE_AA)
    for index, point in enumerate(points):
        if point[2] > KP_CONF_MIN:
            center = tuple(int(value) for value in point[:2])
            cv2.circle(frame, center, 4, (0, 255, 255), -1, cv2.LINE_AA)


def _near_elbow(kp_frame, near_side):
    return SIDES[near_side]["el"]


def render_bicep_curl(
    video_in,
    video_out,
    kp,
    stride,
    result,
    signals,
    reps,
    view,
    show=False,
):
    """Render the final video and optionally display it incrementally."""
    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for preview: {video_in}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_size = (width + PANEL_WIDTH, height)
    writer = cv2.VideoWriter(
        str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, output_size,
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create annotated video: {video_out}")

    rows = result.get("reps", [])
    near_side = result.get("pose_quality", {}).get("near_side", "L")
    stopped = False
    index = 0
    paused = False
    try:
        if show:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                sampled_index = min(index // stride, len(kp) - 1)
                points = kp[sampled_index]
                _draw_skeleton(frame, points)
                elbow_index = _near_elbow(points, near_side)
                elbow_angle = float(signals["elbow_angle"][sampled_index])
                cv2.putText(
                    frame, f"Elbow: {elbow_angle:.0f} deg",
                    (int(points[elbow_index, 0]) + 10, int(points[elbow_index, 1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA,
                )
                completed = sum(rep["end_frame"] <= sampled_index for rep in rows)
                active_rep = min(completed, len(rows) - 1) if rows else None
                displayed_rep = rows[active_rep] if active_rep is not None and completed else None
                current_rep = min(completed + 1, len(rows)) if rows else 0
                score = displayed_rep["score"] if displayed_rep else result.get("overall_score", 0)
                canvas = _draw_panel(
                    frame, view, current_rep, len(rows), score, elbow_angle, displayed_rep,
                )
                writer.write(canvas)
                if show:
                    display = _fit_frame(canvas)
                    cv2.imshow(WINDOW_NAME, display)
                index += 1

            if show:
                key = cv2.waitKey(max(1, round(1000 / fps)) if not paused else 30) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    stopped = True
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
    return not stopped
