"""View-aware Push-Up signals and validated repetition measurements."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from coach import SIDES, clean_keypoints, ang
from .config import SEGMENTATION


def _range(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(np.ptp(finite)) if finite.size else 0.0


def _mean(values, default=0.0):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else default


def _midpoint(points):
    valid = np.isfinite(points).all(axis=2)
    total = np.where(valid[..., None], points, 0.0).sum(axis=1)
    count = valid.sum(axis=1)
    return np.divide(total, np.maximum(count, 1)[:, None],
                     out=np.full_like(total, np.nan), where=count[:, None] > 0)


def compute_push_up_signals(kp):
    xy, conf = clean_keypoints(kp)
    left_conf = float(conf[:, list(SIDES["L"].values())].mean())
    right_conf = float(conf[:, list(SIDES["R"].values())].mean())
    both = min(left_conf, right_conf) >= 0.3
    left = {name: xy[:, index] for name, index in SIDES["L"].items()}
    right = {name: xy[:, index] for name, index in SIDES["R"].items()}
    near = left if left_conf >= right_conf else right
    scale = np.linalg.norm(near["sh"] - near["an"], axis=1) + 1e-6
    mid_sh = _midpoint(xy[:, [5, 6]])
    mid_hip = _midpoint(xy[:, [11, 12]])
    mid_an = _midpoint(xy[:, [15, 16]])
    body = np.linalg.norm(mid_sh - mid_an, axis=1) + 1e-6
    line_error = np.abs(mid_hip[:, 1] - (mid_sh[:, 1] + mid_an[:, 1]) / 2) / body
    torso_angle = np.degrees(np.arctan2(
        mid_hip[:, 1] - mid_sh[:, 1], mid_hip[:, 0] - mid_sh[:, 0]
    ))
    signals = {
        "elbow_angle": ang(near["sh"], near["el"], near["wr"]),
        "shoulder_y": mid_sh[:, 1] / scale,
        "body_line_error": line_error,
        "hip_height": (mid_hip[:, 1] - mid_sh[:, 1]) / scale,
        "elbow_flare": np.abs(near["el"][:, 0] - near["sh"][:, 0]) / scale,
        "lateral_movement": mid_sh[:, 0] / scale,
        "torso_angle": torso_angle,
        "hip_relative_y": (mid_hip[:, 1] - mid_sh[:, 1]) / scale,
        "pose_valid": np.isfinite(mid_sh).all(axis=1).astype(float),
    }
    if both:
        left_angle = ang(left["sh"], left["el"], left["wr"])
        right_angle = ang(right["sh"], right["el"], right["wr"])
        signals["left_elbow_angle"] = left_angle
        signals["right_elbow_angle"] = right_angle
        signals["angle_asymmetry"] = np.abs(left_angle - right_angle)
        signals["shoulder_asymmetry"] = np.abs(left["sh"][:, 1] - right["sh"][:, 1]) / scale
        shoulder_width = np.linalg.norm(left["sh"] - right["sh"], axis=1) + 1e-6
        left_flare = np.abs(left["el"][:, 0] - left["sh"][:, 0]) / shoulder_width
        right_flare = np.abs(right["el"][:, 0] - right["sh"][:, 0]) / shoulder_width
        signals["front_elbow_flare"] = (left_flare + right_flare) / 2
        signals["flare_asymmetry"] = np.abs(left_flare - right_flare)
    else:
        for key in ("left_elbow_angle", "right_elbow_angle", "angle_asymmetry",
                    "shoulder_asymmetry", "front_elbow_flare", "flare_asymmetry"):
            signals[key] = np.full(len(xy), np.nan)
    return signals, {
        "near_side": "L" if left_conf >= right_conf else "R",
        "near_confidence": max(left_conf, right_conf),
        "both_sides_visible": both,
        "left_confidence": left_conf,
        "right_confidence": right_conf,
        "missing_fraction": float(1.0 - np.mean(signals["pose_valid"])),
    }


def segment_push_up_reps(elbow_angle, fps, params=None):
    """Return only complete TOP -> DESCENT -> BOTTOM -> ASCENT -> TOP cycles."""
    params = {**SEGMENTATION, **(params or {})}
    values = np.asarray(elbow_angle, dtype=float)
    if len(values) < 10:
        return []
    fill = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
    signal = np.nan_to_num(values, nan=fill)
    window = min(max(5, int(fps * params["smoothing_window_s"]) | 1),
                 len(signal) if len(signal) % 2 else len(signal) - 1)
    smooth = savgol_filter(signal, window, 2) if window >= 5 else signal
    spread = np.percentile(smooth, 95) - np.percentile(smooth, 5)
    if spread < params["min_rom_deg"]:
        return []
    tops, _ = find_peaks(
        smooth, prominence=max(params["top_prominence_fraction"] * spread, 1e-3),
        distance=max(1, int(params["min_peak_distance_s"] * fps)),
    )
    top_level = np.percentile(smooth, 75)
    candidates = list(tops)
    if smooth[0] >= top_level:
        candidates.insert(0, 0)
    if smooth[-1] >= top_level:
        candidates.append(len(smooth) - 1)
    tops = np.array(sorted(set(candidates)), dtype=int)
    reps = []
    for start, end in zip(tops[:-1], tops[1:]):
        duration = (end - start) / max(fps, 1e-6)
        if not params["min_rep_duration_s"] <= duration <= params["max_rep_duration_s"]:
            continue
        trough = start + int(np.argmin(smooth[start:end + 1]))
        descent = (trough - start) / max(fps, 1e-6)
        ascent = (end - trough) / max(fps, 1e-6)
        part = smooth[start:end + 1]
        rom = float(min(smooth[start], smooth[end]) - smooth[trough])
        if (rom < params["min_rom_deg"] or
                descent < params["min_phase_duration_s"] or
                ascent < params["min_phase_duration_s"]):
            continue
        reps.append({
            "start": int(start), "trough": int(trough), "end": int(end),
            "min_value": float(part.min()), "max_value": float(part.max()),
            "rom": rom, "duration": float(duration),
            "eccentric_duration": float(descent),
            "concentric_duration": float(ascent),
            "phase_valid": True,
        })
    for rep in reps:
        rep["ecc_con_ratio"] = rep["eccentric_duration"] / max(rep["concentric_duration"], 1e-6)
    return reps


def rep_features(signals, rep):
    start, end = rep["start"], rep["end"] + 1
    row = dict(rep)
    for source, target in (
        ("body_line_error", "body_alignment"), ("hip_height", "hip_height"),
        ("elbow_flare", "elbow_flare"), ("lateral_movement", "lateral_movement"),
        ("shoulder_y", "shoulder_displacement"),
    ):
        row[target] = _range(signals[source][start:end])
    row["body_line_mean"] = _mean(signals["body_line_error"][start:end])
    row["hip_height_mean"] = _mean(signals["hip_height"][start:end])
    row["elbow_flare_mean"] = _mean(signals["elbow_flare"][start:end])
    row["front_elbow_flare_mean"] = _mean(signals["front_elbow_flare"][start:end], default=np.nan)
    left = signals["left_elbow_angle"][start:end]
    right = signals["right_elbow_angle"][start:end]
    row["symmetry_deg"] = (float(np.nanmean(signals["angle_asymmetry"][start:end]))
                           if np.isfinite(left).any() and np.isfinite(right).any() else np.nan)
    row["symmetry_score"] = (float(np.clip(1.0 - row["symmetry_deg"] / 45.0, 0.0, 1.0))
                             if np.isfinite(row["symmetry_deg"]) else np.nan)
    row["depth_signal"] = _range(signals["shoulder_y"][start:end])
    row["torso_angle_variation"] = _range(signals["torso_angle"][start:end])
    row["hip_movement"] = _range(signals["hip_relative_y"][start:end])
    row["body_instability"] = float(np.mean([
        row["torso_angle_variation"] / 20.0,
        row["hip_movement"],
        row["lateral_movement"],
    ]))
    row["pose_missing_fraction"] = 1.0 - _mean(signals["pose_valid"][start:end])
    return row


def extract_push_features(signals, fps, reps=None):
    reps = reps if reps is not None else segment_push_up_reps(signals["elbow_angle"], fps)
    rows = [rep_features(signals, rep) for rep in reps]
    if not rows:
        return {"n_reps": 0.0}, []
    table = {}
    keys = ("rom", "duration", "min_value", "max_value", "body_alignment",
            "body_line_mean", "hip_height_mean", "elbow_flare_mean",
            "front_elbow_flare_mean", "symmetry_deg", "symmetry_score", "ecc_con_ratio",
            "torso_angle_variation", "hip_movement", "lateral_movement",
            "body_instability", "pose_missing_fraction")
    for key in keys:
        values = np.array([row.get(key, np.nan) for row in rows], dtype=float)
        table[f"{key}_mean"] = float(np.nanmean(values)) if np.isfinite(values).any() else 0.0
        table[f"{key}_std"] = float(np.nanstd(values)) if np.isfinite(values).any() else 0.0
    table.update({
        "n_reps": float(len(rows)),
        "rom_cv": table["rom_std"] / max(table["rom_mean"], 1e-6),
        "duration_cv": table["duration_std"] / max(table["duration_mean"], 1e-6),
        "alignment_cv": table["body_alignment_std"] / max(table["body_alignment_mean"], 1e-6),
    })
    return table, rows
