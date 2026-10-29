"""Normalized, bicep-curl-specific pose and repetition features."""

from __future__ import annotations

import numpy as np

from coach import SIDES, clean_keypoints, ang, vert_angle
from .rep_analysis import segment_bicep_reps


def _point(xy, side, name):
    return xy[:, SIDES[side][name]]


def _safe_range(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(np.ptp(finite)) if finite.size else 0.0


def compute_bicep_signals(kp):
    """Return per-frame normalized signals and confidence metadata."""
    xy, conf = clean_keypoints(kp)
    c_left = float(conf[:, list(SIDES["L"].values())].mean())
    c_right = float(conf[:, list(SIDES["R"].values())].mean())
    near = "L" if c_left >= c_right else "R"
    both = min(c_left, c_right) > 0.5

    left = {name: _point(xy, "L", name) for name in ("sh", "el", "wr", "hip")}
    right = {name: _point(xy, "R", name) for name in ("sh", "el", "wr", "hip")}
    selected = left if near == "L" else right

    torso = np.linalg.norm(selected["sh"] - selected["hip"], axis=1) + 1e-6
    mid_sh = np.nanmean(xy[:, [5, 6]], axis=1)
    mid_hip = np.nanmean(xy[:, [11, 12]], axis=1)
    mid_torso = np.linalg.norm(mid_sh - mid_hip, axis=1) + 1e-6

    signals = {
        "elbow_angle": ang(selected["sh"], selected["el"], selected["wr"]),
        "shoulder_angle": ang(selected["hip"], selected["sh"], selected["el"]),
        "trunk_tilt": vert_angle(selected["hip"], selected["sh"]),
        "elbow_forward": (selected["el"][:, 0] - selected["sh"][:, 0]) / torso,
        "elbow_vertical": (selected["el"][:, 1] - selected["sh"][:, 1]) / torso,
        "elbow_hip_x": (selected["el"][:, 0] - selected["hip"][:, 0]) / mid_torso,
        "shoulder_x": (selected["sh"][:, 0] - mid_hip[:, 0]) / mid_torso,
        "shoulder_y": (selected["sh"][:, 1] - mid_hip[:, 1]) / mid_torso,
    }
    if both:
        signals["left_elbow_angle"] = ang(left["sh"], left["el"], left["wr"])
        signals["right_elbow_angle"] = ang(right["sh"], right["el"], right["wr"])
        signals["shoulder_asymmetry"] = np.abs(
            left["sh"][:, 1] - right["sh"][:, 1]
        ) / mid_torso
        signals["elbow_flare"] = (
            np.abs(left["el"][:, 0] - right["el"][:, 0]) / mid_torso
        )
    else:
        signals["left_elbow_angle"] = np.full(len(xy), np.nan)
        signals["right_elbow_angle"] = np.full(len(xy), np.nan)
        signals["shoulder_asymmetry"] = np.full(len(xy), np.nan)
        signals["elbow_flare"] = np.full(len(xy), np.nan)

    return signals, {
        "near_side": near,
        "near_confidence": max(c_left, c_right),
        "both_sides_visible": both,
        "left_confidence": c_left,
        "right_confidence": c_right,
    }


def _window_stats(signals, start, end):
    window = {key: value[start:end + 1] for key, value in signals.items()}
    return {
        "elbow_stability": _safe_range(window["elbow_forward"]),
        "torso_stability": _safe_range(window["trunk_tilt"]),
        "shoulder_stability": _safe_range(window["shoulder_angle"]),
        "shoulder_displacement": _safe_range(window["shoulder_y"]),
        "elbow_flare": _safe_range(window["elbow_flare"]),
        "lateral_torso_movement": _safe_range(window["shoulder_x"]),
    }


def extract_bicep_features(signals, fps, primary_reps=None):
    """Build clip-level features and detailed per-repetition measurements."""
    reps = primary_reps or segment_bicep_reps(signals["elbow_angle"], fps)
    rows = []
    for rep in reps:
        values = _window_stats(signals, rep["start"], rep["end"])
        row = dict(rep)
        row.update(values)
        row["rom"] = rep["rom"]
        row["duration"] = rep["duration"]
        row["eccentric_duration"] = rep["eccentric_duration"]
        row["concentric_duration"] = rep["concentric_duration"]
        row["ecc_con_ratio"] = rep["ecc_con_ratio"]
        row["min_elbow_angle"] = rep["min_value"]
        row["max_elbow_angle"] = rep["max_value"]
        left = signals["left_elbow_angle"][rep["start"]:rep["end"] + 1]
        right = signals["right_elbow_angle"][rep["start"]:rep["end"] + 1]
        if np.isfinite(left).any() and np.isfinite(right).any():
            row["symmetry"] = float(abs(_safe_range(left) - _safe_range(right)))
        else:
            row["symmetry"] = np.nan
        rows.append(row)

    if rows:
        durations = np.array([r["duration"] for r in rows])
        roms = np.array([r["rom"] for r in rows])
        elbow_stability = np.array([r["elbow_stability"] for r in rows])
        trunk_stability = np.array([r["torso_stability"] for r in rows])
        clip = {
            "n_reps": float(len(rows)),
            "rom_mean": float(roms.mean()),
            "rom_std": float(roms.std()),
            "duration_mean": float(durations.mean()),
            "duration_std": float(durations.std()),
            "elbow_stability_mean": float(elbow_stability.mean()),
            "torso_stability_mean": float(trunk_stability.mean()),
            "rom_cv": float(roms.std() / (roms.mean() + 1e-6)),
            "duration_cv": float(durations.std() / (durations.mean() + 1e-6)),
            "ecc_con_ratio_mean": float(np.mean([r["ecc_con_ratio"] for r in rows])),
        }
        for key in (
            "min_elbow_angle", "max_elbow_angle", "elbow_stability",
            "torso_stability", "shoulder_stability", "elbow_flare",
            "lateral_torso_movement", "ecc_con_ratio",
            "symmetry",
        ):
            clip[f"{key}_mean"] = float(np.mean([r[key] for r in rows]))
    else:
        clip = {
            "n_reps": 0.0, "rom_mean": 0.0, "rom_std": 0.0,
            "duration_mean": 0.0, "duration_std": 0.0,
            "elbow_stability_mean": 0.0, "torso_stability_mean": 0.0,
            "rom_cv": 0.0, "duration_cv": 0.0, "ecc_con_ratio_mean": 0.0,
        }
        for key in (
            "min_elbow_angle", "max_elbow_angle", "elbow_stability",
            "torso_stability", "shoulder_stability", "elbow_flare",
            "lateral_torso_movement", "ecc_con_ratio",
            "symmetry",
        ):
            clip[f"{key}_mean"] = 0.0
    return clip, rows
