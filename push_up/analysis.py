"""Push-Up per-repetition fault analysis and confidence-aware scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FAULT_THRESHOLDS, FEATURE_WEIGHTS, FAULT_ORDER, FEEDBACK, VIEW_PRIORITIES
from .features import compute_push_up_signals, extract_push_features, rep_features


def _z(value, ref):
    if not ref or not np.isfinite(value):
        return None
    return (float(value) - float(ref["median"])) / max(float(ref["mad"]), 1e-6)


def _fault(name, z):
    problem, recommendation = FEEDBACK[name]
    magnitude = abs(float(z))
    severity = "high" if magnitude >= 3 else "medium" if magnitude >= 2 else "low"
    return {
        "type": name, "severity": severity, "z_score": round(float(z), 3),
        "problem": problem, "recommendation": recommendation,
        "feedback": {"display": recommendation, "speech": recommendation, "priority": 1},
    }


def _select(faults):
    rank = {"high": 3, "medium": 2, "low": 1}
    return sorted(faults, key=lambda x: (-rank.get(x["severity"], 0),
                                         FAULT_ORDER.index(x["type"])))[:1]


def _detect(row, reference, view):
    if not reference:
        return []
    allowed = VIEW_PRIORITIES.get(view, set())
    checks = {
        "hips_sagging": ("body_line_mean", 1),
        "hips_too_high": ("hip_height_mean", -1),
        "insufficient_depth": ("min_value", 1),
        "incomplete_extension": ("max_value", -1),
        "elbows_too_wide": ("front_elbow_flare_mean", 1) if view == "front" else ("elbow_flare_mean", 1),
        "body_instability": ("body_instability", 1),
        "too_fast": ("duration", -1),
        "eccentric_too_fast": ("ecc_con_ratio", -1),
        "asymmetry": ("symmetry_deg", 1),
    }
    faults = []
    for name, (feature, direction) in checks.items():
        if name not in allowed:
            continue
        z = _z(row.get(feature, np.nan), reference.get(feature))
        if name == "insufficient_depth":
            depth_z = _z(row.get("depth_signal", np.nan), reference.get("depth_signal"))
            if z is None or depth_z is None:
                continue
            z = (z + depth_z) / 2
        if z is None or direction * z <= 2.5:
            continue
        faults.append(_fault(name, z))
    return faults


def _score(row, faults, probability, reference):
    rom_ref = reference.get("rom", {}).get("median")
    rom = np.clip(row["rom"] / max(rom_ref, 1e-6), 0, 1) if rom_ref else 0.5
    depth_ref = reference.get("depth_signal", {}).get("median")
    depth = np.clip(row.get("depth_signal", 0) / max(depth_ref, 1e-6), 0, 1) if depth_ref else rom
    alignment = np.clip(1 - row.get("body_alignment", 0), 0, 1)
    stability = np.clip(1 - (
        row.get("torso_angle_variation", 0) / 20
        + row.get("hip_movement", 0)
        + row.get("lateral_movement", 0)
    ) / 3, 0, 1)
    duration_ref = reference.get("duration", {}).get("median")
    tempo = (np.clip(1 - abs(row["duration"] - duration_ref) /
                      max(duration_ref, 1), 0, 1) if duration_ref else 0.5)
    symmetry = row.get("symmetry_score", np.nan)
    symmetry = float(symmetry) if np.isfinite(symmetry) else 0.5
    parts = {"form_probability": np.clip(probability, 0, 1), "rom": rom,
             "depth": depth, "alignment": alignment, "tempo": tempo,
             "symmetry": symmetry, "stability": stability}
    penalty = sum({"low": 0.015, "medium": 0.035, "high": 0.07}[f["severity"]] for f in faults)
    raw = sum(FEATURE_WEIGHTS[k] * parts[k] for k in parts)
    return round(float(np.clip(100 * (0.75 * raw + 0.25 * np.clip(probability, 0, 1) - penalty), 0, 100)), 1), parts


def _series_inconsistency(rows):
    if len(rows) < 3:
        return None
    values = {
        "rom": [r["rom"] for r in rows],
        "duration": [r["duration"] for r in rows],
        "alignment": [r.get("body_alignment", 0) for r in rows],
    }
    cvs = {
        key: float(np.std(value) / max(abs(np.mean(value)), 1e-6))
        for key, value in values.items()
    }
    triggered = sum((
        cvs["rom"] > FAULT_THRESHOLDS["inconsistent_rom_cv"],
        cvs["duration"] > FAULT_THRESHOLDS["inconsistent_duration_cv"],
        cvs["alignment"] > FAULT_THRESHOLDS["inconsistent_alignment_cv"],
    ))
    return max(cvs.values()) + triggered / 10 if triggered >= FAULT_THRESHOLDS["inconsistent_min_signals"] else None


def analyze_video_keypoints(kp, fps, view, artifact=None):
    signals, meta = compute_push_up_signals(kp)
    clip, reps = extract_push_features(signals, fps)
    artifact = artifact or {}
    reference = artifact.get("references", {}).get(view, {})
    probability = 0.5
    model = artifact.get("model")
    if model is not None:
        values = {c: 0.0 for c in artifact["columns"]}
        values.update({c: clip[c] for c in values if c in clip})
        if f"view_{view}" in values:
            values[f"view_{view}"] = 1.0
        probability = float(model.predict_proba(pd.DataFrame(
            [[values[c] for c in artifact["columns"]]], columns=artifact["columns"]
        ))[0, 1])
    low_confidence = (
        meta["near_confidence"] < FAULT_THRESHOLDS["quality_min_confidence"]
        or meta["missing_fraction"] > FAULT_THRESHOLDS["quality_max_missing_fraction"]
        or len(reps) == 0
    )
    rows, all_faults = [], []
    inconsistent_z = _series_inconsistency([rep_features(signals, rep) for rep in reps])
    for index, rep in enumerate(reps, 1):
        row = rep_features(signals, rep)
        faults = [] if low_confidence else _detect(row, reference, view)
        if (index == 1 and inconsistent_z is not None
                and "inconsistent_reps" in VIEW_PRIORITIES.get(view, set())):
            faults.append(_fault("inconsistent_reps", inconsistent_z))
        score, components = _score(row, faults, probability, reference)
        all_faults.extend(faults)
        rows.append({
            "rep": index, "start_frame": rep["start"], "bottom_frame": rep["trough"],
            "end_frame": rep["end"], "score": score, "quality": "good" if score >= 70 else "poor",
            "elbow_angle_min": round(rep["min_value"], 1), "elbow_angle_max": round(rep["max_value"], 1),
            "rom_deg": round(rep["rom"], 1), "rom": rep["rom"],
            "duration_s": round(rep["duration"], 2), "seconds": round(rep["duration"], 2),
            "eccentric_duration_s": round(rep["eccentric_duration"], 2),
            "concentric_duration_s": round(rep["concentric_duration"], 2),
            "eccentric_concentric_ratio": round(rep["ecc_con_ratio"], 2),
            "form_probability": round(probability, 3), "score_components": components,
            "faults": faults, "feedback": _select(faults),
        })
    confidence = "low" if low_confidence else "medium" if meta["near_confidence"] < 0.6 else "high"
    feedback = _select(all_faults) if confidence != "low" else [{
        "type": "low_analysis_confidence", "severity": "low",
        "problem": "Analysis confidence: low",
        "recommendation": "Please adjust camera position and ensure your full body is visible.",
        "feedback": {"display": "Please adjust camera position and ensure your full body is visible.",
                     "speech": "Please adjust camera position and ensure your full body is visible.", "priority": 1},
    }]
    return {
        "exercise": "push_up", "view": view,
        "overall_score": round(float(np.mean([r["score"] for r in rows])) if rows else 0, 1),
        "score": round(float(np.mean([r["score"] for r in rows])) if rows else 0, 1),
        "p_good": round(probability, 3),
        "predicted_label": "good" if probability >= artifact.get("quality_threshold", 0.5) else "bad",
        "classification_threshold": artifact.get("quality_threshold", 0.5),
        "analysis_confidence": confidence,
        "rom_score": round(float(np.mean([min(1, r["rom"] / max(reference.get("rom", {}).get("median", r["rom"]), 1e-6)) for r in rows])) if rows else 0, 3),
        "n_reps": len(rows), "reps": rows, "feedback": feedback,
        "pose_quality": meta, "view_enabled_faults": sorted(VIEW_PRIORITIES.get(view, set())),
    }
