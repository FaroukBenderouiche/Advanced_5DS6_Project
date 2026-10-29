"""Offline bicep-curl analysis with per-repetition explanations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import VIEW_PRIORITIES
from .faults import detect_inconsistency, detect_rep_faults, select_feedback
from .features import compute_bicep_signals, extract_bicep_features
from .scoring import score_rep


def _quality(score):
    return "good" if score >= 70 else "poor"


def analyze_video_keypoints(kp, fps, view, artifact=None):
    signals, meta = compute_bicep_signals(kp)
    clip_features, reps = extract_bicep_features(signals, fps)
    reference = (artifact or {}).get("references", {}).get(view, {})
    model = (artifact or {}).get("model")
    model_probability = 0.5
    if model is not None:
        values = {column: 0.0 for column in artifact["columns"]}
        for column in values:
            if column in clip_features:
                values[column] = clip_features[column]
        view_column = f"view_{view}"
        if view_column in values:
            values[view_column] = 1.0
        model_probability = float(
            model.predict_proba(
                pd.DataFrame([[values[column] for column in artifact["columns"]]],
                             columns=artifact["columns"])
            )[0, 1]
        )
    rows = []
    all_faults = []
    for index, rep in enumerate(reps, start=1):
        enriched = dict(rep)
        enriched.update({
            "elbow_stability": float(np.ptp(signals["elbow_forward"][rep["start"]:rep["end"] + 1])),
            "torso_stability": float(np.ptp(signals["trunk_tilt"][rep["start"]:rep["end"] + 1])),
            "shoulder_stability": float(np.ptp(signals["shoulder_angle"][rep["start"]:rep["end"] + 1])),
            "elbow_flare": float(np.ptp(signals["elbow_flare"][rep["start"]:rep["end"] + 1])),
            "lateral_torso_movement": float(np.ptp(signals["shoulder_x"][rep["start"]:rep["end"] + 1])),
        })
        if np.isfinite(enriched.get("symmetry", np.nan)):
            enriched["symmetry"] = float(enriched["symmetry"])
        faults = detect_rep_faults(
            enriched, reference, view,
            available=meta["near_confidence"] >= 0.3,
        )
        inconsistency = detect_inconsistency(
            enriched, rows[-1] if rows else None, reference, view
        )
        if inconsistency:
            faults.append(inconsistency)
        score, components = score_rep(enriched, faults, model_probability, reference)
        all_faults.extend(faults)
        rows.append({
            "rep": index,
            "start_frame": rep["start"],
            "maximum_flexion_frame": rep["trough"],
            "end_frame": rep["end"],
            "score": score,
            "quality": _quality(score),
            "rom_deg": round(rep["rom"], 1),
            "rom": rep["rom"],
            "min_elbow_angle": round(rep["min_value"], 1),
            "max_elbow_angle": round(rep["max_value"], 1),
            "duration_s": round(rep["duration"], 2),
            "seconds": round(rep["duration"], 2),
            "eccentric_duration_s": round(rep["eccentric_duration"], 2),
            "concentric_duration_s": round(rep["concentric_duration"], 2),
            "eccentric_concentric_ratio": round(rep["ecc_con_ratio"], 2),
            "form_probability": round(model_probability, 3),
            "score_components": components,
            "faults": faults,
            "feedback": select_feedback(faults),
        })
    overall = round(float(np.mean([row["score"] for row in rows])) if rows else 0.0, 1)
    probabilities = [row["form_probability"] for row in rows]
    return {
        "exercise": "bicep_curl",
        "view": view,
        "overall_score": overall,
        "score": overall,
        "p_good": round(float(np.mean(probabilities)) if probabilities else 0.5, 3),
        "rom_score": round(float(np.mean([
            min(1.0, row["rom_deg"] / max(reference.get("rom", {}).get("median", row["rom_deg"]), 1e-6))
            for row in rows
        ])) if rows else 0.0, 3),
        "n_reps": len(rows),
        "reps": rows,
        "feedback": select_feedback(all_faults),
        "pose_quality": meta,
        "view_enabled_faults": sorted(VIEW_PRIORITIES.get(view, set())),
    }


def analyze_video(video_path, view, weights="yolo11m-pose.pt", artifact=None):
    from coach import extract_keypoints

    kp, effective_fps, _ = extract_keypoints(video_path, weights)
    result = analyze_video_keypoints(kp, effective_fps, view, artifact)
    result["source_video"] = str(Path(video_path))
    return result
