"""View-aware fault explanations based on good-repetition references."""

from __future__ import annotations

import math

from .config import BICEP_CURL_FEEDBACK, FAULT_ORDER, VIEW_PRIORITIES


def _severity(z):
    magnitude = abs(float(z))
    if magnitude >= 3.0:
        return "high"
    if magnitude >= 2.0:
        return "medium"
    return "low"


def _z(value, reference):
    if reference is None:
        return None
    median = float(reference["median"])
    mad = max(float(reference["mad"]), 1e-6)
    return (float(value) - median) / mad


def _fault(name, z):
    what, correction = BICEP_CURL_FEEDBACK[name]
    return {
        "type": name,
        "severity": _severity(z),
        "z_score": round(float(z), 3),
        "problem": what,
        "recommendation": correction,
        "feedback": {
            "display": correction,
            "speech": correction,
            "priority": 1,
        },
    }


def detect_rep_faults(rep, reference, view, available=True):
    if not available:
        return []
    allowed = VIEW_PRIORITIES.get(view, set())
    faults = []

    checks = {
        "elbow_movement": ("elbow_stability", "high"),
        "torso_swing": ("torso_stability", "high"),
        "insufficient_flexion": ("min_elbow_angle", "high"),
        "incomplete_extension": ("max_elbow_angle", "high"),
        "shoulder_compensation": ("shoulder_stability", "high"),
        "elbow_flare": ("elbow_flare", "high"),
        "lateral_torso_movement": ("lateral_torso_movement", "high"),
        "too_fast": ("duration", "low"),
        "eccentric_too_fast": ("ecc_con_ratio", "low"),
    }
    for name, (feature, direction) in checks.items():
        if name not in allowed or feature not in rep:
            continue
        z = _z(rep[feature], reference.get(feature))
        if z is None:
            continue
        if name in {"too_fast", "eccentric_too_fast"}:
            triggered = z < -1.5
        elif name == "insufficient_flexion":
            triggered = z > 1.5
        elif name == "incomplete_extension":
            triggered = z < -1.5
        else:
            triggered = z > 1.5
        if triggered:
            faults.append(_fault(name, z))
    if "asymmetry" in allowed and rep.get("symmetry") is not None:
        z = _z(rep["symmetry"], reference.get("symmetry"))
        if z is not None and z > 1.5:
            faults.append(_fault("asymmetry", z))
    return faults


def detect_inconsistency(rep, previous, reference, view):
    if not previous or "inconsistent_reps" not in VIEW_PRIORITIES.get(view, set()):
        return None
    rom_change = abs(rep["rom"] - previous.get("rom", previous.get("rom_deg", 0.0))) / max(
        reference.get("rom", {}).get("median", 1.0), 1.0
    )
    previous_duration = previous.get("duration", previous.get("seconds", 0.0))
    duration_change = abs(rep["duration"] - previous_duration) / max(previous_duration, 1e-6)
    magnitude = max(rom_change, duration_change)
    if magnitude <= 0.25:
        return None
    z = 1.5 + magnitude
    return _fault("inconsistent_reps", z)


def select_feedback(faults):
    return sorted(faults, key=lambda item: (-{"high": 3, "medium": 2, "low": 1}[item["severity"]],
                                             FAULT_ORDER.index(item["type"])))[:1]
