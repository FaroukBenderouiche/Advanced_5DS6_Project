"""Per-repetition and set scoring."""

from __future__ import annotations

import numpy as np

from .config import FEATURE_WEIGHTS


def _bounded(value):
    if not np.isfinite(value):
        return 0.5
    return float(np.clip(value, 0.0, 1.0))


def score_rep(rep, faults, form_probability=0.5, reference=None):
    reference = reference or {}
    rom_ref = reference.get("rom", {}).get("median")
    if rom_ref:
        rom_component = _bounded(rep["rom"] / max(float(rom_ref), 1e-6))
    else:
        rom_component = 0.5

    def stability(feature):
        ref = reference.get(feature, {}).get("median")
        if ref is None or not np.isfinite(rep.get(feature, np.nan)):
            return 0.5
        return _bounded(1.0 - abs(rep.get(feature, ref) - ref) / max(abs(ref), 1.0))

    tempo_ref = reference.get("duration", {}).get("median")
    tempo = _bounded(1.0 - abs(rep["duration"] - tempo_ref) / max(abs(tempo_ref), 1.0)) if tempo_ref else 0.5
    symmetry = 0.5 if "symmetry" not in rep else _bounded(1.0 - rep["symmetry"])
    components = {
        "form_probability": _bounded(form_probability),
        "rom": rom_component,
        "elbow_stability": stability("elbow_stability"),
        "torso_stability": stability("torso_stability"),
        "shoulder_stability": stability("shoulder_stability"),
        "tempo": tempo,
        "symmetry": symmetry,
    }
    fault_penalty = sum({"low": 0.04, "medium": 0.10, "high": 0.18}[f["severity"]] for f in faults)
    raw = sum(FEATURE_WEIGHTS[key] * components[key] for key in FEATURE_WEIGHTS)
    return round(100.0 * _bounded(raw - fault_penalty), 1), components
