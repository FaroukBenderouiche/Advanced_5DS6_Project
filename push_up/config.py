FEATURE_WEIGHTS = {
    "form_probability": 0.35,
    "rom": 0.18,
    "depth": 0.14,
    "alignment": 0.13,
    "tempo": 0.08,
    "symmetry": 0.06,
    "stability": 0.06,
}

SEGMENTATION = {
    "min_rom_deg": 20.0,
    "min_rep_duration_s": 0.4,
    "max_rep_duration_s": 8.0,
    "min_phase_duration_s": 0.12,
    "min_peak_distance_s": 0.55,
    "top_prominence_fraction": 0.16,
    "smoothing_window_s": 0.25,
}

FAULT_THRESHOLDS = {
    "inconsistent_rom_cv": 0.45,
    "inconsistent_duration_cv": 0.45,
    "inconsistent_alignment_cv": 0.60,
    "inconsistent_min_signals": 2,
    "quality_min_confidence": 0.42,
    "quality_max_missing_fraction": 0.35,
}

VIEW_PRIORITIES = {
    "side": {
        "hips_sagging", "hips_too_high", "insufficient_depth",
        "incomplete_extension", "body_instability", "too_fast",
        "eccentric_too_fast", "inconsistent_reps",
    },
    "front": {
        "asymmetry", "elbows_too_wide", "body_instability",
        "too_fast", "inconsistent_reps",
    },
    "diagonal": {
        "hips_sagging", "hips_too_high", "insufficient_depth",
        "incomplete_extension", "body_instability",
        "asymmetry", "too_fast", "eccentric_too_fast", "inconsistent_reps",
    },
    "unknown": set(),
}

FEEDBACK = {
    "hips_sagging": ("Hips sagging", "Keep your body in a straight line. Tighten your core and avoid letting your hips drop."),
    "hips_too_high": ("Hips too high", "Lower your hips and keep your shoulders, hips and ankles aligned."),
    "insufficient_depth": ("Insufficient depth", "Lower your chest further while keeping your body aligned."),
    "incomplete_extension": ("Incomplete extension", "Extend your arms fully at the top without locking aggressively."),
    "elbows_too_wide": ("Elbows too wide", "Keep your elbows closer to your body instead of letting them flare too far outward."),
    "body_instability": ("Body instability", "Keep your core tight and move your body as one unit."),
    "asymmetry": ("Left/right asymmetry", "Keep both sides synchronized and distribute your weight evenly."),
    "too_fast": ("Repetition too fast", "Slow down and keep the movement controlled."),
    "eccentric_too_fast": ("Eccentric phase too fast", "Control the lowering phase instead of dropping quickly."),
    "inconsistent_reps": ("Inconsistent repetitions", "Keep a consistent depth, tempo and body position across repetitions."),
}

FAULT_ORDER = list(FEEDBACK)
