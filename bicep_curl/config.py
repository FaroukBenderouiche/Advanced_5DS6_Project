"""Configuration and user-facing feedback for bicep curl analysis."""

FEATURE_WEIGHTS = {
    "form_probability": 0.35,
    "rom": 0.20,
    "elbow_stability": 0.15,
    "torso_stability": 0.10,
    "shoulder_stability": 0.10,
    "tempo": 0.05,
    "symmetry": 0.05,
}

VIEW_PRIORITIES = {
    "side": {
        "elbow_movement", "insufficient_flexion", "incomplete_extension",
        "torso_swing", "shoulder_compensation", "too_fast",
        "eccentric_too_fast", "inconsistent_reps",
    },
    "front": {
        "asymmetry", "elbow_flare", "lateral_torso_movement",
        "shoulder_asymmetry", "too_fast", "inconsistent_reps",
    },
    "diagonal": {
        "elbow_movement", "insufficient_flexion", "incomplete_extension",
        "torso_swing", "shoulder_compensation", "elbow_flare",
        "asymmetry", "too_fast", "eccentric_too_fast", "inconsistent_reps",
    },
    "unknown": set(),
}

BICEP_CURL_FEEDBACK = {
    "elbow_movement": (
        "Your elbow is moving too much during the curl.",
        "Keep your elbow close to your torso and move mainly your forearm.",
    ),
    "torso_swing": (
        "Your torso is swinging during the curl.",
        "Keep your torso stable and reduce the weight if necessary.",
    ),
    "insufficient_flexion": (
        "Your elbow is not flexing enough at the top.",
        "Curl the weight higher while keeping your upper arm stable.",
    ),
    "incomplete_extension": (
        "Your arm is not extending enough at the bottom.",
        "Extend your arm further while keeping the lowering phase controlled.",
    ),
    "shoulder_compensation": (
        "Your shoulder is helping too much during the curl.",
        "Keep your shoulder down and move mainly from the elbow joint.",
    ),
    "elbow_flare": (
        "Your elbows are moving too far away from your sides.",
        "Keep your elbows closer to your torso throughout the movement.",
    ),
    "asymmetry": (
        "Your arms are not moving symmetrically.",
        "Keep both arms synchronized and use a similar range of motion.",
    ),
    "shoulder_asymmetry": (
        "Your shoulders are moving asymmetrically.",
        "Keep both shoulders level and avoid lifting one shoulder.",
    ),
    "lateral_torso_movement": (
        "Your torso is moving sideways.",
        "Keep your trunk centered and avoid leaning from side to side.",
    ),
    "too_fast": (
        "This repetition is too fast.",
        "Slow down and keep the whole movement controlled.",
    ),
    "eccentric_too_fast": (
        "The lowering phase is too fast.",
        "Control the lowering phase instead of letting the weight drop.",
    ),
    "inconsistent_reps": (
        "Your repetitions are inconsistent.",
        "Keep the same range of motion and tempo across the set.",
    ),
}

FAULT_ORDER = [
    "elbow_movement", "torso_swing", "insufficient_flexion",
    "incomplete_extension", "shoulder_compensation", "elbow_flare",
    "asymmetry", "shoulder_asymmetry", "lateral_torso_movement",
    "too_fast", "eccentric_too_fast", "inconsistent_reps",
]
