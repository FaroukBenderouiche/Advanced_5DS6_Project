"""Create a manually annotatable Push-Up repetition-count validation CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .features import compute_push_up_signals, segment_push_up_reps


def create_annotation_csv(cache_root, output):
    rows = []
    for path in sorted(Path(cache_root).glob("*/*/*.npz")):
        parts = path.relative_to(cache_root).parts
        if len(parts) != 3:
            continue
        if parts[2].endswith("_coach.npz"):
            continue
        data = np.load(path, allow_pickle=True)
        signals, _ = compute_push_up_signals(data["keypoints"])
        reps = segment_push_up_reps(signals["elbow_angle"], float(data["fps"]))
        rows.append({
            "video": str(Path(parts[0]) / parts[1] / parts[2]).replace("\\", "/"),
            "detected_reps": len(reps),
            "manual_reps": "",
            "difference": "",
        })
    result = pd.DataFrame(rows, columns=["video", "detected_reps", "manual_reps", "difference"])
    result.to_csv(output, index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="data/push_up_keypoints")
    parser.add_argument("--output", default="artifacts/push_up/push_up_rep_annotations.csv")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table = create_annotation_csv(args.cache, output)
    print(f"Created {len(table)} rows at {output}; manual_reps is intentionally blank.")
