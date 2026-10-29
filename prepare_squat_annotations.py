#!/usr/bin/env python3
"""Create a squat-only annotation template from the existing index and keypoints."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from coach import compute_signals, segment_reps


ERROR_COLUMNS = [
    "insufficient_depth",
    "excessive_forward_lean",
    "knee_valgus",
    "asymmetry",
    "unstable_movement",
    "movement_too_fast",
    "incomplete_extension",
]


def local_keypoint_path(index_path, keypoints_dir):
    return keypoints_dir / Path(index_path).name


def build_annotations(index_csv, keypoints_dir):
    index = pd.read_csv(index_csv)
    squat = index[index["exercise"].eq("squat")].copy()
    rows = []

    for _, item in squat.iterrows():
        kp_path = local_keypoint_path(item["kp_path"], keypoints_dir)
        if not kp_path.exists():
            raise FileNotFoundError(f"Missing keypoints file: {kp_path}")

        sample = np.load(kp_path)
        kp = sample["kp"]
        fps = float(sample["fps"])
        signals, _ = compute_signals(kp)
        repetitions = segment_reps(signals["knee"], fps)
        video_id = Path(item["path"]).stem

        for rep_id, rep in enumerate(repetitions, start=1):
            row = {
                "video_id": video_id,
                "video_path": item["path"],
                "kp_path": str(kp_path),
                "subject_id": str(item["subject"]),
                "view": item["view"],
                "quality": int(item["quality"]),
                "rep_id": rep_id,
                "rep_start_frame": int(rep["start"]),
                "rep_bottom_frame": int(rep["trough"]),
                "rep_end_frame": int(rep["end"]),
                "rep_start_s": round(rep["start"] / fps, 3),
                "rep_bottom_s": round(rep["trough"] / fps, 3),
                "rep_end_s": round(rep["end"] / fps, 3),
                "annotation_confidence": "auto_proposed",
                "notes": "Review boundaries and labels against the video.",
            }
            row.update({column: "" for column in ERROR_COLUMNS})
            rows.append(row)

    columns = [
        "video_id",
        "video_path",
        "kp_path",
        "subject_id",
        "view",
        "quality",
        "rep_id",
        "rep_start_frame",
        "rep_bottom_frame",
        "rep_end_frame",
        "rep_start_s",
        "rep_bottom_s",
        "rep_end_s",
        *ERROR_COLUMNS,
        "annotation_confidence",
        "notes",
    ]
    return pd.DataFrame(rows, columns=columns)


def main():
    parser = argparse.ArgumentParser(description="Prepare squat annotation CSV")
    parser.add_argument("--index", default=r"d:\index.csv")
    parser.add_argument("--keypoints", default=r"d:\keypoints\keypoints")
    parser.add_argument("--output", default="squat_annotations.csv")
    args = parser.parse_args()

    annotations = build_annotations(Path(args.index), Path(args.keypoints))
    annotations.to_csv(args.output, index=False)
    print(f"Saved {len(annotations)} proposed repetitions from {annotations.video_id.nunique()} squat videos")
    print(f"Output: {Path(args.output).resolve()}")
    print("Review rep boundaries and fill error columns with 0, 1, or uncertain.")


if __name__ == "__main__":
    main()