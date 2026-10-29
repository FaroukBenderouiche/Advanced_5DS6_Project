"""Dataset extraction and training for the bicep-curl-specific quality model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from coach import extract_keypoints
from .features import compute_bicep_signals, extract_bicep_features


def discover_videos(dataset_root):
    rows = []
    for path in sorted(Path(dataset_root).glob("*/*/*.mp4")):
        parts = path.relative_to(dataset_root).parts
        if len(parts) != 3:
            continue
        rows.append({
            "path": str(path),
            "quality": int(parts[0] == "good"),
            "view": parts[1],
            "subject": path.stem.split("_")[1] if "_" in path.stem else path.stem,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    return pd.DataFrame(rows)


def video_metadata(dataset_root):
    rows = []
    for path in sorted(Path(dataset_root).glob("*/*/*.mp4")):
        cap = cv2.VideoCapture(str(path))
        opened = cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS) if opened else 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) if opened else 0.0
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) if opened else 0.0
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) if opened else 0.0
        cap.release()
        rows.append({
            "path": str(path), "opened": opened, "fps": fps,
            "frames": int(frames), "duration_s": frames / fps if fps else 0.0,
            "width": int(width), "height": int(height),
        })
    return pd.DataFrame(rows)


def extract_dataset(dataset_root, cache_root, weights):
    dataset_root = Path(dataset_root)
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    rows = discover_videos(dataset_root)
    updated = []
    for item in rows.to_dict("records"):
        source = Path(item["path"])
        cache = cache_root / source.relative_to(dataset_root).with_suffix(".npz")
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not cache.exists():
            kp, fps, _ = extract_keypoints(source, weights)
            np.savez_compressed(
                cache, keypoints=kp, kp=kp, fps=fps,
                view=item["view"], quality=item["quality"],
                source_video=str(source),
            )
        item["cache"] = str(cache)
        updated.append(item)
    return pd.DataFrame(updated)


def build_feature_table(index):
    rows = []
    for item in index.to_dict("records"):
        data = np.load(item["cache"], allow_pickle=True)
        kp = data["keypoints"] if "keypoints" in data else data["kp"]
        signals, meta = compute_bicep_signals(kp)
        clip, reps = extract_bicep_features(signals, float(data["fps"]))
        row = dict(clip)
        row.update({
            "view": item["view"], "quality": item["quality"],
            "subject": item["subject"], "near_confidence": meta["near_confidence"],
            "both_sides_visible": int(meta["both_sides_visible"]),
            "rep_count": len(reps),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def _models():
    return {
        "LogisticRegression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000),
        ),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=500, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1,
            ),
        ),
        "HistGradientBoosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                max_depth=4, learning_rate=0.05, max_iter=200,
                class_weight="balanced", random_state=42,
            ),
        ),
    }


def evaluate_models(table):
    numeric = table.select_dtypes(include=[np.number]).drop(
        columns=["quality"], errors="ignore"
    )
    X = pd.concat([
        numeric,
        pd.get_dummies(table["view"], prefix="view").astype(float),
    ], axis=1).astype(float)
    y = table["quality"].to_numpy()
    groups = table["subject"].to_numpy()
    n_splits = min(3, table["subject"].nunique())
    if n_splits < 2 or len(np.unique(y)) < 2:
        raise ValueError("Need at least two subjects and both quality labels.")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    reports = []
    predictions = {}
    for name, factory in _models().items():
        proba = cross_val_predict(
            factory, X, y, cv=cv, groups=groups, method="predict_proba",
        )[:, 1]
        predicted = proba >= 0.5
        cm = confusion_matrix(y, predicted, labels=[0, 1])
        reports.append({
            "model": name,
            "accuracy": accuracy_score(y, predicted),
            "precision_good": precision_score(y, predicted, zero_division=0),
            "recall_good": recall_score(y, predicted, zero_division=0),
            "f1": f1_score(y, predicted, zero_division=0),
            "roc_auc": roc_auc_score(y, proba) if len(np.unique(y)) == 2 else None,
            "false_negatives_bad_as_good": int(cm[0, 1]),
            "confusion_matrix": cm.tolist(),
        })
        predictions[name] = proba
    report = pd.DataFrame(reports).sort_values(
        ["false_negatives_bad_as_good", "f1", "roc_auc"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    return report, X, predictions


def train(dataset_root, cache_root, output_path, weights):
    index = extract_dataset(dataset_root, cache_root, weights)
    duplicate_count = int(index.duplicated("sha256", keep="first").sum())
    if duplicate_count:
        print(
            f"Warning: excluding {duplicate_count} exact duplicate video(s) "
            "from training and evaluation; source files are preserved."
        )
        index = index.drop_duplicates("sha256", keep="first").reset_index(drop=True)
    table = build_feature_table(index)
    report, X, predictions = evaluate_models(table)
    best_name = report.iloc[0]["model"]
    model = _models()[best_name].fit(X, table["quality"])
    references = {}
    reference_sources = {
        "rom": "rom_mean",
        "duration": "duration_mean",
        "min_elbow_angle": "min_elbow_angle_mean",
        "max_elbow_angle": "max_elbow_angle_mean",
        "elbow_stability": "elbow_stability_mean",
        "torso_stability": "torso_stability_mean",
        "shoulder_stability": "shoulder_stability_mean",
        "elbow_flare": "elbow_flare_mean",
        "lateral_torso_movement": "lateral_torso_movement_mean",
        "ecc_con_ratio": "ecc_con_ratio_mean",
        "symmetry": "symmetry_mean",
    }
    for view, group in table[table.quality == 1].groupby("view"):
        references[view] = {}
        for name, column in reference_sources.items():
            if column not in group:
                continue
            values = group[column].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            median = float(np.nanmedian(values))
            mad = float(np.nanmedian(np.abs(values - median)) * 1.4826)
            references[view][name] = {
                "median": median,
                "mad": max(mad, 0.05 * abs(median) + 1e-3),
            }
    artifact = {
        "model": model,
        "columns": list(X.columns),
        "references": references,
        "model_name": best_name,
        "feature_version": "bicep_curl_v1",
        "metrics": report.to_dict("records"),
        "excluded_exact_duplicates": duplicate_count,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    report.to_csv(output_path.with_name("bicep_curl_metrics.csv"), index=False)
    table.to_csv(output_path.with_name("bicep_curl_features.csv"), index=False)
    return index, report, output_path


def main():
    parser = argparse.ArgumentParser(description="Train the bicep curl quality model.")
    parser.add_argument("--dataset", default="data/bicep_curl")
    parser.add_argument("--cache", default="data/bicep_curl_keypoints")
    parser.add_argument("--output", default="artifacts/bicep_curl/form_model.joblib")
    parser.add_argument("--weights", default="yolo11m-pose.pt")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        print(video_metadata(args.dataset).to_string(index=False))
        return
    _, report, output = train(args.dataset, args.cache, args.output, args.weights)
    print(report.to_string(index=False))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
