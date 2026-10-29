"""Dataset audit, keypoint caching, references, and model training."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coach import extract_keypoints
from .features import compute_push_up_signals, extract_push_features


def discover_videos(root):
    rows = []
    for path in sorted(Path(root).glob("*/*/*.mp4")):
        if path.stem.endswith("_coach"):
            continue
        parts = path.relative_to(root).parts
        if len(parts) != 3:
            continue
        rows.append({"path": str(path), "quality": int(parts[0] == "good"),
                     "view": parts[1], "subject": path.stem.split("_")[1],
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return pd.DataFrame(rows)


def audit_videos(root):
    rows = []
    for path in sorted(Path(root).glob("*/*/*.mp4")):
        cap = cv2.VideoCapture(str(path))
        opened = cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS) if opened else 0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) if opened else 0
        rows.append({"path": str(path), "readable": opened, "fps": fps,
                     "frames": int(frames), "duration_s": frames / fps if fps else 0,
                     "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0,
                     "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0})
        cap.release()
    return pd.DataFrame(rows)


def extract_dataset(root, cache, weights):
    root, cache = Path(root), Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    rows = discover_videos(root)
    cached = []
    stats = {"reused": 0, "created": 0, "skipped": 0, "errors": 0}
    total = len(rows)
    for number, item in enumerate(rows.to_dict("records"), 1):
        source = Path(item["path"])
        target = cache / source.relative_to(root).with_suffix(".npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        relative = source.relative_to(root)
        print(f"[{number}/{total}] {relative}", flush=True)
        valid = False
        if target.exists():
            try:
                with np.load(target, allow_pickle=True) as data:
                    kp = data["keypoints"] if "keypoints" in data else data["kp"]
                    valid = kp.ndim == 3 and kp.shape[1:] == (17, 3) and len(kp) >= 1
                    valid = valid and np.isfinite(kp).all() and float(data["fps"]) > 0
            except (OSError, ValueError, KeyError):
                valid = False
        if valid:
            stats["reused"] += 1
            print("cache exists -> reused", flush=True)
        else:
            try:
                print("extracting with CUDA/selected device...", flush=True)
                kp, fps, _ = extract_keypoints(source, weights)
                if len(kp) == 0:
                    stats["skipped"] += 1
                    print("skipped -> no keypoints", flush=True)
                    continue
                np.savez_compressed(target, keypoints=kp, fps=fps, view=item["view"], quality=item["quality"])
                stats["created"] += 1
                print(f"saved -> {target}", flush=True)
            except (OSError, RuntimeError, ValueError) as exc:
                stats["errors"] += 1
                print(f"error -> {exc}", flush=True)
                continue
        item["cache"] = str(target)
        cached.append(item)
    print("\nCache extraction summary:")
    print(f"Caches reused: {stats['reused']}")
    print(f"Caches newly created: {stats['created']}")
    print(f"Videos skipped: {stats['skipped']}")
    print(f"Errors: {stats['errors']}")
    print(f"Total: {total}")
    return pd.DataFrame(cached)


def build_feature_table(index):
    output = []
    for item in index.to_dict("records"):
        data = np.load(item["cache"], allow_pickle=True)
        signals, meta = compute_push_up_signals(data["keypoints"])
        clip, reps = extract_push_features(signals, float(data["fps"]))
        clip.update({"view": item["view"], "quality": item["quality"], "subject": item["subject"],
                     "near_confidence": meta["near_confidence"], "both_sides_visible": int(meta["both_sides_visible"]),
                     "rep_count": len(reps)})
        output.append(clip)
    return pd.DataFrame(output)


def _models():
    return {
        "LogisticRegression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=.5, class_weight="balanced", max_iter=3000)),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", random_state=42, n_jobs=-1)),
        "HistGradientBoosting": make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_depth=4, learning_rate=.05, max_iter=200, class_weight="balanced", random_state=42)),
    }


def _threshold_report(y, proba, thresholds=(.50, .55, .60, .65, .70)):
    rows = []
    for threshold in thresholds:
        predicted = proba >= threshold
        cm = confusion_matrix(y, predicted, labels=[0, 1])
        rows.append({
            "threshold": threshold,
            "bad_predicted_as_good": int(cm[0, 1]),
            "good_predicted_as_bad": int(cm[1, 0]),
            "accuracy": accuracy_score(y, predicted),
            "balanced_accuracy": balanced_accuracy_score(y, predicted),
            "precision_good": precision_score(y, predicted, zero_division=0),
            "recall_good": recall_score(y, predicted, zero_division=0),
        })
    return pd.DataFrame(rows)


def train(root, cache, output, weights):
    index = extract_dataset(root, cache, weights)
    duplicates = int(index.duplicated("sha256").sum())
    index = index.drop_duplicates("sha256").reset_index(drop=True)
    table = build_feature_table(index)
    numeric = table.select_dtypes(include=[np.number]).drop(columns=["quality"])
    X = pd.concat([numeric, pd.get_dummies(table["view"], prefix="view").astype(float)], axis=1).astype(float)
    y, groups = table["quality"].to_numpy(), table["subject"].to_numpy()
    splits = min(5, table["subject"].nunique())
    if splits < 2:
        raise ValueError("Need at least two subjects for grouped validation.")
    cv = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=42)
    reports = []
    oof_predictions = {}
    for name, factory in _models().items():
        proba = cross_val_predict(factory, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
        oof_predictions[name] = proba
        predicted = proba >= .5
        cm = confusion_matrix(y, predicted, labels=[0, 1])
        reports.append({"model": name, "accuracy": accuracy_score(y, predicted),
                        "precision_good": precision_score(y, predicted, zero_division=0),
                        "recall_good": recall_score(y, predicted, zero_division=0),
                        "f1": f1_score(y, predicted, zero_division=0),
                        "balanced_accuracy": balanced_accuracy_score(y, predicted),
                        "roc_auc": roc_auc_score(y, proba), "bad_predicted_as_good": int(cm[0, 1]),
                        "confusion_matrix": cm.tolist()})
    report = pd.DataFrame(reports).sort_values(
        ["bad_predicted_as_good", "balanced_accuracy", "f1", "roc_auc"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)
    best = report.iloc[0]["model"]
    model = _models()[best].fit(X, y)
    print("\nGlobal validation:")
    print(report.to_string(index=False))
    print("\nPer-view validation (out-of-fold predictions):")
    for view in ("side", "front", "diagonal"):
        mask = table["view"].to_numpy() == view
        if not mask.any():
            continue
        proba = oof_predictions[best][mask]
        predicted = proba >= 0.5
        cm = confusion_matrix(y[mask], predicted, labels=[0, 1])
        print(view.upper())
        print(f"good correctly detected: {int(cm[1, 1])}")
        print(f"bad correctly detected: {int(cm[0, 0])}")
        print(f"false good: {int(cm[0, 1])}")
        print(f"accuracy: {accuracy_score(y[mask], predicted):.3f}")
        print(f"balanced accuracy: {balanced_accuracy_score(y[mask], predicted):.3f}")
    references = {}
    reference_names = {
        "rom": "rom_mean", "duration": "duration_mean", "min_value": "min_value_mean",
        "max_value": "max_value_mean", "body_alignment": "body_alignment_mean",
        "body_line_mean": "body_line_mean_mean", "hip_height_mean": "hip_height_mean_mean",
        "elbow_flare_mean": "elbow_flare_mean_mean",
        "front_elbow_flare_mean": "front_elbow_flare_mean_mean",
        "depth_signal": "depth_signal_mean", "symmetry_deg": "symmetry_deg_mean",
        "ecc_con_ratio": "ecc_con_ratio_mean",
    }
    for view, group in table[table.quality == 1].groupby("view"):
        references[view] = {}
        for name, column in reference_names.items():
            if column not in group:
                continue
            values = group[column].to_numpy(float)
            values = values[np.isfinite(values)]
            if len(values):
                median = float(np.median(values))
                mad = float(np.median(np.abs(values - median)) * 1.4826)
                references[view][name] = {"median": median, "mad": max(mad, .05 * abs(median) + 1e-3),
                                          "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90))}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    threshold_table = _threshold_report(y, oof_predictions[best])
    threshold_row = threshold_table.sort_values(
        ["bad_predicted_as_good", "balanced_accuracy", "good_predicted_as_bad"],
        ascending=[True, False, True],
    ).iloc[0]
    selected_threshold = float(threshold_row["threshold"])
    print("\nThreshold evaluation:")
    print(threshold_table.to_string(index=False))
    joblib.dump({"model": model, "columns": list(X.columns), "references": references,
                 "best_model": best, "duplicate_count": duplicates,
                 "quality_threshold": selected_threshold,
                 "threshold_metrics": threshold_table.to_dict("records"),
                 "feature_schema_version": 2}, output)
    report.to_csv(output.with_name("push_up_metrics.csv"), index=False)
    threshold_table.to_csv(output.with_name("push_up_threshold_metrics.csv"), index=False)
    table.to_csv(output.with_name("push_up_features.csv"), index=False)
    print(f"Cached {len(index)} unique videos; excluded {duplicates} exact duplicate(s).")
    print(report.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/push_up")
    parser.add_argument("--cache", default="data/push_up_keypoints")
    parser.add_argument("--output", default="artifacts/push_up/form_model.joblib")
    parser.add_argument("--weights", default="yolo11m-pose.pt")
    args = parser.parse_args()
    train(args.dataset, args.cache, args.output, args.weights)
