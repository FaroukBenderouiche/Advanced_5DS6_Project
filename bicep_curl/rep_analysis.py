"""Repetition segmentation and a small stateful interface for live use."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, savgol_filter


def segment_bicep_reps(elbow_angle, fps, min_period_s=0.7):
    values = np.asarray(elbow_angle, dtype=float)
    finite = np.isfinite(values)
    fill = float(np.nanmedian(values)) if finite.any() else 0.0
    signal = np.nan_to_num(values, nan=fill)
    if len(signal) < 10:
        return []
    window = max(5, int(fps * 0.25) | 1)
    if len(signal) > window:
        window = min(window, len(signal) if len(signal) % 2 else len(signal) - 1)
        smoothed = savgol_filter(signal, window, 2)
    else:
        smoothed = signal
    spread = np.percentile(smoothed, 95) - np.percentile(smoothed, 5)
    if spread < 1e-3:
        return []

    peaks, _ = find_peaks(
        smoothed,
        prominence=max(0.30 * spread, 1e-3),
        distance=max(1, int(min_period_s * fps)),
    )
    bounds = list(zip(peaks[:-1], peaks[1:])) if len(peaks) >= 2 else [(0, len(signal) - 1)]
    reps = []
    for start, end in bounds:
        segment = smoothed[start:end + 1]
        if len(segment) < 3:
            continue
        trough = start + int(segment.argmin())
        eccentric = max(trough - start, 1) / fps
        concentric = max(end - trough, 1) / fps
        reps.append({
            "start": int(start),
            "trough": int(trough),
            "end": int(end),
            "min_value": float(segment.min()),
            "max_value": float(segment.max()),
            "rom": float(segment.max() - segment.min()),
            "duration": float((end - start) / fps),
            "eccentric_duration": float(eccentric),
            "concentric_duration": float(concentric),
            "ecc_con_ratio": float(eccentric / concentric),
        })
    return reps


class BicepRepState:
    """Incremental buffer suitable for a future webcam adapter."""

    def __init__(self, fps, max_seconds=12):
        self.fps = float(fps)
        self.max_frames = max(10, int(max_seconds * fps))
        self.frames = []
        self.rep_count = 0

    def process_frame(self, elbow_angle):
        self.frames.append(float(elbow_angle))
        if len(self.frames) > self.max_frames:
            self.frames.pop(0)
        reps = segment_bicep_reps(np.asarray(self.frames), self.fps)
        return reps[-1] if reps else None
