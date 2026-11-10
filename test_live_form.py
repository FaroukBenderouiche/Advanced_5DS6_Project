"""Unit tests for live_form (no server, no YOLO, synthetic keypoints).

1. Rep counter: a sine-wave squat produces the right number of reps and the
   sliding buffer never double-counts.
2. Instant alerts: trunk lean raises after ~0.3 s continuously bad and clears
   after ~0.5 s continuously OK, with no flicker.

Run:  .\\venv\\Scripts\\python.exe test_live_form.py
"""

import math
import warnings

import numpy as np

import coach
import live_form


# --------------------------------------------------------------------------- #
# synthetic pose builder
# --------------------------------------------------------------------------- #
def _base_pose():
    """A simple side-view standing skeleton in pixels."""
    kp = np.zeros((17, 3), dtype=np.float32)
    # left side (COCO): 5 shoulder, 7 elbow, 9 wrist, 11 hip, 13 knee, 15 ankle
    kp[5] = [320, 120, 0.95]    # shoulder
    kp[7] = [320, 200, 0.95]    # elbow
    kp[9] = [320, 280, 0.95]    # wrist
    kp[11] = [320, 260, 0.95]   # hip
    kp[13] = [320, 380, 0.95]   # knee
    kp[15] = [320, 500, 0.95]   # ankle
    # right side mirrors a little to the right
    for src, dst in [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
        kp[dst] = kp[src] + np.array([25, 0, 0], dtype=np.float32)
    return kp


def _bend_knee(kp, angle_deg):
    """Put the knee between hip and ankle so that the knee angle == angle_deg."""
    hip = kp[11, :2].astype(np.float64)
    knee = kp[13, :2].astype(np.float64)
    upper = 120.0  # hip->knee length
    lower = 120.0  # knee->ankle length
    # Place the ankle so the angle at the knee is angle_deg
    # keep the hip->knee direction pointing straight down
    a = math.radians(angle_deg)
    # ankle relative to knee: rotate the "straight down" vector by (180-angle)
    # when angle=180 the ankle is straight below, when angle=90 it's horizontal
    dx = lower * math.sin(math.pi - a)
    dy = lower * math.cos(math.pi - a)
    ankle = knee + np.array([dx, dy])
    for hip_i, knee_i, ank_i, off in ((11, 13, 15, 0.0), (12, 14, 16, 25.0)):
        shift = np.array([off, 0.0])
        kp[hip_i, :2] = hip + shift
        kp[knee_i, :2] = knee + shift
        kp[ank_i, :2] = ankle + shift
    return kp


def _squat_frame(angle_deg):
    kp = _base_pose()
    return _bend_knee(kp, angle_deg)


def _tilt(kp, deg):
    """Rotate the whole upper body (shoulders) around the hip by deg."""
    out = kp.copy()
    hip = kp[11, :2].astype(np.float64)
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    for idx in (5, 6, 7, 8, 9, 10):
        p = kp[idx, :2].astype(np.float64) - hip
        out[idx, :2] = hip + np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]])
    return out


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #
def test_rep_counter_no_double_counting():
    art = coach.load_artifacts("artifacts/form_model.joblib")

    fps = 15.0
    duration = 10.0          # 5 full cycles at 0.5 Hz -> ~5 reps
    n = int(duration * fps)
    base = 1000.0

    scorer = live_form.LiveFormScorer(art, exercise="squat", view="side")

    history = []
    for i in range(n):
        t = base + i / fps
        # knee opens/closes between 90 and 170 deg, one cycle every 2 s
        angle = 130.0 + 40.0 * math.sin(2 * math.pi * 0.5 * (i / fps))
        scorer.process_frame(_squat_frame(angle), t)
        state = scorer.get_state(t)
        history.append(state["reps"])

    print(f"rep history (every 15th): {history[::15]}")
    print(f"final reps: {history[-1]}")

    # One cycle every 2 s over 10 s -> 5 peaks -> ~4 completed rep segments
    assert 3 <= history[-1] <= 6, f"expected ~4-5 reps, got {history[-1]}"

    prev = 0
    for i, r in enumerate(history):
        assert r >= prev, f"reps went backwards at frame {i}"
        assert r - prev <= 1, f"reps jumped by {r - prev} at frame {i} (double count)"
        prev = r

    print("PASS: rep counter monotonic, no double counting")


def test_instant_alert_hysteresis():
    art = coach.load_artifacts("artifacts/form_model.joblib")
    fps = 15.0
    base = 1000.0
    dt = 1.0 / fps

    # push_up checks body_line; a big trunk rotation breaks it
    scorer = live_form.LiveFormScorer(art, exercise="push_up", view="side")

    def feed(kp, t):
        scorer.process_frame(kp, t)
        return scorer.get_state(t)

    good = _base_pose()
    bad = _tilt(good, 85.0)

    # 1) 1.5 s good -> no alerts
    i = 0
    for _ in range(int(1.5 * fps)):
        st = feed(good, base + i * dt)
        i += 1
        assert st["live_ok"], "false alert while good"

    # 2) go bad at t_bad; raise must not happen instantly
    t_bad = base + i * dt
    raised_at = None
    for _ in range(int(0.2 * fps)):
        st = feed(bad, base + i * dt)
        i += 1
        assert st["live_ok"], "alert raised before the 0.3 s hold"

    # 3) keep feeding bad until it raises
    for _ in range(int(1.0 * fps)):
        st = feed(bad, base + i * dt)
        i += 1
        if not st["live_ok"]:
            raised_at = base + (i - 1) * dt
            break
    assert raised_at is not None, "alert never raised"
    raise_latency = raised_at - t_bad
    assert raise_latency <= 0.45, f"raise latency {raise_latency:.2f}s > 0.45s"
    print(f"  raised after {raise_latency:.2f}s: {st['live_alerts'][0]['text']}")
    assert st["highlight_kp"], "highlight_kp should be non-empty while alerting"

    # 4) go good; must not clear instantly
    t_good = base + i * dt
    for _ in range(int(0.3 * fps)):
        st = feed(good, base + i * dt)
        i += 1
        assert not st["live_ok"], "alert cleared before the 0.5 s hold"

    # 5) keep feeding good until it clears
    cleared_at = None
    for _ in range(int(1.2 * fps)):
        st = feed(good, base + i * dt)
        i += 1
        if st["live_ok"]:
            cleared_at = base + (i - 1) * dt
            break
    assert cleared_at is not None, "alert never cleared"
    clear_latency = cleared_at - t_good
    assert clear_latency <= 0.7, f"clear latency {clear_latency:.2f}s > 0.7s"
    print(f"  cleared after {clear_latency:.2f}s")
    assert st["live_alerts"] == []
    assert st["highlight_kp"] == []
    print("PASS: alert hysteresis raise/clear, no flicker")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    print("=" * 60)
    test_rep_counter_no_double_counting()
    print()
    test_instant_alert_hysteresis()
    print("=" * 60)
    print("All live_form tests passed.")
