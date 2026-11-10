"""Parity check: live streaming logic vs offline coach.analyze().

Why this does not go through the WebSocket server
-------------------------------------------------
The server runs YOLO on CPU at ~5-8 fps, which is slower than a recorded
video's native rate.  Frames sent over the socket therefore arrive in slow
motion and the model correctly reports "reps are slower than typical" - an
artefact of the test harness, not of the live code.

So this script simulates a phone that captures at exactly the video's rate:
it extracts keypoints once, feeds them to LiveFormScorer with real video
timestamps, then compares with coach.analyze() on the whole video.  This
isolates the thing we actually want to verify: the live windowing / rep
detection / scoring path.

Usage:
    python test_live_parity.py videos/squat_1human.mp4 squat side
    python test_live_parity.py videos/pushup_side.mp4 push_up side
"""

import sys
import warnings

import numpy as np

import coach
import live_form


def run_live(kp_all, fps, exercise, view):
    """Feed keypoints to LiveFormScorer at the video's native rate."""
    scorer = live_form.LiveFormScorer(coach.load_artifacts("artifacts/form_model.joblib"),
                                      exercise=exercise, view=view)
    base = 1000.0
    last_reps = 0
    last_score = None

    for i in range(len(kp_all)):
        t = base + i / fps
        scorer.process_frame(kp_all[i], t)
        state = scorer.get_state(t)
        if state["reps"] != last_reps:
            last_reps = state["reps"]
        if state["form"] is not None:
            last_score = state["form"]

    # let a pending background scoring thread finish
    if scorer._score_thread is not None:
        scorer._score_thread.join(timeout=10.0)

    return scorer, last_score


def run_offline(kp_all, fps, exercise, view):
    """Offline analysis exactly like coach.main() (stride 2)."""
    kp = kp_all[::coach.FRAME_STRIDE]
    eff_fps = fps / coach.FRAME_STRIDE
    art = coach.load_artifacts("artifacts/form_model.joblib")
    try:
        result, _S, _reps = coach.analyze(kp, eff_fps, art, exercise, view)
    except SystemExit as e:
        print(f"offline analyze exited: {e}")
        return None
    return result


def main():
    if len(sys.argv) < 4:
        print("Usage: python test_live_parity.py <video> <exercise> <view>")
        sys.exit(1)

    video, exercise, view = sys.argv[1], sys.argv[2], sys.argv[3]

    print("=" * 64)
    print("PARITY CHECK: live scoring path vs offline coach.analyze()")
    print("=" * 64)

    print(f"\n[1/3] extracting keypoints from {video} ...")
    kp_all, eff_fps, video_fps = coach.extract_keypoints(video, stride=1)
    print(f"      {len(kp_all)} frames @ {video_fps:.1f} fps (eff {eff_fps:.1f})")

    if len(kp_all) < 30:
        print("Too few frames.")
        sys.exit(1)

    print(f"\n[2/3] live path ...")
    scorer, live_form_result = run_live(kp_all, video_fps, exercise, view)
    print(f"      live reps: {scorer.total_reps}")
    if live_form_result:
        print(f"      live score: {live_form_result['score']:.1f} "
              f"({live_form_result['label']}, {live_form_result['reps_scored']} reps)")

    print(f"\n[3/3] offline path ...")
    offline = run_offline(kp_all, video_fps, exercise, view)
    if offline:
        print(f"      offline score: {offline['score']:.1f} "
              f"(p_good={offline['p_good']:.3f}, rom={offline['rom_score']:.3f}, "
              f"{offline['n_reps']} reps)")

    print("\n" + "=" * 64)
    print("RESULT")
    print("=" * 64)
    if live_form_result and offline:
        gap = abs(live_form_result["score"] - offline["score"])
        print(f"live    : {live_form_result['score']:.1f}")
        print(f"offline : {offline['score']:.1f}")
        print(f"gap     : {gap:.1f} points")
        if gap <= 10:
            print("PASS: within 10 points")
        else:
            print("LARGER GAP - expected causes:")
            print("  * live scores only the last min(5, completed) reps,")
            print("    offline scores the whole clip")
            print("  * live re-samples to a uniform grid, offline uses stride 2")
            print("  * rep segmentation can differ by one rep at clip edges")
        print(f"\nreps    : live={scorer.total_reps}, offline={offline['n_reps']}")
    else:
        print("Could not compare (missing score).")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()
