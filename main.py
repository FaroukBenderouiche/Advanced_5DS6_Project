#!/usr/bin/env python3
"""
Unified Gym Form Analysis Pipeline

Chains two components:
1. Exercise Classifier: Detects which exercise (squat, pushup, etc.)
2. AI Coach: Analyzes form quality and gives feedback

Usage:
    python main.py squat_1human.mp4 --view side
    python main.py pushup.mp4 --view front
    python main.py bench.mp4 --view side --show

Output:
    <video>_coach.mp4   - annotated video with skeleton and feedback
    <video>_coach.json  - detailed form analysis results
"""

import sys
import argparse
import json
from pathlib import Path
import numpy as np

# Import the components
from exercise_classifier import extract_keypoints_fast, exercise_features, load_yolo
import joblib
import pandas as pd


def extract_keypoints_from_video(video_path, weights="yolo11m-pose.pt"):
    """Extract YOLO keypoints from video."""
    from exercise_classifier import FAST_STRIDE
    print(f"\n[Pipeline] Step 1: Extracting keypoints from video...")
    load_yolo(weights)
    kp, fps = extract_keypoints_fast(video_path)
    
    if len(kp) < 15:
        sys.exit(f"Error: Video too short or no person detected. Got {len(kp)} frames, need at least 15.")
    
    print(f"✓ Extracted {len(kp)} frames @ {fps:.1f} fps (stride={FAST_STRIDE})")
    return kp, fps, FAST_STRIDE


def classify_exercise(kp, fps, model_path="models/exercise_classifier.joblib", min_conf=0.5):
    """Classify exercise from keypoints."""
    print(f"\n[Pipeline] Step 2: Classifying exercise...")
    
    if not Path(model_path).exists():
        sys.exit(f"Error: Model not found: {model_path}")
    
    # Load model
    bundle = joblib.load(model_path)
    
    # Extract features
    features = exercise_features(kp, fps)
    
    # Predict
    try:
        x = pd.DataFrame([features]).reindex(columns=bundle["columns"])
    except KeyError:
        # If columns key doesn't exist, use features as-is
        x = pd.DataFrame([features])
    
    proba = bundle["model"].predict_proba(x)[0]
    classes = bundle["model"].classes_
    order = proba.argsort()[::-1]
    
    top_exercise = classes[order[0]]
    top_conf = float(proba[order[0]])
    
    if top_conf < min_conf:
        print(f"⚠ Warning: Low confidence ({top_conf:.1%}). Result may be unreliable.")
    
    print(f"✓ Predicted: {top_exercise} ({top_conf:.1%})")
    print(f"  Top 3: {', '.join(f'{classes[i]} {proba[i]:.1%}' for i in order[:3])}")
    
    return top_exercise, top_conf


def analyze_form(video_path, exercise, view, kp, fps, stride,
                 coach_artifacts="artifacts/form_model.joblib", 
                 yolo_weights="yolo11m-pose.pt", show=False, enable_voice=False, correction_video=None):
    """Run AI coach analysis on the video."""
    print(f"\n[Pipeline] Step 3: Analyzing form with AI Coach...")
    
    # Import coach functions
    from coach import load_artifacts, analyze, render
    
    # Load coach artifacts
    art = load_artifacts(coach_artifacts)
    exercises = sorted(art["primary"].keys())
    
    if exercise not in exercises:
        sys.exit(f"Error: Exercise '{exercise}' not supported by coach.\n"
                f"Supported: {', '.join(exercises)}")
    
    if view not in ["front", "side", "diagonal", "unknown"]:
        sys.exit(f"Error: Invalid view '{view}'. Must be: front, side, diagonal, unknown")
    
    # Analyze
    result, S, reps = analyze(kp, fps, art, exercise, view)
    
    print(f"✓ Form analysis complete")
    print(f"  Score: {result['score']}/100")
    print(f"  Reps detected: {result['n_reps']}")
    
    # Render annotated video
    vid = Path(video_path)
    out_video = vid.with_name(vid.stem + "_coach.mp4")
    out_json = out_video.with_suffix(".json")
    
    print(f"\n[Pipeline] Step 4: Rendering annotated video...")
    render(video_path, out_video, kp, stride, result, S, reps, 
           art["primary"][exercise], show, enable_voice, correction_video)
    
    # Save JSON
    out_json.write_text(json.dumps(result, indent=2))
    print(f"✓ Saved annotated video: {out_video}")
    print(f"✓ Saved results: {out_json}")
    
    return result, out_video, out_json


def print_results(result):
    """Print human-readable results."""
    print("\n" + "="*60)
    print("FORM ANALYSIS RESULTS")
    print("="*60)
    print(f"Exercise: {result['exercise']} ({result['view']} view)")
    print(f"Form Score: {result['score']}/100")
    print(f"  - P(good form): {result['p_good']:.1%}")
    print(f"  - ROM score: {result['rom_score']:.1%}")
    print(f"\nReps Detected: {result['n_reps']}")
    
    if result['reps']:
        print("\nRep Details:")
        for r in result['reps']:
            print(f"  Rep {r['rep']}: ROM {r['rom_deg']}° | {r['seconds']}s")
    
    print("\nFeedback:")
    for msg in result['feedback']:
        print(f"  • {msg}")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Unified Gym Form Analysis Pipeline (Classifier → Coach)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py squat.mp4 --view side
  python main.py pushup.mp4 --view front --show
  python main.py bench.mp4 --view side --model models/exercise_classifier.joblib
        """
    )
    
    parser.add_argument("video", help="Input video file (.mp4, .avi, etc.)")
    parser.add_argument("--view", required=True, 
                       choices=["front", "side", "diagonal", "unknown"],
                       help="Camera view angle")
    parser.add_argument("--model", default="models/exercise_classifier.joblib",
                       help="Path to exercise classifier model")
    parser.add_argument("--coach-artifacts", default="artifacts/form_model.joblib",
                       help="Path to coach form model")
    parser.add_argument("--yolo-weights", default="yolo11m-pose.pt",
                       help="YOLO pose weights")
    parser.add_argument("--min-conf", type=float, default=0.5,
                       help="Minimum confidence for exercise classification")
    parser.add_argument("--show", action="store_true",
                       help="Display annotated video while processing")
    parser.add_argument("--voice", action="store_true",
                       help="Enable voice feedback for corrections")
    parser.add_argument("--correction-video", default=None,
                       help="Path to correction video to display alongside")
    parser.add_argument("--no-cache", action="store_true",
                       help="Recompute keypoints even if cache exists")
    parser.add_argument("--agent", choices=["ml", "rules"], default="ml",
                       help="ml = trained form model (default); rules = deterministic rule-based "
                            "agent (red/green skeleton, voice, similar-exercise report) for tricep / bicep_curl")
    parser.add_argument("--split-screen", action="store_true",
                       help="(--agent rules) video shows correct form on top and wrong form below")
    
    args = parser.parse_args()
    
    # Validate input
    video_path = Path(args.video)
    if not video_path.exists():
        sys.exit(f"Error: Video file not found: {video_path}")
    
    print("\n" + "="*60)
    print("GYM FORM ANALYSIS PIPELINE")
    print("="*60)
    print(f"Video: {video_path.name}")
    print(f"View: {args.view}")
    print(f"Exercise Classifier: {args.model}")
    print(f"Form Coach: {args.coach_artifacts}")
    print("="*60)
    
    try:
        # Step 1: Extract keypoints
        kp, fps, stride = extract_keypoints_from_video(str(video_path), args.yolo_weights)
        
        # Step 2: Classify exercise
        exercise, confidence = classify_exercise(kp, fps, args.model, args.min_conf)
        
        # Step 3 (optional): deterministic rule-based agent (form_agent.py)
        if args.agent == "rules":
            import form_agent
            if exercise in form_agent.PROFILES and args.view in ("side", "front"):
                cmd = ["form_agent.py", str(video_path), "--exercise", exercise,
                       "--view", args.view, "--weights", args.yolo_weights]
                if args.split_screen:
                    cmd.append("--split-screen")
                sys.argv = cmd
                form_agent.main()
                return
            print(f"\n[Pipeline] Rule-based agent supports {sorted(form_agent.PROFILES)} "
                  f"with view side/front; got exercise '{exercise}', view '{args.view}'. "
                  f"Falling back to the ML coach.")

        # Step 3: Analyze form with coach
        result, out_video, out_json = analyze_form(
            str(video_path), exercise, args.view, kp, fps, stride,
            args.coach_artifacts, args.yolo_weights, args.show, args.voice, args.correction_video
        )
        
        # Step 4: Print results
        print_results(result)
        
    except KeyboardInterrupt:
        print("\n\n[Pipeline] Interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[Pipeline] Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()