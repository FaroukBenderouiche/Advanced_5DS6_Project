"""Direct test of rep counting logic without server overhead."""

import sys
import time
import numpy as np
import cv2
from ultralytics import YOLO

import coach
import live_form
from device import select_device

def test_rep_counting(video_path="videos/pushup_side.mp4", exercise="push_up", view="side"):
    """Test rep counting with a real video."""
    
    # Load model and artifacts
    print("Loading model and artifacts...")
    torch_device, device = select_device(log=False)
    model = YOLO("yolo11m-pose.pt")
    
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        art = coach.load_artifacts("artifacts/form_model.joblib")
    
    # Create scorer
    scorer = live_form.LiveFormScorer(art, exercise=exercise, view=view)
    print(f"Scorer created: exercise={scorer.exercise}, locked={scorer.exercise_locked}\n")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open {video_path}")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Testing with {total_frames} frames from {video_path} @ {video_fps:.1f} fps\n")
    
    frame_no = 0
    prev_center = None
    last_print = 0
    
    base_time = time.time()
    
    max_frames = int(sys.argv[1]) if len(sys.argv) > 1 else total_frames
    
    while frame_no < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        
        frame_no += 1
        t_receive = base_time + frame_no / video_fps  # real-time playback
        
        # YOLO inference
        results = model.predict(frame, device=device, imgsz=640, verbose=False)[0]
        
        if results.keypoints is None or results.boxes is None or len(results.boxes) == 0:
            scorer.get_state(t_receive)  # let the scorer notice the dropout
            continue
        
        # Pick person
        person_idx = coach.pick_person(results, prev_center)
        if person_idx is None:
            scorer.get_state(t_receive)
            continue
        
        xyxy = results.boxes.xyxy[person_idx].cpu().numpy()
        prev_center = np.array([(xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2])
        
        # Extract keypoints
        kp_pixels = results.keypoints.xy[person_idx].cpu().numpy()
        kp_conf = results.keypoints.conf[person_idx].cpu().numpy()
        kp_full = np.column_stack([kp_pixels, kp_conf]).astype(np.float32)
        
        # Add to scorer
        scorer.process_frame(kp_full, t_receive)
        
        # Get state
        state = scorer.get_state(t_receive)
        
        # Print every 15 frames or when reps change
        if frame_no == 1 or frame_no % 15 == 0 or state["reps"] != last_print:
            print(f"Frame {frame_no}/{total_frames}: reps={state['reps']}, fps={state['fps']:.1f}, buffer={len(scorer.buffer)}")
            
            if state["form"]:
                print(f"  FORM: score={state['form']['score']:.1f} ({state['form']['label']})")
            if state["corrections"]:
                print(f"  CORRECTIONS: {state['corrections']}")
            
            last_print = state["reps"]
    
    cap.release()
    print(f"\n=== Test Complete ===")
    print(f"Final reps: {scorer.total_reps}")
    if scorer.last_form_result:
        print(f"Final form score: {scorer.last_form_result}")

if __name__ == "__main__":
    video = sys.argv[2] if len(sys.argv) > 2 else "videos/pushup_side.mp4"
    ex = sys.argv[3] if len(sys.argv) > 3 else "push_up"
    vw = sys.argv[4] if len(sys.argv) > 4 else "side"
    test_rep_counting(video, ex, vw)
