#!/usr/bin/env python3
"""
Overlay form analysis directly on the original triceps.mp4 video.
Highlights wrong movements in red on actual video footage with voice instructions.
"""
import sys
import numpy as np
import cv2
from pathlib import Path
import joblib

sys.path.insert(0, str(Path(__file__).parent))

from coach import load_artifacts, analyze, extract_keypoints, SKELETON, KP_CONF_MIN, SIDES

def overlay_on_original_video():
    """Overlay analysis on original video with red highlighting and voice."""
    
    video_path = "c:/Users/ASUS/Downloads/triceps.mp4"
    artifacts_path = "artifacts/form_model.joblib"
    
    print("Loading model and extracting keypoints...")
    art = load_artifacts(artifacts_path)
    
    # Extract keypoints from the video
    kp, fps, hw = extract_keypoints(video_path, weights="yolo11m-pose.pt")
    
    print(f"Extracted {len(kp)} frames @ {fps} FPS")
    
    # Analyze the video
    result, S, reps = analyze(kp, fps, art, "tricep", "side")
    
    print(f"Form Score: {result['score']}/100")
    print(f"Feedback: {result['feedback']}")
    
    # Get problematic parts for red highlighting
    issues = result.get("issues", [])
    red_parts = set()
    for issue in issues:
        if "body_line" in issue or "hip" in issue:
            red_parts.update(["shoulder", "hip", "ankle"])
        if "trunk" in issue:
            red_parts.update(["shoulder", "hip"])
        if "rom" in issue:
            red_parts.update(["elbow", "wrist"])
    
    output_path = "c:/Users/ASUS/Downloads/triceps_analyzed.mp4"
    
    # Open original video
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    fs = max(0.6, height / 900)
    th = max(2, int(round(fs * 3)))
    
    # Voice instructions
    voice_messages = [
        "Keep your body straight",
        "Slow down your reps",
        "Stop swinging your torso"
    ]
    
    # Try to initialize TTS
    tts_engine = None
    try:
        import pyttsx3
        tts_engine = pyttsx3.init()
        tts_engine.setProperty('rate', 130)
        print("✓ Voice enabled")
    except ImportError:
        print("⚠ pyttsx3 not installed - voice disabled")
    
    print("Overlaying analysis on original video...")
    
    current_voice_idx = 0
    last_voice_frame = 0
    
    for i in range(min(len(kp), total_frames)):
        ret, frame = cap.read()
        if not ret:
            break
        
        video_frame_kp = kp[i]
        cL = video_frame_kp[list(range(5, 17, 2)), 2].mean()
        cR = video_frame_kp[list(range(6, 17, 2)), 2].mean()
        near = "L" if cL >= cR else "R"
        side_idx = SIDES[near]
        
        # Draw skeleton overlay on original video
        for a, b in SKELETON:
            if video_frame_kp[a, 2] > KP_CONF_MIN and video_frame_kp[b, 2] > KP_CONF_MIN:
                line_color = (0, 255, 255)
                line_thickness = th + 2
                
                # Red for wrong movements
                for part_name in red_parts:
                    if part_name == "elbow":
                        idx_part = side_idx["el"]
                    elif part_name == "wrist":
                        idx_part = side_idx["wr"]
                    elif part_name == "shoulder":
                        idx_part = side_idx["sh"]
                    elif part_name == "hip":
                        idx_part = side_idx["hip"]
                    elif part_name == "ankle":
                        idx_part = side_idx["an"]
                    else:
                        continue
                    if a == idx_part or b == idx_part:
                        line_color = (0, 0, 255)
                        line_thickness = th + 6
                
                pt1 = (int(video_frame_kp[a, 0]), int(video_frame_kp[a, 1]))
                pt2 = (int(video_frame_kp[b, 0]), int(video_frame_kp[b, 1]))
                cv2.line(frame, pt1, pt2, line_color, line_thickness)
        
        # Draw keypoints
        for j in range(17):
            if video_frame_kp[j, 2] > KP_CONF_MIN:
                circle_color = (0, 255, 255)
                circle_radius = th + 4
                
                for part_name in red_parts:
                    if part_name == "elbow":
                        idx_part = side_idx["el"]
                    elif part_name == "wrist":
                        idx_part = side_idx["wr"]
                    elif part_name == "shoulder":
                        idx_part = side_idx["sh"]
                    elif part_name == "hip":
                        idx_part = side_idx["hip"]
                    elif part_name == "ankle":
                        idx_part = side_idx["an"]
                    else:
                        continue
                    if j == idx_part:
                        circle_color = (0, 0, 255)
                        circle_radius = th + 8
                
                pt = (int(video_frame_kp[j, 0]), int(video_frame_kp[j, 1]))
                cv2.circle(frame, pt, circle_radius, circle_color, -1)
        
        # Top panel with score
        ph = int(100 * fs)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, ph), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        cv2.putText(frame, "TRICEPS FORM ANALYSIS", (12, int(35 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9, (255, 255, 255), th)
        cv2.putText(frame, f"Score: {result['score']:.0f}/100", (12, int(70 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, (0, 0, 255), th + 1)
        
        # Live rep counter
        done = sum(1 for r in reps if r["end"] <= i)
        cv2.putText(frame, f"Reps: {done}/{result['n_reps']}", (width - 150, int(50 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (0, 255, 255), th)
        
        # Bottom panel with corrections
        bh = int(120 * fs)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, height - bh), (width, height), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        cv2.putText(frame, "CORRECTIONS:", (12, height - bh + int(30 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (255, 100, 100), th + 1)
        
        short_instructions = []
        for msg in result['feedback']:
            if "hips" in msg.lower():
                short_instructions.append("Keep body straight")
            elif "fast" in msg.lower():
                short_instructions.append("Slow down reps")
            elif "torso" in msg.lower() or "swinging" in msg.lower():
                short_instructions.append("Stop swinging")
            else:
                short_instructions.append(msg)
        
        for idx, instruction in enumerate(short_instructions[:3]):
            cv2.putText(frame, f"• {instruction}", (12, height - bh + int(60 * fs) + idx * int(30 * fs)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs * 0.65, (255, 180, 180), th)
        
        # Voice instruction display
        if i - last_voice_frame > 30:
            current_voice_idx = (current_voice_idx + 1) % len(voice_messages)
            last_voice_frame = i
            
            if tts_engine:
                try:
                    tts_engine.say(voice_messages[current_voice_idx])
                    tts_engine.runAndWait()
                except:
                    pass
        
        cv2.putText(frame, f"VOICE: {voice_messages[current_voice_idx]}", 
                    (12, height - bh + int(105 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.6, (255, 255, 0), th)
        
        cv2.putText(frame, "RED = Wrong Movement", 
                    (width - 250, height - bh + int(30 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.6, (255, 255, 255), th)
        
        out.write(frame)
        
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{min(len(kp), total_frames)} frames")
    
    cap.release()
    out.release()
    if tts_engine:
        tts_engine.stop()
    
    print(f"\n✓ Analyzed video saved: {output_path}")
    print("✓ Original video with red highlighting on wrong movements")
    print("✓ Voice instructions included")
    
    import subprocess
    subprocess.Popen(["start", "", output_path], shell=True)
    print("✓ Video opened")

if __name__ == "__main__":
    overlay_on_original_video()
