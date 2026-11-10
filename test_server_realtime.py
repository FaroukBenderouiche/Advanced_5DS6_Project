"""Test the real-time server with form scoring using a video file.

Usage:
    python test_server_realtime.py videos/pushup_side.mp4
    python test_server_realtime.py videos/pushup_side.mp4 60
    python test_server_realtime.py videos/pushup_side.mp4 60 push_up side
    
Environment:
    WS_URL: WebSocket URL (default: ws://127.0.0.1:8001/ws)
"""

import asyncio
import json
import os
import sys

import cv2
import websockets

WS_URL = os.environ.get("WS_URL", "ws://127.0.0.1:8001/ws")


async def test_streaming(
    video_path: str,
    max_frames: int = 0,
    exercise: str = "auto",
    view: str = "side"
):
    """Stream frames from video to server and print results."""
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open {video_path}")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = min(total_frames, max_frames) if max_frames else total_frames
    print(f"Testing with {limit}/{total_frames} frames from {video_path}")
    print(f"Exercise: {exercise}, View: {view}")
    print(f"Connecting to {WS_URL}...")
    
    async with websockets.connect(WS_URL, max_size=None) as ws:
        # Send config
        config_msg = {"type": "config", "exercise": exercise, "view": view}
        await ws.send(json.dumps(config_msg))
        config_reply = await ws.recv()
        print(f"Config: {config_reply}\n")
        
        frame_no = 0
        last_form_score = None
        last_rep = None
        last_corrections = []
        last_alerts = []
        
        while frame_no < limit:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            
            # Encode to JPEG
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ok:
                continue
            
            await ws.send(buf.tobytes())
            
            try:
                reply = await asyncio.wait_for(ws.recv(), timeout=10.0)
                result = json.loads(reply)
            except asyncio.TimeoutError:
                print(f"Frame {frame_no}: timeout")
                continue
            except Exception as exc:
                print(f"Frame {frame_no}: error {exc}")
                break
            
            # Print on first, every 15th, or when something changes
            form = result.get("form")
            rep_info = result.get("last_rep")
            corrections = result.get("corrections", [])
            alerts = result.get("live_alerts", [])
            
            should_print = (
                frame_no == 1
                or frame_no % 15 == 0
                or frame_no == limit
                or (form and form != last_form_score)
                or (rep_info and rep_info != last_rep)
                or corrections != last_corrections
                or alerts != last_alerts
            )
            
            if should_print:
                angles = result.get("angles", {})
                angle_txt = ", ".join(f"{k}={v}" for k, v in list(angles.items())[:2])
                
                status = (
                    f"Frame {frame_no}/{limit}: "
                    f"ex={result.get('exercise')}, "
                    f"locked={result.get('exercise_locked')}, "
                    f"reps={result.get('reps')}, "
                    f"phase={result.get('phase')}, "
                    f"kp={len(result.get('keypoints', []))}, "
                    f"fps={result.get('fps')}"
                )
                print(status)
                
                if angles:
                    print(f"  angles: {angle_txt}")
                
                if alerts:
                    alert_txt = ", ".join(a["text"] for a in alerts)
                    print(f"  ALERTS: {alert_txt}")
                    print(f"  live_ok: {result.get('live_ok')}")
                
                if form and form != last_form_score:
                    print(f"  FORM SCORE: {form['score']:.1f} ({form['label']}) "
                          f"p_good={form['p_good']:.2f} rom={form['rom_score']:.2f} "
                          f"n_reps={form['reps_scored']}")
                    last_form_score = form
                
                if rep_info and rep_info != last_rep:
                    print(f"  LAST REP: #{rep_info['rep']} rom={rep_info['rom_deg']:.1f}° "
                          f"t={rep_info['seconds']:.1f}s quality={rep_info['quality']}")
                    last_rep = rep_info
                
                if corrections != last_corrections:
                    if corrections:
                        print(f"  CORRECTIONS: {', '.join(corrections)}")
                    last_corrections = corrections
                
                voice = result.get("voice")
                if voice:
                    print(f"  VOICE: {voice}")
                
                highlight = result.get("highlight_kp", [])
                rep_highlight = result.get("rep_highlight_kp", [])
                if highlight:
                    print(f"  highlight_kp: {highlight}")
                if rep_highlight:
                    print(f"  rep_highlight_kp: {rep_highlight}")
                
                print()
            
            last_alerts = alerts
    
    cap.release()
    print("Test complete!")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_server_realtime.py <video_path> [max_frames] [exercise] [view]")
        sys.exit(1)
    
    video_path = sys.argv[1]
    max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    exercise = sys.argv[3] if len(sys.argv) > 3 else "auto"
    view = sys.argv[4] if len(sys.argv) > 4 else "side"
    
    asyncio.run(test_streaming(video_path, max_frames, exercise, view))
