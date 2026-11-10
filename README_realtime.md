# Real-Time Mobile Streaming Setup

Live phone-camera coaching on top of the existing (unchanged) analysis code.

## New files

| File | Purpose |
|---|---|
| `server_realtime.py` | FastAPI + WebSocket server, YOLO11m-pose, live reps/angles/feedback |
| `test_server_realtime.py` | Streams a video file to the server, so you can test before using the phone |
| `README_realtime.md` | This file |

**Untouched:** `coach.py`, `exercise_classifier.py`, `main.py`.

## 1. Install (once)

The project venv already has torch (CPU), ultralytics, opencv, websockets.
Only two things were missing:

```powershell
cd D:\Datascience_Project_Esprit
.\venv\Scripts\python.exe -m pip install fastapi
```

(`uvicorn` and `websockets` are already installed.)

`fastapi` is now listed in `requirements.txt`.

## 2. Start the server

```powershell
cd D:\Datascience_Project_Esprit
.\venv\Scripts\python.exe -m uvicorn server_realtime:app --host 0.0.0.0 --port 8001
```

Startup takes ~5-10 s: it loads `yolo11m-pose.pt`, the classifier bundle and warms the model up.

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
# ok=True  device=cpu  model=yolo11m-pose.pt  exercise_classifier=ready  fps=15
```

## 3. Test with a video before using the phone

```powershell
.\venv\Scripts\python.exe test_server_realtime.py videos/pushup_side.mp4
.\venv\Scripts\python.exe test_server_realtime.py videos/pushup_side.mp4 60   # quick: 60 frames
```

Expected output (values vary):

```
Testing with 516/516 frames from videos/pushup_side.mp4
Frame 1/516: exercise=detecting, reps=0, phase=unknown, keypoints=17, angles=[], feedback='Keep going!'
Frame 15/516: exercise=detecting, reps=0, phase=unknown, keypoints=17, angles=[elbow_left=161.4, elbow_right=159.0], feedback='Keep going!'
Frame 30/516: exercise=push_up, reps=0, phase=up, keypoints=17, angles=[...], feedback='Good form!'
```

## 4. Run the Flutter app on the phone

```powershell
ipconfig          # find the Wi-Fi IPv4, e.g. 192.168.1.20
```

```powershell
cd D:\flutter-workspace\flutter_data_science_app
flutter run --dart-define=WS_URL=ws://192.168.1.20:8001/ws
```

The phone and the PC must be on the same Wi-Fi network.

## Firewall (run once, as Administrator)

```powershell
netsh advfirewall firewall add rule name="gymcoach" dir=in action=allow protocol=TCP localport=8001
```

## JSON contract

Client → server: one binary JPEG per WebSocket message.

Server → client:

```json
{
  "keypoints": [[0.51, 0.42, 0.98], "… 17 COCO points, x/y in 0..1"],
  "exercise": "push_up",
  "reps": 5,
  "angles": {"elbow_left": 92.1, "knee_left": 171.0},
  "phase": "down",
  "feedback": "Good form!"
}
```

`exercise` is `"detecting"` until ~2 s of frames have been buffered. Classifier labels are:
`abs, back, bicep_curl, push_up, shoulder, squat, tricep`.

## How it works

```
Phone (15 FPS) ──JPEG──► YOLO11m-pose (imgsz 480)
                          │
                          ├─ keypoints (17) ──────────────► response
                          ├─ classifier every 30 frames ───► exercise
                          ├─ joint angles (elbow/knee/hip/shoulder)
                          └─ phase + rep counter (6 s rolling buffer)
```

- Rep counting is exercise-aware: knee angle for squats, elbow angle for push-ups/curls/triceps.
  Bicep curls count the *flexion* direction (the app's "up" phase).
- One model instance is shared and guarded by a lock, so simultaneous connections cannot corrupt inference.

## Limitations

- Simplified rep counting / feedback compared with the full video pipeline (`main.py`).
- CPU-only: expect roughly 5-10 FPS end-to-end with `yolo11m-pose.pt`. Swap to `yolo11n-pose.pt`
  in `server_realtime.py` if you need more FPS on the phone.
- For detailed reports, keep using `main.py` on recorded videos.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: coach` | Start uvicorn from the project root `D:\Datascience_Project_Esprit` |
| `ModuleNotFoundError: fastapi` | `.\venv\Scripts\python.exe -m pip install fastapi` |
| Phone cannot connect | Same Wi-Fi? Correct IP from `ipconfig`? Firewall rule added? |
| `exercise` stays `detecting` | Person not detected, or fewer than 15 frames buffered |
| Everything is slow | Expected on CPU; reduce `imgsz` or switch to `yolo11n-pose.pt` |
| Port 8001 busy | `Get-NetTCPConnection -LocalPort 8001` then `taskkill /PID <pid> /T /F` |
