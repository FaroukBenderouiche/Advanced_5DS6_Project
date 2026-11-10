"""Real-time gym coach WebSocket server with live form scoring.

Uses the trained model (artifacts/form_model.joblib) for per-rep scoring,
plus instant posture alerts on every frame.

Contract
--------
Client -> server (text): {"type":"config","exercise":"squat"|"auto","view":"side"|"front"}
                         {"type":"reset"}
Client -> server (binary): JPEG frame bytes

Server -> client (JSON):
    {
      "keypoints": [[x, y, conf], ...],      # 17 COCO, normalized 0..1
      "exercise": "push_up",
      "exercise_locked": true,
      "view": "side",
      "reps": 5,
      "angles": {"elbow_left": 92.1, ...},
      "phase": "down",
      "feedback": "Keep your back straight",  # instant or latest correction
      "form": {"score": 78.4, "label": "good", "p_good": 0.81, ...} | null,
      "last_rep": {"rep": 5, "rom_deg": 96.2, "seconds": 2.1, "quality": "good"} | null,
      "corrections": ["...", "..."],
      "voice": "Go through full range",
      "live_alerts": [{"id":"trunk_lean","text":"...","severity":"warn","kp":[5,6,11,12]}],
      "live_ok": true,
      "highlight_kp": [5,6,11,12],            # union of active alert kp
      "rep_highlight_kp": [7,9],              # from model issues
      "fps": 14.2
    }

Run: .\\venv\\Scripts\\python.exe -m uvicorn server_realtime:app --host 0.0.0.0 --port 8001
"""

import asyncio
import json
import os
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from ultralytics import YOLO

import coach
import live_form
from device import select_device

BASE = Path(__file__).resolve().parent
WEIGHTS = BASE / "yolo11m-pose.pt"
ARTIFACTS = BASE / "artifacts" / "form_model.joblib"

# Configurable via env
IMGSZ = int(os.environ.get("GYM_IMGSZ", str(coach.IMGSZ)))

app = FastAPI(title="Gym Coach Real-Time Server")

TORCH_DEVICE, DEVICE = select_device(log=False)

MODEL = YOLO(str(WEIGHTS))
_MODEL_LOCK = threading.Lock()

# Load form model artifacts
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ART = coach.load_artifacts(str(ARTIFACTS))

# Warm up
with _MODEL_LOCK:
    MODEL.predict(
        np.zeros((IMGSZ, IMGSZ, 3), np.uint8), device=DEVICE, imgsz=IMGSZ, verbose=False
    )

# Joint angle computation helpers (for backward compatibility)
JOINT_POINTS = {
    "elbow": ((5, 7, 9), (6, 8, 10)),
    "knee": ((11, 13, 15), (12, 14, 16)),
    "hip": ((5, 11, 13), (6, 12, 14)),
    "shoulder": ((11, 5, 7), (12, 6, 8)),
}
CONF_MIN = 0.5


class StreamAnalyzer:
    """Stateful analyzer for one phone connection."""

    def __init__(self):
        self.scorer = live_form.LiveFormScorer(ART, exercise="auto", view="side")
        self.prev_center = None

    def configure(self, exercise: str, view: str):
        """Handle config message."""
        self.scorer.configure(exercise, view)

    def reset(self):
        """Handle reset message."""
        self.scorer.reset()
        self.prev_center = None

    def process_frame(self, jpeg_bytes: bytes) -> Dict[str, Any]:
        """Process one JPEG frame and return analysis."""
        # Decode JPEG
        frame = cv2.imdecode(
            np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR
        )
        if frame is None:
            return self._error_response("decode_failed")

        # YOLO inference
        with _MODEL_LOCK:
            results = MODEL.predict(
                frame,
                device=DEVICE,
                imgsz=IMGSZ,
                verbose=False,
            )[0]

        if results.keypoints is None or results.boxes is None or len(results.boxes) == 0:
            return self._no_person_response()

        # Pick person (spatial continuity)
        person_idx = coach.pick_person(results, self.prev_center)
        if person_idx is None:
            return self._no_person_response()

        # Update tracking
        xyxy = results.boxes.xyxy[person_idx].cpu().numpy()
        self.prev_center = np.array([(xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2])

        # Extract keypoints
        kp_pixels = results.keypoints.xy[person_idx].cpu().numpy()  # (17, 2) PIXELS
        kp_conf = results.keypoints.conf[person_idx].cpu().numpy()  # (17,)
        kp_norm = results.keypoints.xyn[person_idx].cpu().numpy()  # (17, 2) normalized

        # Store in scorer (pixels for analysis)
        kp_full = np.column_stack([kp_pixels, kp_conf]).astype(np.float32)  # (17, 3)
        t_now = time.time()
        self.scorer.process_frame(kp_full, t_now)

        # Get analysis state (including instant alerts)
        state = self.scorer.get_state(t_now)

        # Compute simple angles for backward compat
        angles = self._compute_angles(kp_full)

        # Phase detection (simple threshold-based, for smooth UI)
        phase = self._detect_phase_simple(angles, state["exercise"])

        # Build response
        return {
            "keypoints": [[float(x), float(y), float(c)] for x, y, c in np.column_stack([kp_norm, kp_conf])],
            "exercise": state["exercise"],
            "exercise_locked": state["exercise_locked"],
            "view": state["view"],
            "reps": state["reps"],
            "angles": angles,
            "phase": phase,
            "feedback": state["feedback"],
            "form": state["form"],
            "last_rep": state["last_rep"],
            "corrections": state["corrections"],
            "voice": state["voice"],
            "live_alerts": state["live_alerts"],
            "live_ok": state["live_ok"],
            "highlight_kp": state["highlight_kp"],
            "rep_highlight_kp": state["rep_highlight_kp"],
            "fps": state["fps"],
        }

    def _error_response(self, error: str) -> Dict[str, Any]:
        state = self.scorer.get_state(time.time())
        resp = self._state_response(state, [])
        resp["error"] = error
        return resp

    def _no_person_response(self) -> Dict[str, Any]:
        state = self.scorer.get_state(time.time())
        return self._state_response(state, [])

    @staticmethod
    def _state_response(state: Dict[str, Any], keypoints) -> Dict[str, Any]:
        """Full JSON contract, whether or not a person was found."""
        return {
            "keypoints": keypoints,
            "exercise": state["exercise"],
            "exercise_locked": state["exercise_locked"],
            "view": state["view"],
            "reps": state["reps"],
            "angles": state.get("angles", {}),
            "phase": state.get("phase", "unknown"),
            "feedback": state["feedback"],
            "form": state["form"],
            "last_rep": state["last_rep"],
            "corrections": state["corrections"],
            "voice": state["voice"],
            "live_alerts": state["live_alerts"],
            "live_ok": state["live_ok"],
            "highlight_kp": state["highlight_kp"],
            "rep_highlight_kp": state["rep_highlight_kp"],
            "fps": state["fps"],
        }

    def _compute_angles(self, kp: np.ndarray) -> Dict[str, float]:
        """Compute joint angles from keypoints (17, 3)."""
        angles: Dict[str, float] = {}
        for joint, (left, right) in JOINT_POINTS.items():
            for side, (a, b, c) in (("left", left), ("right", right)):
                if kp[a, 2] > CONF_MIN and kp[b, 2] > CONF_MIN and kp[c, 2] > CONF_MIN:
                    value = coach.ang(kp[a, :2], kp[b, :2], kp[c, :2])
                    angles[f"{joint}_{side}"] = round(float(value), 1)
        return angles

    def _detect_phase_simple(self, angles: Dict[str, float], exercise: str) -> str:
        """Simple threshold-based phase for smooth UI."""
        # Map exercise to joint
        joint_map = {
            "squat": "knee",
            "push_up": "elbow",
            "bicep_curl": "elbow",
            "tricep": "elbow",
        }
        joint = joint_map.get(exercise, "elbow")
        
        angle = angles.get(f"{joint}_left") or angles.get(f"{joint}_right")
        if angle is None:
            return "unknown"
        
        if angle < 100:
            return "down"
        elif angle > 150:
            return "up"
        else:
            return "transition"


@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "ok": True,
        "device": str(DEVICE),
        "model": WEIGHTS.name,
        "artifacts": ARTIFACTS.name,
        "imgsz": IMGSZ,
        "exercise_classifier": "ready",
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for live streaming."""
    await websocket.accept()
    analyzer = StreamAnalyzer()

    try:
        while True:
            message = await websocket.receive()
            
            # Text message: config or reset
            if "text" in message:
                try:
                    msg = json.loads(message["text"])
                    msg_type = msg.get("type")
                    
                    if msg_type == "config":
                        exercise = msg.get("exercise", "auto")
                        view = msg.get("view", "side")
                        analyzer.configure(exercise, view)
                        await websocket.send_json({"status": "configured", "exercise": exercise, "view": view})
                        continue
                    
                    elif msg_type == "reset":
                        analyzer.reset()
                        await websocket.send_json({"status": "reset"})
                        continue
                
                except json.JSONDecodeError:
                    await websocket.send_json({"error": "invalid_json"})
                    continue
            
            # Binary message: JPEG frame
            elif "bytes" in message:
                jpeg_bytes = message["bytes"]
                result = await asyncio.to_thread(analyzer.process_frame, jpeg_bytes)
                await websocket.send_json(result)
            
    except WebSocketDisconnect:
        print("[realtime] client disconnected")
    except Exception as exc:
        print(f"[realtime] error: {exc}")
        import traceback
        traceback.print_exc()
        try:
            await websocket.close()
        except Exception:
            pass
