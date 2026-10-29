"""Causal, non-blocking voice coaching for recorded push-up previews."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from .config import FAULT_THRESHOLDS


VOICE_COOLDOWN_SECONDS = 2.0
AUDIO_DIR = Path("artifacts/temp_audio")

PHRASES = {
    "hips_sagging": "Keep your body straight. Tighten your core.",
    "hips_too_high": "Lower your hips.",
    "insufficient_depth": "Go a little lower.",
    "incomplete_extension": "Fully extend your arms.",
    "body_instability": "Keep your body stable.",
    "too_fast": "Slow down.",
}

DISPLAY_TEXT = {
    "hips_sagging": (
        "Keep your body in a straight line. "
        "Tighten your core and avoid letting your hips drop."
    ),
    "hips_too_high": "Lower your hips and keep your body aligned.",
    "insufficient_depth": "Lower your chest further while keeping your body aligned.",
    "incomplete_extension": "Extend your arms fully at the top.",
    "body_instability": "Keep your core tight and move your body as one unit.",
    "too_fast": "Slow down and keep the movement controlled.",
}

PRIORITY = {
    "hips_sagging": 6,
    "hips_too_high": 5,
    "insufficient_depth": 4,
    "incomplete_extension": 3,
    "body_instability": 2,
    "too_fast": 1,
}


def speak_windows_audio(text, engine=None):
    """Generate a WAV with pyttsx3 and play it through the Windows audio device."""
    import winsound
    import pyttsx3

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    wav_path = AUDIO_DIR / f"sportini_{uuid4().hex}.wav"
    owns_engine = engine is None
    try:
        if owns_engine:
            engine = pyttsx3.init()
        print(f"[AUDIO GENERATE] text: {text}", flush=True)
        engine.save_to_file(text, str(wav_path))
        engine.runAndWait()
        exists = wav_path.exists()
        size = wav_path.stat().st_size if exists else 0
        print(f"[AUDIO FILE] path: {wav_path}", flush=True)
        print(f"[AUDIO FILE] exists: {exists}", flush=True)
        print(f"[AUDIO FILE] size: {size}", flush=True)
        if not exists or size <= 0:
            raise RuntimeError(f"Generated WAV is missing or empty: {wav_path}")
        print("[AUDIO PLAY] start", flush=True)
        winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
        print("[AUDIO PLAY] end", flush=True)
        return wav_path
    except Exception as error:
        print(f"[AUDIO ERROR] {type(error).__name__}: {error!r}", flush=True)
        raise
    finally:
        if owns_engine and engine is not None:
            engine.stop()


class SpeechManager:
    """Fresh per-preview speech lifecycle with FIFO playback and recovery."""

    def __init__(self):
        print("[VOICE INIT] creating new SpeechManager", flush=True)
        self._items = queue.Queue()
        print("[VOICE INIT] new queue created", flush=True)
        self._stop = threading.Event()
        print("[VOICE INIT] new stop_event created", flush=True)
        self._ready = threading.Event()
        self._thread = None
        self.started = []
        self._start_worker()
        if not self._ready.wait(timeout=10):
            raise RuntimeError("TTS worker did not become ready")
        print("[VOICE INIT] ready", flush=True)

    def _start_worker(self):
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._run, name="sportini-tts", daemon=True
        )
        print("[TTS WORKER] starting", flush=True)
        self._thread.start()

    def speak(self, phrase, video_time=0.0, queued_at=None, priority=0):
        print(
            f"[TTS STATE] worker_alive: {self.is_alive()}; "
            f"stop_event_set: {self._stop.is_set()}; queue_size: {self._items.qsize()}",
            flush=True,
        )
        if self._stop.is_set():
            print(f"[TTS QUEUE] rejected after stop: {phrase}", flush=True)
            return False
        if not self.is_alive():
            print("[TTS WORKER] died unexpectedly; restarting", flush=True)
            self._start_worker()
            if not self._ready.wait(timeout=10):
                print(f"[TTS ERROR] worker restart failed for {phrase!r}", flush=True)
                return False
        self._items.put((phrase, float(video_time),
                         float(queued_at or time.monotonic())))
        print(f"[TTS QUEUE] {phrase}", flush=True)
        return True

    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def _run(self):
        try:
            import pyttsx3
            print("[TTS ENGINE] creating pyttsx3 engine", flush=True)
            engine = pyttsx3.init()
            print("[TTS ENGINE] ready", flush=True)
            engine.stop()
            del engine
            self._ready.set()
            while True:
                phrase, video_time, queued_at = self._items.get()
                if phrase is None:
                    break
                print(f"[TTS WORKER] received: {phrase}", flush=True)
                started = time.monotonic()
                self.started.append({
                    "phrase": phrase,
                    "video_time": video_time,
                    "queued_at": queued_at,
                    "started_at": started,
                    "queue_latency_ms": round((started - queued_at) * 1000, 1),
                })
                try:
                    print(f"[TTS START] {phrase}", flush=True)
                    speak_windows_audio(phrase)
                    print(f"[TTS END] {phrase}", flush=True)
                except Exception as error:
                    print(f"[TTS ERROR] {error!r}", flush=True)
        except Exception as error:
            self._ready.set()
            print(f"[TTS ERROR] {error!r}", flush=True)
        finally:
            print("[TTS WORKER] exiting", flush=True)

    def close(self):
        print("[VOICE CLEANUP] start", flush=True)
        print("[VOICE CLEANUP] queue stop signal", flush=True)
        self._items.put((None, 0.0, 0.0))
        self._stop.set()
        print("[VOICE CLEANUP] wait for worker", flush=True)
        self._thread.join()
        print("[VOICE CLEANUP] worker stopped", flush=True)
        self._thread = None
        print("[VOICE CLEANUP] complete", flush=True)


@dataclass
class CoachUpdate:
    phase: str
    rep: int
    fault: str | None
    phrase: str
    quality_ok: bool
    severity: str = ""
    confidence: str = ""
    persistence: int = 0
    display: str = ""
    speech: str = ""


class CausalPushUpCoach:
    """Consumes one sampled frame at a time and never looks ahead."""

    def __init__(self, signals, sample_fps, view, artifact=None, analysis_confidence="high"):
        self.signals = signals
        self.fps = max(float(sample_fps), 1e-6)
        self.view = view
        self.reference = (artifact or {}).get("references", {}).get(view, {})
        self.analysis_confidence = analysis_confidence
        self.phase = "TOP"
        self.rep = 0
        self._last_angle = None
        self._phase_started = 0
        self._rep_start_sample = None
        self._fault_streak = {}
        self._last_voice_time = None
        self.voice_enabled = True
        self.worker = SpeechManager()
        self.events = []
        print("[VOICE] enabled", flush=True)
        self.worker.speak("Sportini voice ready.")

    def _ref(self, name, default):
        return float(self.reference.get(name, {}).get("median", default))

    def _persistent_fault(self, name, detected):
        if detected:
            self._fault_streak[name] = self._fault_streak.get(name, 0) + 1
        else:
            self._fault_streak[name] = 0

    def handle_feedback(self, feedback, current_time):
        """Display and speak the same active feedback with one global cooldown."""
        if feedback is None:
            return None
        name = feedback["fault"]
        persistence = self._fault_streak.get(name, 0)
        severity = "high" if PRIORITY.get(name, 0) >= 5 else "medium"
        confidence = "high" if self.analysis_confidence != "low" else "low"
        feedback = {
            "fault": name,
            "display": DISPLAY_TEXT[name],
            "speech": PHRASES[name],
            "severity": severity,
            "confidence": confidence,
            "persistence": persistence,
        }
        displayed = CoachUpdate(
            self.phase, self.rep, name, feedback["speech"], True,
            severity, confidence, persistence, feedback["display"], feedback["speech"],
        )
        print(f"[FEEDBACK] {name}", flush=True)
        print(f"[FEEDBACK DISPLAY] fault: {name}; text: {feedback['display']}", flush=True)
        remaining = (
            0.0 if self._last_voice_time is None else
            max(0.0, VOICE_COOLDOWN_SECONDS - (current_time - self._last_voice_time))
        )
        eligible = self.voice_enabled and remaining <= 0
        print(
            f"[VOICE CHECK] voice_enabled: {self.voice_enabled}; eligible: {eligible}; "
            f"reason: {'cooldown_active' if not eligible else 'speak'}; "
            f"current_video_time: {current_time:.2f}; last_spoken_time: {self._last_voice_time}; "
            f"global_cooldown_remaining: {remaining:.2f}",
            flush=True,
        )
        if eligible:
            queued_at = time.monotonic()
            self.worker.speak(displayed.speech, current_time, queued_at)
            self._last_voice_time = current_time
            self.events.append({
                "fault": name, "phrase": displayed.speech,
                "video_time": round(current_time, 3),
                "queued_monotonic": queued_at,
            })
        return displayed

    def _phase(self, angle, sample_index):
        previous = self._last_angle
        self._last_angle = angle
        slope = 0.0 if previous is None else angle - previous
        if self.phase == "TOP":
            if slope < -1.0:
                self.phase = "DESCENDING"
                self._rep_start_sample = sample_index
        elif self.phase == "DESCENDING":
            if angle <= 115:
                self.phase = "BOTTOM"
        elif self.phase == "BOTTOM":
            if slope > 1.0:
                self.phase = "ASCENDING"
        elif self.phase == "ASCENDING" and angle >= 145:
            self.phase = "TOP"
            self.rep += 1
        if self.phase != getattr(self, "_previous_phase", self.phase):
            self._phase_started = sample_index
            self._previous_phase = self.phase
        return slope

    def update(self, sample_index, video_time):
        angle = float(self.signals["elbow_angle"][sample_index])
        if not np.isfinite(angle):
            return CoachUpdate(self.phase, self.rep, None, "", False)
        slope = self._phase(angle, sample_index)
        valid = bool(self.signals["pose_valid"][sample_index])
        quality_ok = (
            valid and self.analysis_confidence != "low"
        )
        if not quality_ok:
            return CoachUpdate(self.phase, self.rep, None, "", False)

        body_error = float(self.signals["body_line_error"][sample_index])
        hip_height = float(self.signals["hip_height"][sample_index])
        body_limit = float(self.reference.get("body_line_mean", {}).get(
            "p90", self._ref("body_line_mean", 0.03) + 3 * 0.015
        ))
        hip_low = self._ref("hip_height_mean", 0.075) - 3 * float(
            self.reference.get("hip_height_mean", {}).get("mad", 0.02)
        )
        detected = {name: False for name in PHRASES}
        if self.phase in ("DESCENDING", "BOTTOM", "ASCENDING"):
            if body_error > body_limit:
                detected["hips_sagging"] = True
            if hip_height < hip_low:
                detected["hips_too_high"] = True
            recent_start = max(0, sample_index - 3)
            torso_change = np.ptp(self.signals["torso_angle"][recent_start:sample_index + 1])
            if np.isfinite(torso_change) and torso_change > 35:
                detected["body_instability"] = True

        if self.phase == "BOTTOM":
            depth = float(self.signals["shoulder_y"][sample_index])
            detected["insufficient_depth"] = (
                depth < self._ref("shoulder_y", depth)
                if "shoulder_y" in self.reference else angle > 125
            )
        if self.phase == "TOP" and self.rep > 0:
            extension_limit = float(self.reference.get("max_value", {}).get(
                "p10", self._ref("max_value", 156) - 2
            ))
            detected["incomplete_extension"] = angle < extension_limit
        if self.phase == "TOP" and self.rep > 0 and self._rep_start_sample is not None:
            duration = (sample_index - self._rep_start_sample) / self.fps
            fast_limit = float(self.reference.get("duration", {}).get("p10", 1.4))
            detected["too_fast"] = duration < fast_limit
        for name, is_detected in detected.items():
            self._persistent_fault(name, is_detected)

        active = max(
            (name for name, is_detected in detected.items() if is_detected),
            key=lambda name: PRIORITY.get(name, 0),
            default=None,
        )
        return self.handle_feedback(
            {"fault": active} if active else None, video_time
        ) or CoachUpdate(self.phase, self.rep, None, "", True)

    def close(self):
        self.worker.close()
