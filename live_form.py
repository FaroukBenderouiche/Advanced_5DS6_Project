"""Live form scoring and instant posture alerts for real-time streaming.

Simplified implementation focusing on reliability over complexity.
"""

import logging
import os
import sys
import threading
import time
from collections import deque
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd

import coach

# Setup logging (set GYM_DEBUG=1 for verbose output)
logging.basicConfig(
    level=logging.DEBUG if os.environ.get("GYM_DEBUG") else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("live_form")

# Minimum time between rep-detection passes (spec: every ~0.5 s)
REP_CHECK_INTERVAL = 0.4
# A rep counts as completed only when its end peak is this far behind the buffer end
REP_COMPLETE_MARGIN = 0.3
# How many completed reps feed the model
SCORE_LAST_N_REPS = 5
# Extra margin appended after the last scored rep
SCORE_TAIL_MARGIN = 0.3

# Form score quality thresholds
SCORE_GOOD = 75.0
SCORE_NEEDS_WORK = 50.0

# Instant alert thresholds
ALERT_K = 2.0
ALERT_RAISE_DURATION = 0.3  # seconds continuously bad before raising
ALERT_CLEAR_DURATION = 0.5  # seconds continuously OK before clearing
SMOOTH_ALPHA = 0.7          # causal EMA on the raw signal

# Exercise-specific checks
INSTANT_CHECKS = {
    "squat": ["trunk_tilt", "body_line", "knee_symmetry"],
    "push_up": ["body_line", "elbow_symmetry"],
    "bicep_curl": ["trunk_tilt", "elbow_symmetry"],
    "tricep": ["trunk_tilt", "elbow_symmetry"],
    "shoulder": ["trunk_tilt"],
    "abs": ["body_line"],
    "back": ["body_line"],
}

ALERT_SPECS = {
    "trunk_tilt": {"text": "Keep your back straight", "severity": "warn", "kp": [5, 6, 11, 12]},
    "body_line": {"text": "Maintain straight alignment", "severity": "warn", "kp": [5, 6, 11, 12, 15, 16]},
    "elbow_symmetry": {"text": "Keep both elbows even", "severity": "info", "kp": [7, 8, 9, 10]},
    "knee_symmetry": {"text": "Keep both knees aligned", "severity": "info", "kp": [13, 14, 15, 16]},
}

SIGNAL_TO_CHECK = {
    "trunk_tilt": "trunk_tilt",
    "body_line": "body_line",
    "asym_elbow": "elbow_symmetry",
    "asym_knee": "knee_symmetry",
}


class LiveFormScorer:
    """Simplified live form scorer with reliable rep counting."""

    def __init__(self, art: dict, exercise: str = "auto", view: str = "side"):
        self.art = art
        self.exercise = exercise
        self.view = view
        self.exercise_locked = exercise != "auto"
        
        # Frame buffer: (t, kp_pixels[17,3])
        self.buffer = deque(maxlen=int(20 * 15))  # ~20s at 15fps
        
        # FPS measurement
        self.recent_intervals = deque(maxlen=30)
        self.last_t = None
        
        # Person tracking
        self.prev_center = None
        
        # Completed reps, each: {"start_time", "end_time", "peak_time", "rep"}
        # end_time is the absolute time of the rep's end peak (used for dedupe)
        self.completed_reps: List[dict] = []
        self.last_rep_peak_time = None
        self.total_reps = 0
        self.last_rep_check = 0.0
        self._classifier_bundle = None

        # Background scoring (coach.analyze takes ~300 ms on CPU)
        self._state_lock = threading.Lock()
        self._score_thread: Optional[threading.Thread] = None
        self._generation = 0
        
        # Latest scores
        self.last_form_result = None
        self.last_rep_info = None
        self.last_analysis_time = 0.0
        self.last_corrections = []
        self.last_voice = ""
        self.last_rep_highlight_kp = []
        
        # Instant checker (created when exercise locked)
        self.instant_checker = None
        if self.exercise_locked:
            self.instant_checker = InstantChecker(art, exercise)
        
        # Classifier state
        self.classifier_predictions = deque(maxlen=2)
        
    def reset(self):
        """Clear buffer and state."""
        self.buffer.clear()
        self.recent_intervals.clear()
        self.last_t = None
        self.prev_center = None
        self.completed_reps = []
        self.last_rep_peak_time = None
        self.total_reps = 0
        self.last_rep_check = 0.0
        self._generation += 1  # invalidate any in-flight scoring thread
        self.last_form_result = None
        self.last_rep_info = None
        self.last_corrections = []
        self.last_voice = ""
        self.last_rep_highlight_kp = []
        if self.instant_checker:
            self.instant_checker = InstantChecker(self.art, self.exercise)
    
    def configure(self, exercise: str, view: str):
        """Update exercise and view."""
        if exercise != "auto":
            if not self.exercise_locked or exercise != self.exercise:
                self.exercise = exercise
                self.exercise_locked = True
                self.instant_checker = InstantChecker(self.art, exercise)
                self.reset()
        self.view = view
    
    def _measure_fps(self, t: float) -> float:
        """Estimate effective fps from frame intervals."""
        if self.last_t is not None:
            dt = t - self.last_t
            if 0.001 < dt < 2.0:
                self.recent_intervals.append(dt)
        self.last_t = t
        
        if len(self.recent_intervals) < 5:
            return 15.0
        
        median_dt = float(np.median(self.recent_intervals))
        fps = 1.0 / median_dt if median_dt > 0 else 15.0
        return np.clip(fps, 5.0, 15.0)
    
    def _resample_window(self, fps: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Resample buffer to uniform grid.
        
        Returns:
            (kp_uniform, t_grid) or None
        """
        if len(self.buffer) < 5:
            return None
        
        times = np.array([t for t, _ in self.buffer])
        kps = np.array([kp for _, kp in self.buffer])
        
        # Check for gaps >1s
        gaps = np.diff(times)
        if len(gaps) > 0 and gaps.max() > 1.0:
            split_idx = len(gaps) - 1 - np.where(gaps[::-1] > 1.0)[0][0]
            times = times[split_idx + 1:]
            kps = kps[split_idx + 1:]
        
        if len(times) < 5:
            return None
        
        duration = times[-1] - times[0]
        if duration < 0.5:
            return None
        
        n_samples = max(3, int(duration * fps))
        t_grid = np.linspace(times[0], times[-1], n_samples)
        
        kp_uniform = np.zeros((n_samples, 17, 3), dtype=np.float32)
        for j in range(17):
            for c in range(3):
                kp_uniform[:, j, c] = np.interp(t_grid, times, kps[:, j, c])
        
        return kp_uniform, t_grid
    
    def _try_classify(self, kp_window: np.ndarray, fps: float):
        """Attempt to classify exercise if in auto mode."""
        if self.exercise_locked or len(kp_window) < 30:
            return
        
        try:
            import exercise_classifier
            import joblib
            import warnings
            
            features = exercise_classifier.exercise_features(kp_window, fps)
            
            if self._classifier_bundle is None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._classifier_bundle = joblib.load("models/exercise_classifier.joblib")
            ex_bundle = self._classifier_bundle
            
            row = pd.DataFrame([features]).reindex(columns=ex_bundle["columns"], fill_value=0.0)
            proba = ex_bundle["model"].predict_proba(row)[0]
            pred_label = ex_bundle["model"].classes_[proba.argmax()]
            pred_conf = proba.max()
            
            if pred_conf >= 0.6:
                self.classifier_predictions.append(pred_label)
                
                if len(self.classifier_predictions) == 2 and \
                   self.classifier_predictions[0] == self.classifier_predictions[1]:
                    self.exercise = pred_label
                    self.exercise_locked = True
                    self.instant_checker = InstantChecker(self.art, self.exercise)
                    logger.info("Exercise locked to %s", pred_label)
        except Exception as e:
            logger.warning("classification error: %s", e)
    
    def _detect_new_reps(self, kp_window: np.ndarray, fps: float,
                         window_times: np.ndarray) -> List[dict]:
        """Detect reps whose end peak is at least REP_COMPLETE_MARGIN behind the buffer end.

        coach.segment_reps() returns a single placeholder rep spanning the whole
        window when fewer than 2 peaks exist.  That placeholder must be ignored:
        its ``end`` is always the last frame, so it never completes and would
        otherwise hide every real rep.

        Returns a list of NEWLY completed reps (absolute times + rep details).
        """
        if not self.exercise_locked or len(kp_window) < 15:
            return []

        try:
            S, _ = coach.compute_signals(kp_window)
            primary_signal = self.art["primary"].get(self.exercise)
            if primary_signal not in S:
                logger.warning("No primary signal '%s' for %s", primary_signal, self.exercise)
                return []

            reps = coach.segment_reps(S[primary_signal], fps)
            n = len(kp_window)

            # Placeholder when there are fewer than 2 peaks
            if len(reps) == 1 and reps[0]["start"] == 0 and reps[0]["end"] == n - 1:
                logger.debug("segment_reps placeholder (needs >=2 peaks), ignoring")
                return []

            current_time = float(window_times[-1])
            new_reps: List[dict] = []

            for rep in reps:
                end_idx = int(rep["end"])
                if end_idx <= 0 or end_idx >= n:
                    continue
                end_time = float(window_times[end_idx])
                since = current_time - end_time

                if since < REP_COMPLETE_MARGIN:
                    logger.debug("rep not complete yet: peak %.2fs ago (need %.1fs)",
                                 since, REP_COMPLETE_MARGIN)
                    continue

                # Dedupe against any rep we already recorded near this end peak
                if self.last_rep_peak_time is not None and end_time <= self.last_rep_peak_time + 0.2:
                    continue

                info = {
                    "start_time": float(window_times[int(rep["start"])]),
                    "end_time": end_time,
                    "peak_time": end_time,
                    "rep": rep,
                }
                self.last_rep_peak_time = end_time
                new_reps.append(info)

            if new_reps:
                logger.info("completed rep(s): +%d (total %d)",
                            len(new_reps), self.total_reps + len(new_reps))
            return new_reps

        except Exception as e:
            logger.error("rep detection error: %s", e, exc_info=True)
            return []

    def _score_recent_reps(self, kp_window: np.ndarray, fps: float,
                           window_times: np.ndarray):
        """Launch background scoring of the last SCORE_LAST_N_REPS completed reps.

        coach.analyze() takes ~300 ms on CPU, so it must never run on the frame
        path.  If a scoring pass is already running we simply skip this trigger;
        the next completed rep will fire again.
        """
        if len(self.completed_reps) < 2:
            logger.debug("need >=2 completed reps to score (have %d)", len(self.completed_reps))
            return

        if self._score_thread is not None and self._score_thread.is_alive():
            logger.debug("scoring already in progress, skipping trigger")
            return

        selected = self.completed_reps[-SCORE_LAST_N_REPS:]
        t0_abs = selected[0]["start_time"]
        t1_abs = selected[-1]["end_time"] + SCORE_TAIL_MARGIN

        i0 = int(np.searchsorted(window_times, t0_abs, side="left"))
        i1 = int(np.searchsorted(window_times, t1_abs, side="right"))
        i0 = max(0, min(i0, len(kp_window) - 1))
        i1 = max(i0 + 1, min(i1, len(kp_window)))

        window = np.array(kp_window[i0:i1], copy=True)
        if len(window) < 15:
            logger.debug("scoring window too short (%d frames), skipping", len(window))
            return

        logger.info("scoring %d rep(s) over %d frames (%.2fs) in background",
                    len(selected), len(window), len(window) / max(fps, 1e-6))

        self._score_thread = threading.Thread(
            target=self._score_worker,
            args=(window, float(fps), len(selected), self.exercise, self.view,
                  self._generation, self.total_reps),
            daemon=True,
            name="form-scorer",
        )
        self._score_thread.start()

    def _score_worker(self, window: np.ndarray, fps: float, n_reps: int,
                      exercise: str, view: str, generation: int, rep_number: int):
        """Run coach.analyze off the frame path and publish the result."""
        t_start = time.time()
        try:
            result, _S, _reps = coach.analyze(window, fps, self.art, exercise, view)
        except SystemExit:
            logger.warning("coach.analyze() exited (too few frames / sklearn issue)")
            return
        except Exception as e:
            logger.error("coach.analyze() failed: %s", e, exc_info=True)
            return

        dt = time.time() - t_start
        label = self._score_to_label(result["score"])
        form = {
            "score": result["score"],
            "label": label,
            "p_good": result["p_good"],
            "rom_score": result["rom_score"],
            "reps_scored": n_reps,
        }
        corrections = list(result["feedback"])[:2]
        voice = result["voice_feedback"]
        rep_kp = self._map_issues_to_kp(
            result["issues"], result["pose_quality"]["near_side"]
        )
        last_rep = None
        if result.get("reps"):
            last = result["reps"][-1]
            last_rep = {
                "rep": rep_number,
                "rom_deg": last["rom_deg"],
                "seconds": last["seconds"],
                "quality": label,
            }

        with self._state_lock:
            if generation != self._generation:
                logger.info("discarding stale score (reset happened)")
                return
            self.last_form_result = form
            self.last_corrections = corrections
            self.last_voice = voice
            self.last_rep_highlight_kp = rep_kp
            if last_rep is not None:
                self.last_rep_info = last_rep
            self.last_analysis_time = time.time()

        logger.info("form score %.1f (%s) in %.0f ms", result["score"], label, dt * 1000)
    
    def _score_to_label(self, score: float) -> str:
        if score >= SCORE_GOOD:
            return "good"
        elif score >= SCORE_NEEDS_WORK:
            return "needs_work"
        else:
            return "bad"
    
    def _map_issues_to_kp(self, issues: List[str], near_side: str) -> List[int]:
        """Map issue feature names to COCO keypoint indices."""
        kp_indices = set()
        for issue in issues:
            parts = coach.BODY_PART_ISSUES.get(issue, [])
            for part in parts:
                idx = coach.get_body_part_indices(part, near_side)
                if idx is not None:
                    kp_indices.add(idx)
        return sorted(kp_indices)
    
    def process_frame(self, kp_pixels: np.ndarray, t_receive: float) -> bool:
        """Add frame to buffer."""
        if kp_pixels is None or len(kp_pixels) != 17:
            return False
        self.buffer.append((t_receive, kp_pixels))
        return True
    
    def get_state(self, now: float) -> Dict[str, Any]:
        """Get current analysis state."""
        fps = self._measure_fps(now)

        # No person for more than 1 s -> start a fresh window
        if self.buffer and (now - self.buffer[-1][0]) > 1.0:
            logger.info("no person for >1s, starting a new window")
            self.buffer.clear()
            self.completed_reps.clear()
            self.last_rep_peak_time = None

        window_result = self._resample_window(fps)
        
        kp_window = None
        window_times = None
        if window_result is not None:
            kp_window, window_times = window_result
        
        # Try classification
        if kp_window is not None:
            self._try_classify(kp_window, fps)
        
        # Count new reps (throttled to ~0.4 s, per spec)
        if kp_window is not None and self.exercise_locked and window_times is not None:
            if now - self.last_rep_check >= REP_CHECK_INTERVAL:
                self.last_rep_check = now
                new_reps = self._detect_new_reps(kp_window, fps, window_times)
                if new_reps:
                    self.total_reps += len(new_reps)
                    self.completed_reps.extend(new_reps)
                    # Keep only what we could ever need
                    self.completed_reps = self.completed_reps[-(SCORE_LAST_N_REPS + 2):]
                    self._score_recent_reps(kp_window, fps, window_times)
        
        # Instant posture check
        live_alerts = []
        live_ok = True
        if kp_window is not None and self.instant_checker:
            live_alerts, live_ok = self.instant_checker.check(kp_window, fps, now)
        
        # Build highlight_kp
        highlight_kp = []
        for alert in live_alerts:
            highlight_kp.extend(alert["kp"])
        highlight_kp = sorted(set(highlight_kp))
        
        # Feedback
        feedback = "Keep going!"
        if live_alerts:
            feedback = live_alerts[0]["text"]
        elif self.last_corrections and (now - self.last_analysis_time) < 3.0:
            feedback = self.last_corrections[0]
        
        return {
            "exercise": self.exercise,
            "exercise_locked": self.exercise_locked,
            "view": self.view,
            "reps": self.total_reps,
            "form": self.last_form_result,
            "last_rep": self.last_rep_info,
            "corrections": self.last_corrections if (now - self.last_analysis_time) < 3.0 else [],
            "voice": self.last_voice if (now - self.last_analysis_time) < 3.0 else "",
            "feedback": feedback,
            "live_alerts": live_alerts,
            "live_ok": live_ok,
            "highlight_kp": highlight_kp,
            "rep_highlight_kp": self.last_rep_highlight_kp,
            "fps": round(fps, 1),
        }


class EMA:
    """Exponential moving average."""
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.value = None

    def update(self, x):
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1 - self.alpha) * self.value
        return self.value


class InstantChecker:
    """Per-frame posture checks."""

    def __init__(self, art: dict, exercise: str):
        self.art = art
        self.exercise = exercise
        self.ref_ex = art["ref"].get(exercise, {})
        self.ema = {}
        self.alerts = {}
        for check in INSTANT_CHECKS.get(exercise, []):
            self.alerts[check] = {"bad_since": None, "ok_since": None, "raised": False}

    def check(self, kp_window: np.ndarray, fps: float, now: float) -> Tuple[List[Dict], bool]:
        """Check posture on recent frames."""
        if len(kp_window) < 5:
            return [], True

        n_frames = min(len(kp_window), int(fps) + 1)
        recent = kp_window[-n_frames:]

        try:
            S, meta = coach.compute_signals(recent)
        except:
            return [], True

        active = []
        for check_id in INSTANT_CHECKS.get(self.exercise, []):
            signal_name = None
            for sig, chk in SIGNAL_TO_CHECK.items():
                if chk == check_id:
                    signal_name = sig
                    break
            
            if signal_name is None or signal_name not in S:
                continue

            sig_val = S[signal_name][-1] if len(S[signal_name]) > 0 else 0.0
            if signal_name not in self.ema:
                self.ema[signal_name] = EMA(alpha=SMOOTH_ALPHA)
            smoothed = self.ema[signal_name].update(sig_val)

            is_bad = self._is_out_of_range(signal_name, smoothed)

            state = self.alerts[check_id]

            if is_bad:
                state["ok_since"] = None
                if state["bad_since"] is None:
                    state["bad_since"] = now
                if not state["raised"] and (now - state["bad_since"]) >= ALERT_RAISE_DURATION:
                    state["raised"] = True
                    logger.debug("%s raised after %.2fs", check_id,
                                 now - state["bad_since"])
            else:
                state["bad_since"] = None
                if state["raised"]:
                    if state["ok_since"] is None:
                        state["ok_since"] = now
                    if (now - state["ok_since"]) >= ALERT_CLEAR_DURATION:
                        state["raised"] = False
                        state["ok_since"] = None
                        logger.debug("%s cleared after %.2fs", check_id,
                                     ALERT_CLEAR_DURATION)
                else:
                    state["ok_since"] = None

            if state["raised"]:
                spec = ALERT_SPECS[check_id]
                active.append({
                    "id": check_id,
                    "text": spec["text"],
                    "severity": spec["severity"],
                    "kp": spec["kp"],
                })

        return active, len(active) == 0

    def _is_out_of_range(self, signal_name: str, value: float) -> bool:
        """Check if value is outside acceptable range."""
        mean_key = f"{signal_name}_mean"
        p5_key = f"{signal_name}_p5"
        p95_key = f"{signal_name}_p95"

        ref_mean = self.ref_ex.get(mean_key)
        ref_p5 = self.ref_ex.get(p5_key)
        ref_p95 = self.ref_ex.get(p95_key)

        # Handle tuples from artifacts
        if isinstance(ref_mean, (list, tuple)):
            ref_mean = ref_mean[0] if len(ref_mean) > 0 else None
        if isinstance(ref_p5, (list, tuple)):
            ref_p5 = ref_p5[0] if len(ref_p5) > 0 else None
        if isinstance(ref_p95, (list, tuple)):
            ref_p95 = ref_p95[0] if len(ref_p95) > 0 else None

        if ref_mean is None:
            return False

        if ref_p5 is not None and ref_p95 is not None:
            mad = (ref_p95 - ref_p5) / 3.29
        else:
            mad = 0.0

        if mad < 1e-3:
            return False

        lower = ref_mean - ALERT_K * mad
        upper = ref_mean + ALERT_K * mad

        return value < lower or value > upper
