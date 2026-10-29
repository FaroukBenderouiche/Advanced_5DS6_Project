#!/usr/bin/env python3
"""
PySide6 AI Gym Coach dashboard.

Keeps the existing coach.py ML pipeline intact:
  load_artifacts -> extract_keypoints/cache -> compute_signals -> analyze
Pose extraction and analysis run in a QThread so the UI remains responsive.

Run:
  python pyside_dashboard.py path/to/video.mp4 --exercise squat --view side
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QSlider,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFrame, QProgressBar,
    QComboBox, QFileDialog, QMessageBox, QSplitter
)

from coach import (
    load_artifacts, extract_keypoints, compute_signals,
    analyze, FRAME_STRIDE, DEFAULT_WEIGHTS
)

APP_STYLE = """
QMainWindow, QWidget { background: #071321; color: #e7f1ff; font-family: Segoe UI; font-size: 10pt; }
QFrame#Card { background: #0d2033; border: 1px solid #183852; border-radius: 14px; }
QLabel#Muted { color: #91aac3; }
QLabel#Metric { color: #f4f8ff; font-size: 22pt; font-weight: 700; }
QLabel#Heading { color: #eaf4ff; font-size: 12pt; font-weight: 700; }
QPushButton { background: #173653; border: 1px solid #245174; border-radius: 8px; padding: 9px 15px; font-weight: 600; }
QPushButton:hover { background: #205078; }
QPushButton#Primary { background: #1686f8; border: 0; color: white; }
QPushButton#Primary:hover { background: #3699ff; }
QSlider::groove:horizontal { height: 6px; background: #203a52; border-radius: 3px; }
QSlider::handle:horizontal { width: 14px; margin: -5px 0; border-radius: 7px; background: #45b8ff; }
QProgressBar { background: #203a52; border: 0; border-radius: 5px; height: 8px; text-align: center; }
QProgressBar::chunk { background: #16d6a0; border-radius: 5px; }
QComboBox { background: #132b41; border: 1px solid #244862; border-radius: 7px; padding: 6px; }
"""

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)
]


class AnalysisWorker(QThread):
    progress = Signal(str)
    completed = Signal(object, object, object, float, str)
    failed = Signal(str)

    def __init__(self, video_path, exercise, view, artifacts_path, weights):
        super().__init__()
        self.video_path = str(video_path)
        self.exercise = exercise
        self.view = view
        self.artifacts_path = str(artifacts_path)
        self.weights = str(weights)

    def run(self):
        try:
            video = Path(self.video_path)
            root = Path(__file__).resolve().parent
            results_dir = root / "results"
            results_dir.mkdir(exist_ok=True)
            cache = results_dir / f"{video.stem}.kp_{Path(self.weights).stem}.npz"

            self.progress.emit("Loading form model…")
            art = load_artifacts(self.artifacts_path)
            allowed = sorted(art["primary"].keys())
            if self.exercise not in allowed:
                raise ValueError(f"Unknown exercise '{self.exercise}'. Model supports: {', '.join(allowed)}")

            if cache.exists():
                self.progress.emit("Loading cached pose keypoints…")
                with np.load(cache) as z:
                    kp = z["kp"]
                    eff_fps = float(z["fps"])
            else:
                self.progress.emit("Detecting body pose (first run can take a while)…")
                kp, eff_fps, _ = extract_keypoints(
                    self.video_path, self.weights, FRAME_STRIDE
                )
                np.savez_compressed(cache, kp=kp, fps=eff_fps)

            self.progress.emit("Calculating angles and form score…")
            signals, _ = compute_signals(kp)
            result, _, reps = analyze(kp, eff_fps, art, self.exercise, self.view)
            self.completed.emit(art, result, (kp, signals, reps), eff_fps, str(cache))
        except Exception as exc:
            self.failed.emit(f"{exc}")


class GymCoachWindow(QMainWindow):
    def __init__(self, video_path, exercise, view, artifacts_path, weights):
        super().__init__()
        self.setWindowTitle("AI Gym Coach")
        self.resize(1440, 900)
        self.setMinimumSize(1000, 680)
        self.video_path = str(video_path)
        self.exercise = exercise
        self.view = view
        self.artifacts_path = artifacts_path
        self.weights = weights
        self.cap = None
        self.total_frames = 0
        self.video_fps = 30.0
        self.frame_index = 0
        self.is_playing = False
        self.seeking = False
        self.analysis_ready = False
        self.art = self.result = self.kp = self.signals = self.reps = None
        self.worker = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 16, 20, 18)
        root.setSpacing(14)

        header = QHBoxLayout()
        brand = QLabel("✦  AI GYM COACH")
        brand.setFont(QFont("Segoe UI", 19, QFont.Bold))
        brand.setStyleSheet("color:#5bbcff;")
        header.addWidget(brand)
        subtitle = QLabel("  /  FORM ANALYSIS")
        subtitle.setObjectName("Muted")
        header.addWidget(subtitle)
        header.addStretch()
        self.status = QLabel("Preparing analysis…")
        self.status.setObjectName("Muted")
        header.addWidget(self.status)
        root.addLayout(header)

        top = QHBoxLayout()
        self.exercise_label = self.info_card("EXERCISE", self.exercise.replace("_", " ").title())
        self.view_label = self.info_card("CAMERA VIEW", self.view.title())
        self.video_name_label = self.info_card("VIDEO", Path(self.video_path).name)
        top.addWidget(self.exercise_label, 1)
        top.addWidget(self.view_label, 1)
        top.addWidget(self.video_name_label, 2)
        root.addLayout(top)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        video_card = self.card()
        video_layout = QVBoxLayout(video_card)
        video_layout.setContentsMargins(10, 10, 10, 10)
        self.video_view = QLabel("Preparing your analysis…\n\nPose extraction may take time on the first run.")
        self.video_view.setAlignment(Qt.AlignCenter)
        self.video_view.setMinimumSize(520, 320)
        self.video_view.setStyleSheet("background:#030a11; border-radius:10px; color:#91aac3;")
        video_layout.addWidget(self.video_view, 1)
        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setObjectName("Muted")
        video_layout.addWidget(self.time_label)
        self.seek = QSlider(Qt.Horizontal)
        self.seek.setRange(0, 0)
        self.seek.sliderPressed.connect(self.begin_seek)
        self.seek.sliderReleased.connect(self.end_seek)
        self.seek.valueChanged.connect(self.seek_changed)
        video_layout.addWidget(self.seek)
        controls = QHBoxLayout()
        self.play_button = QPushButton("▶  Play")
        self.play_button.setObjectName("Primary")
        self.play_button.clicked.connect(self.toggle_play)
        controls.addWidget(self.play_button)
        self.reset_button = QPushButton("↺  Restart")
        self.reset_button.clicked.connect(self.restart)
        controls.addWidget(self.reset_button)
        controls.addStretch()
        controls.addWidget(QLabel("Speed"))
        self.speed = QComboBox()
        self.speed.addItems(["0.5×", "0.75×", "1.0×", "1.25×", "1.5×"])
        self.speed.setCurrentText("1.0×")
        self.speed.currentTextChanged.connect(self.update_timer_interval)
        controls.addWidget(self.speed)
        video_layout.addLayout(controls)
        left_layout.addWidget(video_card, 1)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)
        right_layout.setSpacing(12)

        metrics = QGridLayout()
        self.score_value = self.metric_card(metrics, 0, 0, "FORM SCORE", "—", "score")
        self.reps_value = self.metric_card(metrics, 0, 1, "REPETITIONS", "—", "reps")
        self.angle_value = self.metric_card(metrics, 1, 0, "PRIMARY ANGLE", "—", "angle")
        self.conf_value = self.metric_card(metrics, 1, 1, "MODEL P(GOOD)", "—", "confidence")
        right_layout.addLayout(metrics)

        angles_card = self.card()
        angles_layout = QVBoxLayout(angles_card)
        angles_layout.addWidget(self.heading("JOINT ANGLES"))
        self.angle_labels = {}
        angle_row = QGridLayout()
        for i, name in enumerate(["elbow", "shoulder", "hip", "knee", "trunk_tilt"]):
            label = QLabel("—")
            label.setObjectName("Metric")
            label.setStyleSheet("font-size:16pt; color:#57c3ff;")
            self.angle_labels[name] = label
            col = i % 3
            row = i // 3
            cell = QVBoxLayout()
            title = QLabel(name.replace("_", " ").title())
            title.setObjectName("Muted")
            cell.addWidget(title)
            cell.addWidget(label)
            angle_row.addLayout(cell, row, col)
        angles_layout.addLayout(angle_row)
        right_layout.addWidget(angles_card)

        chart_card = self.card()
        chart_layout = QVBoxLayout(chart_card)
        chart_layout.addWidget(self.heading("MOVEMENT SIGNAL"))
        self.chart = SignalPlot()
        chart_layout.addWidget(self.chart, 1)
        right_layout.addWidget(chart_card, 1)

        feedback_card = self.card()
        feedback_layout = QVBoxLayout(feedback_card)
        feedback_layout.addWidget(self.heading("COACH FEEDBACK"))
        self.feedback = QLabel("Feedback will appear after analysis.")
        self.feedback.setWordWrap(True)
        self.feedback.setStyleSheet("color:#c7d9eb; line-height:150%;")
        feedback_layout.addWidget(self.feedback)
        right_layout.addWidget(feedback_card)

        splitter.addWidget(right)
        splitter.setSizes([780, 540])

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance_frame)
        self.start_analysis()

    def card(self):
        frame = QFrame()
        frame.setObjectName("Card")
        return frame

    def heading(self, text):
        label = QLabel(text)
        label.setObjectName("Heading")
        return label

    def info_card(self, title, value):
        card = self.card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 9, 14, 9)
        title_label = QLabel(title)
        title_label.setObjectName("Muted")
        value_label = QLabel(value)
        value_label.setStyleSheet("font-weight:600; font-size:11pt;")
        value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(title_label)
        layout.addWidget(value_label)
        return card

    def metric_card(self, grid, row, col, title, value, key):
        card = self.card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        title_label = QLabel(title)
        title_label.setObjectName("Muted")
        value_label = QLabel(value)
        value_label.setObjectName("Metric")
        layout.addWidget(title_label)
        layout.addWidget(value_label)
        grid.addWidget(card, row, col)
        setattr(self, f"{key}_value", value_label)
        return value_label

    def start_analysis(self):
        self.worker = AnalysisWorker(
            self.video_path, self.exercise, self.view, self.artifacts_path, self.weights
        )
        self.worker.progress.connect(self.status.setText)
        self.worker.completed.connect(self.analysis_complete)
        self.worker.failed.connect(self.analysis_failed)
        self.worker.start()

    def analysis_complete(self, art, result, payload, eff_fps, cache_path):
        self.art = art
        self.result = result
        self.kp, self.signals, self.reps = payload
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            self.analysis_failed(f"Could not open video: {self.video_path}")
            return
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.seek.setRange(0, max(0, self.total_frames - 1))
        self.score_value.setText(f"{result['score']:.0f}/100")
        self.reps_value.setText(str(result["n_reps"]))
        self.conf_value.setText(f"{result.get('p_good', 0):.0%}")
        primary = art["primary"][self.exercise]
        self.chart.set_series(self.signals.get(primary, np.array([])), eff_fps, primary)
        feedback = result.get("feedback", ["No feedback was generated."])
        self.feedback.setText("\n".join(f"•  {line}" for line in feedback[:4]))
        self.status.setText(f"Analysis ready  ·  cached pose data available")
        self.analysis_ready = True
        self.show_frame(0)

    def analysis_failed(self, message):
        self.status.setText("Analysis failed")
        QMessageBox.critical(self, "AI Gym Coach", message)
        self.video_view.setText("Analysis failed. Check the video, model artifacts, and console output.")

    def current_speed(self):
        return float(self.speed.currentText().replace("×", ""))

    def update_timer_interval(self):
        if self.is_playing:
            self.timer.start(max(1, int(1000 / (self.video_fps * self.current_speed()))))

    def toggle_play(self):
        if not self.analysis_ready:
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_button.setText("Ⅱ  Pause")
            self.timer.start(max(1, int(1000 / (self.video_fps * self.current_speed()))))
        else:
            self.play_button.setText("▶  Play")
            self.timer.stop()

    def restart(self):
        self.timer.stop()
        self.is_playing = False
        self.play_button.setText("▶  Play")
        self.show_frame(0)

    def begin_seek(self):
        self.seeking = True

    def end_seek(self):
        self.seeking = False
        self.show_frame(self.seek.value())

    def seek_changed(self, value):
        if not self.seeking and self.analysis_ready:
            self.show_frame(value)

    def advance_frame(self):
        next_index = self.frame_index + 1
        if next_index >= self.total_frames:
            self.timer.stop()
            self.is_playing = False
            self.play_button.setText("▶  Play")
            return
        self.show_frame(next_index)

    def show_frame(self, frame_number):
        frame_number = max(
        0, min(int(frame_number), max(0, self.total_frames - 1))
        )

        # Seek only when jumping, not during normal sequential playback.
        expected_next = getattr(self, "_decoder_next_frame", None)

        if expected_next != frame_number:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        ok, frame = self.cap.read()
        if not ok:
            return

        self.frame_index = frame_number
        self._decoder_next_frame = frame_number + 1
        if self.kp is not None and len(self.kp):
            # coach.extract_keypoints samples every FRAME_STRIDE frames.
            kp_index = min(frame_number // FRAME_STRIDE, len(self.kp) - 1)
            self.draw_skeleton(frame, self.kp[kp_index])
            self.draw_overlay(frame, kp_index)
        h, w = frame.shape[:2]
        target_w = max(320, self.video_view.width())
        target_h = max(220, self.video_view.height())
        scale = min(target_w / w, target_h / h)
        resized = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        self.video_view.setPixmap(QPixmap.fromImage(qimg))
        if not self.seeking:
            self.seek.blockSignals(True)
            self.seek.setValue(frame_number)
            self.seek.blockSignals(False)
        self.time_label.setText(f"{self.format_time(frame_number / self.video_fps)} / {self.format_time(self.total_frames / self.video_fps)}")
        self.update_metrics(frame_number)

    def draw_skeleton(self, frame, keypoints):
        for a, b in SKELETON:
            if keypoints[a, 2] > 0.3 and keypoints[b, 2] > 0.3:
                p1 = tuple(np.round(keypoints[a, :2]).astype(int))
                p2 = tuple(np.round(keypoints[b, :2]).astype(int))
                cv2.line(frame, p1, p2, (255, 190, 45), 2, cv2.LINE_AA)
        for x, y, conf in keypoints:
            if conf > 0.3:
                cv2.circle(frame, (int(x), int(y)), 4, (60, 220, 160), -1, cv2.LINE_AA)

    def draw_overlay(self, frame, kp_index):
        primary = self.art["primary"][self.exercise]
        angle = self.signals.get(primary, [])
        angle_text = f"{primary}: {angle[kp_index]:.0f}°" if kp_index < len(angle) and np.isfinite(angle[kp_index]) else f"{primary}: —"
        cv2.rectangle(frame, (12, 12), (frame.shape[1] - 12, 58), (7, 19, 33), -1)
        cv2.putText(frame, f"FORM {self.result['score']:.0f}/100    {angle_text}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 245, 255), 2, cv2.LINE_AA)

    def update_metrics(self, frame_number):
        kp_index = min(frame_number // FRAME_STRIDE, len(self.kp) - 1)
        primary = self.art["primary"][self.exercise]
        signal = self.signals.get(primary, [])
        if kp_index < len(signal) and np.isfinite(signal[kp_index]):
            self.angle_value.setText(f"{signal[kp_index]:.0f}°")
        for name, label in self.angle_labels.items():
            vals = self.signals.get(name, [])
            if kp_index < len(vals) and np.isfinite(vals[kp_index]):
                label.setText(f"{vals[kp_index]:.0f}°")
            else:
                label.setText("—")

    @staticmethod
    def format_time(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def closeEvent(self, event):
        self.timer.stop()
        if self.worker and self.worker.isRunning():
            self.worker.wait(1500)
        if self.cap:
            self.cap.release()
        event.accept()


class SignalPlot(QWidget):
    """Lightweight QPainter line plot; avoids expensive Matplotlib redraws during playback."""
    def __init__(self):
        super().__init__()
        self.values = np.array([])
        self.fps = 30.0
        self.name = "Movement"
        self.setMinimumHeight(130)

    def set_series(self, values, fps, name):
        self.values = np.asarray(values, dtype=float)
        self.fps = max(float(fps), 1.0)
        self.name = name
        self.update()

    def paintEvent(self, event):
        from PySide6.QtGui import QPainter, QPen, QColor
        from PySide6.QtCore import QPointF
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(38, 12, -12, -26)
        painter.setPen(QColor("#91aac3"))
        painter.drawText(4, 18, self.name)
        painter.setPen(QPen(QColor("#24435c"), 1))
        for i in range(4):
            y = rect.top() + i * rect.height() / 3
            painter.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))
        finite = self.values[np.isfinite(self.values)] if self.values.size else np.array([])
        if finite.size < 2 or rect.width() < 2 or rect.height() < 2:
            painter.setPen(QColor("#91aac3"))
            painter.drawText(rect, Qt.AlignCenter, "Movement signal will appear here")
            painter.end()
            return
        lo, hi = float(np.percentile(finite, 2)), float(np.percentile(finite, 98))
        if hi - lo < 1e-6:
            hi = lo + 1
        # Downsample only for drawing; the analysis data remains unchanged.
        indices = np.linspace(0, len(self.values) - 1, min(len(self.values), max(2, int(rect.width())))).astype(int)
        points = []
        for idx in indices:
            v = self.values[idx]
            if not np.isfinite(v):
                continue
            x = rect.left() + idx / max(1, len(self.values) - 1) * rect.width()
            y = rect.bottom() - (v - lo) / (hi - lo) * rect.height()
            points.append(QPointF(x, y))
        painter.setPen(QPen(QColor("#35b8ff"), 2))
        for a, b in zip(points, points[1:]):
            painter.drawLine(a, b)
        painter.setPen(QColor("#91aac3"))
        painter.drawText(4, self.height() - 5, f"{lo:.0f}°")
        painter.drawText(4, rect.bottom(), f"{hi:.0f}°")
        painter.drawText(rect.left(), self.height() - 5, "0 s")
        painter.drawText(rect.right() - 55, self.height() - 5, f"{len(self.values)/self.fps:.1f} s")
        painter.end()


def main():
    parser = argparse.ArgumentParser(description="PySide6 AI Gym Coach dashboard")
    parser.add_argument("video", help="Input video file")
    parser.add_argument("--exercise", required=True, help="Exercise name used by the trained form model")
    parser.add_argument("--view", default="side", choices=["front", "side", "diagonal", "unknown"])
    parser.add_argument("--artifacts", default="artifacts/form_model.joblib")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    video = Path(args.video)
    if not video.exists():
        parser.error(f"Video file not found: {video}")

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)
    window = GymCoachWindow(video, args.exercise, args.view, args.artifacts, args.weights)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
