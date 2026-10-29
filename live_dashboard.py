#!/usr/bin/env python3
"""
Real-time AI Gym Coach Dashboard with Live Video Display
Shows video playback with synchronized graphs and metrics

Usage:
    python live_dashboard.py squat_1human.mp4 --exercise squat --view side
    python live_dashboard.py pushup.mp4 --exercise push_up --view side
"""

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
import threading
import queue
from collections import deque

try:
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import matplotlib.animation as animation
    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False
    print("matplotlib required. Install: pip install matplotlib")

try:
    import tkinter as tk
    from tkinter import ttk
    HAVE_TK = True
except ImportError:
    HAVE_TK = False
    print("tkinter required (usually comes with Python)")

from coach import (
    load_artifacts, extract_keypoints, compute_signals, 
    segment_reps, analyze, FRAME_STRIDE, DEFAULT_WEIGHTS
)


class LiveDashboard:
    """Real-time dashboard showing video with live metrics and graphs."""
    
    def __init__(self, video_path, exercise, view, artifacts_path, weights):
        self.video_path = video_path
        self.exercise = exercise
        self.view = view
        self.artifacts_path = artifacts_path
        self.weights = weights
        
        # Data storage
        self.kp = None
        self.eff_fps = None
        self.signals = None
        self.reps = []
        self.result = None
        self.art = None
        
        # Video properties
        self.cap = None
        self.total_frames = 0
        self.current_frame_idx = 0
        self.fps = 30
        self.is_playing = False
        self.is_paused = False
        
        # Live data buffers
        self.live_angles = {
            'elbow': deque(maxlen=100),
            'shoulder': deque(maxlen=100),
            'hip': deque(maxlen=100),
            'knee': deque(maxlen=100),
            'trunk_tilt': deque(maxlen=100),
        }
        self.time_buffer = deque(maxlen=100)
        self.current_rep = 0
        
        # UI elements
        self.root = None
        self.video_label = None
        self.fig = None
        self.axes = {}
        self.canvas = None
        
    def initialize(self):
        """Load video and perform analysis."""
        print("\n[Dashboard] Initializing...")
        
        # Load artifacts
        print("[Dashboard] Loading form model...")
        self.art = load_artifacts(self.artifacts_path)
        
        # Create results directory
        results_dir = Path(__file__).parent / "results"
        results_dir.mkdir(exist_ok=True)
        
        # Extract keypoints - save cache in results folder
        print("[Dashboard] Extracting keypoints from video...")
        video_name = Path(self.video_path).stem
        cache = results_dir / f"{video_name}.kp_{Path(self.weights).stem}.npz"
        
        if cache.exists():
            z = np.load(cache)
            self.kp = z['kp']
            self.eff_fps = float(z['fps'])
            print(f"[Dashboard] Loaded cached keypoints: {cache.name}")
        else:
            self.kp, self.eff_fps, _ = extract_keypoints(
                self.video_path, self.weights, FRAME_STRIDE
            )
            np.savez_compressed(cache, kp=self.kp, fps=self.eff_fps)
        
        # Compute signals and analyze
        print("[Dashboard] Computing movement signals...")
        self.signals, _ = compute_signals(self.kp)
        
        print("[Dashboard] Analyzing form...")
        self.result, _, self.reps = analyze(
            self.kp, self.eff_fps, self.art, self.exercise, self.view
        )
        
        # Open video
        self.cap = cv2.VideoCapture(self.video_path)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        print(f"[Dashboard] Ready! Score: {self.result['score']:.1f}/100")
        print(f"[Dashboard] Reps detected: {self.result['n_reps']}")
        
    def create_ui(self):
        """Create the dashboard UI with Tkinter."""
        self.root = tk.Tk()
        self.root.title("🏋️ AI Gym Coach - Live Dashboard")
        self.root.geometry("1600x900")
        self.root.configure(bg='#2c3e50')
        
        # Main container
        main_frame = tk.Frame(self.root, bg='#2c3e50')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left side: Video + controls
        left_panel = tk.Frame(main_frame, bg='#34495e', relief=tk.RIDGE, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Video display
        video_frame = tk.Frame(left_panel, bg='#000000')
        video_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.video_label = tk.Label(video_frame, bg='#000000')
        self.video_label.pack()
        
        # Controls
        control_frame = tk.Frame(left_panel, bg='#34495e')
        control_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Play/Pause button
        self.play_button = tk.Button(
            control_frame, text="▶ Play", command=self.toggle_play,
            font=('Arial', 12, 'bold'), bg='#27ae60', fg='white',
            width=10, height=2
        )
        self.play_button.pack(side=tk.LEFT, padx=5)
        
        # Progress bar
        self.progress = ttk.Scale(
            control_frame, from_=0, to=self.total_frames-1,
            orient=tk.HORIZONTAL, command=self.on_progress_change
        )
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        
        # Frame counter
        self.frame_label = tk.Label(
            control_frame, text="0 / 0", font=('Arial', 10),
            bg='#34495e', fg='white'
        )
        self.frame_label.pack(side=tk.LEFT, padx=5)
        
        # Right side: Metrics and graphs
        right_panel = tk.Frame(main_frame, bg='#34495e', relief=tk.RIDGE, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Metrics panel (top)
        metrics_frame = tk.Frame(right_panel, bg='#2c3e50', relief=tk.SUNKEN, bd=2)
        metrics_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Score display
        score_color = '#27ae60' if self.result['score'] >= 70 else (
            '#f39c12' if self.result['score'] >= 50 else '#e74c3c'
        )
        
        tk.Label(
            metrics_frame, text=f"Form Score",
            font=('Arial', 14, 'bold'), bg='#2c3e50', fg='white'
        ).grid(row=0, column=0, padx=20, pady=5)
        
        tk.Label(
            metrics_frame, text=f"{self.result['score']:.1f}/100",
            font=('Arial', 32, 'bold'), bg='#2c3e50', fg=score_color
        ).grid(row=1, column=0, padx=20, pady=5)
        
        # Exercise info
        tk.Label(
            metrics_frame, text=f"Exercise",
            font=('Arial', 14, 'bold'), bg='#2c3e50', fg='white'
        ).grid(row=0, column=1, padx=20, pady=5)
        
        tk.Label(
            metrics_frame, text=f"{self.exercise.upper()}\n({self.view})",
            font=('Arial', 16), bg='#2c3e50', fg='#3498db'
        ).grid(row=1, column=1, padx=20, pady=5)
        
        # Rep counter
        tk.Label(
            metrics_frame, text=f"Reps",
            font=('Arial', 14, 'bold'), bg='#2c3e50', fg='white'
        ).grid(row=0, column=2, padx=20, pady=5)
        
        self.rep_label = tk.Label(
            metrics_frame, text=f"0 / {self.result['n_reps']}",
            font=('Arial', 32, 'bold'), bg='#2c3e50', fg='#e67e22'
        )
        self.rep_label.grid(row=1, column=2, padx=20, pady=5)
        
        # Live angle display
        angle_frame = tk.Frame(right_panel, bg='#2c3e50', relief=tk.SUNKEN, bd=2)
        angle_frame.pack(fill=tk.X, padx=10, pady=(0, 10))
        
        tk.Label(
            angle_frame, text="Live Joint Angles",
            font=('Arial', 12, 'bold'), bg='#2c3e50', fg='white'
        ).pack(pady=5)
        
        self.angle_labels = {}
        angles_grid = tk.Frame(angle_frame, bg='#2c3e50')
        angles_grid.pack(fill=tk.X, padx=10, pady=5)
        
        for i, (angle, color) in enumerate([
            ('elbow', '#3498db'), ('shoulder', '#e67e22'),
            ('hip', '#2ecc71'), ('knee', '#e74c3c'),
            ('trunk_tilt', '#9b59b6')
        ]):
            row = i // 2
            col = i % 2
            
            frame = tk.Frame(angles_grid, bg='#34495e', relief=tk.RAISED, bd=1)
            frame.grid(row=row, column=col, padx=5, pady=5, sticky='ew')
            angles_grid.columnconfigure(col, weight=1)
            
            tk.Label(
                frame, text=angle.replace('_', ' ').title(),
                font=('Arial', 10), bg='#34495e', fg='white'
            ).pack()
            
            self.angle_labels[angle] = tk.Label(
                frame, text="--°", font=('Arial', 18, 'bold'),
                bg='#34495e', fg=color
            )
            self.angle_labels[angle].pack()
        
        # Feedback panel
        feedback_frame = tk.Frame(right_panel, bg='#2c3e50', relief=tk.SUNKEN, bd=2)
        feedback_frame.pack(fill=tk.X, padx=10, pady=(0, 10))
        
        tk.Label(
            feedback_frame, text="💬 Feedback",
            font=('Arial', 12, 'bold'), bg='#2c3e50', fg='white'
        ).pack(pady=5)
        
        feedback_text = tk.Text(
            feedback_frame, height=6, font=('Arial', 10),
            bg='#34495e', fg='white', wrap=tk.WORD,
            relief=tk.FLAT, padx=10, pady=5
        )
        feedback_text.pack(fill=tk.BOTH, padx=10, pady=5)
        
        for i, fb in enumerate(self.result['feedback'][:5], 1):
            feedback_text.insert(tk.END, f"{i}. {fb}\n\n")
        feedback_text.config(state=tk.DISABLED)
        
        # Graphs panel
        graph_frame = tk.Frame(right_panel, bg='#2c3e50')
        graph_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        # Create matplotlib figure
        self.fig, self.axes = plt.subplots(2, 1, figsize=(6, 6), facecolor='#2c3e50')
        self.fig.tight_layout(pad=3)
        
        # Style the plots
        for ax in self.axes:
            ax.set_facecolor('#34495e')
            ax.tick_params(colors='white', labelsize=8)
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['left'].set_color('white')
            ax.spines['right'].set_color('white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.title.set_color('white')
        
        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initialize plots
        self.init_plots()
        
    def init_plots(self):
        """Initialize the plot axes."""
        self.axes[0].set_title('Joint Angles (Real-time)', fontsize=10, fontweight='bold')
        self.axes[0].set_xlabel('Time (s)', fontsize=9)
        self.axes[0].set_ylabel('Angle (°)', fontsize=9)
        self.axes[0].set_ylim(0, 180)
        self.axes[0].grid(True, alpha=0.3, color='white')
        
        self.axes[1].set_title('Range of Motion per Rep', fontsize=10, fontweight='bold')
        self.axes[1].set_xlabel('Rep Number', fontsize=9)
        self.axes[1].set_ylabel('ROM (°)', fontsize=9)
        self.axes[1].grid(True, alpha=0.3, color='white')
        
        # Plot ROM bars if reps available
        if self.reps:
            rep_nums = [r['rep'] for r in self.result['reps']]
            rom_vals = [r['rom_deg'] for r in self.result['reps']]
            bars = self.axes[1].bar(rep_nums, rom_vals, color='#3498db', alpha=0.7)
            
            # Highlight completed reps
            self.rom_bars = bars
        
        self.canvas.draw()
        
    def update_plots(self):
        """Update plots with current data."""
        # Clear and redraw angle timeline
        self.axes[0].clear()
        self.axes[0].set_title('Joint Angles (Real-time)', fontsize=10, fontweight='bold')
        self.axes[0].set_xlabel('Time (s)', fontsize=9)
        self.axes[0].set_ylabel('Angle (°)', fontsize=9)
        self.axes[0].set_ylim(0, 180)
        self.axes[0].grid(True, alpha=0.3, color='white')
        
        if len(self.time_buffer) > 0:
            times = list(self.time_buffer)
            colors = {
                'elbow': '#3498db', 'shoulder': '#e67e22',
                'hip': '#2ecc71', 'knee': '#e74c3c',
                'trunk_tilt': '#9b59b6'
            }
            
            for angle, color in colors.items():
                if len(self.live_angles[angle]) > 0:
                    vals = list(self.live_angles[angle])
                    self.axes[0].plot(times[-len(vals):], vals, 
                                    color=color, linewidth=2, label=angle.replace('_', ' ').title())
            
            self.axes[0].legend(loc='upper left', fontsize=7, framealpha=0.8)
        
        # Update ROM bars
        self.axes[1].clear()
        self.axes[1].set_title('Range of Motion per Rep', fontsize=10, fontweight='bold')
        self.axes[1].set_xlabel('Rep Number', fontsize=9)
        self.axes[1].set_ylabel('ROM (°)', fontsize=9)
        self.axes[1].grid(True, alpha=0.3, color='white')
        
        if self.reps:
            rep_nums = [r['rep'] for r in self.result['reps']]
            rom_vals = [r['rom_deg'] for r in self.result['reps']]
            
            # Color bars based on completion
            colors = ['#27ae60' if i < self.current_rep else '#34495e' 
                     for i in range(len(rep_nums))]
            
            self.axes[1].bar(rep_nums, rom_vals, color=colors, alpha=0.8, edgecolor='white')
        
        self.canvas.draw()
        
    def update_frame(self):
        """Update video frame and metrics."""
        if not self.is_playing or self.is_paused:
            return
        
        ret, frame = self.cap.read()
        
        if not ret:
            self.is_playing = False
            self.play_button.config(text="▶ Play")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.current_frame_idx = 0
            return
        
        # Get corresponding keypoint frame
        kp_idx = min(self.current_frame_idx // FRAME_STRIDE, len(self.kp) - 1)
        
        # Draw skeleton
        frame = self.draw_skeleton_on_frame(frame, self.kp[kp_idx])
        
        # Add overlay info
        frame = self.add_overlay_info(frame, kp_idx)
        
        # Convert and display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (800, 600))
        
        from PIL import Image, ImageTk
        img = Image.fromarray(frame_resized)
        imgtk = ImageTk.PhotoImage(image=img)
        
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)
        
        # Update live metrics
        self.update_live_metrics(kp_idx)
        
        # Update progress
        self.current_frame_idx += 1
        self.progress.set(self.current_frame_idx)
        self.frame_label.config(text=f"{self.current_frame_idx} / {self.total_frames}")
        
        # Schedule next frame
        delay = int(1000 / self.fps)
        self.root.after(delay, self.update_frame)
        
    def draw_skeleton_on_frame(self, frame, keypoints):
        """Draw skeleton on video frame."""
        skeleton = [
            (5, 7), (7, 9), (6, 8), (8, 10), (5, 6),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (0, 5), (0, 6)
        ]
        
        # Draw lines
        for start, end in skeleton:
            if keypoints[start, 2] > 0.3 and keypoints[end, 2] > 0.3:
                pt1 = tuple(keypoints[start, :2].astype(int))
                pt2 = tuple(keypoints[end, :2].astype(int))
                cv2.line(frame, pt1, pt2, (0, 255, 255), 3)
        
        # Draw points
        for i in range(17):
            if keypoints[i, 2] > 0.3:
                pt = tuple(keypoints[i, :2].astype(int))
                cv2.circle(frame, pt, 5, (255, 0, 255), -1)
        
        return frame
        
    def add_overlay_info(self, frame, kp_idx):
        """Add text overlay with current metrics."""
        h, w = frame.shape[:2]
        
        # Semi-transparent overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Score
        score = self.result['score']
        color = (80, 200, 80) if score >= 70 else ((0, 165, 255) if score >= 50 else (60, 60, 230))
        cv2.putText(frame, f"Form Score: {score:.0f}/100", (20, 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        # Rep counter
        cv2.putText(frame, f"Rep: {self.current_rep}/{self.result['n_reps']}", (20, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        # Current angle (primary)
        primary = self.art['primary'][self.exercise]
        if primary in self.signals and kp_idx < len(self.signals[primary]):
            angle_val = self.signals[primary][kp_idx]
            if not np.isnan(angle_val):
                cv2.putText(frame, f"{primary}: {angle_val:.0f}deg", (w-300, 45),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        return frame
        
    def update_live_metrics(self, kp_idx):
        """Update live angle displays and graphs."""
        current_time = self.current_frame_idx / self.fps
        self.time_buffer.append(current_time)
        
        # Update angle values
        for angle_name in self.live_angles.keys():
            if angle_name in self.signals and kp_idx < len(self.signals[angle_name]):
                angle_val = self.signals[angle_name][kp_idx]
                if not np.isnan(angle_val):
                    self.live_angles[angle_name].append(angle_val)
                    self.angle_labels[angle_name].config(text=f"{angle_val:.0f}°")
        
        # Update rep counter
        for rep in self.reps:
            if rep['start'] <= kp_idx <= rep['end']:
                rep_num = rep['rep']
                if rep_num != self.current_rep:
                    self.current_rep = rep_num
                    self.rep_label.config(text=f"{self.current_rep} / {self.result['n_reps']}")
                break
        
        # Update plots every few frames
        if self.current_frame_idx % 5 == 0:
            self.update_plots()
        
    def toggle_play(self):
        """Toggle play/pause."""
        if not self.is_playing:
            self.is_playing = True
            self.is_paused = False
            self.play_button.config(text="⏸ Pause", bg='#e74c3c')
            self.update_frame()
        else:
            self.is_paused = not self.is_paused
            if self.is_paused:
                self.play_button.config(text="▶ Resume", bg='#27ae60')
            else:
                self.play_button.config(text="⏸ Pause", bg='#e74c3c')
                self.update_frame()
        
    def on_progress_change(self, value):
        """Handle progress bar changes."""
        frame_num = int(float(value))
        self.current_frame_idx = frame_num
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        self.frame_label.config(text=f"{frame_num} / {self.total_frames}")
        
    def run(self):
        """Run the dashboard."""
        self.create_ui()
        self.root.mainloop()
        
    def cleanup(self):
        """Cleanup resources."""
        if self.cap:
            self.cap.release()


def main():
    parser = argparse.ArgumentParser(
        description="Real-time AI Gym Coach Dashboard with Live Video"
    )
    parser.add_argument('video', help='Input video file')
    parser.add_argument('--exercise', required=True,
                       help='Exercise name (squat, push_up, bicep_curl, etc.)')
    parser.add_argument('--view', default='side',
                       choices=['front', 'side', 'diagonal', 'unknown'],
                       help='Camera view angle')
    parser.add_argument('--artifacts', default='artifacts/form_model.joblib',
                       help='Path to form model artifacts')
    parser.add_argument('--weights', default=DEFAULT_WEIGHTS,
                       help='YOLO weights file')
    
    args = parser.parse_args()
    
    if not HAVE_MATPLOTLIB or not HAVE_TK:
        print("\nError: Missing required packages")
        print("Install with: pip install matplotlib pillow")
        sys.exit(1)
    
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("🏋️  AI GYM COACH - LIVE DASHBOARD")
    print("="*60)
    
    try:
        dashboard = LiveDashboard(
            str(video_path), args.exercise, args.view,
            args.artifacts, args.weights
        )
        
        dashboard.initialize()
        dashboard.run()
        dashboard.cleanup()
        
    except KeyboardInterrupt:
        print("\n\nDashboard closed by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
