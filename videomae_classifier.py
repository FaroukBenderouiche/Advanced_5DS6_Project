"""
Exercise Classification using VideoMAE
Classifies which exercise is being performed from video

Model: MCG-NJU/videomae-base-finetuned-kinetics
Extracted from: videomae_base_finetuned_kinetics.ipynb
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Tuple, List, Dict

try:
    from transformers import VideoMAEImageProcessor, VideoMAEForVideoClassification
    HAVE_VIDEOMAE = True
except ImportError:
    HAVE_VIDEOMAE = False


class VideoMAEClassifier:
    """
    Classify exercise type from video using VideoMAE model.
    
    Usage:
        classifier = VideoMAEClassifier()
        exercise, confidence = classifier.classify(video_path)
    """
    
    def __init__(self, model_name: str = "MCG-NJU/videomae-base-finetuned-kinetics",
                 device: str = None, num_frames: int = 16):
        """
        Initialize VideoMAE classifier.
        
        Args:
            model_name: HuggingFace model ID
            device: "cuda" or "cpu" (auto-detect if None)
            num_frames: number of frames to sample from video
        """
        if not HAVE_VIDEOMAE:
            raise ImportError(
                "transformers required. Install with:\n"
                "pip install transformers"
            )
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_frames = num_frames
        self.model_name = model_name
        
        print(f"[VideoMAE] Loading model on {self.device}...")
        self.processor = VideoMAEImageProcessor.from_pretrained(model_name)
        self.model = VideoMAEForVideoClassification.from_pretrained(model_name)
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"[VideoMAE] Model loaded: {model_name}")
    
    def extract_frames(self, video_path: str) -> Tuple[List[np.ndarray], float]:
        """
        Extract frames from video (memory-efficient).
        
        Args:
            video_path: path to video file
        
        Returns:
            frames: list of RGB frames (H, W, 3)
            fps: frames per second
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Sample frames uniformly to avoid loading all frames
        frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        frames = []
        frame_idx = 0
        
        while cap.isOpened() and len(frames) < self.num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx in frame_indices:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
            
            frame_idx += 1
        
        cap.release()
        return frames, fps
    
    def classify(self, video_path: str) -> Tuple[str, float, Dict[str, float]]:
        """
        Classify exercise from video.
        
        Args:
            video_path: path to video file
        
        Returns:
            exercise: predicted exercise name (Kinetics-400 class)
            confidence: probability of top prediction [0, 1]
            top_predictions: dict of top 5 predictions {name: score}
        """
        print(f"[VideoMAE] Processing: {Path(video_path).name}")
        
        # Extract frames (memory-efficient - samples uniformly)
        print(f"[VideoMAE] Extracting {self.num_frames} frames...")
        frames, fps = self.extract_frames(video_path)
        print(f"[VideoMAE] Extracted {len(frames)} frames @ {fps:.1f} fps")
        
        if len(frames) == 0:
            raise ValueError("No frames could be extracted from video")
        
        # Pad if needed
        if len(frames) < self.num_frames:
            frames = frames + [frames[-1]] * (self.num_frames - len(frames))
        
        # Process and classify
        print(f"[VideoMAE] Running inference...")
        inputs = self.processor(frames, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(pixel_values)
            logits = outputs.logits
        
        # Get predictions
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        predicted_class = np.argmax(probabilities)
        confidence = float(probabilities[predicted_class])
        
        # Get class names
        id2label = self.model.config.id2label
        top_indices = np.argsort(probabilities)[::-1][:5]
        
        exercise = id2label[predicted_class]
        top_predictions = {
            id2label[idx]: float(probabilities[idx])
            for idx in top_indices
        }
        
        print(f"[VideoMAE] Predicted: {exercise} ({confidence:.1%})")
        print(f"[VideoMAE] Top 5 predictions:")
        for name, score in top_predictions.items():
            print(f"  {name:40s}: {score:.1%}")
        
        return exercise, confidence, top_predictions
    
    def classify_batch(self, video_paths: List[str]) -> List[Tuple[str, float, Dict]]:
        """
        Classify multiple videos.
        
        Args:
            video_paths: list of video file paths
        
        Returns:
            results: list of (exercise, confidence, top_predictions) tuples
        """
        results = []
        for i, video_path in enumerate(video_paths, 1):
            print(f"\n[VideoMAE] [{i}/{len(video_paths)}]")
            try:
                result = self.classify(video_path)
                results.append(result)
            except Exception as e:
                print(f"[VideoMAE] Error: {e}")
                results.append(("error", 0.0, {}))
        
        return results


def classify_exercise(video_path: str, device: str = None) -> Tuple[str, float]:
    """
    Convenience function: classify exercise from single video.
    
    Args:
        video_path: path to video file
        device: "cuda" or "cpu"
    
    Returns:
        exercise: predicted exercise name
        confidence: probability [0, 1]
    
    Example:
        exercise, conf = classify_exercise("squat.mp4")
        print(f"{exercise}: {conf:.1%}")
    """
    classifier = VideoMAEClassifier(device=device)
    exercise, confidence, _ = classifier.classify(video_path)
    return exercise, confidence


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python videomae_classifier.py <video.mp4> [<video2.mp4> ...]")
        sys.exit(1)
    
    video_paths = sys.argv[1:]
    classifier = VideoMAEClassifier()
    
    print("\n" + "="*60)
    print("VIDEOMAE EXERCISE CLASSIFICATION")
    print("="*60)
    
    results = classifier.classify_batch(video_paths)
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    for video_path, (exercise, confidence, _) in zip(video_paths, results):
        print(f"{Path(video_path).name:30s} -> {exercise:30s} ({confidence:.1%})")
