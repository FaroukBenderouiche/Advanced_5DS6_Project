"""Bicep curl specific analysis built on the project's YOLO keypoints."""

from .analysis import analyze_video_keypoints
from .feedback import FeedbackCooldown

__all__ = ["FeedbackCooldown", "analyze_video_keypoints"]
