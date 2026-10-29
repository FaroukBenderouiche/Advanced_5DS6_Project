"""Cooldown-aware feedback selection for a future live adapter."""

from __future__ import annotations


class FeedbackCooldown:
    def __init__(self, cooldown_frames=20):
        self.cooldown_frames = max(1, int(cooldown_frames))
        self.last_type = None
        self.last_frame = -self.cooldown_frames

    def update(self, faults, frame_index):
        if not faults:
            return None
        candidate = sorted(
            faults,
            key=lambda item: (
                -{"high": 3, "medium": 2, "low": 1}[item["severity"]],
                item["type"],
            ),
        )[0]
        if (
            candidate["type"] == self.last_type
            and frame_index - self.last_frame < self.cooldown_frames
        ):
            return None
        self.last_type = candidate["type"]
        self.last_frame = frame_index
        return {
            "display": candidate["recommendation"],
            "speech": candidate["recommendation"],
            "priority": 1,
        }
