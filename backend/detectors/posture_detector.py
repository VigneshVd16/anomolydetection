"""Posture and Fall Detector

Uses pose estimator metrics to identify unsafe posture or falls.
"""

from typing import Optional, Dict, Any
from models.pose_estimator import PoseEstimator, PersonPose
from config import THRESHOLDS


class PostureDetector:
    """Detects unsafe posture or potential falls."""

    def __init__(self, pose_estimator: PoseEstimator):
        self.pose = pose_estimator

    def detect(self, pose: Optional[PersonPose]) -> Dict[str, Any]:
        if pose is None:
            return {"is_unsafe": False, "confidence": 0.0}

        result = self.pose.detect_unsafe_posture(pose)

        # Map to boolean
        return {
            "is_unsafe": result.get("is_unsafe", False),
            "confidence": float(result.get("confidence", 0.0)),
            "type": result.get("type", "unknown"),
            "reason": result.get("reason", "")
        }