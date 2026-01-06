"""Fighting Detector

Analyzes clip and pose evidence to determine if fighting/violent interaction
is occurring in a frame.
"""

from typing import List, Dict, Any
import numpy as np
from models.pose_estimator import PoseEstimator, PersonPose
from models.clip_model import CLIPAnomalyDetector
from config import THRESHOLDS


class FightingDetector:
    """Detects fighting between two or more people in a single frame."""

    def __init__(self, clip_detector: CLIPAnomalyDetector, pose_estimator: PoseEstimator):
        self.clip = clip_detector
        self.pose = pose_estimator

    def detect(self, frame: Any, poses: List[PersonPose]) -> Dict[str, Any]:
        """Return a dictionary with detection outcome and evidence."""
        result = {
            "is_fighting": False,
            "confidence": 0.0,
            "participants": len(poses),
            "evidence": {}
        }

        if len(poses) < 2:
            return result

        # CLIP signal
        clip_scores = self.clip.detect_single(frame)
        clip_score = clip_scores.get("fighting", 0.0)

        # Pose-based analysis
        pose_analysis = self.pose.detect_fighting_pose(poses)
        pose_conf = pose_analysis.get("confidence", 0.0)

        # Combine signals
        combined = 0.6 * clip_score + 0.4 * pose_conf

        result["is_fighting"] = combined > THRESHOLDS.get("fighting", 0.75)
        result["confidence"] = float(min(combined, 1.0))
        result["evidence"] = {
            "clip_score": float(clip_score),
            "pose_confidence": float(pose_conf),
            "pose_reason": pose_analysis.get("reason", "")
        }

        return result