"""Phone Usage Detector

Detects phone usage posture using pose metrics and optional CLIP signal.
"""

from typing import Optional, Dict, Any
from models.pose_estimator import PoseEstimator, PersonPose
from models.clip_model import CLIPAnomalyDetector
from config import THRESHOLDS


class PhoneDetector:
    """Detects likely phone-use based on hands near head and inclination."""

    def __init__(self, clip_detector: CLIPAnomalyDetector, pose_estimator: PoseEstimator):
        self.clip = clip_detector
        self.pose = pose_estimator

    def detect(self, frame, pose: Optional[PersonPose]) -> Dict[str, Any]:
        if pose is None:
            return {"is_phone_usage": False, "confidence": 0.0}

        clip_scores = self.clip.detect_single(frame)
        clip_score = clip_scores.get("phone_usage", 0.0)

        metrics = self.pose.calculate_pose_metrics(pose)
        inclination = metrics.get("body_inclination", 90)
        left_hand = metrics.get("left_hand_to_head", 999)
        right_hand = metrics.get("right_hand_to_head", 999)

        hand_close = min(left_hand, right_hand)

        posture_score = 0.0
        if hand_close < 80 and inclination < 25:
            posture_score = 0.8
        elif hand_close < 120 and inclination < 35:
            posture_score = 0.4

        combined = 0.7 * clip_score + 0.3 * posture_score

        # If pose strongly suggests phone usage, boost combined score so pose can dominate
        if posture_score > 0.6:
            combined = max(combined, posture_score * 0.9)

        return {
            "is_phone_usage": combined >= THRESHOLDS.get("phone_usage", 0.65),
            "confidence": float(min(combined, 1.0)),
            "clip_score": float(clip_score),
            "posture_score": float(posture_score)
        }