"""Smoking Detector

Combines CLIP cues and pose-based proximity of hand to head to detect smoking.
"""

from typing import Optional, Dict, Any
from models.pose_estimator import PoseEstimator, PersonPose
from models.clip_model import CLIPAnomalyDetector
from config import THRESHOLDS


class SmokingDetector:
    def __init__(self, clip_detector: CLIPAnomalyDetector, pose_estimator: PoseEstimator):
        self.clip = clip_detector
        self.pose = pose_estimator

    def detect(self, frame, pose: Optional[PersonPose]) -> Dict[str, Any]:
        if pose is None:
            return {"is_smoking": False, "confidence": 0.0}

        clip_scores = self.clip.detect_single(frame)
        clip_score = clip_scores.get("smoking", 0.0)

        metrics = self.pose.calculate_pose_metrics(pose)
        left_hand = metrics.get("left_hand_to_head", 999)
        right_hand = metrics.get("right_hand_to_head", 999)

        hand_near_face = min(left_hand, right_hand) < 100
        posture_score = 0.8 if hand_near_face else 0.0

        # Balance visual and pose evidence slightly more evenly so proximity + moderate CLIP
        # score can trigger detection in realistic edge cases
        combined = 0.5 * clip_score + 0.5 * posture_score

        return {
            "is_smoking": combined >= THRESHOLDS.get("smoking", 0.7),
            "confidence": float(min(combined, 1.0)),
            "clip_score": float(clip_score),
            "hand_near_face": bool(hand_near_face)
        }