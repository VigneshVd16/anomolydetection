"""
Main Anomaly Detection Pipeline
Combines CLIP, Pose Estimation, and Temporal Analysis
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

from config import THRESHOLDS
from models.clip_model import CLIPAnomalyDetector
from models.pose_estimator import PoseEstimator, PersonPose
from models.temporal_model import TemporalAnalyzer, TemporalFeatures


@dataclass
class AnomalyDetection:
    """Represents a detected anomaly"""
    frame_index: int
    type: str
    confidence: float
    timestamp: float
    evidence: Dict
    explanation: str


class AnomalyDetector:
    """
    Multi-modal anomaly detector combining:
    - CLIP vision-language understanding
    - Pose estimation for body language
    - Temporal analysis for behavioral patterns
    """
    
    ANOMALY_TYPES = ['fighting', 'smoking', 'phone_usage', 'loitering', 'unsafe_posture']
    
    def __init__(self, 
                 clip_detector: CLIPAnomalyDetector,
                 pose_estimator: PoseEstimator,
                 temporal_analyzer: TemporalAnalyzer):
        """
        Initialize the anomaly detector
        
        Args:
            clip_detector: CLIP-based visual detector
            pose_estimator: MediaPipe pose detector
            temporal_analyzer: LSTM temporal analyzer
        """
        self.clip = clip_detector
        self.pose = pose_estimator
        self.temporal = temporal_analyzer
        
        self.thresholds = THRESHOLDS.copy()
        
        print("Anomaly Detector initialized with multi-modal fusion")
    
    def detect(self, 
               frames: List[np.ndarray],
               clip_scores: List[Dict[str, float]],
               poses: List[Optional[PersonPose]],
               temporal_features: TemporalFeatures) -> List[AnomalyDetection]:
        """
        Detect anomalies using multi-modal fusion
        
        Args:
            frames: Batch of video frames
            clip_scores: CLIP detection scores per frame
            poses: Pose estimations per frame
            temporal_features: Temporal analysis results
            
        Returns:
            List of detected anomalies
        """
        detections = []
        
        for idx, (frame, scores, pose) in enumerate(zip(frames, clip_scores, poses)):
            # Analyze each anomaly type
            for anomaly_type in self.ANOMALY_TYPES:
                detection = self._analyze_anomaly(
                    frame, scores, pose, temporal_features,
                    anomaly_type, idx
                )
                
                if detection:
                    detections.append(detection)
        
        # Non-maximum suppression for overlapping detections
        detections = self._nms(detections)
        
        return detections
    
    def _analyze_anomaly(self,
                         frame: np.ndarray,
                         clip_scores: Dict[str, float],
                         pose: Optional[PersonPose],
                         temporal: TemporalFeatures,
                         anomaly_type: str,
                         frame_idx: int) -> Optional[AnomalyDetection]:
        """
        Analyze a specific anomaly type
        
        Args:
            frame: Video frame
            clip_scores: CLIP detection scores
            pose: Detected pose
            temporal: Temporal features
            anomaly_type: Type to analyze
            frame_idx: Frame index
            
        Returns:
            AnomalyDetection if detected, None otherwise
        """
        threshold = self.thresholds[anomaly_type]
        
        # Get base CLIP score
        clip_score = clip_scores.get(anomaly_type, 0.0)
        
        # Modifiers based on additional evidence
        pose_modifier = 1.0
        temporal_modifier = 1.0
        evidence = {}
        explanation_parts = []
        
        if anomaly_type == 'fighting':
            # Fighting requires multiple people with aggressive poses
            if pose:
                pose_metrics = self.pose.calculate_pose_metrics(pose)
                
                # High arm extension indicates potential punch
                arm_ext = max(
                    pose_metrics.get('left_arm_extension', 0),
                    pose_metrics.get('right_arm_extension', 0)
                )
                if arm_ext > 100:
                    pose_modifier = 1.3
                    evidence['arm_extension'] = arm_ext
                    explanation_parts.append("Extended arm detected")
            
            # Sudden motion strengthens fighting detection
            if self.temporal.detect_sudden_motion(temporal):
                temporal_modifier = 1.4
                evidence['sudden_motion'] = True
                explanation_parts.append("Sudden aggressive motion")
                
        elif anomaly_type == 'smoking':
            # Smoking: hand near face with small object
            if pose:
                pose_metrics = self.pose.calculate_pose_metrics(pose)
                
                hand_to_head = min(
                    pose_metrics.get('left_hand_to_head', 999),
                    pose_metrics.get('right_hand_to_head', 999)
                )
                
                if hand_to_head < 100:
                    pose_modifier = 1.4
                    evidence['hand_near_face'] = hand_to_head
                    explanation_parts.append("Hand positioned near face")
                    
        elif anomaly_type == 'phone_usage':
            # Phone usage: specific hand-to-face position + looking down
            if pose:
                pose_metrics = self.pose.calculate_pose_metrics(pose)
                
                # Check for head tilt (looking down at phone)
                inclination = pose_metrics.get('body_inclination', 0)
                
                hand_to_head = min(
                    pose_metrics.get('left_hand_to_head', 999),
                    pose_metrics.get('right_hand_to_head', 999)
                )
                
                if hand_to_head < 80 and inclination < 20:
                    pose_modifier = 1.3
                    evidence['phone_posture'] = True
                    explanation_parts.append("Phone-holding posture detected")
                    
        elif anomaly_type == 'loitering':
            # Loitering is primarily temporal
            if temporal.motion_intensity < 5 and temporal.trajectory_variance < 50:
                temporal_modifier = 1.5
                evidence['low_motion'] = temporal.motion_intensity
                explanation_parts.append("Minimal movement detected")
                
        elif anomaly_type == 'unsafe_posture':
            # Check pose metrics for unsafe positions
            if pose:
                pose_result = self.pose.detect_unsafe_posture(pose)
                
                if pose_result['is_unsafe']:
                    pose_modifier = 1.5
                    evidence['posture_analysis'] = pose_result
                    explanation_parts.append(pose_result['reason'])
        
        # Calculate final confidence
        final_confidence = clip_score * pose_modifier * temporal_modifier
        
        # Add temporal anomaly score
        final_confidence = 0.7 * final_confidence + 0.3 * temporal.anomaly_score
        
        if final_confidence >= threshold:
            explanation = self._generate_explanation(
                anomaly_type, final_confidence, explanation_parts, evidence
            )
            
            return AnomalyDetection(
                frame_index=frame_idx,
                type=anomaly_type,
                confidence=min(final_confidence, 1.0),
                timestamp=0.0,  # Will be set by caller
                evidence=evidence,
                explanation=explanation
            )
        
        return None
    
    def _generate_explanation(self,
                              anomaly_type: str,
                              confidence: float,
                              parts: List[str],
                              evidence: Dict) -> str:
        """Generate human-readable explanation"""
        
        type_descriptions = {
            'fighting': "Physical altercation detected",
            'smoking': "Smoking behavior detected",
            'phone_usage': "Unauthorized phone usage detected",
            'loitering': "Suspicious loitering behavior detected",
            'unsafe_posture': "Unsafe posture or fall detected"
        }
        
        base = type_descriptions.get(anomaly_type, "Anomaly detected")
        
        explanation = f"{base} (confidence: {confidence:.1%})"
        
        if parts:
            explanation += ". Evidence: " + "; ".join(parts)
        
        return explanation
    
    def _nms(self, detections: List[AnomalyDetection],
             window: int = 5) -> List[AnomalyDetection]:
        """
        Non-maximum suppression to remove duplicate detections
        
        Args:
            detections: Raw detections
            window: Frame window for grouping
            
        Returns:
            Filtered detections
        """
        if not detections:
            return []
        
        # Sort by confidence
        detections.sort(key=lambda x: x.confidence, reverse=True)
        
        kept = []
        suppressed = set()
        
        for i, det in enumerate(detections):
            if i in suppressed:
                continue
            
            kept.append(det)
            
            # Suppress nearby detections of same type
            for j, other in enumerate(detections[i+1:], i+1):
                if other.type == det.type:
                    if abs(other.frame_index - det.frame_index) <= window:
                        suppressed.add(j)
        
        return kept
    
    def update_thresholds(self, new_thresholds: Dict[str, float]):
        """Update detection thresholds"""
        for key, value in new_thresholds.items():
            if key in self.thresholds:
                self.thresholds[key] = value
    
    def get_detection_summary(self, 
                              detections: List[AnomalyDetection]) -> Dict:
        """Generate summary statistics for detections"""
        if not detections:
            return {"total": 0, "by_type": {}}
        
        summary = {
            "total": len(detections),
            "by_type": {},
            "avg_confidence": np.mean([d.confidence for d in detections]),
            "high_confidence_count": sum(1 for d in detections if d.confidence > 0.8)
        }
        
        for anomaly_type in self.ANOMALY_TYPES:
            type_detections = [d for d in detections if d.type == anomaly_type]
            if type_detections:
                summary["by_type"][anomaly_type] = {
                    "count": len(type_detections),
                    "avg_confidence": np.mean([d.confidence for d in type_detections]),
                    "max_confidence": max(d.confidence for d in type_detections)
                }
        
        return summary


class FightingDetector:
    """Specialized detector for fighting/violence"""
    
    def __init__(self, clip_detector: CLIPAnomalyDetector,
                 pose_estimator: PoseEstimator):
        self.clip = clip_detector
        self.pose = pose_estimator
    
    def detect(self, frame: np.ndarray, 
               all_poses: List[PersonPose]) -> Dict[str, any]:
        """Detect fighting between multiple people"""
        
        result = {
            "is_fighting": False,
            "confidence": 0.0,
            "participants": 0,
            "evidence": []
        }
        
        if len(all_poses) < 2:
            return result
        
        # Get CLIP score
        clip_scores = self.clip.detect_single(frame)
        fighting_score = clip_scores.get('fighting', 0)
        
        # Analyze pose interactions
        pose_result = self.pose.detect_fighting_pose(all_poses)
        
        # Combine scores
        combined_score = 0.6 * fighting_score + 0.4 * pose_result['confidence']
        
        result['is_fighting'] = combined_score > THRESHOLDS['fighting']
        result['confidence'] = combined_score
        result['participants'] = len(all_poses)
        result['evidence'].append({
            "clip_score": fighting_score,
            "pose_analysis": pose_result
        })
        
        return result


class SmokingDetector:
    """Specialized detector for smoking"""
    
    def __init__(self, clip_detector: CLIPAnomalyDetector,
                 pose_estimator: PoseEstimator):
        self.clip = clip_detector
        self.pose = pose_estimator
    
    def detect(self, frame: np.ndarray,
               pose: Optional[PersonPose]) -> Dict[str, any]:
        """Detect smoking behavior"""
        
        # Get CLIP score
        clip_scores = self.clip.detect_single(frame)
        smoking_score = clip_scores.get('smoking', 0)
        
        pose_modifier = 1.0
        
        if pose:
            metrics = self.pose.calculate_pose_metrics(pose)
            
            # Hand near face is strong indicator
            left_hand = metrics.get('left_hand_to_head', 999)
            right_hand = metrics.get('right_hand_to_head', 999)
            
            if min(left_hand, right_hand) < 100:
                pose_modifier = 1.4
        
        final_score = smoking_score * pose_modifier
        
        return {
            "is_smoking": final_score > THRESHOLDS['smoking'],
            "confidence": min(final_score, 1.0),
            "clip_score": smoking_score,
            "pose_modifier": pose_modifier
        }
