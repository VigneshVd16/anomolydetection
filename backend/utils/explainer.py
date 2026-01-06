"""
Explainable AI Module
Generates human-interpretable explanations for anomaly detections
"""

import numpy as np
try:
    import cv2
except Exception:
    cv2 = None
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from models.pose_estimator import PersonPose


@dataclass
class Explanation:
    """Container for anomaly explanation"""
    summary: str
    confidence: float
    evidence_points: List[str]
    visual_regions: List[Tuple[int, int, int, int]]  # Regions of interest
    contributing_factors: Dict[str, float]
    recommendations: List[str]


class AnomalyExplainer:
    """
    Generates human-readable explanations for detected anomalies.
    Follows XAI (Explainable AI) principles for transparency.
    """
    
    ANOMALY_TEMPLATES = {
        'fighting': {
            'summary': "Physical altercation detected between individuals",
            'factors': [
                "Multiple people in close proximity",
                "Aggressive body postures",
                "Rapid arm movements",
                "High motion intensity"
            ],
            'recommendations': [
                "Review video clip to confirm incident",
                "Identify individuals involved",
                "Check for injuries",
                "Document for security records"
            ]
        },
        'smoking': {
            'summary': "Smoking behavior detected",
            'factors': [
                "Hand positioned near face",
                "Small object visible near mouth",
                "Characteristic smoking posture",
                "Repeated hand-to-mouth motion"
            ],
            'recommendations': [
                "Verify if location is smoke-free zone",
                "Issue reminder of smoking policy",
                "Document repeat offenses"
            ]
        },
        'phone_usage': {
            'summary': "Unauthorized mobile phone usage detected",
            'factors': [
                "Hand holding rectangular object",
                "Head tilted downward",
                "Characteristic phone-viewing posture",
                "Focused attention on handheld device"
            ],
            'recommendations': [
                "Verify if phone use is prohibited in this area",
                "Issue policy reminder if applicable",
                "Consider if safety-critical situation"
            ]
        },
        'loitering': {
            'summary': "Suspicious loitering behavior detected",
            'factors': [
                "Extended presence in area",
                "Minimal purposeful movement",
                "Repeated circular patterns",
                "No apparent legitimate activity"
            ],
            'recommendations': [
                "Monitor for continued presence",
                "Consider security check-in",
                "Review if area is restricted",
                "Document time and duration"
            ]
        },
        'unsafe_posture': {
            'summary': "Unsafe posture or potential fall detected",
            'factors': [
                "Abnormal body angle",
                "Loss of balance indicators",
                "Collapsed or prone position",
                "Sudden change in posture"
            ],
            'recommendations': [
                "Immediately check on individual's welfare",
                "Assess if medical attention needed",
                "Review for workplace hazards",
                "Document incident for safety records"
            ]
        }
    }
    
    def __init__(self):
        """Initialize the explainer"""
        print("Anomaly Explainer initialized")
    
    def explain(self,
                frame: np.ndarray,
                anomaly_type: str,
                confidence: float,
                pose: Optional[PersonPose] = None,
                additional_evidence: Dict = None) -> Explanation:
        """
        Generate explanation for a detected anomaly
        
        Args:
            frame: The frame containing the anomaly
            anomaly_type: Type of anomaly detected
            confidence: Detection confidence score
            pose: Detected pose if available
            additional_evidence: Extra evidence from detectors
            
        Returns:
            Explanation object with detailed information
        """
        template = self.ANOMALY_TEMPLATES.get(anomaly_type, {})
        
        # Build evidence points based on confidence and detection data
        evidence_points = self._build_evidence_points(
            anomaly_type, confidence, pose, additional_evidence
        )
        
        # Identify visual regions of interest
        visual_regions = self._identify_regions(frame, pose, anomaly_type)
        
        # Calculate contributing factors
        contributing_factors = self._calculate_factors(
            anomaly_type, confidence, pose, additional_evidence
        )
        
        # Generate summary
        summary = self._generate_summary(
            anomaly_type, confidence, evidence_points
        )
        
        return Explanation(
            summary=summary,
            confidence=confidence,
            evidence_points=evidence_points,
            visual_regions=visual_regions,
            contributing_factors=contributing_factors,
            recommendations=template.get('recommendations', [])
        )
    
    def _build_evidence_points(self,
                                anomaly_type: str,
                                confidence: float,
                                pose: Optional[PersonPose],
                                evidence: Dict = None) -> List[str]:
        """Build list of evidence points supporting the detection"""
        points = []
        evidence = evidence or {}
        
        # Confidence-based points
        if confidence > 0.9:
            points.append("Very high visual confidence in detection")
        elif confidence > 0.7:
            points.append("Strong visual indicators present")
        else:
            points.append("Moderate visual indicators detected")
        
        # Pose-based evidence
        if pose:
            points.append(f"Human pose detected with {pose.confidence:.0%} confidence")
            
            if anomaly_type == 'fighting':
                points.append("Multiple body poses indicate physical interaction")
            elif anomaly_type == 'smoking':
                if evidence.get('hand_near_face'):
                    points.append(f"Hand detected near face region")
            elif anomaly_type == 'phone_usage':
                if evidence.get('phone_posture'):
                    points.append("Body posture consistent with phone viewing")
            elif anomaly_type == 'unsafe_posture':
                if evidence.get('posture_analysis'):
                    points.append(evidence['posture_analysis'].get('reason', ''))
        
        # Additional evidence-based points
        if evidence.get('sudden_motion'):
            points.append("Sudden aggressive motion detected in sequence")
        
        if evidence.get('low_motion'):
            points.append(f"Low motion intensity ({evidence['low_motion']:.1f}) indicates stationary behavior")
        
        return points
    
    def _identify_regions(self,
                          frame: np.ndarray,
                          pose: Optional[PersonPose],
                          anomaly_type: str) -> List[Tuple[int, int, int, int]]:
        """Identify regions of interest in the frame"""
        regions = []
        h, w = frame.shape[:2]
        
        if pose:
            # Add pose bounding box
            bbox = pose.bounding_box
            if all(v > 0 for v in bbox):
                regions.append(bbox)
            
            # Add specific regions based on anomaly type
            kp_dict = {kp.name: kp for kp in pose.keypoints}
            
            if anomaly_type in ['smoking', 'phone_usage']:
                # Highlight hand and face regions
                for side in ['left', 'right']:
                    wrist = kp_dict.get(f'{side}_wrist')
                    if wrist and wrist.visibility > 0.5:
                        x, y = int(wrist.x), int(wrist.y)
                        regions.append((x - 40, y - 40, 80, 80))
                
                nose = kp_dict.get('nose')
                if nose and nose.visibility > 0.5:
                    x, y = int(nose.x), int(nose.y)
                    regions.append((x - 60, y - 60, 120, 120))
            
            elif anomaly_type == 'fighting':
                # Highlight arm regions
                for side in ['left', 'right']:
                    shoulder = kp_dict.get(f'{side}_shoulder')
                    wrist = kp_dict.get(f'{side}_wrist')
                    if shoulder and wrist:
                        x1 = min(int(shoulder.x), int(wrist.x)) - 20
                        y1 = min(int(shoulder.y), int(wrist.y)) - 20
                        x2 = max(int(shoulder.x), int(wrist.x)) + 20
                        y2 = max(int(shoulder.y), int(wrist.y)) + 20
                        regions.append((x1, y1, x2 - x1, y2 - y1))
        
        # Ensure all regions are within frame bounds
        valid_regions = []
        for x, y, rw, rh in regions:
            x = max(0, x)
            y = max(0, y)
            rw = min(rw, w - x)
            rh = min(rh, h - y)
            if rw > 0 and rh > 0:
                valid_regions.append((x, y, rw, rh))
        
        return valid_regions
    
    def _calculate_factors(self,
                           anomaly_type: str,
                           confidence: float,
                           pose: Optional[PersonPose],
                           evidence: Dict = None) -> Dict[str, float]:
        """Calculate contribution of different factors to detection"""
        factors = {
            'visual_similarity': confidence * 0.6,  # CLIP contribution
            'pose_analysis': 0.0,
            'temporal_pattern': 0.0,
            'contextual_cues': 0.0
        }
        
        evidence = evidence or {}
        
        if pose:
            factors['pose_analysis'] = pose.confidence * 0.25
        
        if evidence.get('sudden_motion') or evidence.get('low_motion'):
            factors['temporal_pattern'] = 0.15
        
        if evidence.get('arm_extension') or evidence.get('hand_near_face'):
            factors['contextual_cues'] = 0.1
        
        # Normalize to sum to confidence
        total = sum(factors.values())
        if total > 0:
            scale = confidence / total
            factors = {k: v * scale for k, v in factors.items()}
        
        return factors
    
    def _generate_summary(self,
                          anomaly_type: str,
                          confidence: float,
                          evidence_points: List[str]) -> str:
        """Generate human-readable summary"""
        template = self.ANOMALY_TEMPLATES.get(anomaly_type, {})
        base_summary = template.get('summary', f"{anomaly_type.replace('_', ' ').title()} detected")
        
        confidence_desc = "high" if confidence > 0.8 else "moderate" if confidence > 0.6 else "low"
        
        summary = f"{base_summary} with {confidence_desc} confidence ({confidence:.0%}). "
        
        if evidence_points:
            summary += f"Key indicators: {evidence_points[0].lower()}"
            if len(evidence_points) > 1:
                summary += f", and {len(evidence_points) - 1} additional supporting factors."
        
        return summary
    
    def generate_report(self,
                        explanations: List[Explanation],
                        video_metadata: Dict) -> str:
        """
        Generate a full text report of all explanations
        
        Args:
            explanations: List of explanation objects
            video_metadata: Video file metadata
            
        Returns:
            Formatted text report
        """
        report = []
        report.append("=" * 60)
        report.append("SURVEILLANCE ANOMALY DETECTION REPORT")
        report.append("=" * 60)
        report.append("")
        report.append(f"Video Duration: {video_metadata.get('duration', 0):.1f} seconds")
        report.append(f"Resolution: {video_metadata.get('width', 0)}x{video_metadata.get('height', 0)}")
        report.append(f"Total Anomalies Detected: {len(explanations)}")
        report.append("")
        report.append("-" * 60)
        
        for i, exp in enumerate(explanations, 1):
            report.append(f"\nANOMALY #{i}")
            report.append(f"Summary: {exp.summary}")
            report.append(f"Confidence: {exp.confidence:.1%}")
            report.append("")
            report.append("Evidence Points:")
            for point in exp.evidence_points:
                report.append(f"  • {point}")
            report.append("")
            report.append("Contributing Factors:")
            for factor, value in exp.contributing_factors.items():
                report.append(f"  • {factor.replace('_', ' ').title()}: {value:.1%}")
            report.append("")
            report.append("Recommendations:")
            for rec in exp.recommendations:
                report.append(f"  → {rec}")
            report.append("-" * 60)
        
        report.append("")
        report.append("END OF REPORT")
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def create_visual_explanation(self,
                                   frame: np.ndarray,
                                   explanation: Explanation) -> np.ndarray:
        """
        Create visual overlay showing explanation
        
        Args:
            frame: Original frame
            explanation: Explanation object
            
        Returns:
            Frame with visual explanations overlaid
        """
        output = frame.copy()
        h, w = output.shape[:2]
        
        # Draw regions of interest
        for i, (x, y, rw, rh) in enumerate(explanation.visual_regions):
            color = (0, 255, 0) if i == 0 else (255, 255, 0)
            cv2.rectangle(output, (x, y), (x + rw, y + rh), color, 2)
        
        # Add text panel at bottom
        panel_height = 120
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)
        
        # Add summary text
        y_pos = 25
        cv2.putText(panel, f"Detection: {explanation.summary[:70]}...",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        y_pos += 25
        cv2.putText(panel, f"Confidence: {explanation.confidence:.1%}",
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Add factor bars
        y_pos += 30
        bar_width = 100
        for i, (factor, value) in enumerate(list(explanation.contributing_factors.items())[:3]):
            x_start = 10 + i * (bar_width + 80)
            
            # Factor name
            cv2.putText(panel, factor[:12], (x_start, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Factor bar
            bar_length = int(bar_width * value)
            cv2.rectangle(panel, (x_start, y_pos + 5),
                         (x_start + bar_length, y_pos + 15), (0, 200, 0), -1)
            cv2.rectangle(panel, (x_start, y_pos + 5),
                         (x_start + bar_width, y_pos + 15), (100, 100, 100), 1)
        
        # Combine frame and panel
        output = np.vstack([output, panel])
        
        return output
