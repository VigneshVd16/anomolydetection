"""
Pose Estimation Module using MediaPipe
Detects human body landmarks for posture and activity analysis
"""

import importlib
try:
    import cv2
except Exception:
    cv2 = None
import numpy as np
# Dynamically import MediaPipe if present
try:
    mp = importlib.import_module("mediapipe")
except Exception:  # pragma: no cover - optional dependency
    mp = None  # type: ignore
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class PoseKeypoint:
    """Represents a single pose keypoint"""
    x: float
    y: float
    z: float
    visibility: float
    name: str


@dataclass
class PersonPose:
    """Represents detected pose for one person"""
    keypoints: List[PoseKeypoint]
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float


class PoseEstimator:
    """
    MediaPipe-based pose estimation for human activity analysis.
    Provides skeletal keypoints for fighting, posture detection.
    Falls back to a lightweight dummy implementation when MediaPipe is not available.
    """

    # MediaPipe landmark names
    LANDMARK_NAMES = [
        'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer',
        'right_eye_inner', 'right_eye', 'right_eye_outer',
        'left_ear', 'right_ear', 'mouth_left', 'mouth_right',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_pinky', 'right_pinky',
        'left_index', 'right_index', 'left_thumb', 'right_thumb',
        'left_hip', 'right_hip', 'left_knee', 'right_knee',
        'left_ankle', 'right_ankle', 'left_heel', 'right_heel',
        'left_foot_index', 'right_foot_index'
    ]

    def __init__(self, 
                 static_image_mode: bool = False,
                 model_complexity: int = 1,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        Initialize MediaPipe Pose estimator
        
        Args:
            static_image_mode: Treat each frame independently
            model_complexity: 0, 1, or 2 (higher = more accurate but slower)
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
        """
        # If MediaPipe not available, operate in degraded mode
        if mp is None or cv2 is None:
            print("MediaPipe not available; using dummy PoseEstimator (no pose outputs)")
            self.available = False
            self.pose = None
            return

        self.available = True
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        print("Pose Estimator initialized successfully")
    
    def estimate_single(self, frame: np.ndarray) -> Optional[PersonPose]:
        """
        Estimate pose for a single frame
        
        Args:
            frame: OpenCV BGR frame
            
        Returns:
            PersonPose object or None if no pose detected
        """
        if not getattr(self, 'available', True):
            return None

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        results = self.pose.process(rgb_frame)
        
        if not results.pose_landmarks:
            return None
        
        # Extract keypoints
        keypoints = []
        h, w = frame.shape[:2]
        
        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            keypoints.append(PoseKeypoint(
                x=landmark.x * w,
                y=landmark.y * h,
                z=landmark.z,
                visibility=landmark.visibility,
                name=self.LANDMARK_NAMES[idx]
            ))
        
        # Calculate bounding box
        x_coords = [kp.x for kp in keypoints if kp.visibility > 0.5]
        y_coords = [kp.y for kp in keypoints if kp.visibility > 0.5]
        
        if x_coords and y_coords:
            bbox = (
                int(min(x_coords)),
                int(min(y_coords)),
                int(max(x_coords) - min(x_coords)),
                int(max(y_coords) - min(y_coords))
            )
        else:
            bbox = (0, 0, 0, 0)
        
        # Calculate overall confidence
        confidence = np.mean([kp.visibility for kp in keypoints])
        
        return PersonPose(
            keypoints=keypoints,
            bounding_box=bbox,
            confidence=confidence
        )
    
    def estimate_batch(self, frames: List[np.ndarray]) -> List[Optional[PersonPose]]:
        """
        Estimate poses for a batch of frames
        
        Args:
            frames: List of OpenCV BGR frames
            
        Returns:
            List of PersonPose objects (None for frames without detected pose)
        """
        if not getattr(self, 'available', True):
            return [None for _ in frames]
        return [self.estimate_single(frame) for frame in frames]    
    def calculate_pose_metrics(self, pose: PersonPose) -> Dict[str, float]:
        """
        Calculate various pose metrics for anomaly detection
        
        Args:
            pose: Detected PersonPose
            
        Returns:
            Dictionary of metric names to values
        """
        if not pose:
            return {}

        kp_dict = {kp.name: kp for kp in pose.keypoints}        
        metrics = {}
        
        # Body inclination angle (for fall/unsafe posture detection)
        if all(kp_dict.get(k) for k in ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']):
            shoulder_center = (
                (kp_dict['left_shoulder'].x + kp_dict['right_shoulder'].x) / 2,
                (kp_dict['left_shoulder'].y + kp_dict['right_shoulder'].y) / 2
            )
            hip_center = (
                (kp_dict['left_hip'].x + kp_dict['right_hip'].x) / 2,
                (kp_dict['left_hip'].y + kp_dict['right_hip'].y) / 2
            )
            
            # Angle from vertical
            dx = shoulder_center[0] - hip_center[0]
            dy = hip_center[1] - shoulder_center[1]  # Inverted Y
            
            angle = np.degrees(np.arctan2(dx, dy))
            metrics['body_inclination'] = abs(angle)
        
        # Arm extension (for fighting detection)
        for side in ['left', 'right']:
            shoulder = kp_dict.get(f'{side}_shoulder')
            elbow = kp_dict.get(f'{side}_elbow')
            wrist = kp_dict.get(f'{side}_wrist')
            
            if all([shoulder, elbow, wrist]):
                # Calculate arm extension ratio
                upper_arm = np.sqrt(
                    (elbow.x - shoulder.x)**2 + (elbow.y - shoulder.y)**2
                )
                forearm = np.sqrt(
                    (wrist.x - elbow.x)**2 + (wrist.y - elbow.y)**2
                )
                
                # Angle at elbow
                v1 = np.array([shoulder.x - elbow.x, shoulder.y - elbow.y])
                v2 = np.array([wrist.x - elbow.x, wrist.y - elbow.y])
                
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
                elbow_angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
                
                metrics[f'{side}_elbow_angle'] = elbow_angle
                metrics[f'{side}_arm_extension'] = upper_arm + forearm
        
        # Hand position relative to head (for phone detection)
        nose = kp_dict.get('nose')
        for side in ['left', 'right']:
            wrist = kp_dict.get(f'{side}_wrist')
            if nose and wrist and wrist.visibility > 0.5:
                distance = np.sqrt(
                    (wrist.x - nose.x)**2 + (wrist.y - nose.y)**2
                )
                metrics[f'{side}_hand_to_head'] = distance
        
        # Height ratio (for fall detection)
        if 'left_ankle' in kp_dict and 'nose' in kp_dict:
            height = abs(kp_dict['nose'].y - kp_dict['left_ankle'].y)
            metrics['body_height'] = height
        
        return metrics
    
    def detect_fighting_pose(self, poses: List[PersonPose]) -> Dict[str, any]:
        """
        Analyze multiple poses for fighting indicators
        
        Args:
            poses: List of detected poses in frame
            
        Returns:
            Dictionary with fighting detection results
        """
        if not getattr(self, 'available', True):
            return {"is_fighting": False, "confidence": 0.0, "reason": "Pose estimator unavailable"}

        if len(poses) < 2:
            return {"is_fighting": False, "confidence": 0.0, "reason": "Insufficient people"}        
        fighting_indicators = []
        
        for i, pose1 in enumerate(poses):
            for pose2 in poses[i+1:]:
                # Check proximity
                bbox1 = pose1.bounding_box
                bbox2 = pose2.bounding_box
                
                center1 = (bbox1[0] + bbox1[2]/2, bbox1[1] + bbox1[3]/2)
                center2 = (bbox2[0] + bbox2[2]/2, bbox2[1] + bbox2[3]/2)
                
                distance = np.sqrt(
                    (center1[0] - center2[0])**2 + (center1[1] - center2[1])**2
                )
                
                # Check for extended arms toward each other
                metrics1 = self.calculate_pose_metrics(pose1)
                metrics2 = self.calculate_pose_metrics(pose2)
                
                # High arm extension + close proximity = potential fighting
                arm_extension = max(
                    metrics1.get('left_arm_extension', 0),
                    metrics1.get('right_arm_extension', 0),
                    metrics2.get('left_arm_extension', 0),
                    metrics2.get('right_arm_extension', 0)
                )
                
                avg_height = (
                    metrics1.get('body_height', 200) + 
                    metrics2.get('body_height', 200)
                ) / 2
                
                if distance < avg_height * 0.8:  # Close proximity
                    fighting_indicators.append({
                        "distance": distance,
                        "arm_extension": arm_extension,
                        "proximity_score": 1 - (distance / (avg_height * 2))
                    })
        
        if fighting_indicators:
            max_score = max(ind['proximity_score'] for ind in fighting_indicators)
            return {
                "is_fighting": max_score > 0.6,
                "confidence": max_score,
                "reason": "Close proximity with extended arms detected",
                "details": fighting_indicators
            }
        
        return {"is_fighting": False, "confidence": 0.0, "reason": "No fighting indicators"}
    
    def detect_unsafe_posture(self, pose: PersonPose) -> Dict[str, any]:
        """
        Detect unsafe posture or fall
        
        Args:
            pose: Detected PersonPose
            
        Returns:
            Dictionary with posture analysis results
        """
        if not getattr(self, 'available', True):
            return {
                "is_unsafe": False,
                "confidence": 0.0,
                "type": "normal",
                "reason": "Pose estimator unavailable"
            }

        metrics = self.calculate_pose_metrics(pose)
        
        # Check body inclination
        inclination = metrics.get('body_inclination', 0)        
        # Severe inclination indicates fall or unsafe posture
        if inclination > 45:
            return {
                "is_unsafe": True,
                "confidence": min(inclination / 90, 1.0),
                "type": "severe_inclination",
                "reason": f"Body inclined at {inclination:.1f} degrees"
            }
        
        # Check if body height is too small (person on ground)
        height = metrics.get('body_height', 100)
        if height < 50:  # Very compressed height
            return {
                "is_unsafe": True,
                "confidence": 0.8,
                "type": "collapsed",
                "reason": "Person appears collapsed or on ground"
            }
        
        return {
            "is_unsafe": False,
            "confidence": 0.0,
            "type": "normal",
            "reason": "Posture appears normal"
        }
    
    def draw_pose(self, frame: np.ndarray, pose: PersonPose) -> np.ndarray:
        """
        Draw pose skeleton on frame for visualization
        
        Args:
            frame: OpenCV BGR frame
            pose: Detected PersonPose
            
        Returns:
            Frame with drawn skeleton
        """
        # If pose estimator not available or pose missing, return original frame
        if not getattr(self, 'available', True) or pose is None:
            return frame

        output = frame.copy()
        
        # Draw keypoints
        for kp in pose.keypoints:
            if kp.visibility > 0.5:
                cv2.circle(output, (int(kp.x), int(kp.y)), 5, (0, 255, 0), -1)
        
        # Draw connections
        connections = [
            ('left_shoulder', 'right_shoulder'),
            ('left_shoulder', 'left_elbow'),
            ('left_elbow', 'left_wrist'),
            ('right_shoulder', 'right_elbow'),
            ('right_elbow', 'right_wrist'),
            ('left_shoulder', 'left_hip'),
            ('right_shoulder', 'right_hip'),
            ('left_hip', 'right_hip'),
            ('left_hip', 'left_knee'),
            ('left_knee', 'left_ankle'),
            ('right_hip', 'right_knee'),
            ('right_knee', 'right_ankle'),
        ]
        
        kp_dict = {kp.name: kp for kp in pose.keypoints}
        
        for start, end in connections:
            if start in kp_dict and end in kp_dict:
                kp1, kp2 = kp_dict[start], kp_dict[end]
                if kp1.visibility > 0.5 and kp2.visibility > 0.5:
                    cv2.line(
                        output,
                        (int(kp1.x), int(kp1.y)),
                        (int(kp2.x), int(kp2.y)),
                        (255, 0, 0), 2
                    )
        
        return output
    
    def close(self):
        """Release resources"""
        self.pose.close()
