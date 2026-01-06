"""
Temporal Sequence Modeling for Anomaly Detection
Uses LSTM/GRU for analyzing temporal patterns in pose sequences
"""

import numpy as np
try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None
from typing import List, Dict, Optional, Tuple
from collections import deque
from dataclasses import dataclass

from config import TEMPORAL_WINDOW, DEVICE


@dataclass
class TemporalFeatures:
    """Container for extracted temporal features"""
    motion_intensity: float
    velocity: np.ndarray
    acceleration: np.ndarray
    trajectory_variance: float
    periodicity_score: float
    anomaly_score: float


class TemporalLSTM(nn.Module if nn is not None else object):
    """LSTM model for temporal anomaly detection"""
    
    def __init__(self, input_size: int = 66, hidden_size: int = 128,
                 num_layers: int = 2, num_classes: int = 6):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,
            num_heads=4,
            dropout=0.1
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        if nn is None:
            return x
        lstm_out, _ = self.lstm(x)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        last_out = attn_out[:, -1, :]
        output = self.fc(last_out)
        return self.sigmoid(output)


class TemporalAnalyzer:
    """
    Analyzes temporal sequences of poses for anomaly detection.
    Tracks motion patterns, velocities, and behavioral indicators.
    """
    
    # Class labels
    CLASSES = ['normal', 'fighting', 'smoking', 'phone_usage', 
               'loitering', 'unsafe_posture']
    
    def __init__(self, window_size: int = None):
        """
        Initialize temporal analyzer
        
        Args:
            window_size: Number of frames to analyze together
        """
        self.window_size = window_size or TEMPORAL_WINDOW
        self.device = DEVICE
        
        if torch is not None and nn is not None:
            self.model = TemporalLSTM()
            try:
                self.model = self.model.to(self.device)
                self.model.eval()
            except Exception:
                self.model = None
        else:
            self.model = None
        
        # Pose history for trajectory analysis
        self.pose_history = deque(maxlen=self.window_size)
        
        # Tracking state
        self.person_trajectories = {}
        
        print(f"Temporal Analyzer initialized (window: {self.window_size} frames)")
    
    def extract_pose_features(self, pose) -> Optional[np.ndarray]:
        """
        Extract feature vector from pose
        
        Args:
            pose: PersonPose object
            
        Returns:
            Feature vector or None
        """
        if pose is None:
            return None
        
        # Extract x, y coordinates for each keypoint
        features = []
        for kp in pose.keypoints:
            features.extend([kp.x, kp.y])
        
        return np.array(features)
    
    def analyze(self, poses: List) -> TemporalFeatures:
        """
        Analyze a sequence of poses for temporal patterns
        
        Args:
            poses: List of PersonPose objects
            
        Returns:
            TemporalFeatures with analysis results
        """
        # Extract features from poses
        features = []
        for pose in poses:
            feat = self.extract_pose_features(pose)
            if feat is not None:
                features.append(feat)
        
        if len(features) < 2:
            return TemporalFeatures(
                motion_intensity=0.0,
                velocity=np.zeros(2),
                acceleration=np.zeros(2),
                trajectory_variance=0.0,
                periodicity_score=0.0,
                anomaly_score=0.0
            )
        
        features = np.array(features)
        
        # Calculate velocities (frame-to-frame differences)
        velocities = np.diff(features, axis=0)
        
        # Calculate accelerations
        accelerations = np.diff(velocities, axis=0) if len(velocities) > 1 else np.zeros_like(velocities)
        
        # Motion intensity (average velocity magnitude)
        motion_intensity = np.mean(np.linalg.norm(velocities, axis=1))
        
        # Average velocity vector
        avg_velocity = np.mean(velocities, axis=0)[:2] if velocities.size > 0 else np.zeros(2)
        
        # Average acceleration
        avg_acceleration = np.mean(accelerations, axis=0)[:2] if accelerations.size > 0 else np.zeros(2)
        
        # Trajectory variance (how erratic is the movement)
        trajectory_variance = np.var(features, axis=0).mean()
        
        # Periodicity detection using autocorrelation
        periodicity_score = self._calculate_periodicity(features[:, 0])  # X coordinate
        
        # Neural network anomaly score
        anomaly_score = self._predict_anomaly(features)
        
        return TemporalFeatures(
            motion_intensity=float(motion_intensity),
            velocity=avg_velocity,
            acceleration=avg_acceleration,
            trajectory_variance=float(trajectory_variance),
            periodicity_score=float(periodicity_score),
            anomaly_score=float(anomaly_score)
        )
    
    def _calculate_periodicity(self, signal: np.ndarray) -> float:
        """Calculate periodicity score using autocorrelation"""
        if len(signal) < 4:
            return 0.0
        
        # Normalize signal
        signal = signal - np.mean(signal)
        
        # Autocorrelation
        autocorr = np.correlate(signal, signal, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        autocorr = autocorr / (autocorr[0] + 1e-6)
        
        # Find peaks (excluding first element)
        if len(autocorr) > 1:
            peak_score = np.max(autocorr[1:])
            return max(0, peak_score)
        
        return 0.0
    
    def _predict_anomaly(self, features: np.ndarray) -> float:
        """Use LSTM to predict anomaly probability"""
        if len(features) < 3 or self.model is None or torch is None:
            return 0.0
        
        # Pad or truncate to window size
        if len(features) < self.window_size:
            padding = np.zeros((self.window_size - len(features), features.shape[1]))
            features = np.vstack([padding, features])
        else:
            features = features[-self.window_size:]
        
        # Convert to tensor
        x = torch.FloatTensor(features).unsqueeze(0)
        
        # Predict
        with torch.no_grad():
            output = self.model(x)
            # Return max non-normal class probability
            probs = output[0].cpu().numpy()
            anomaly_prob = max(probs[1:]) if len(probs) > 1 else 0.0
        
        return anomaly_prob
    
    def detect_loitering(self, trajectory: List[Tuple[float, float]], 
                         timestamps: List[float]) -> Dict[str, any]:
        """
        Detect loitering behavior from trajectory
        
        Args:
            trajectory: List of (x, y) positions
            timestamps: Corresponding timestamps
            
        Returns:
            Loitering detection results
        """
        if len(trajectory) < 2:
            return {"is_loitering": False, "confidence": 0.0}
        
        positions = np.array(trajectory)
        
        # Calculate total displacement
        total_displacement = np.linalg.norm(positions[-1] - positions[0])
        
        # Calculate total path length
        path_length = np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
        
        # Time spent
        time_spent = timestamps[-1] - timestamps[0]
        
        # Loitering indicators:
        # 1. Low displacement relative to path length (moving in circles)
        # 2. Long time spent in area
        # 3. Low average velocity
        
        displacement_ratio = total_displacement / (path_length + 1e-6)
        avg_velocity = path_length / (time_spent + 1e-6)
        
        # Calculate bounding box of trajectory
        bbox_area = (np.max(positions[:, 0]) - np.min(positions[:, 0])) * \
                    (np.max(positions[:, 1]) - np.min(positions[:, 1]))
        
        # Loitering score
        loitering_score = 0.0
        
        # Low displacement ratio indicates circular movement
        if displacement_ratio < 0.3:
            loitering_score += 0.3
        
        # Long time in small area
        if time_spent > 120 and bbox_area < 10000:  # 2 minutes, small area
            loitering_score += 0.4
        
        # Very low velocity
        if avg_velocity < 10:  # pixels per second
            loitering_score += 0.3
        
        return {
            "is_loitering": loitering_score > 0.5,
            "confidence": min(loitering_score, 1.0),
            "time_spent": time_spent,
            "displacement_ratio": displacement_ratio,
            "area_covered": bbox_area,
            "avg_velocity": avg_velocity
        }
    
    def update_trajectory(self, person_id: str, position: Tuple[float, float],
                          timestamp: float):
        """
        Update trajectory for a tracked person
        
        Args:
            person_id: Unique identifier for person
            position: Current (x, y) position
            timestamp: Current timestamp
        """
        if person_id not in self.person_trajectories:
            self.person_trajectories[person_id] = {
                'positions': deque(maxlen=300),  # ~1 minute at 5fps
                'timestamps': deque(maxlen=300)
            }
        
        self.person_trajectories[person_id]['positions'].append(position)
        self.person_trajectories[person_id]['timestamps'].append(timestamp)
    
    def get_trajectory_analysis(self, person_id: str) -> Dict[str, any]:
        """Get loitering analysis for a tracked person"""
        if person_id not in self.person_trajectories:
            return {"error": "Person not tracked"}
        
        traj = self.person_trajectories[person_id]
        return self.detect_loitering(
            list(traj['positions']),
            list(traj['timestamps'])
        )
    
    def detect_sudden_motion(self, features: TemporalFeatures,
                             threshold: float = 50.0) -> bool:
        """
        Detect sudden/violent motion
        
        Args:
            features: Extracted temporal features
            threshold: Motion intensity threshold
            
        Returns:
            True if sudden motion detected
        """
        # High motion intensity with high acceleration
        if features.motion_intensity > threshold:
            if np.linalg.norm(features.acceleration) > threshold / 2:
                return True
        
        return False
    
    def reset(self):
        """Reset analyzer state"""
        self.pose_history.clear()
        self.person_trajectories.clear()
