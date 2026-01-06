"""Loitering Detector

Simple wrapper around the temporal analyzer to detect loitering behavior.
"""

from typing import List, Tuple, Dict
from models.temporal_model import TemporalAnalyzer


class LoiteringDetector:
    """Detects loitering for tracked persons using temporal trajectories."""

    def __init__(self, temporal_analyzer: TemporalAnalyzer):
        self.temporal = temporal_analyzer

    def detect(self, person_id: str, trajectory: List[Tuple[float, float]], timestamps: List[float]) -> Dict:
        """Detect whether a given trajectory indicates loitering.

        Returns a dict with 'is_loitering', 'confidence' and supporting statistics.
        """
        if not trajectory or not timestamps:
            return {"is_loitering": False, "confidence": 0.0}

        result = self.temporal.detect_loitering(trajectory, timestamps)

        return {
            "person_id": person_id,
            "is_loitering": bool(result.get("is_loitering", False)),
            "confidence": float(result.get("confidence", 0.0)),
            "time_spent": float(result.get("time_spent", 0.0)),
            "displacement_ratio": float(result.get("displacement_ratio", 0.0)),
            "area_covered": float(result.get("area_covered", 0.0)),
            "avg_velocity": float(result.get("avg_velocity", 0.0))
        }