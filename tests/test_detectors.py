import sys
import os
import pytest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import numpy as np

from detectors.fighting_detector import FightingDetector
from detectors.smoking_detector import SmokingDetector
from detectors.phone_detector import PhoneDetector
from detectors.posture_detector import PostureDetector
from detectors.loitering_detector import LoiteringDetector

# Mocks
class MockCLIP:
    def __init__(self, scores):
        self._scores = scores
    def detect_single(self, frame):
        return self._scores

class MockPoseEstimator:
    def __init__(self, metrics=None, fighting_result=None, unsafe_result=None):
        self._metrics = metrics or {}
        self._fighting = fighting_result or {"is_fighting": False, "confidence": 0.0}
        self._unsafe = unsafe_result or {"is_unsafe": False, "confidence": 0.0, "type":"normal","reason":""}
    def calculate_pose_metrics(self, pose):
        return self._metrics
    def detect_fighting_pose(self, poses):
        return self._fighting
    def detect_unsafe_posture(self, pose):
        return self._unsafe

class MockTemporal:
    def __init__(self, loitering_result=None, sudden=False):
        self._loiter = loitering_result or {"is_loitering": False, "confidence": 0.0}
        self._sudden = sudden
    def detect_loitering(self, trajectory, timestamps):
        return self._loiter
    def detect_sudden_motion(self, features):
        return self._sudden


def test_fighting_detector_combines_clip_and_pose():
    clip = MockCLIP({"fighting": 0.9})
    pose = MockPoseEstimator(fighting_result={"is_fighting": True, "confidence": 0.8, "reason": "close"})

    fd = FightingDetector(clip, pose)

    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    # two dummy poses
    p1 = SimpleNamespace()
    p2 = SimpleNamespace()

    result = fd.detect(frame, [p1, p2])
    assert result['is_fighting'] is True
    assert result['confidence'] > 0.5
    assert result['participants'] == 2


def test_smoking_detector_with_hand_near_face():
    clip = MockCLIP({"smoking": 0.6})
    pose = MockPoseEstimator(metrics={"left_hand_to_head": 30, "right_hand_to_head": 200})

    sd = SmokingDetector(clip, pose)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    # construct a fake pose object (not used by MockPoseEstimator)
    fake_pose = SimpleNamespace()
    res = sd.detect(frame, fake_pose)

    assert res['is_smoking'] is True
    assert res['hand_near_face'] is True


def test_phone_detector_detects_phone_posture():
    clip = MockCLIP({"phone_usage": 0.2})
    pose = MockPoseEstimator(metrics={"left_hand_to_head": 40, "right_hand_to_head": 150, "body_inclination": 10})

    pd = PhoneDetector(clip, pose)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    fake_pose = SimpleNamespace()

    res = pd.detect(frame, fake_pose)
    assert res['is_phone_usage'] is True


def test_posture_detector_detects_unsafe():
    pose = MockPoseEstimator(unsafe_result={"is_unsafe": True, "confidence": 0.8, "type":"severe_inclination","reason":"tilted"})
    detector = PostureDetector(pose)

    fake_pose = SimpleNamespace()
    res = detector.detect(fake_pose)
    assert res['is_unsafe'] is True
    assert res['type'] == 'severe_inclination'


def test_loitering_detector_uses_temporal():
    temporal = MockTemporal(loitering_result={"is_loitering": True, "confidence": 0.7, "time_spent": 200})
    ld = LoiteringDetector(temporal)

    traj = [(0,0),(1,1),(0.5,0.5)]
    timestamps = [0, 60, 120]

    res = ld.detect('person1', traj, timestamps)
    assert res['is_loitering'] is True
    assert res['confidence'] == pytest.approx(0.7)
