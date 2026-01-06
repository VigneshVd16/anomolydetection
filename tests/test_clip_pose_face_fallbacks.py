import importlib
import sys
import os
import pytest

# Ensure backend module import works from tests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from models.clip_model import CLIPAnomalyDetector
from models.pose_estimator import PoseEstimator
from models.face_detector import FaceDetector


def test_clip_fallback_returns_normal_when_unavailable(monkeypatch):
    # Simulate clip module missing by monkeypatching the module-level 'clip' to None
    import models.clip_model as cm
    monkeypatch.setattr(cm, 'clip', None)

    detector = CLIPAnomalyDetector()

    # Create a dummy frame (small black image)
    import numpy as np
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    scores = detector.detect_single(frame)
    assert isinstance(scores, dict)
    # When CLIP not available, 'normal' should be favored
    assert scores.get('normal', 0.0) == pytest.approx(1.0)


def test_pose_estimator_fallback(monkeypatch):
    import models.pose_estimator as pm
    monkeypatch.setattr(pm, 'mp', None)

    pe = PoseEstimator()

    assert not getattr(pe, 'available', True)

    import numpy as np
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    assert pe.estimate_single(frame) is None
    assert pe.estimate_batch([frame, frame]) == [None, None]


def test_face_detector_fallback(monkeypatch):
    import models.face_detector as fm
    monkeypatch.setattr(fm, 'mp', None)

    fd = FaceDetector()

    import numpy as np
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    assert fd.detect(frame) == []
