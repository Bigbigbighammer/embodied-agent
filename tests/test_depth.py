import numpy as np
from src.common.schemas import Detection
from src.perception.depth import HeuristicDepthEstimator

def test_heuristic_near():
    estimator = HeuristicDepthEstimator()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # bbox covers ~20% of image -> NEAR
    det = Detection(label="chair", bbox=[0, 0, 150, 120], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    assert estimator.estimate(img, det) == "NEAR"

def test_heuristic_medium():
    estimator = HeuristicDepthEstimator()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # bbox covers ~10% of image -> MEDIUM
    det = Detection(label="chair", bbox=[100, 100, 200, 190], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    assert estimator.estimate(img, det) == "MEDIUM"

def test_heuristic_far():
    estimator = HeuristicDepthEstimator()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # bbox covers ~1.5% of image -> FAR
    det = Detection(label="chair", bbox=[140, 140, 170, 160], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    assert estimator.estimate(img, det) == "FAR"

def test_heuristic_no_detection():
    estimator = HeuristicDepthEstimator()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    assert estimator.estimate(img, None) is None

def test_heuristic_custom_thresholds():
    estimator = HeuristicDepthEstimator(near_threshold=0.3, far_threshold=0.1)
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # bbox ~20% -> between thresholds -> MEDIUM with custom thresholds
    det = Detection(label="chair", bbox=[0, 0, 150, 120], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    assert estimator.estimate(img, det) == "MEDIUM"
