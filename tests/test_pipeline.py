import numpy as np
from unittest.mock import MagicMock
from src.common.schemas import TaskSpec, Observation, Detection
from src.perception.pipeline import PerceptionPipeline
from src.perception.depth import HeuristicDepthEstimator

def make_task(target="chair"):
    return TaskSpec(instruction="Go to the chair", task_type="navigation",
                    target_object=target, target_attributes=[], interact_action=None)

def make_obs():
    return Observation(rgb_image=np.zeros((300, 300, 3), dtype=np.uint8), step=0,
                       scene_name="FloorPlan1", agent_position={"x":0,"y":0,"z":0},
                       agent_heading=0.0, collision=False)

def test_pipeline_rule_mode_no_detector():
    """Pipeline with matcher=None should use label matching"""
    mock_detector = MagicMock()
    mock_detector.detect.return_value = [
        Detection(label="chair", bbox=[50,50,150,150], confidence=0.9,
                  screen_position="center", clip_score=0.0)
    ]
    depth = HeuristicDepthEstimator()
    pipeline = PerceptionPipeline(detector=mock_detector, matcher=None, depth_estimator=depth)

    result = pipeline.process(make_obs(), make_task())
    assert result.target_found is True
    assert result.target_detection.label == "chair"

def test_pipeline_target_not_found():
    """No matching detections -> target_found=False"""
    mock_detector = MagicMock()
    mock_detector.detect.return_value = [
        Detection(label="sofa", bbox=[50,50,150,150], confidence=0.9,
                  screen_position="center", clip_score=0.0)
    ]
    pipeline = PerceptionPipeline(detector=mock_detector, matcher=None, depth_estimator=HeuristicDepthEstimator())
    result = pipeline.process(make_obs(), make_task("chair"))
    assert result.target_found is False
    assert result.target_detection is None

def test_match_by_label_yolo_name():
    """Match using YOLO label directly"""
    pipeline = PerceptionPipeline(detector=None, matcher=None, depth_estimator=HeuristicDepthEstimator())
    detections = [Detection(label="chair", bbox=[10,10,100,100], confidence=0.9,
                             screen_position="left", clip_score=0.0)]
    result = pipeline._match_by_label(detections, "chair")
    assert result.label == "chair"

def test_match_by_label_thor_name():
    """Match using THOR name (reverse mapping: 'Sofa' -> 'couch')"""
    pipeline = PerceptionPipeline(detector=None, matcher=None, depth_estimator=HeuristicDepthEstimator())
    detections = [Detection(label="couch", bbox=[10,10,100,100], confidence=0.9,
                             screen_position="left", clip_score=0.0)]
    result = pipeline._match_by_label(detections, "Sofa")
    assert result.label == "couch"

def test_match_by_label_no_match():
    pipeline = PerceptionPipeline(detector=None, matcher=None, depth_estimator=HeuristicDepthEstimator())
    detections = [Detection(label="dog", bbox=[10,10,100,100], confidence=0.9,
                             screen_position="left", clip_score=0.0)]
    result = pipeline._match_by_label(detections, "chair")
    assert result is None
