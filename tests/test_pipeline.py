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


def test_pipeline_preserves_raw_yolo_detections_separate_from_target_candidates():
    """Pipeline should expose raw YOLO detections separately from target-filtered candidates."""
    raw_detections = [
        Detection(label="microwave", bbox=[20, 20, 80, 80], confidence=0.91,
                  screen_position="center", clip_score=0.0),
        Detection(label="chair", bbox=[100, 100, 180, 220], confidence=0.84,
                  screen_position="right", clip_score=0.0),
    ]

    mock_detector = MagicMock()
    mock_detector.detect.return_value = raw_detections
    pipeline = PerceptionPipeline(detector=mock_detector, matcher=None,
                                  depth_estimator=HeuristicDepthEstimator())

    obs = make_obs()
    result = pipeline.process(obs, make_task("chair"))

    assert result.raw_detections == raw_detections
    assert result.detections == [raw_detections[1]]
    assert result.target_detection == raw_detections[1]
    mock_detector.detect.assert_called_once()
    args, kwargs = mock_detector.detect.call_args
    assert args[0] is obs.rgb_image
    assert kwargs == {}


def test_pipeline_matches_single_word_target_to_multi_word_yolo_label():
    raw_detections = [
        Detection(label="potted plant", bbox=[100, 100, 180, 220], confidence=0.69,
                  screen_position="center", clip_score=0.0),
    ]

    mock_detector = MagicMock()
    mock_detector.detect.return_value = raw_detections
    pipeline = PerceptionPipeline(detector=mock_detector, matcher=None,
                                  depth_estimator=HeuristicDepthEstimator())

    result = pipeline.process(make_obs(), make_task("plant"))

    assert result.detections == raw_detections
    assert result.target_found is True
    assert result.target_detection == raw_detections[0]


def test_pipeline_does_not_match_partial_word_target_to_yolo_label():
    raw_detections = [
        Detection(label="potted plant", bbox=[100, 100, 180, 220], confidence=0.69,
                  screen_position="center", clip_score=0.0),
    ]

    mock_detector = MagicMock()
    mock_detector.detect.return_value = raw_detections
    pipeline = PerceptionPipeline(detector=mock_detector, matcher=None,
                                  depth_estimator=HeuristicDepthEstimator())

    result = pipeline.process(make_obs(), make_task("ant"))

    assert result.detections == []
    assert result.target_found is False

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
