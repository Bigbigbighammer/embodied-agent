import numpy as np
from unittest.mock import patch, MagicMock
from src.perception.matcher import CLIPMatcher
from src.common.schemas import Detection

def test_matcher_returns_highest_score():
    """With mocked CLIP, verify matcher returns the detection with highest score"""
    matcher = CLIPMatcher(model_name="ViT-B/32")
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    detections = [
        Detection(label="chair", bbox=[0,0,100,100], confidence=0.9,
                  screen_position="left", clip_score=0.0),
        Detection(label="sofa", bbox=[100,100,200,200], confidence=0.8,
                  screen_position="center", clip_score=0.0),
    ]
    with patch.object(matcher, '_compute_clip_scores', return_value=[0.85, 0.40]):
        result = matcher.match("Go to the chair", img, detections)
    assert result.label == "chair"
    assert result.clip_score == 0.85

def test_matcher_no_detections():
    matcher = CLIPMatcher(model_name="ViT-B/32")
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    result = matcher.match("Go to the chair", img, [])
    assert result is None

def test_matcher_updates_clip_scores():
    """All detections should have clip_score updated"""
    matcher = CLIPMatcher(model_name="ViT-B/32")
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    detections = [
        Detection(label="chair", bbox=[0,0,100,100], confidence=0.9,
                  screen_position="left", clip_score=0.0),
        Detection(label="sofa", bbox=[100,100,200,200], confidence=0.8,
                  screen_position="center", clip_score=0.0),
    ]
    with patch.object(matcher, '_compute_clip_scores', return_value=[0.9, 0.3]):
        matcher.match("Find the chair", img, detections)
    assert detections[0].clip_score == 0.9
    assert detections[1].clip_score == 0.3
