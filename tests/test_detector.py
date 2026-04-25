import numpy as np
from src.perception.detector import YOLODetector, YOLO_TO_THOR, THOR_TO_YOLO

def test_yolo_to_thor_mapping():
    assert YOLO_TO_THOR["couch"] == "Sofa"
    assert YOLO_TO_THOR["tv"] == "Television"
    assert YOLO_TO_THOR["refrigerator"] == "Fridge"

def test_thor_to_yolo_reverse():
    assert "couch" in THOR_TO_YOLO["Sofa"]
    assert "tv" in THOR_TO_YOLO["Television"]

def test_detector_init():
    detector = YOLODetector(model_name="yolov8n.pt", confidence=0.3)
    assert detector is not None
    assert detector.confidence == 0.3

def test_detector_returns_detections():
    img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    detector = YOLODetector(model_name="yolov8n.pt", confidence=0.1)
    detections = detector.detect(img)
    assert isinstance(detections, list)
    for d in detections:
        assert d.label
        assert len(d.bbox) == 4
        assert d.confidence > 0
        assert d.screen_position in ("left", "center", "right")
        assert d.clip_score == 0.0

def test_detector_with_target_classes():
    img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    detector = YOLODetector(model_name="yolov8n.pt", confidence=0.1)
    detections = detector.detect(img, target_classes=["chair"])
    assert isinstance(detections, list)
    # Only chair detections should be returned (may be empty for random image)
    for d in detections:
        assert d.label.lower() == "chair" or YOLO_TO_THOR.get(d.label, "").lower() == "chair"
