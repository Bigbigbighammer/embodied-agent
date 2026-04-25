import numpy as np
from ultralytics import YOLO
from src.common.schemas import Detection
from src.common.logger import setup_logger

logger = setup_logger("detector")

# YOLO COCO class names -> AI2-THOR object type names
YOLO_TO_THOR = {
    "tv": "Television", "tvmonitor": "Television",
    "couch": "Sofa", "sofa": "Sofa",
    "chair": "Chair", "dining table": "DiningTable",
    "refrigerator": "Fridge", "microwave": "Microwave",
    "oven": "StoveBurner", "toaster": "Toaster",
    "sink": "Sink", "toilet": "Toilet",
    "bed": "Bed", "potted plant": "HousePlant",
    "book": "Book", "cup": "Mug", "bowl": "Bowl",
    "bottle": "Bottle", "remote": "RemoteControl",
    "cell phone": "CellPhone", "laptop": "Laptop",
}

# Reverse mapping: THOR name -> YOLO names
THOR_TO_YOLO = {}
for yolo_name, thor_name in YOLO_TO_THOR.items():
    if thor_name not in THOR_TO_YOLO:
        THOR_TO_YOLO[thor_name] = []
    THOR_TO_YOLO[thor_name].append(yolo_name)


class YOLODetector:
    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.3):
        self.model = YOLO(model_name)
        self.confidence = confidence
        logger.info(f"YOLO detector loaded: {model_name}, confidence={confidence}")

    def detect(self, image: np.ndarray, target_classes: list[str] = None) -> list[Detection]:
        """Run YOLO detection on image, return list of Detection objects.

        Args:
            image: RGB image (HxWx3, uint8)
            target_classes: If provided, filter detections to only these YOLO class names.
                           Also checks THOR equivalents via YOLO_TO_THOR mapping.
        """
        results = self.model(image, conf=self.confidence, verbose=False)
        detections = []

        img_h, img_w = image.shape[:2]

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                label = result.names[int(box.cls[0])]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Check if this detection matches target classes
                if target_classes:
                    thor_name = YOLO_TO_THOR.get(label, label)
                    # Check both YOLO label and THOR name against targets
                    if not any(
                        tc.lower() in (label.lower(), thor_name.lower())
                        for tc in target_classes
                    ):
                        continue

                # Determine screen position from bbox center x
                center_x = (x1 + x2) / 2
                if center_x < img_w / 3:
                    screen_pos = "left"
                elif center_x < 2 * img_w / 3:
                    screen_pos = "center"
                else:
                    screen_pos = "right"

                detections.append(Detection(
                    label=label,
                    bbox=[x1, y1, x2, y2],
                    confidence=conf,
                    screen_position=screen_pos,
                    clip_score=0.0  # will be updated by CLIP matcher later
                ))

        return detections
