from abc import ABC, abstractmethod
import numpy as np
from src.common.schemas import Detection
from src.common.logger import setup_logger

logger = setup_logger("depth")


class DepthEstimator(ABC):
    @abstractmethod
    def estimate(self, image: np.ndarray, detection: Detection | None) -> str | None:
        """Estimate distance level: 'NEAR', 'MEDIUM', 'FAR', or None"""
        ...


class HeuristicDepthEstimator(DepthEstimator):
    """Distance estimation based on detection bounding box area ratio."""

    def __init__(self, near_threshold: float = 0.15, far_threshold: float = 0.05):
        self.near_threshold = near_threshold
        self.far_threshold = far_threshold

    def estimate(self, image: np.ndarray, detection: Detection | None) -> str | None:
        if detection is None:
            return None

        img_h, img_w = image.shape[:2]
        img_area = img_h * img_w

        x1, y1, x2, y2 = detection.bbox
        bbox_area = (x2 - x1) * (y2 - y1)
        area_ratio = bbox_area / img_area

        if area_ratio > self.near_threshold:
            return "NEAR"
        elif area_ratio > self.far_threshold:
            return "MEDIUM"
        else:
            return "FAR"
