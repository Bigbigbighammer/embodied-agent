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
            result = "NEAR"
        elif area_ratio > self.far_threshold:
            result = "MEDIUM"
        else:
            result = "FAR"

        logger.info(f"Heuristic depth: bbox_area={bbox_area}, img_area={img_area}, "
                     f"ratio={area_ratio:.4f} -> {result}")
        return result


class DepthAnythingEstimator(DepthEstimator):
    """Depth estimation using Depth Anything V2 model with lazy loading.

    Falls back to HeuristicDepthEstimator if the model cannot be loaded
    (e.g. missing package, insufficient VRAM, CUDA unavailable).
    """

    def __init__(self, near_threshold: float = 0.4, far_threshold: float = 0.7,
                 model_name: str = "depth_anything_v2_vits"):
        self.near_threshold = near_threshold
        self.far_threshold = far_threshold
        self.model_name = model_name
        self._model = None
        self._fallback = None
        self._load_attempted = False

    def _try_load_model(self):
        """Attempt to load the Depth Anything V2 model.

        Sets self._model on success, or self._fallback on failure.
        Only called once (lazy loading).
        """
        if self._load_attempted:
            return
        self._load_attempted = True

        try:
            import torch
            from depth_anything_v2.dpt import DepthAnythingV2

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                logger.warning("CUDA not available, falling back to heuristic depth estimator")
                self._fallback = HeuristicDepthEstimator()
                return

            model_configs = {
                "depth_anything_v2_vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
                "depth_anything_v2_vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
                "depth_anything_v2_vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
            }

            if self.model_name not in model_configs:
                logger.warning(f"Unknown model name '{self.model_name}', falling back to heuristic")
                self._fallback = HeuristicDepthEstimator()
                return

            cfg = model_configs[self.model_name]
            self._model = DepthAnythingV2(**cfg)
            self._model.load_state_dict(torch.hub.load_state_dict_from_url(
                f"https://huggingface.co/depth-anything/Depth-Anything-V2-{cfg['encoder'].replace('vit','ViT')}/resolve/main/{self.model_name}.pth",
                map_location="cpu",
            ))
            self._model = self._model.to(device).eval()
            logger.info(f"Depth Anything V2 loaded: {self.model_name} on {device}")

        except Exception as e:
            logger.warning(f"Failed to load Depth Anything V2 ({e}), falling back to heuristic")
            self._fallback = HeuristicDepthEstimator()

    def estimate(self, image: np.ndarray, detection: Detection | None) -> str | None:
        """Run depth inference and classify distance within detection bbox.

        Returns 'NEAR', 'MEDIUM', 'FAR', or None.
        """
        if detection is None:
            return None

        # Lazy-load model on first call
        self._try_load_model()

        # If model failed to load, use fallback
        if self._fallback is not None:
            return self._fallback.estimate(image, detection)

        # Run depth inference (model expects RGB, image is already RGB)
        import torch
        with torch.no_grad():
            depth_map = self._model.infer_image(image)

        # Average depth within detection bbox
        x1, y1, x2, y2 = [int(v) for v in detection.bbox]
        h, w = depth_map.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return "FAR"

        bbox_depth = depth_map[y1:y2, x1:x2]
        avg_depth = float(np.mean(bbox_depth))

        # Normalize depth to [0, 1] range relative to full image
        full_mean = float(np.mean(depth_map))
        if full_mean > 0:
            norm_depth = avg_depth / full_mean
        else:
            norm_depth = 0.5

        # Map normalized depth to distance categories
        # Smaller depth values = closer, larger = farther
        if norm_depth < self.near_threshold:
            return "NEAR"
        elif norm_depth < self.far_threshold:
            return "MEDIUM"
        else:
            return "FAR"
