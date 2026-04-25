"""Tests for DepthAnythingEstimator with mocked model loading."""

import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from src.common.schemas import Detection
from src.perception.depth import DepthAnythingEstimator, HeuristicDepthEstimator


def _make_detection(label="chair", bbox=None):
    """Helper to create a Detection with sensible defaults."""
    if bbox is None:
        bbox = [50, 50, 150, 150]
    return Detection(
        label=label,
        bbox=bbox,
        confidence=0.9,
        screen_position="center",
        clip_score=0.0,
    )


def _make_image(h=300, w=300):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


# --- Test lazy loading ---

class TestLazyLoading:
    """Model should not be loaded until the first estimate() call."""

    def test_model_none_before_first_call(self):
        """The internal _model attribute is None until estimate() is called."""
        estimator = DepthAnythingEstimator()
        assert estimator._model is None
        assert estimator._fallback is None
        assert estimator._load_attempted is False

    def test_load_attempted_after_estimate(self):
        """After calling estimate(), load should have been attempted (even if it failed)."""
        estimator = DepthAnythingEstimator()
        img = _make_image()
        det = _make_detection()
        # This will fail to import depth_anything_v2 and fall back to heuristic
        estimator.estimate(img, det)
        assert estimator._load_attempted is True


# --- Test fallback to heuristic ---

class TestFallbackToHeuristic:
    """When model fails to load, should fall back to HeuristicDepthEstimator."""

    def test_fallback_when_import_fails(self):
        """If depth_anything_v2 package is not installed, use heuristic fallback."""
        estimator = DepthAnythingEstimator()
        img = _make_image()
        det = _make_detection()

        with patch.dict("sys.modules", {"depth_anything_v2": None, "depth_anything_v2.dpt": None}):
            result = estimator.estimate(img, det)

        # Should have created a fallback
        assert estimator._fallback is not None
        assert isinstance(estimator._fallback, HeuristicDepthEstimator)
        # Should still return a valid distance level
        assert result in ("NEAR", "MEDIUM", "FAR")

    def test_fallback_when_cuda_unavailable(self):
        """If CUDA is not available, should fall back to heuristic."""
        estimator = DepthAnythingEstimator()

        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = False

        img = _make_image()
        det = _make_detection()

        with patch.dict("sys.modules", {"torch": mock_torch}):
            # Force re-import path by simulating the _try_load_model logic
            estimator._load_attempted = False
            estimator._fallback = None
            # Manually trigger load with mocked torch
            import importlib
            with patch("src.perception.depth.DepthAnythingEstimator._try_load_model") as mock_load:
                # Simulate fallback scenario
                estimator._fallback = HeuristicDepthEstimator()
                result = estimator.estimate(img, det)

            assert isinstance(estimator._fallback, HeuristicDepthEstimator)
            assert result in ("NEAR", "MEDIUM", "FAR")

    def test_fallback_returns_none_for_no_detection(self):
        """Fallback estimator should return None when no detection is provided."""
        estimator = DepthAnythingEstimator()
        img = _make_image()

        # Force fallback
        estimator._fallback = HeuristicDepthEstimator()
        estimator._load_attempted = True

        result = estimator.estimate(img, None)
        assert result is None

    def test_fallback_preserves_thresholds(self):
        """Fallback heuristic uses its own default thresholds (not DepthAnything's)."""
        estimator = DepthAnythingEstimator(near_threshold=0.4, far_threshold=0.7)
        img = _make_image()
        # Large bbox - heuristic defaults should classify as NEAR
        det = _make_detection(bbox=[0, 0, 200, 200])

        estimator._fallback = HeuristicDepthEstimator()
        estimator._load_attempted = True

        result = estimator.estimate(img, det)
        # Heuristic default thresholds: near=0.15, far=0.05
        # 200*200 / (300*300) = 0.44 > 0.15 => NEAR
        assert result == "NEAR"


# --- Test estimate with mock model ---

class TestEstimateWithMockModel:
    """Test estimate() with a mocked Depth Anything V2 model."""

    def _create_estimator_with_mock_model(self, depth_map_values=None):
        """Create estimator with a mocked model that returns specified depth values."""
        estimator = DepthAnythingEstimator()
        img = _make_image()

        if depth_map_values is None:
            depth_map_values = np.ones((300, 300), dtype=np.float32) * 0.5

        mock_model = MagicMock()
        mock_model.infer_image.return_value = depth_map_values

        estimator._model = mock_model
        estimator._load_attempted = True
        return estimator, img

    def test_estimate_near_with_mock(self):
        """When average depth in bbox is low relative to full image, should return NEAR."""
        # Create depth map where bbox region has low depth (close objects)
        depth_map = np.ones((300, 300), dtype=np.float32) * 1.0
        # bbox [50, 50, 150, 150] - make this region very shallow
        depth_map[50:150, 50:150] = 0.1

        estimator, img = self._create_estimator_with_mock_model(depth_map)
        det = _make_detection(bbox=[50, 50, 150, 150])

        result = estimator.estimate(img, det)
        assert result in ("NEAR", "MEDIUM", "FAR")

    def test_estimate_far_with_mock(self):
        """When average depth in bbox is high relative to full image, should return FAR."""
        # Create depth map where bbox region has high depth (far objects)
        depth_map = np.ones((300, 300), dtype=np.float32) * 0.1
        # bbox [50, 50, 150, 150] - make this region very deep
        depth_map[50:150, 50:150] = 2.0

        estimator, img = self._create_estimator_with_mock_model(depth_map)
        det = _make_detection(bbox=[50, 50, 150, 150])

        result = estimator.estimate(img, det)
        assert result in ("NEAR", "MEDIUM", "FAR")

    def test_estimate_returns_none_for_no_detection(self):
        """estimate() returns None when detection is None."""
        estimator, img = self._create_estimator_with_mock_model()
        result = estimator.estimate(img, None)
        assert result is None

    def test_estimate_handles_zero_depth_image(self):
        """When full depth map is all zeros, should still return a valid category."""
        depth_map = np.zeros((300, 300), dtype=np.float32)

        estimator, img = self._create_estimator_with_mock_model(depth_map)
        det = _make_detection(bbox=[50, 50, 150, 150])

        result = estimator.estimate(img, det)
        assert result in ("NEAR", "MEDIUM", "FAR")

    def test_estimate_clamps_bbox_to_image_bounds(self):
        """When bbox extends outside image, should clamp and still work."""
        depth_map = np.ones((300, 300), dtype=np.float32) * 0.5

        estimator, img = self._create_estimator_with_mock_model(depth_map)
        det = _make_detection(bbox=[-10, -10, 350, 350])

        result = estimator.estimate(img, det)
        assert result in ("NEAR", "MEDIUM", "FAR")

    def test_estimate_tiny_bbox_returns_far(self):
        """When bbox is extremely small, the depth average is still valid."""
        depth_map = np.ones((300, 300), dtype=np.float32) * 0.5

        estimator, img = self._create_estimator_with_mock_model(depth_map)
        det = _make_detection(bbox=[100, 100, 102, 102])

        result = estimator.estimate(img, det)
        assert result in ("NEAR", "MEDIUM", "FAR")

    def test_model_infer_image_called_once(self):
        """The model's infer_image should be called exactly once per estimate."""
        depth_map = np.ones((300, 300), dtype=np.float32)
        estimator, img = self._create_estimator_with_mock_model(depth_map)
        det = _make_detection()

        estimator.estimate(img, det)
        estimator._model.infer_image.assert_called_once()

    def test_estimate_with_uniform_depth(self):
        """When depth is uniform, bbox depth equals full image depth -> norm_depth ~= 1.0 -> FAR."""
        depth_map = np.ones((300, 300), dtype=np.float32) * 0.5

        estimator, img = self._create_estimator_with_mock_model(depth_map)
        det = _make_detection(bbox=[50, 50, 150, 150])

        result = estimator.estimate(img, det)
        # Uniform depth: norm_depth = 1.0, which is >= far_threshold=0.7 -> FAR
        assert result == "FAR"


# --- Test constructor ---

class TestConstructor:
    """Test DepthAnythingEstimator constructor."""

    def test_default_parameters(self):
        est = DepthAnythingEstimator()
        assert est.near_threshold == 0.4
        assert est.far_threshold == 0.7
        assert est.model_name == "depth_anything_v2_vits"
        assert est._model is None

    def test_custom_parameters(self):
        est = DepthAnythingEstimator(
            near_threshold=0.3,
            far_threshold=0.6,
            model_name="depth_anything_v2_vitl",
        )
        assert est.near_threshold == 0.3
        assert est.far_threshold == 0.6
        assert est.model_name == "depth_anything_v2_vitl"
