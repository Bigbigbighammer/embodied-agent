"""Tests for all dataclass schemas in src/common/schemas.py"""

import numpy as np
import pytest

from src.common.schemas import (
    TaskSpec,
    Observation,
    Detection,
    PerceptionResult,
    ActionDecision,
    EpisodeResult,
)


class TestTaskSpec:
    """Tests for TaskSpec dataclass."""

    def test_navigation_task(self):
        """Create a TaskSpec for navigation and verify fields."""
        task = TaskSpec(
            instruction="Go to the chair",
            task_type="navigation",
            target_object="chair",
            target_attributes=["red"],
            interact_action=None,
        )
        assert task.instruction == "Go to the chair"
        assert task.task_type == "navigation"
        assert task.target_object == "chair"
        assert task.target_attributes == ["red"]
        assert task.interact_action is None

    def test_interaction_task(self):
        """Create a TaskSpec for interaction and verify interact_action."""
        task = TaskSpec(
            instruction="Open the fridge",
            task_type="interaction",
            target_object="fridge",
            target_attributes=[],
            interact_action="open",
        )
        assert task.instruction == "Open the fridge"
        assert task.task_type == "interaction"
        assert task.target_object == "fridge"
        assert task.target_attributes == []
        assert task.interact_action == "open"


class TestObservation:
    """Tests for Observation dataclass."""

    def test_observation_with_numpy_array(self):
        """Create an Observation with a numpy array and verify shape."""
        rgb = np.zeros((300, 300, 3), dtype=np.uint8)
        obs = Observation(
            rgb_image=rgb,
            step=5,
            scene_name="FloorPlan1",
            agent_position={"x": 1.0, "y": 0.0, "z": 2.0},
            agent_heading=90.0,
            collision=False,
        )
        assert obs.rgb_image.shape == (300, 300, 3)
        assert obs.step == 5
        assert obs.scene_name == "FloorPlan1"
        assert obs.agent_position == {"x": 1.0, "y": 0.0, "z": 2.0}
        assert obs.agent_heading == 90.0
        assert obs.collision is False


class TestDetection:
    """Tests for Detection dataclass."""

    def test_detection_all_fields(self):
        """Create a Detection and verify all fields."""
        det = Detection(
            label="chair",
            bbox=[10.0, 20.0, 100.0, 200.0],
            confidence=0.95,
            screen_position="center",
            clip_score=0.88,
        )
        assert det.label == "chair"
        assert det.bbox == [10.0, 20.0, 100.0, 200.0]
        assert det.confidence == 0.95
        assert det.screen_position == "center"
        assert det.clip_score == 0.88


class TestPerceptionResult:
    """Tests for PerceptionResult dataclass."""

    def test_perception_result_target_found(self):
        """Create a PerceptionResult with target found and verify."""
        detection = Detection(
            label="chair",
            bbox=[10.0, 20.0, 100.0, 200.0],
            confidence=0.92,
            screen_position="center",
            clip_score=0.90,
        )
        result = PerceptionResult(
            detections=[detection],
            target_found=True,
            target_detection=detection,
            distance_level="NEAR",
        )
        assert result.target_found is True
        assert result.target_detection is not None
        assert result.target_detection.label == "chair"
        assert result.distance_level == "NEAR"
        assert len(result.detections) == 1

    def test_perception_result_target_not_found(self):
        """Create a PerceptionResult with no target found."""
        result = PerceptionResult(
            detections=[],
            target_found=False,
            target_detection=None,
            distance_level=None,
        )
        assert result.target_found is False
        assert result.target_detection is None
        assert result.distance_level is None
        assert len(result.detections) == 0


class TestActionDecision:
    """Tests for ActionDecision dataclass."""

    def test_action_decision_fields(self):
        """Create an ActionDecision and verify fields."""
        decision = ActionDecision(
            action="MOVE_FORWARD",
            reason="Target is directly ahead",
            policy_name="rule",
            latency_ms=12.5,
        )
        assert decision.action == "MOVE_FORWARD"
        assert decision.reason == "Target is directly ahead"
        assert decision.policy_name == "rule"
        assert decision.latency_ms == 12.5


class TestEpisodeResult:
    """Tests for EpisodeResult dataclass."""

    def test_episode_result_with_spl(self):
        """Create an EpisodeResult with SPL calculation and verify spl == 0.8."""
        task = TaskSpec(
            instruction="Go to the chair",
            task_type="navigation",
            target_object="chair",
            target_attributes=[],
            interact_action=None,
        )
        action = ActionDecision(
            action="STOP",
            reason="Reached target",
            policy_name="rule",
            latency_ms=5.0,
        )

        # SPL = shortest_path / max(shortest_path, path_length)
        # For SPL == 0.8: shortest_path / max(shortest_path, path_length) = 0.8
        # If shortest_path = 10, path_length = 12.5:
        # SPL = 10 / max(10, 12.5) = 10 / 12.5 = 0.8
        shortest_path = 10.0
        path_length = 12.5
        spl = shortest_path / max(shortest_path, path_length)

        result = EpisodeResult(
            task=task,
            success=True,
            steps=15,
            path_length=path_length,
            shortest_path=shortest_path,
            spl=spl,
            actions=[action],
            frames=[np.zeros((300, 300, 3), dtype=np.uint8) for _ in range(15)],
            video_path="outputs/episode_001.mp4",
        )
        assert result.spl == pytest.approx(0.8)
        assert result.success is True
        assert result.steps == 15
        assert result.path_length == 12.5
        assert result.shortest_path == 10.0
        assert len(result.actions) == 1
        assert len(result.frames) == 15
        assert result.video_path == "outputs/episode_001.mp4"
