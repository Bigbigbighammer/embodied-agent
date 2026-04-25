import pytest
from src.common.schemas import TaskSpec
from src.agent.controllers import ThorController
from src.perception.detector import YOLODetector
from src.perception.depth import HeuristicDepthEstimator
from src.perception.pipeline import PerceptionPipeline
from src.decision.rule_policy import RulePolicy
from src.agent.runner import EpisodeRunner

@pytest.fixture
def runner():
    config = {
        "thor": {"width": 300, "height": 300, "field_of_view": 90},
        "episode": {"max_steps": 20, "success_distance": 1.5},
    }
    controller = ThorController(config)
    detector = YOLODetector(model_name="yolov8n.pt", confidence=0.1)
    depth = HeuristicDepthEstimator()
    pipeline = PerceptionPipeline(detector=detector, matcher=None, depth_estimator=depth)
    policy = RulePolicy()
    runner = EpisodeRunner(controller, pipeline, policy, config)
    yield runner
    controller.stop()

def test_runner_returns_episode_result(runner):
    task = TaskSpec(instruction="Go to the chair", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)
    result = runner.run(task, "FloorPlan1", seed=42)
    assert result.steps > 0
    assert result.steps <= 20
    assert isinstance(result.success, bool)
    assert len(result.actions) == result.steps
    assert result.path_length >= 0
    assert len(result.frames) > 0
