import pytest
from src.common.schemas import TaskSpec, ActionDecision, EpisodeResult
from src.evaluation.metrics import compute_success_rate, compute_spl, compute_avg_steps, compute_avg_decision_time, classify_failure

def make_result(success, steps, path_length=5.0, shortest_path=4.0):
    task = TaskSpec(instruction="test", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)
    actions = [ActionDecision(action="MOVE_FORWARD", reason="moving", policy_name="rule", latency_ms=50.0)
               for _ in range(steps)]
    spl = shortest_path / max(path_length, shortest_path) if success else 0.0
    return EpisodeResult(
        task=task, success=success, steps=steps,
        path_length=path_length, shortest_path=shortest_path, spl=spl,
        actions=actions, frames=[], video_path=None
    )

def test_success_rate():
    results = [make_result(True, 5), make_result(True, 8), make_result(False, 20)]
    assert compute_success_rate(results) == pytest.approx(2/3, abs=0.01)

def test_success_rate_all_fail():
    results = [make_result(False, 10), make_result(False, 15)]
    assert compute_success_rate(results) == 0.0

def test_spl():
    results = [make_result(True, 5, 5.0, 4.0)]
    spl = compute_spl(results)
    assert spl == pytest.approx(4.0 / 5.0, abs=0.01)

def test_spl_with_failures():
    results = [make_result(True, 5, 5.0, 4.0), make_result(False, 20, 10.0, 4.0)]
    spl = compute_spl(results)
    assert spl == pytest.approx(4.0 / 5.0 / 2, abs=0.01)

def test_avg_steps():
    results = [make_result(True, 5), make_result(True, 8)]
    assert compute_avg_steps(results) == 6.5

def test_avg_decision_time():
    results = [make_result(True, 4), make_result(True, 6)]
    # Each action has latency_ms=50.0
    assert compute_avg_decision_time(results) == 50.0

def test_classify_failure_not_loop():
    result = make_result(False, 5)
    failure_type = classify_failure(result)
    assert isinstance(failure_type, str)
