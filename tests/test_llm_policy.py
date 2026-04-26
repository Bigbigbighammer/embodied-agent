from unittest.mock import patch, MagicMock
from src.decision.llm_policy import LLMPolicy
from src.common.schemas import TaskSpec, Observation, PerceptionResult, Detection, ActionDecision

import numpy as np


def make_task():
    return TaskSpec(instruction="Go to the chair", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)


def make_observation(collision=False, step=0):
    return Observation(
        rgb_image=np.zeros((300, 300, 3), dtype=np.uint8),
        step=step, scene_name="FloorPlan1",
        agent_position={"x": 0, "y": 0, "z": 0},
        agent_heading=90.0, collision=collision
    )


def make_perception(target_found=True, position="center", distance="NEAR"):
    if target_found:
        det = Detection(label="chair", bbox=[100,100,200,200], confidence=0.9,
                        screen_position=position, clip_score=0.85)
    else:
        det = None
    return PerceptionResult(
        detections=[det] if det else [],
        target_found=target_found,
        target_detection=det,
        distance_level=distance if target_found else None
    )


def test_llm_returns_valid_action():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    with patch.object(policy, '_call_llm', return_value="MOVE_FORWARD"):
        decision = policy.decide(make_task(), make_observation(), make_perception(True, "center", "FAR"), [])
    assert decision.action == "MOVE_FORWARD"
    assert decision.policy_name == "llm"


def test_llm_invalid_action_fallback():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    with patch.object(policy, '_call_llm', return_value="JUMP"):
        decision = policy.decide(make_task(), make_observation(), make_perception(True, "center", "FAR"), [])
    assert decision.policy_name == "llm_fallback"
    assert decision.action in ("MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP")


def test_llm_timeout_fallback():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    with patch.object(policy, '_call_llm', side_effect=TimeoutError()):
        decision = policy.decide(make_task(), make_observation(), make_perception(True, "center", "FAR"), [])
    assert decision.policy_name == "llm_fallback"


def test_action_validation():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    assert policy._validate("MOVE_FORWARD")
    assert policy._validate("STOP")
    assert policy._validate("INTERACT_OPEN")
    assert not policy._validate("JUMP")
    assert not policy._validate("RUN")


def test_system_prompt_includes_navigation_actions():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    sys_prompt = policy._build_system_prompt(make_task())
    assert "MOVE_FORWARD" in sys_prompt
    assert "STOP" in sys_prompt


def test_system_prompt_includes_interact_actions():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    task = TaskSpec(instruction="Open the fridge", task_type="interaction",
                    target_object="fridge", target_attributes=[], interact_action="open")
    sys_prompt = policy._build_system_prompt(task)
    assert "INTERACT_OPEN" in sys_prompt


def test_parse_action_extracts_from_text():
    policy = LLMPolicy(api_key="test-key")
    assert policy._parse_action("I choose MOVE_FORWARD") == "MOVE_FORWARD"
    assert policy._parse_action("TURN_LEFT") == "TURN_LEFT"
    assert policy._parse_action("stop") == "STOP"


def test_conversation_memory_grows():
    """Verify messages accumulate across calls."""
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    with patch.object(policy, '_call_llm', return_value="MOVE_FORWARD"):
        policy.decide(make_task(), make_observation(), make_perception(False), [])
        assert len(policy._messages) >= 3  # system + user + assistant
        policy.decide(make_task(), make_observation(step=1), make_perception(False), [])
        assert len(policy._messages) >= 5  # system + 2*(user + assistant)


def test_conversation_memory_resets_on_new_task():
    """Verify messages reset when task changes."""
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    task1 = make_task()
    task2 = TaskSpec(instruction="Find the sofa", task_type="navigation",
                     target_object="sofa", target_attributes=[], interact_action=None)
    with patch.object(policy, '_call_llm', return_value="MOVE_FORWARD"):
        policy.decide(task1, make_observation(), make_perception(False), [])
        msgs_after_task1 = len(policy._messages)
        policy.decide(task2, make_observation(), make_perception(False), [])
        # Should have reset and started fresh for task2
        assert len(policy._messages) < msgs_after_task1 + 3


def test_observation_message_includes_collision():
    """Verify collision info appears in observation message."""
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    obs = make_observation(collision=True)
    msg = policy._build_observation_message(obs, make_perception(False), [])
    assert "COLLISION" in msg
