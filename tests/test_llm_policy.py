from unittest.mock import patch, MagicMock
from src.decision.llm_policy import LLMPolicy
from src.common.schemas import TaskSpec, Observation, PerceptionResult, Detection, ActionDecision

def make_task():
    return TaskSpec(instruction="Go to the chair", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)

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
        decision = policy.decide(make_task(), MagicMock(), make_perception(True, "center", "FAR"), [])
    assert decision.action == "MOVE_FORWARD"
    assert decision.policy_name == "llm"

def test_llm_invalid_action_fallback():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    with patch.object(policy, '_call_llm', return_value="JUMP"):
        decision = policy.decide(make_task(), MagicMock(), make_perception(True, "center", "FAR"), [])
    assert decision.policy_name == "llm_fallback"
    assert decision.action in ("MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP")

def test_llm_timeout_fallback():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    with patch.object(policy, '_call_llm', side_effect=TimeoutError()):
        decision = policy.decide(make_task(), MagicMock(), make_perception(True, "center", "FAR"), [])
    assert decision.policy_name == "llm_fallback"

def test_action_validation():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    assert policy._validate("MOVE_FORWARD")
    assert policy._validate("STOP")
    assert policy._validate("INTERACT_OPEN")
    assert not policy._validate("JUMP")
    assert not policy._validate("RUN")

def test_prompt_includes_available_actions_navigation():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    prompt = policy._build_prompt(make_task(), make_perception(True, "center", "FAR"), [])
    assert "MOVE_FORWARD" in prompt
    assert "STOP" in prompt

def test_prompt_includes_interact_actions():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    task = TaskSpec(instruction="Open the fridge", task_type="interaction",
                    target_object="fridge", target_attributes=[], interact_action="open")
    prompt = policy._build_prompt(task, make_perception(True, "center", "NEAR"), [])
    assert "INTERACT_OPEN" in prompt

def test_parse_action_extracts_from_text():
    policy = LLMPolicy(api_key="test-key")
    assert policy._parse_action("I choose MOVE_FORWARD") == "MOVE_FORWARD"
    assert policy._parse_action("TURN_LEFT") == "TURN_LEFT"
    assert policy._parse_action("stop") == "STOP"
