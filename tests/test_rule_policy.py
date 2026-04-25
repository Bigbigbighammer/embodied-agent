from src.decision.rule_policy import RulePolicy
from src.common.schemas import TaskSpec, Observation, PerceptionResult, Detection, ActionDecision

def make_task():
    return TaskSpec(instruction="Go to the chair", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)

def make_obs(collision=False):
    return Observation(rgb_image=None, step=0, scene_name="FloorPlan1",
                       agent_position={"x":0,"y":0,"z":0}, agent_heading=0.0, collision=collision)

def test_target_not_found_rotate():
    policy = RulePolicy()
    perception = PerceptionResult(detections=[], target_found=False,
                                   target_detection=None, distance_level=None)
    decision = policy.decide(make_task(), make_obs(), perception, [])
    assert decision.action == "TURN_LEFT"
    assert decision.policy_name == "rule"

def test_target_left_turn_left():
    policy = RulePolicy()
    det = Detection(label="chair", bbox=[10,10,50,50], confidence=0.9,
                    screen_position="left", clip_score=0.0)
    perception = PerceptionResult(detections=[det], target_found=True,
                                   target_detection=det, distance_level="FAR")
    decision = policy.decide(make_task(), make_obs(), perception, [])
    assert decision.action == "TURN_LEFT"

def test_target_right_turn_right():
    policy = RulePolicy()
    det = Detection(label="chair", bbox=[250,10,290,50], confidence=0.9,
                    screen_position="right", clip_score=0.0)
    perception = PerceptionResult(detections=[det], target_found=True,
                                   target_detection=det, distance_level="FAR")
    decision = policy.decide(make_task(), make_obs(), perception, [])
    assert decision.action == "TURN_RIGHT"

def test_target_center_far_forward():
    policy = RulePolicy()
    det = Detection(label="chair", bbox=[120,120,180,180], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    perception = PerceptionResult(detections=[det], target_found=True,
                                   target_detection=det, distance_level="FAR")
    decision = policy.decide(make_task(), make_obs(), perception, [])
    assert decision.action == "MOVE_FORWARD"

def test_target_center_near_stop():
    policy = RulePolicy()
    det = Detection(label="chair", bbox=[50,50,250,250], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    perception = PerceptionResult(detections=[det], target_found=True,
                                   target_detection=det, distance_level="NEAR")
    decision = policy.decide(make_task(), make_obs(), perception, [])
    assert decision.action == "STOP"

def test_collision_priority():
    policy = RulePolicy()
    det = Detection(label="chair", bbox=[120,120,180,180], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    perception = PerceptionResult(detections=[det], target_found=True,
                                   target_detection=det, distance_level="FAR")
    decision = policy.decide(make_task(), make_obs(collision=True), perception, [])
    assert decision.action == "TURN_LEFT"

def test_loop_detection():
    policy = RulePolicy()
    perception = PerceptionResult(detections=[], target_found=False,
                                   target_detection=None, distance_level=None)
    history = [
        ActionDecision(action="TURN_LEFT", reason="", policy_name="rule", latency_ms=0),
        ActionDecision(action="TURN_LEFT", reason="", policy_name="rule", latency_ms=0),
        ActionDecision(action="TURN_LEFT", reason="", policy_name="rule", latency_ms=0),
    ]
    decision = policy.decide(make_task(), make_obs(), perception, history)
    assert decision.action != "TURN_LEFT"  # should break the loop

def test_interaction_task_near():
    policy = RulePolicy()
    task = TaskSpec(instruction="Open the fridge", task_type="interaction",
                    target_object="fridge", target_attributes=[], interact_action="open")
    det = Detection(label="refrigerator", bbox=[50,50,250,250], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    perception = PerceptionResult(detections=[det], target_found=True,
                                   target_detection=det, distance_level="NEAR")
    decision = policy.decide(task, make_obs(), perception, [])
    assert decision.action == "INTERACT_OPEN"
