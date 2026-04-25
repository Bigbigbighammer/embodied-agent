import random
from src.decision.base import DecisionPolicy
from src.common.schemas import TaskSpec, Observation, PerceptionResult, ActionDecision
from src.common.logger import setup_logger

logger = setup_logger("rule_policy")

VALID_NAV_ACTIONS = ["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP"]
VALID_INTERACT_ACTIONS = ["INTERACT_OPEN", "INTERACT_PICKUP", "INTERACT_TOGGLE"]


class RulePolicy(DecisionPolicy):
    def __init__(self):
        self.name = "rule"

    def decide(self, task: TaskSpec, observation: Observation,
               perception: PerceptionResult, history: list[ActionDecision]) -> ActionDecision:
        import time
        start = time.time()

        # 1. Check collision override
        if observation.collision and len(history) >= 3:
            recent_collisions = sum(1 for h in history[-3:] if hasattr(h, '_collision') and h._collision)
            if recent_collisions >= 2:
                action = random.choice(["TURN_LEFT", "TURN_RIGHT"])
                return ActionDecision(action=action, reason="Random break after repeated collisions",
                                       policy_name=self.name, latency_ms=(time.time() - start) * 1000)

        # Collision priority: turn left to avoid obstacle
        if observation.collision:
            return ActionDecision(action="TURN_LEFT", reason="Collision detected, turning left",
                                   policy_name=self.name, latency_ms=(time.time() - start) * 1000)

        # 2. Loop detection: if recent actions show repetitive turning
        if len(history) >= 3:
            recent_actions = [h.action for h in history[-4:]] if len(history) >= 4 else [h.action for h in history]
            same_turn = recent_actions[-3:].count(recent_actions[-1]) if len(recent_actions) >= 3 else 0

            if same_turn >= 3:
                # Break the loop
                if recent_actions[-1] == "TURN_LEFT":
                    action = "TURN_RIGHT"
                elif recent_actions[-1] == "TURN_RIGHT":
                    action = "TURN_LEFT"
                else:
                    action = "MOVE_FORWARD"
                return ActionDecision(action=action, reason=f"Breaking loop (repeated {recent_actions[-1]})",
                                       policy_name=self.name, latency_ms=(time.time() - start) * 1000)

        # 3. Core rules
        if not perception.target_found:
            action = "TURN_LEFT"
            reason = "Target not visible, searching"
        elif perception.target_detection.screen_position == "left":
            action = "TURN_LEFT"
            reason = "Target on left side"
        elif perception.target_detection.screen_position == "right":
            action = "TURN_RIGHT"
            reason = "Target on right side"
        elif perception.distance_level in ("FAR", "MEDIUM"):
            action = "MOVE_FORWARD"
            reason = f"Target centered, distance={perception.distance_level}"
        elif perception.distance_level == "NEAR":
            # Check if this is an interaction task
            if task.task_type == "interaction" and task.interact_action:
                action = f"INTERACT_{task.interact_action.upper()}"
                reason = f"Target near, executing {task.interact_action}"
            else:
                action = "STOP"
                reason = "Target reached (NEAR)"
        else:
            # distance_level is None but target found — move forward
            action = "MOVE_FORWARD"
            reason = "Target found but distance unknown"

        return ActionDecision(action=action, reason=reason,
                               policy_name=self.name, latency_ms=(time.time() - start) * 1000)
