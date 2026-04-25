import os
import time
from openai import OpenAI
from src.decision.base import DecisionPolicy
from src.decision.rule_policy import RulePolicy
from src.common.schemas import TaskSpec, Observation, PerceptionResult, ActionDecision
from src.common.logger import setup_logger

logger = setup_logger("llm_policy")

VALID_ACTIONS = ["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP",
                 "INTERACT_OPEN", "INTERACT_PICKUP", "INTERACT_TOGGLE"]

NAV_ACTIONS = ["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP"]

TURN_ACTIONS = {"TURN_LEFT", "TURN_RIGHT"}


class LLMPolicy(DecisionPolicy):
    def __init__(self, api_key: str = None, model: str = "gpt-5.2", timeout: float = 30.0, max_retries: int = 1):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.name = "llm"
        self._fallback_policy = RulePolicy()

        # Init OpenAI client
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_BASE_URL", None)
        client_kwargs = {"api_key": key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs) if key else None

    def decide(self, task: TaskSpec, observation: Observation,
               perception: PerceptionResult, history: list[ActionDecision]) -> ActionDecision:
        start = time.time()

        # Anti-loop: if oscillating (LEFT-RIGHT alternating) or too many turns without progress, force forward
        loop_action = self._detect_loop(history)
        if loop_action:
            latency = (time.time() - start) * 1000
            logger.info(f"Loop detected, overriding with {loop_action}")
            return ActionDecision(
                action=loop_action,
                reason=f"Breaking oscillation loop",
                policy_name="llm_loop_break",
                latency_ms=latency,
            )

        try:
            prompt = self._build_prompt(task, observation, perception, history)
            response = self._call_llm(prompt)
            action = self._parse_action(response)

            if self._validate(action):
                latency = (time.time() - start) * 1000
                return ActionDecision(action=action, reason=f"LLM chose {action}",
                                       policy_name=self.name, latency_ms=latency)
            else:
                logger.warning(f"Invalid LLM action: {action}, falling back to rule")
                return self._fallback(task, observation, perception, history, start)
        except Exception as e:
            logger.warning(f"LLM error: {e}, falling back to rule")
            return self._fallback(task, observation, perception, history, start)

    def _detect_loop(self, history: list[ActionDecision]) -> str | None:
        """Detect oscillation or excessive turning. Returns override action or None."""
        if len(history) < 4:
            return None

        recent = [h.action for h in history[-6:]]

        # Pattern 1: LEFT-RIGHT-LEFT-RIGHT oscillation (alternating turns)
        if len(recent) >= 4:
            last4 = recent[-4:]
            if last4 in (["TURN_LEFT", "TURN_RIGHT", "TURN_LEFT", "TURN_RIGHT"],
                         ["TURN_RIGHT", "TURN_LEFT", "TURN_RIGHT", "TURN_LEFT"]):
                return "MOVE_FORWARD"

        # Pattern 2: 5+ turns out of last 6 actions with no MOVE_FORWARD
        turn_count = sum(1 for a in recent if a in TURN_ACTIONS)
        forward_count = sum(1 for a in recent if a == "MOVE_FORWARD")
        if turn_count >= 5 and forward_count == 0:
            return "MOVE_FORWARD"

        # Pattern 3: 8+ consecutive turns across longer history
        if len(history) >= 8:
            last8 = [h.action for h in history[-8:]]
            if all(a in TURN_ACTIONS for a in last8):
                return "MOVE_FORWARD"

        return None

    def _build_prompt(self, task, observation, perception, history):
        # Determine available actions
        if task.task_type == "interaction" and task.interact_action:
            interact_action = f"INTERACT_{task.interact_action.upper()}"
            available = NAV_ACTIONS + [interact_action]
        else:
            available = NAV_ACTIONS

        # Summarize detections
        det_summary = ", ".join(f"{d.label}({d.confidence:.2f})" for d in perception.detections) if perception.detections else "None"

        # Summarize recent actions
        recent = [h.action for h in history[-8:]] if history else []

        # Count recent turns vs forwards
        recent_turns = sum(1 for a in recent[-6:] if a in TURN_ACTIONS) if recent else 0
        recent_forwards = sum(1 for a in recent[-6:] if a == "MOVE_FORWARD") if recent else 0

        return f"""You are an indoor navigation agent. Choose the next action to reach the target object.

CRITICAL RULES:
- Do NOT oscillate between TURN_LEFT and TURN_RIGHT. If you just turned one way, do NOT immediately turn back.
- If you have been turning for several steps without finding the target, MOVE_FORWARD to explore new areas.
- Prefer MOVE_FORWARD over turning when the target is not visible and you've already scanned around.
- If target is visible and NEAR, STOP. If target is in center and FAR, MOVE_FORWARD.

Task: {task.instruction}
Target object: {task.target_object}
Detected objects: {det_summary}
Target visible: {perception.target_found}
Target position: {perception.target_detection.screen_position if perception.target_detection else 'N/A'}
Target distance: {perception.distance_level or 'N/A'}
Recent actions (last {len(recent)}): {recent}
Recent turns: {recent_turns}, Recent forwards: {recent_forwards}
Collision: {observation.collision}

Available actions: {', '.join(available)}
Output ONLY one action name, nothing else."""

    def _call_llm(self, prompt: str) -> str:
        if self.client is None:
            raise RuntimeError("OpenAI client not configured")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=20,
            temperature=0.0,
            timeout=self.timeout
        )
        return response.choices[0].message.content.strip()

    def _parse_action(self, response: str) -> str:
        """Extract action name from LLM response."""
        response = response.upper().strip()
        for action in VALID_ACTIONS:
            if action in response:
                return action
        return response  # will fail validation

    def _validate(self, action: str) -> bool:
        return action in VALID_ACTIONS

    def _fallback(self, task, observation, perception, history, start_time):
        """Fall back to rule-based policy"""
        decision = self._fallback_policy.decide(task, observation, perception, history)
        decision.policy_name = "llm_fallback"
        decision.latency_ms = (time.time() - start_time) * 1000
        return decision
