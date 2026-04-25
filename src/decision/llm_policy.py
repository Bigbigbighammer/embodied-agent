import json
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


class LLMPolicy(DecisionPolicy):
    def __init__(self, api_key: str = None, model: str = "gpt-5.2", timeout: float = 2.0, max_retries: int = 1):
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

        try:
            prompt = self._build_prompt(task, perception, history)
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

    def _build_prompt(self, task, perception, history):
        # Determine available actions
        if task.task_type == "interaction" and task.interact_action:
            interact_action = f"INTERACT_{task.interact_action.upper()}"
            available = NAV_ACTIONS + [interact_action]
        else:
            available = NAV_ACTIONS

        # Summarize detections
        det_summary = ", ".join(f"{d.label}({d.confidence:.2f})" for d in perception.detections) if perception.detections else "None"

        # Summarize recent actions
        recent = [h.action for h in history[-5:]] if history else []

        return f"""You are an indoor navigation agent. Choose the next action based on the information below.

Task: {task.instruction}
Target object: {task.target_object}
Detected objects: {det_summary}
Target visible: {perception.target_found}
Target position: {perception.target_detection.screen_position if perception.target_detection else 'N/A'}
Target distance: {perception.distance_level or 'N/A'}
Recent actions: {recent}
Collision: {perception.target_detection is None and len(history) > 0}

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
