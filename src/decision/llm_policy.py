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

# Max conversation turns to keep (bounds token usage)
MAX_CONVERSATION_TURNS = 20


class LLMPolicy(DecisionPolicy):
    def __init__(self, api_key: str = None, model: str = "gpt-5.2", timeout: float = 30.0, max_retries: int = 1):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.name = "llm"
        self._fallback_policy = RulePolicy()

        # Multi-turn conversation memory
        self._messages: list[dict] = []
        self._current_task_desc: str = ""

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

        # Anti-loop: if oscillating or excessive turning, force forward
        loop_action = self._detect_loop(history)
        if loop_action:
            latency = (time.time() - start) * 1000
            logger.info(f"Loop detected, overriding with {loop_action}")
            self._append_observation(observation, perception, forced=f"loop_break->{loop_action}")
            return ActionDecision(
                action=loop_action,
                reason=f"Breaking oscillation loop",
                policy_name="llm_loop_break",
                latency_ms=latency,
            )

        # Initialize conversation on first call for this task
        task_desc = f"{task.instruction}|{task.target_object}"
        if task_desc != self._current_task_desc:
            self._messages = []
            self._current_task_desc = task_desc
            self._messages.append({"role": "system", "content": self._build_system_prompt(task)})

        try:
            # Append current observation as user message
            obs_msg = self._build_observation_message(observation, perception, history)
            self._messages.append({"role": "user", "content": obs_msg})

            # Trim conversation to stay within limits
            self._trim_conversation()

            response = self._call_llm()
            action = self._parse_action(response)

            # Log LLM conversation details
            logger.info(f"  [LLM] Conversation turns: {len(self._messages)//2}")
            logger.info(f"  [LLM] Raw response: '{response}' -> parsed: '{action}'")

            # Record LLM's decision as assistant message
            self._messages.append({"role": "assistant", "content": action})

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

    def _build_system_prompt(self, task) -> str:
        """Build the system prompt that persists across the conversation."""
        if task.task_type == "interaction" and task.interact_action:
            available = NAV_ACTIONS + [f"INTERACT_{task.interact_action.upper()}"]
        else:
            available = NAV_ACTIONS

        return f"""You are an indoor navigation agent in a 3D environment. Your goal is to find and reach the target object.

MISSION: {task.instruction}
TARGET: {task.target_object}

RULES:
1. You see through a front-facing camera (90° field of view). You CANNOT see behind or to the sides.
2. Each step you get an observation with detected objects, collision info, and heading.
3. Do NOT oscillate between TURN_LEFT and TURN_RIGHT — pick a direction and commit.
4. If you've been turning without finding the target, MOVE_FORWARD to explore new areas.
5. If collision=True, you just hit a wall. Do NOT MOVE_FORWARD again — turn instead.
6. Use your conversation memory: remember what you've seen and where you've been.
7. STOP only when target is visible and NEAR. Do NOT STOP if target is not found.

ACTIONS: {', '.join(available)}
Respond with ONLY one action name per turn."""

    def _build_observation_message(self, observation, perception, history) -> str:
        """Build the observation summary for the current step."""
        parts = [f"Step {observation.step + 1}"]

        # Collision — most important signal
        if observation.collision:
            parts.append("!! COLLISION — you hit a wall, cannot go forward")

        # Heading
        parts.append(f"Heading: {observation.agent_heading:.0f}°")

        # Detections
        if perception.detections:
            det_strs = []
            for d in perception.detections:
                s = f"{d.label}(conf={d.confidence:.2f}"
                if d.clip_score > 0:
                    s += f",clip={d.clip_score:.2f}"
                s += f",pos={d.screen_position})"
                det_strs.append(s)
            parts.append(f"Detected: {', '.join(det_strs)}")
        else:
            parts.append("Detected: nothing in view")

        # Target status
        if perception.target_found and perception.target_detection:
            td = perception.target_detection
            parts.append(f">>> TARGET FOUND: {td.label} at {td.screen_position}, distance={perception.distance_level}")
        else:
            parts.append("Target: not visible")

        # Recent action summary
        if history:
            recent = [h.action for h in history[-6:]]
            turns = sum(1 for a in recent if a in TURN_ACTIONS)
            forwards = sum(1 for a in recent if a == "MOVE_FORWARD")
            parts.append(f"Recent({len(recent)}): turns={turns}, forwards={forwards}")

        return " | ".join(parts)

    def _append_observation(self, observation, perception, forced: str = None):
        """Append observation to conversation even when action was overridden."""
        obs_msg = self._build_observation_message(observation, perception, [])
        if forced:
            obs_msg += f" [SYSTEM OVERRIDE: {forced}]"
        self._messages.append({"role": "user", "content": obs_msg})
        self._messages.append({"role": "assistant", "content": forced.split("->")[-1] if forced else "N/A"})

    def _trim_conversation(self):
        """Keep conversation within token budget by trimming old messages."""
        # Keep system message + last N turns (1 turn = 1 user + 1 assistant = 2 messages)
        if len(self._messages) > MAX_CONVERSATION_TURNS * 2 + 1:
            # Always keep system prompt (index 0)
            system_msg = self._messages[0]
            # Keep the most recent messages
            recent = self._messages[-(MAX_CONVERSATION_TURNS * 2):]
            self._messages = [system_msg] + recent

    def _detect_loop(self, history: list[ActionDecision]) -> str | None:
        """Detect oscillation or excessive turning. Returns override action or None."""
        if len(history) < 4:
            return None

        recent = [h.action for h in history[-6:]]

        # Pattern 1: LEFT-RIGHT-LEFT-RIGHT oscillation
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

        # Pattern 3: 8+ consecutive turns
        if len(history) >= 8:
            last8 = [h.action for h in history[-8:]]
            if all(a in TURN_ACTIONS for a in last8):
                return "MOVE_FORWARD"

        return None

    def _call_llm(self) -> str:
        if self.client is None:
            raise RuntimeError("OpenAI client not configured")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=self._messages,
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
