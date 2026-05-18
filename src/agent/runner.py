import numpy as np
from src.common.schemas import TaskSpec, Observation, EpisodeResult, ActionDecision
from src.agent.controllers import ThorController
from src.perception.pipeline import PerceptionPipeline
from src.decision.base import DecisionPolicy
from src.common.logger import setup_logger

logger = setup_logger("runner")


class EpisodeRunner:
    def __init__(self, controller: ThorController, perception_pipeline: PerceptionPipeline,
                 decision_policy: DecisionPolicy, config: dict):
        self.controller = controller
        self.perception_pipeline = perception_pipeline
        self.decision_policy = decision_policy
        self.config = config

    def run(self, task: TaskSpec, scene_name: str, seed: int = None) -> EpisodeResult:
        logger.info(f"Starting episode: {task.instruction} in {scene_name}")
        obs = self.controller.reset_scene(scene_name, random_seed=seed)
        history = []
        frames = [obs.rgb_image.copy()]
        max_steps = self.config.get("episode", {}).get("max_steps", 100)

        for step in range(max_steps):
            # Perceive
            perception = self.perception_pipeline.process(obs, task)

            # Override distance with real AI2-THOR distance when target found
            if perception.target_found:
                real_dist = self.controller.distance_to_object(task.target_object)
                if real_dist is not None:
                    success_dist = self.config.get("episode", {}).get("success_distance", 1.5)
                    if real_dist < success_dist:
                        perception.distance_level = "NEAR"
                    elif real_dist < success_dist * 3:
                        perception.distance_level = "MEDIUM"
                    else:
                        perception.distance_level = "FAR"
                    logger.info(f"  [Distance] Real dist to {task.target_object}: {real_dist:.2f}m -> {perception.distance_level}")
                else:
                    logger.warning(f"  [Distance] Could not find {task.target_object} in metadata")

            # Log perception details
            raw_detections = perception.raw_detections or perception.detections
            if raw_detections:
                raw_details = []
                for d in raw_detections:
                    raw_details.append(f"{d.label}(conf={d.confidence:.2f},pos={d.screen_position})")
                logger.info(f"  [Perception] Raw YOLO detected: {', '.join(raw_details)}")
            else:
                logger.info(f"  [Perception] Raw YOLO detected: nothing")

            if perception.detections:
                det_details = []
                for d in perception.detections:
                    det_details.append(f"{d.label}(conf={d.confidence:.2f},pos={d.screen_position},clip={d.clip_score:.2f})")
                logger.info(f"  [Perception] Target candidates: {', '.join(det_details)}")
            else:
                logger.info(f"  [Perception] Target candidates: nothing")

            if perception.target_found:
                td = perception.target_detection
                logger.info(f"  [Perception] Target matched: {td.label} at {td.screen_position}, clip_score={td.clip_score:.2f}")
                logger.info(f"  [Perception] Distance: {perception.distance_level}")
            else:
                logger.info(f"  [Perception] Target NOT matched")

            # Decide
            decision = self.decision_policy.decide(task, obs, perception, history)
            history.append(decision)
            logger.info(f"  [Decision] {decision.action} | reason={decision.reason} | policy={decision.policy_name} | latency={decision.latency_ms:.0f}ms")
            logger.info(f"Step {step+1}: {decision.action} ({decision.reason})")

            # Check STOP
            if decision.action == "STOP":
                break

            # Execute
            obs = self.controller.execute_action(decision.action)
            frames.append(obs.rgb_image.copy())

        result = self._build_result(task, history, frames, obs)
        logger.info(f"Episode done: success={result.success}, steps={result.steps}, spl={result.spl:.3f}" if result.spl else f"Episode done: success={result.success}, steps={result.steps}")
        return result

    def _build_result(self, task, history, frames, final_obs):
        success = self._check_success(final_obs, task)
        path_length = self._compute_path_length(history)
        shortest_path = self._compute_shortest_path(task)

        if success and shortest_path and shortest_path > 0:
            spl = shortest_path / max(path_length, shortest_path) if path_length > 0 else 1.0
        else:
            spl = 0.0

        return EpisodeResult(
            task=task, success=success, steps=len(history),
            path_length=path_length, shortest_path=shortest_path, spl=spl,
            actions=history, frames=frames, video_path=None
        )

    def _check_success(self, obs, task):
        """Check success using AI2-THOR metadata (evaluation only, not used in decisions)"""
        real_dist = self.controller.distance_to_object(task.target_object)
        if real_dist is None:
            return False
        threshold = self.config.get("episode", {}).get("success_distance", 1.5)
        return real_dist < threshold

    def _compute_path_length(self, history):
        """Compute actual path length from action history.
        Each MOVE_FORWARD = 0.25m in AI2-THOR (grid size)."""
        forward_count = sum(1 for h in history if h.action == "MOVE_FORWARD")
        return forward_count * 0.25

    def _compute_shortest_path(self, task):
        """Compute shortest path using BFS on reachable positions.
        Returns path length in meters or None if unreachable."""
        try:
            positions = self.controller.get_reachable_positions()
            obj_positions = self.controller.get_object_positions()

            # Find target position
            target_key = task.target_object
            target_pos = None
            for obj_type, pos in obj_positions.items():
                if obj_type.lower() == target_key.lower() or target_key.lower() in obj_type.lower():
                    target_pos = pos
                    break

            if target_pos is None or not positions:
                return None

            # Get agent start position from controller
            agent_pos = self.controller.get_observation().agent_position

            # Simple grid-based BFS
            # AI2-THOR grid size is 0.25m
            grid_size = 0.25

            def to_grid(pos):
                return (round(pos["x"] / grid_size), round(pos["z"] / grid_size))

            # Build reachable set
            reachable_set = set(to_grid(p) for p in positions)

            start = to_grid(agent_pos)
            goal = to_grid(target_pos)

            # BFS
            from collections import deque
            queue = deque([(start, 0)])
            visited = {start}

            while queue:
                (gx, gz), dist = queue.popleft()
                if abs(gx - goal[0]) <= 2 and abs(gz - goal[1]) <= 2:
                    return dist * grid_size

                for dx, dz in [(1,0),(-1,0),(0,1),(0,-1)]:
                    nx, nz = gx + dx, gz + dz
                    if (nx, nz) not in visited and (nx, nz) in reachable_set:
                        visited.add((nx, nz))
                        queue.append(((nx, nz), dist + 1))

            return None  # unreachable
        except Exception as e:
            logger.warning(f"Shortest path computation failed: {e}")
            return None
