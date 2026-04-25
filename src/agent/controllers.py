import ai2thor.controller
import numpy as np
from src.common.schemas import Observation
from src.common.logger import setup_logger

logger = setup_logger("controller")

ACTION_MAP = {
    "MOVE_FORWARD": "MoveAhead",
    "TURN_LEFT": "RotateLeft",
    "TURN_RIGHT": "RotateRight",
}


class ThorController:
    def __init__(self, config: dict):
        self.config = config
        self._controller = None
        self._last_event = None
        self._step_count = 0

    def _ensure_controller(self):
        """Lazy-init AI2-THOR controller"""
        if self._controller is None:
            thor_config = self.config.get("thor", {})
            self._controller = ai2thor.controller.Controller(
                width=thor_config.get("width", 300),
                height=thor_config.get("height", 300),
                fieldOfView=thor_config.get("field_of_view", 90),
                renderDepthImage=thor_config.get("render_depth_image", False),
                renderInstanceSegmentation=thor_config.get(
                    "render_instance_segmentation", False
                ),
            )

    def reset_scene(self, scene_name: str, random_seed: int = None) -> Observation:
        """Load scene, optionally set random seed, return first observation"""
        self._ensure_controller()
        self._step_count = 0
        self._controller.reset(scene_name)
        if random_seed is not None:
            self._controller.step(action="InitialRandomSpawn", randomSeed=random_seed)
            agent = self._controller.last_event.metadata["agent"]
            self._controller.step(
                action="TeleportFull",
                x=agent["position"]["x"],
                y=agent["position"]["y"],
                z=agent["position"]["z"],
                rotation=agent["rotation"]["y"],
                horizon=0.0,
                standing=True,
            )
        self._last_event = self._controller.last_event
        return self._get_observation()

    def _get_observation(self) -> Observation:
        """Extract Observation from last AI2-THOR event"""
        agent = self._last_event.metadata["agent"]
        return Observation(
            rgb_image=self._last_event.cv2img,
            step=self._step_count,
            scene_name=self._last_event.metadata["sceneName"],
            agent_position={
                "x": agent["position"]["x"],
                "y": agent["position"]["y"],
                "z": agent["position"]["z"],
            },
            agent_heading=agent["rotation"]["y"],
            collision=agent.get("isColliding", False)
            or self._last_event.metadata.get("lastActionSuccess", True) == False,
        )

    def get_observation(self) -> Observation:
        return self._get_observation()

    def execute_action(self, action: str) -> Observation:
        """Map action string to AI2-THOR API call"""
        self._step_count += 1

        if action in ACTION_MAP:
            self._last_event = self._controller.step(action=ACTION_MAP[action])
        elif action.startswith("INTERACT_OPEN"):
            self._last_event = self._controller.step(
                action="OpenObject", objectId=self._find_target_object_id()
            )
        elif action.startswith("INTERACT_PICKUP"):
            self._last_event = self._controller.step(
                action="PickupObject", objectId=self._find_target_object_id()
            )
        elif action.startswith("INTERACT_TOGGLE"):
            obj_id = self._find_target_object_id()
            obj = self._find_object_by_id(obj_id)
            if obj and obj.get("isOn", False):
                self._last_event = self._controller.step(
                    action="ToggleObjectOff", objectId=obj_id
                )
            else:
                self._last_event = self._controller.step(
                    action="ToggleObjectOn", objectId=obj_id
                )
        else:
            logger.warning(f"Unknown action: {action}")
            return self._get_observation()

        return self._get_observation()

    def _find_target_object_id(self) -> str:
        """Find the first visible interactable object"""
        for obj in self._last_event.metadata["objects"]:
            if obj["visible"] and obj["interactable"]:
                return obj["objectId"]
        return ""

    def _find_object_by_id(self, object_id: str) -> dict:
        for obj in self._last_event.metadata["objects"]:
            if obj["objectId"] == object_id:
                return obj
        return None

    def get_reachable_positions(self) -> list:
        """Get all reachable positions (for BFS shortest path, evaluation only)"""
        self._ensure_controller()
        event = self._controller.step(action="GetReachablePositions")
        return [
            {"x": p["x"], "y": p["y"], "z": p["z"]}
            for p in event.metadata["actionReturn"]
        ]

    def get_object_positions(self) -> dict:
        """Get all object positions (for success check and failure analysis, evaluation only)"""
        result = {}
        for obj in self._last_event.metadata["objects"]:
            obj_type = obj["objectType"]
            if obj_type not in result:
                result[obj_type] = {
                    "x": obj["position"]["x"],
                    "y": obj["position"]["y"],
                    "z": obj["position"]["z"],
                    "visible": obj["visible"],
                    "objectId": obj["objectId"],
                }
        return result

    def stop(self):
        """Stop the AI2-THOR controller"""
        if self._controller is not None:
            self._controller.stop()
            self._controller = None
