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

# Smaller rotation for fine-grained control
SMALL_TURN_DEGREES = 30

# Success distance threshold (meters)
SUCCESS_DISTANCE = 1.5


class ThorController:
    def __init__(self, config: dict):
        self.config = config
        self._controller = None
        self._last_event = None
        self._step_count = 0
        self._success_distance = config.get("episode", {}).get("success_distance", SUCCESS_DISTANCE)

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
        elif action == "TURN_LEFT_SMALL":
            self._last_event = self._controller.step(action="RotateLeft", degrees=SMALL_TURN_DEGREES)
        elif action == "TURN_RIGHT_SMALL":
            self._last_event = self._controller.step(action="RotateRight", degrees=SMALL_TURN_DEGREES)
        elif action.startswith("INTERACT_OPEN"):
            self._last_event = self._controller.step(
                action="OpenObject", objectId=self._find_target_object_id("openable")
            )
        elif action.startswith("INTERACT_PICKUP"):
            self._last_event = self._controller.step(
                action="PickupObject", objectId=self._find_target_object_id("pickupable")
            )
        elif action.startswith("INTERACT_TOGGLE"):
            obj_id = self._find_target_object_id("toggleable")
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

    def _find_target_object_id(self, interaction_property: str | None = None) -> str:
        """Find the first visible object that supports the requested interaction."""
        interaction_properties = (interaction_property,) if interaction_property else ("openable", "pickupable", "toggleable")
        for obj in self._last_event.metadata["objects"]:
            if not obj.get("visible", False):
                continue
            if any(obj.get(prop, False) for prop in interaction_properties):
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

    def distance_to_object(self, target_object: str) -> float | None:
        """Get real distance from agent to target object using AI2-THOR metadata.
        Returns distance in meters, or None if object not found."""
        agent = self._last_event.metadata["agent"]
        ax, az = agent["position"]["x"], agent["position"]["z"]

        target_lower = target_object.lower()
        best_dist = None
        for obj in self._last_event.metadata["objects"]:
            obj_type = obj["objectType"]
            # Match: exact, substring, or common aliases
            obj_lower = obj_type.lower()
            if (obj_lower == target_lower or
                target_lower in obj_lower or
                obj_lower in target_lower):
                dx = ax - obj["position"]["x"]
                dz = az - obj["position"]["z"]
                dist = float(np.sqrt(dx*dx + dz*dz))
                if best_dist is None or dist < best_dist:
                    best_dist = dist
        return best_dist

    def stop(self):
        """Stop the AI2-THOR controller"""
        if self._controller is not None:
            self._controller.stop()
            self._controller = None
