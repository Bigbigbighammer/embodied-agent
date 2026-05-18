import numpy as np
from dataclasses import dataclass, field


@dataclass
class TaskSpec:
    instruction: str              # Raw natural language
    task_type: str                # "navigation" | "interaction"
    target_object: str            # "chair"
    target_attributes: list[str]  # ["red"]
    interact_action: str | None   # "open" | "pickup" | "toggle" | None


@dataclass
class Observation:
    rgb_image: np.ndarray         # H x W x 3
    step: int
    scene_name: str               # "FloorPlan1"
    agent_position: dict          # {"x": ..., "y": ..., "z": ...}
    agent_heading: float          # degrees
    collision: bool               # did last action cause collision


@dataclass
class Detection:
    label: str
    bbox: list[float]             # [x1, y1, x2, y2]
    confidence: float
    screen_position: str          # "left" | "center" | "right"
    clip_score: float             # semantic match score (0-1)


@dataclass
class PerceptionResult:
    detections: list[Detection]
    target_found: bool
    target_detection: Detection | None
    distance_level: str | None    # "NEAR" | "MEDIUM" | "FAR"
    raw_detections: list[Detection] = field(default_factory=list)


@dataclass
class ActionDecision:
    action: str                   # MOVE_FORWARD / TURN_LEFT / TURN_RIGHT / STOP / INTERACT_*
    reason: str                   # decision reason
    policy_name: str              # "rule" | "llm"
    latency_ms: float


@dataclass
class EpisodeResult:
    task: TaskSpec
    success: bool
    steps: int
    path_length: float
    shortest_path: float | None   # BFS estimated
    spl: float | None
    actions: list[ActionDecision]
    frames: list[np.ndarray]      # per-step RGB frames
    video_path: str | None
