# Embodied Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a multimodal embodied AI agent that navigates AI2-THOR scenes using natural language instructions, with rule-based and LLM decision strategies for comparison.

**Architecture:** Modular "Perception → Decision → Execution → Evaluation" pipeline. `PerceptionPipeline` composes YOLO detection, CLIP matching (optional), and depth estimation. `DecisionPolicy` abstract interface with `RulePolicy` and `LLMPolicy` implementations. Episode runner orchestrates the loop.

**Tech Stack:** Python 3.10+, AI2-THOR, YOLOv8 (ultralytics), CLIP, Depth Anything V2, GPT-5.2 API, OpenCV, imageio, numpy, pandas, pyyaml

**Spec:** `docs/superpowers/specs/2026-04-25-embodied-agent-design.md`

**Environment:** WSL2 (Ubuntu 22.04) + NVIDIA GPU (8GB+ VRAM)

**IMPORTANT — All bash commands target WSL2.** The project lives at `D:\Project4P\embodied-agent` on Windows, accessed as `/mnt/d/Project4P/embodied-agent` inside WSL2. All `python`, `pip`, `pytest` commands must run inside WSL2. AI2-THOR requires a Linux environment and will not run under native Windows Python.

**PYTHONPATH:** Scripts import from `src.*`. Before running any script or test, set:
```bash
export PYTHONPATH=/mnt/d/Project4P/embodied-agent
```
Or add to `~/.bashrc` for persistence. All commands below assume this is set.

---

## Pre-Task 0: Environment Setup

- [ ] **Step 0.1: Verify WSL2 GPU access**

```bash
nvidia-smi
```

Expected: GPU info displayed. If not, update NVIDIA drivers (≥525) and enable WSL2 GPU passthrough.

- [ ] **Step 0.2: Create Python virtual environment**

```bash
cd /mnt/d/Project4P/embodied-agent
python3 -m venv .venv
source .venv/bin/activate
```

- [ ] **Step 0.3: Install dependencies**

```bash
pip install -r requirements.txt
```

- [ ] **Step 0.4: Verify AI2-THOR**

```bash
python -c "
import ai2thor.controller
c = ai2thor.controller.Controller(scene='FloorPlan1', width=300, height=300, renderDepthImage=False)
print('AI2-THOR OK:', c.last_event.metadata['sceneName'])
c.stop()
"
```

Expected: `AI2-THOR OK: FloorPlan1`. If this fails, debug WSL2 display (WSLg/VcXsrv) and ai2thor version.

- [ ] **Step 0.5: Set PYTHONPATH**

```bash
export PYTHONPATH=/mnt/d/Project4P/embodied-agent
echo 'export PYTHONPATH=/mnt/d/Project4P/embodied-agent' >> ~/.bashrc
```

- [ ] **Step 0.6: Verify YOLOv8 downloads model weights**

```bash
python -c "from ultralytics import YOLO; m = YOLO('yolov8n.pt'); print('YOLO OK')"
```

- [ ] **Step 0.7: Verify CLIP**

```bash
python -c "import clip; model, preprocess = clip.load('ViT-B/32', device='cpu'); print('CLIP OK')"
```

- [ ] **Step 0.8: Verify OpenAI API key**

```bash
echo $OPENAI_API_KEY | head -c 10
```

Expected: Shows first 10 chars of your key. If empty, set it: `export OPENAI_API_KEY=sk-...`

---

## File Structure

```
embodied-agent/
├── configs/
│   ├── default.yaml
│   └── scenes.yaml
├── src/
│   ├── __init__.py
│   ├── common/
│   │   ├── __init__.py
│   │   ├── schemas.py          # TaskSpec, Observation, Detection, PerceptionResult, ActionDecision, EpisodeResult
│   │   └── logger.py           # Structured logging setup
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── controllers.py      # ThorController — AI2-THOR wrapper
│   │   └── runner.py           # EpisodeRunner — main loop
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── detector.py         # YOLODetector — YOLOv8 detection
│   │   ├── matcher.py          # CLIPMatcher — CLIP semantic matching
│   │   ├── depth.py            # HeuristicDepthEstimator, DepthAnythingEstimator
│   │   └── pipeline.py         # PerceptionPipeline — composes above three
│   ├── decision/
│   │   ├── __init__.py
│   │   ├── base.py             # DecisionPolicy ABC
│   │   ├── rule_policy.py      # RulePolicy
│   │   └── llm_policy.py       # LLMPolicy
│   ├── task/
│   │   ├── __init__.py
│   │   ├── parser.py           # TaskParser — NL → TaskSpec
│   │   └── episode_generator.py # EpisodeGenerator — reads scenes.yaml
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py          # Success Rate, SPL, etc.
│       └── visualizer.py       # Trajectory video, comparison table
├── tests/
│   ├── __init__.py
│   ├── test_schemas.py
│   ├── test_detector.py
│   ├── test_depth.py
│   ├── test_pipeline.py
│   ├── test_rule_policy.py
│   ├── test_llm_policy.py
│   ├── test_parser.py
│   ├── test_episode_generator.py
│   ├── test_metrics.py
│   └── test_runner.py
├── scripts/
│   ├── run_episode.py
│   ├── run_experiment.py
│   └── demo.py
├── outputs/                     # Auto-generated
├── requirements.txt
└── .gitignore
```

---

## Task 1: Project Scaffold & Data Structures

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `src/__init__.py`, `src/common/__init__.py`
- Create: `src/common/schemas.py`
- Create: `src/common/logger.py`
- Create: `tests/__init__.py`
- Create: `configs/default.yaml`
- Create: `configs/scenes.yaml`
- Test: `tests/test_schemas.py`

- [ ] **Step 1: Create requirements.txt**

```
ai2thor>=5.0
ultralytics>=8.0
openai-clip>=1.0
openai>=1.0
opencv-python>=4.8
Pillow>=10.0
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
imageio>=2.31
imageio-ffmpeg>=0.4.9
pyyaml>=6.0
```

- [ ] **Step 2: Create .gitignore**

```
__pycache__/
*.pyc
.pytest_cache/
outputs/
*.egg-info/
dist/
build/
.env
.idea/
.superpowers/
wandb/
weights/
*.pt
*.pth
```

- [ ] **Step 3: Write test for schemas**

Create `tests/test_schemas.py`:

```python
import numpy as np
from src.common.schemas import (
    TaskSpec, Observation, Detection, PerceptionResult,
    ActionDecision, EpisodeResult
)

def test_task_spec_navigation():
    task = TaskSpec(
        instruction="Go to the red chair",
        task_type="navigation",
        target_object="chair",
        target_attributes=["red"],
        interact_action=None
    )
    assert task.task_type == "navigation"
    assert task.target_object == "chair"
    assert task.interact_action is None

def test_task_spec_interaction():
    task = TaskSpec(
        instruction="Open the fridge",
        task_type="interaction",
        target_object="fridge",
        target_attributes=[],
        interact_action="open"
    )
    assert task.task_type == "interaction"
    assert task.interact_action == "open"

def test_observation():
    obs = Observation(
        rgb_image=np.zeros((300, 300, 3), dtype=np.uint8),
        step=0,
        scene_name="FloorPlan1",
        agent_position={"x": 0.0, "y": 0.0, "z": 0.0},
        agent_heading=0.0,
        collision=False
    )
    assert obs.rgb_image.shape == (300, 300, 3)
    assert obs.step == 0
    assert not obs.collision

def test_detection():
    det = Detection(
        label="chair",
        bbox=[100, 100, 200, 200],
        confidence=0.85,
        screen_position="center",
        clip_score=0.0
    )
    assert det.label == "chair"
    assert det.confidence > 0.8

def test_perception_result():
    det = Detection(label="chair", bbox=[100,100,200,200],
                    confidence=0.85, screen_position="center", clip_score=0.92)
    result = PerceptionResult(
        detections=[det],
        target_found=True,
        target_detection=det,
        distance_level="MEDIUM"
    )
    assert result.target_found
    assert result.distance_level == "MEDIUM"

def test_action_decision():
    action = ActionDecision(
        action="MOVE_FORWARD",
        reason="Target is centered and far",
        policy_name="rule",
        latency_ms=15.3
    )
    assert action.action == "MOVE_FORWARD"
    assert action.policy_name == "rule"

def test_episode_result():
    task = TaskSpec(instruction="Go to the chair", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)
    result = EpisodeResult(
        task=task, success=True, steps=10,
        path_length=5.0, shortest_path=4.0,
        spl=4.0 / max(5.0, 4.0),
        actions=[], frames=[], video_path=None
    )
    assert result.success
    assert result.spl == 0.8
```

- [ ] **Step 4: Run test — expect failure**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_schemas.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'src.common.schemas'`

- [ ] **Step 5: Create directory structure and __init__.py files**

```bash
mkdir -p src/common src/agent src/perception src/decision src/task src/evaluation tests scripts configs outputs
touch src/__init__.py src/common/__init__.py src/agent/__init__.py src/perception/__init__.py
touch src/decision/__init__.py src/task/__init__.py src/evaluation/__init__.py tests/__init__.py
```

- [ ] **Step 6: Implement schemas.py**

Create `src/common/schemas.py` with all dataclasses from spec section 3:
- `TaskSpec` (instruction, task_type, target_object, target_attributes, interact_action)
- `Observation` (rgb_image, step, scene_name, agent_position, agent_heading, collision)
- `Detection` (label, bbox, confidence, screen_position, clip_score)
- `PerceptionResult` (detections, target_found, target_detection, distance_level)
- `ActionDecision` (action, reason, policy_name, latency_ms)
- `EpisodeResult` (task, success, steps, path_length, shortest_path, spl, actions, frames, video_path)

All fields exactly as specified in the design doc section 3.

- [ ] **Step 7: Implement logger.py**

Create `src/common/logger.py`:

```python
import logging
import sys

def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%H:%M:%S"
        ))
        logger.addHandler(handler)
    return logger
```

- [ ] **Step 8: Create configs/default.yaml**

Copy the full YAML from spec section 7.

- [ ] **Step 9: Create configs/scenes.yaml**

Copy the full YAML from spec section 4.9.

- [ ] **Step 10: Run tests — expect pass**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_schemas.py -v
```

Expected: 7 passed

- [ ] **Step 11: Commit**

```bash
git add requirements.txt .gitignore src/ tests/ configs/
git commit -m "feat: project scaffold with data structures, configs, and tests"
```

---

## Task 2: AI2-THOR Environment Controller

**Files:**
- Create: `src/agent/controllers.py`
- Test: `tests/test_controllers.py`

**Prerequisite:** AI2-THOR installed and GPU available in WSL2.

- [ ] **Step 1: Verify AI2-THOR installation**

```bash
cd /mnt/d/Project4P/embodied-agent && python -c "
import ai2thor.controller
controller = ai2thor.controller.Controller(scene='FloorPlan1', width=300, height=300)
print('AI2-THOR OK:', controller.last_event.metadata['sceneName'])
controller.stop()
"
```

Expected: `AI2-THOR OK: FloorPlan1`

If this fails, debug WSL2 GPU passthrough and ai2thor version before proceeding.

- [ ] **Step 2: Implement ThorController**

Create `src/agent/controllers.py` implementing:

- `ThorController.__init__(self, config: dict)` — stores config, lazy-inits controller
- `reset_scene(self, scene_name, random_seed=None) -> Observation` — loads scene, returns first observation
- `get_observation(self) -> Observation` — extracts RGB, position, heading, collision from last event
- `execute_action(self, action: str) -> Observation` — maps action string to AI2-THOR API call, returns new observation
- `get_reachable_positions(self) -> list` — for BFS shortest path (evaluation only)
- `get_object_positions(self) -> dict` — returns {object_type: {"x":..., "y":..., "z":...}} (evaluation only)

Action mapping dict:
```python
ACTION_MAP = {
    "MOVE_FORWARD": "MoveAhead",
    "TURN_LEFT": "RotateLeft",
    "TURN_RIGHT": "RotateRight",
}
```

STOP is handled by the runner (no API call needed).
INTERACT_* actions require objectId — resolve from visible objects matching target.

- [ ] **Step 3: Write integration test**

Create `tests/test_controllers.py`:

```python
import pytest
from src.agent.controllers import ThorController

@pytest.fixture
def controller():
    config = {"thor": {"width": 300, "height": 300, "field_of_view": 90}}
    ctrl = ThorController(config)
    yield ctrl
    ctrl.stop()

def test_reset_scene(controller):
    obs = controller.reset_scene("FloorPlan1", random_seed=42)
    assert obs.rgb_image.shape == (300, 300, 3)
    assert obs.scene_name == "FloorPlan1"
    assert obs.step == 0

def test_execute_move_forward(controller):
    controller.reset_scene("FloorPlan1", random_seed=42)
    obs = controller.execute_action("MOVE_FORWARD")
    assert obs.step == 1
    assert not obs.collision  # usually no collision on first move

def test_execute_turn(controller):
    controller.reset_scene("FloorPlan1", random_seed=42)
    obs1 = controller.execute_action("TURN_LEFT")
    assert obs1.step == 1
    obs2 = controller.execute_action("TURN_RIGHT")
    assert obs2.step == 2

def test_get_object_positions(controller):
    controller.reset_scene("FloorPlan1", random_seed=42)
    positions = controller.get_object_positions()
    assert isinstance(positions, dict)
    assert len(positions) > 0

def test_get_reachable_positions(controller):
    controller.reset_scene("FloorPlan1", random_seed=42)
    positions = controller.get_reachable_positions()
    assert isinstance(positions, list)
    assert len(positions) > 0
```

- [ ] **Step 4: Run tests**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_controllers.py -v
```

Expected: 5 passed (requires running WSL2 with AI2-THOR)

- [ ] **Step 5: Commit**

```bash
git add src/agent/controllers.py tests/test_controllers.py
git commit -m "feat: AI2-THOR controller with scene management and action execution"
```

---

## Task 3: YOLO Detector & Heuristic Depth Estimator

**Files:**
- Create: `src/perception/detector.py`
- Create: `src/perception/depth.py`
- Test: `tests/test_detector.py`
- Test: `tests/test_depth.py`

- [ ] **Step 1: Write detector test**

Create `tests/test_detector.py`:

```python
import numpy as np
from src.perception.detector import YOLODetector, YOLO_TO_THOR

def test_yolo_to_thor_mapping():
    assert YOLO_TO_THOR["couch"] == "Sofa"
    assert YOLO_TO_THOR["tv"] == "Television"
    assert YOLO_TO_THOR["refrigerator"] == "Fridge"

def test_detector_init():
    detector = YOLODetector(model_name="yolov8n.pt", confidence=0.3)
    assert detector is not None

def test_detector_returns_detections():
    # Create a synthetic image with some structure (not blank)
    img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    detector = YOLODetector(model_name="yolov8n.pt", confidence=0.1)
    detections = detector.detect(img)
    assert isinstance(detections, list)
    for d in detections:
        assert d.label
        assert len(d.bbox) == 4
        assert d.confidence > 0
        assert d.screen_position in ("left", "center", "right")

def test_detector_with_target_classes():
    img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    detector = YOLODetector(model_name="yolov8n.pt", confidence=0.1)
    detections = detector.detect(img, target_classes=["chair"])
    assert isinstance(detections, list)
```

- [ ] **Step 2: Implement detector.py**

Create `src/perception/detector.py`:

- Define `YOLO_TO_THOR` mapping dict from spec section 4.2
- `YOLODetector.__init__` — load YOLO model, store confidence threshold
- `YOLODetector.detect(image, target_classes=None)` — run YOLO inference, filter by target_classes if provided, convert results to `Detection` objects with `screen_position` computed from bbox center x coordinate (left/center/right thirds)

- [ ] **Step 3: Write depth estimator test**

Create `tests/test_depth.py`:

```python
import numpy as np
from src.common.schemas import Detection
from src.perception.depth import HeuristicDepthEstimator

def test_heuristic_near():
    estimator = HeuristicDepthEstimator()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # bbox covers 20% of image → NEAR
    det = Detection(label="chair", bbox=[0, 0, 150, 120], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    result = estimator.estimate(img, det)
    assert result == "NEAR"

def test_heuristic_medium():
    estimator = HeuristicDepthEstimator()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # bbox covers ~10% of image → MEDIUM
    det = Detection(label="chair", bbox=[100, 100, 200, 190], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    result = estimator.estimate(img, det)
    assert result == "MEDIUM"

def test_heuristic_far():
    estimator = HeuristicDepthEstimator()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # bbox covers ~2% of image → FAR
    det = Detection(label="chair", bbox=[140, 140, 170, 160], confidence=0.9,
                    screen_position="center", clip_score=0.0)
    result = estimator.estimate(img, det)
    assert result == "FAR"

def test_heuristic_no_detection():
    estimator = HeuristicDepthEstimator()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    result = estimator.estimate(img, None)
    assert result is None
```

- [ ] **Step 4: Implement depth.py**

Create `src/perception/depth.py`:

- `DepthEstimator` ABC with `estimate(image, detection) -> str | None`
- `HeuristicDepthEstimator` — computes bbox area / image area ratio:
  - > 0.15 → "NEAR"
  - 0.05–0.15 → "MEDIUM"
  - < 0.05 → "FAR"
  - None detection → None

- [ ] **Step 5: Run tests**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_detector.py tests/test_depth.py -v
```

Expected: All pass

- [ ] **Step 6: Commit**

```bash
git add src/perception/detector.py src/perception/depth.py tests/test_detector.py tests/test_depth.py
git commit -m "feat: YOLO detector with class mapping and heuristic depth estimator"
```

---

## Task 4: Perception Pipeline & Rule Policy

**Files:**
- Create: `src/perception/pipeline.py`
- Create: `src/decision/base.py`
- Create: `src/decision/rule_policy.py`
- Test: `tests/test_pipeline.py`
- Test: `tests/test_rule_policy.py`

- [ ] **Step 1: Write pipeline test**

Create `tests/test_pipeline.py`:

```python
import numpy as np
from src.common.schemas import TaskSpec, Observation, Detection
from src.perception.pipeline import PerceptionPipeline
from src.perception.detector import YOLODetector
from src.perception.depth import HeuristicDepthEstimator

def test_pipeline_rule_mode():
    """Pipeline with matcher=None should use label matching (no CLIP)"""
    detector = YOLODetector(model_name="yolov8n.pt", confidence=0.1)
    depth = HeuristicDepthEstimator()
    pipeline = PerceptionPipeline(detector=detector, matcher=None, depth_estimator=depth)

    task = TaskSpec(instruction="Go to the chair", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)
    obs = Observation(
        rgb_image=np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8),
        step=0, scene_name="FloorPlan1",
        agent_position={"x": 0, "y": 0, "z": 0}, agent_heading=0.0, collision=False
    )
    result = pipeline.process(obs, task)
    assert hasattr(result, 'detections')
    assert hasattr(result, 'target_found')
    assert hasattr(result, 'distance_level')

def test_pipeline_match_by_label():
    """Label matching should find targets by YOLO class name or THOR name"""
    pipeline = PerceptionPipeline(detector=None, matcher=None, depth_estimator=HeuristicDepthEstimator())
    detections = [
        Detection(label="couch", bbox=[10,10,100,100], confidence=0.9,
                  screen_position="left", clip_score=0.0),
        Detection(label="chair", bbox=[150,150,200,200], confidence=0.8,
                  screen_position="center", clip_score=0.0),
    ]
    # Match by YOLO label "chair"
    result = pipeline._match_by_label(detections, "chair")
    assert result.label == "chair"

    # Match by THOR name "Sofa" (maps from YOLO "couch")
    result = pipeline._match_by_label(detections, "Sofa")
    assert result.label == "couch"
```

- [ ] **Step 2: Implement pipeline.py**

Create `src/perception/pipeline.py` — full implementation from spec section 4.5:
- `PerceptionPipeline.__init__(detector, matcher, depth_estimator)`
- `process(observation, task) -> PerceptionResult`
- `_match_by_label(detections, target_object) -> Detection | None` — uses `YOLO_TO_THOR` for reverse lookup

- [ ] **Step 3: Write rule policy test**

Create `tests/test_rule_policy.py`:

```python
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
    assert decision.action == "TURN_LEFT"  # collision → turn first

def test_loop_detection():
    policy = RulePolicy()
    perception = PerceptionResult(detections=[], target_found=False,
                                   target_detection=None, distance_level=None)
    # 3 consecutive TURN_LEFTs → should break loop
    history = [
        ActionDecision(action="TURN_LEFT", reason="", policy_name="rule", latency_ms=0),
        ActionDecision(action="TURN_LEFT", reason="", policy_name="rule", latency_ms=0),
        ActionDecision(action="TURN_LEFT", reason="", policy_name="rule", latency_ms=0),
    ]
    decision = policy.decide(make_task(), make_obs(), perception, history)
    assert decision.action != "TURN_LEFT"  # should break the loop
```

- [ ] **Step 4: Implement decision/base.py**

Create `src/decision/base.py`:

```python
from abc import ABC, abstractmethod
from src.common.schemas import TaskSpec, Observation, PerceptionResult, ActionDecision

class DecisionPolicy(ABC):
    @abstractmethod
    def decide(self, task: TaskSpec, observation: Observation,
               perception: PerceptionResult, history: list[ActionDecision]) -> ActionDecision:
        ...
```

- [ ] **Step 5: Implement rule_policy.py**

Create `src/decision/rule_policy.py` — full rule logic from spec section 4.6:
- Target not found → TURN_LEFT (search)
- Target left → TURN_LEFT
- Target right → TURN_RIGHT
- Target center + FAR/MEDIUM → MOVE_FORWARD
- Target center + NEAR → STOP
- Collision override → TURN_LEFT
- Loop detection: 3+ same turns in last 4 steps → MOVE_FORWARD or opposite turn
- 3+ consecutive collisions → random action

- [ ] **Step 6: Run tests**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_pipeline.py tests/test_rule_policy.py -v
```

Expected: All pass

- [ ] **Step 7: Commit**

```bash
git add src/perception/pipeline.py src/decision/ tests/test_pipeline.py tests/test_rule_policy.py
git commit -m "feat: perception pipeline (label mode) and rule-based decision policy"
```

---

## Task 5: Episode Runner & End-to-End Rule Navigation

**Files:**
- Create: `src/agent/runner.py`
- Test: `tests/test_runner.py`
- Create: `scripts/run_episode.py`

- [ ] **Step 1: Implement runner.py**

Create `src/agent/runner.py` — full `EpisodeRunner` from spec section 4.12:
- Constructor takes controller, perception_pipeline, decision_policy, config
- `run(task, scene_name, seed) -> EpisodeResult` — main loop
- `_build_result()` — compute success, path_length, shortest_path, SPL
- `_check_success()` — use metadata distance check
- `_compute_path_length()` — sum of position deltas between steps
- `_compute_shortest_path()` — BFS on reachable positions grid

- [ ] **Step 2: Write runner integration test**

Create `tests/test_runner.py`:

```python
import pytest
from src.common.schemas import TaskSpec
from src.agent.controllers import ThorController
from src.perception.detector import YOLODetector
from src.perception.depth import HeuristicDepthEstimator
from src.perception.pipeline import PerceptionPipeline
from src.decision.rule_policy import RulePolicy
from src.agent.runner import EpisodeRunner

@pytest.fixture
def runner():
    config = {
        "thor": {"width": 300, "height": 300, "field_of_view": 90},
        "episode": {"max_steps": 20, "success_distance": 1.5},
    }
    controller = ThorController(config)
    detector = YOLODetector(model_name="yolov8n.pt", confidence=0.1)
    depth = HeuristicDepthEstimator()
    pipeline = PerceptionPipeline(detector=detector, matcher=None, depth_estimator=depth)
    policy = RulePolicy()
    runner = EpisodeRunner(controller, pipeline, policy, config)
    yield runner
    controller.stop()

def test_runner_returns_episode_result(runner):
    task = TaskSpec(instruction="Go to the chair", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)
    result = runner.run(task, "FloorPlan1", seed=42)
    assert result.steps > 0
    assert result.steps <= 20
    assert isinstance(result.success, bool)
    assert len(result.actions) == result.steps
```

- [ ] **Step 3: Run integration test**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_runner.py -v --timeout=120
```

Expected: 1 passed (slow, ~30-60s, runs AI2-THOR + YOLO)

- [ ] **Step 4: Create run_episode.py script**

Create `scripts/run_episode.py` — CLI entry point that:
1. Loads config from `configs/default.yaml`
2. Creates all components (controller, detector, pipeline, policy)
3. Creates a TaskSpec from command-line argument
4. Runs the episode
5. Prints result summary (success/fail, steps, SPL)

Usage: `python scripts/run_episode.py "Go to the chair" --scene FloorPlan1 --strategy rule`

- [ ] **Step 5: Smoke test the script**

```bash
cd /mnt/d/Project4P/embodied-agent && python scripts/run_episode.py "Go to the chair" --scene FloorPlan1 --strategy rule --max-steps 20
```

Expected: Output showing step-by-step actions and final result.

- [ ] **Step 6: Commit**

```bash
git add src/agent/runner.py tests/test_runner.py scripts/run_episode.py
git commit -m "feat: episode runner with rule-based navigation end-to-end"
```

**Milestone: Phase 2 complete — rule-based auto-navigation works.**

---

## Task 6: CLIP Matcher & LLM Decision Policy

**Files:**
- Create: `src/perception/matcher.py`
- Create: `src/decision/llm_policy.py`
- Test: `tests/test_llm_policy.py`

- [ ] **Step 1: Implement matcher.py**

Create `src/perception/matcher.py` — `CLIPMatcher` from spec section 4.3:
- Load CLIP model (ViT-B/32) and preprocessing
- `match(instruction, image, detections)` — crop each detection region, compute CLIP similarity with instruction text, return highest-scoring Detection with clip_score updated
- Use batch processing for efficiency (all crops in one forward pass)

- [ ] **Step 1b: Write matcher test**

Create `tests/test_matcher.py`:

```python
import numpy as np
from unittest.mock import patch, MagicMock
from src.perception.matcher import CLIPMatcher
from src.common.schemas import Detection

def test_matcher_returns_highest_score():
    """With mocked CLIP, verify matcher returns the detection with highest score"""
    matcher = CLIPMatcher(model_name="ViT-B/32")
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    detections = [
        Detection(label="chair", bbox=[0,0,100,100], confidence=0.9,
                  screen_position="left", clip_score=0.0),
        Detection(label="sofa", bbox=[100,100,200,200], confidence=0.8,
                  screen_position="center", clip_score=0.0),
    ]
    # Mock CLIP to return higher score for first detection
    with patch.object(matcher, '_compute_clip_scores', return_value=[0.85, 0.40]):
        result = matcher.match("Go to the chair", img, detections)
    assert result.label == "chair"
    assert result.clip_score == 0.85

def test_matcher_no_detections():
    matcher = CLIPMatcher(model_name="ViT-B/32")
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    result = matcher.match("Go to the chair", img, [])
    assert result is None

def test_matcher_updates_clip_scores():
    """All detections should have clip_score updated, not just the winner"""
    matcher = CLIPMatcher(model_name="ViT-B/32")
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    detections = [
        Detection(label="chair", bbox=[0,0,100,100], confidence=0.9,
                  screen_position="left", clip_score=0.0),
        Detection(label="sofa", bbox=[100,100,200,200], confidence=0.8,
                  screen_position="center", clip_score=0.0),
    ]
    with patch.object(matcher, '_compute_clip_scores', return_value=[0.9, 0.3]):
        matcher.match("Find the chair", img, detections)
    assert detections[0].clip_score == 0.9
    assert detections[1].clip_score == 0.3
```

- [ ] **Step 1c: Run matcher tests**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_matcher.py -v
```

Expected: 3 passed

- [ ] **Step 2: Write LLM policy test (with mock)**

Create `tests/test_llm_policy.py`:

```python
from unittest.mock import patch, MagicMock
from src.decision.llm_policy import LLMPolicy
from src.common.schemas import TaskSpec, Observation, PerceptionResult, Detection, ActionDecision

def make_task():
    return TaskSpec(instruction="Go to the chair", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)

def make_perception(target_found=True, position="center", distance="NEAR"):
    det = Detection(label="chair", bbox=[100,100,200,200], confidence=0.9,
                    screen_position=position, clip_score=0.85) if target_found else None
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
    assert not policy._validate("JUMP")
    assert not policy._validate("RUN")

def test_prompt_includes_available_actions():
    policy = LLMPolicy(api_key="test-key", model="gpt-5.2")
    task_nav = make_task()
    prompt = policy._build_prompt(task_nav, make_perception(True, "center", "FAR"), [])
    assert "MOVE_FORWARD" in prompt
    assert "STOP" in prompt

    task_int = TaskSpec(instruction="Open the fridge", task_type="interaction",
                        target_object="fridge", target_attributes=[], interact_action="open")
    prompt = policy._build_prompt(task_int, make_perception(True, "center", "NEAR"), [])
    assert "INTERACT_OPEN" in prompt
```

- [ ] **Step 3: Implement llm_policy.py**

Create `src/decision/llm_policy.py` — full implementation from spec section 4.7:
- Constructor: api_key, model name, timeout (2s), max_retries
- `_build_prompt(task, perception, history)` — format prompt from template, include `available_actions` based on task type and distance
- `_call_llm(prompt)` — OpenAI API call with timeout
- `_parse_action(response)` — extract action name from LLM response
- `_validate(action)` — whitelist check
- `_fallback(perception)` — delegate to RulePolicy logic
- `decide()` — orchestrate above methods

- [ ] **Step 4: Run tests**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_llm_policy.py -v
```

Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/perception/matcher.py src/decision/llm_policy.py tests/test_llm_policy.py
git commit -m "feat: CLIP matcher and LLM decision policy with fallback"
```

---

## Task 7: Task Parser, Episode Generator & Evaluation

**Files:**
- Create: `src/task/parser.py`
- Create: `src/task/episode_generator.py`
- Create: `src/evaluation/metrics.py`
- Test: `tests/test_parser.py`
- Test: `tests/test_episode_generator.py`
- Test: `tests/test_metrics.py`

- [ ] **Step 1: Write parser test**

Create `tests/test_parser.py`:

```python
from src.task.parser import TaskParser

def test_parse_navigation():
    parser = TaskParser(llm_client=None)  # regex fallback
    task = parser.parse("Go to the red chair")
    assert task.task_type == "navigation"
    assert task.target_object == "chair"

def test_parse_interaction_open():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Open the fridge")
    assert task.task_type == "interaction"
    assert task.target_object == "fridge"
    assert task.interact_action == "open"

def test_parse_find():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Find the microwave")
    assert task.task_type == "navigation"
    assert task.target_object == "microwave"

def test_parse_pickup():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Pick up the mug")
    assert task.task_type == "interaction"
    assert task.target_object == "mug"
    assert task.interact_action == "pickup"

def test_parse_toggle():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Toggle on the lamp")
    assert task.task_type == "interaction"
    assert task.target_object == "lamp"
    assert task.interact_action == "toggle"
```

- [ ] **Step 2: Implement parser.py**

Create `src/task/parser.py` — regex-based fallback:
- Navigation verbs: "go to", "find", "navigate to", "move near", "walk to"
- Interaction verbs: "open" → open, "pick up" / "grab" → pickup, "toggle" / "turn on" / "switch" → toggle
- Extract target_object using pattern: verb + "the" + optional_adjective + noun
- If LLM client provided, use it; otherwise regex

- [ ] **Step 3: Write episode generator test**

Create `tests/test_episode_generator.py`:

```python
from src.task.episode_generator import EpisodeGenerator

def test_generate_episodes():
    gen = EpisodeGenerator("configs/scenes.yaml")
    episodes = gen.generate()
    assert len(episodes) > 0
    for ep in episodes:
        assert ep.scene_name
        assert ep.target_object
        assert ep.task_type in ("navigation", "interaction")
        assert ep.instruction
        assert isinstance(ep.random_seed, int)

def test_same_seed_for_strategies():
    gen = EpisodeGenerator("configs/scenes.yaml")
    episodes = gen.generate()
    # Each episode should have a deterministic seed
    seeds = [(ep.target_object, ep.random_seed) for ep in episodes]
    assert len(set(seeds)) == len(seeds)  # all unique
```

- [ ] **Step 4: Implement episode_generator.py**

Create `src/task/episode_generator.py` from spec section 4.9:
- `EpisodeSpec` dataclass
- `EpisodeGenerator.__init__(config_path)` — load scenes.yaml
- `generate()` — create EpisodeSpec list: for each scene × target × instruction, generate `episodes_per_target` specs with sequential random seeds

- [ ] **Step 5: Write metrics test**

Create `tests/test_metrics.py`:

```python
import pytest
from src.common.schemas import TaskSpec, ActionDecision, EpisodeResult
from src.evaluation.metrics import compute_success_rate, compute_spl, compute_avg_steps, classify_failure

def make_result(success, steps, path_length=5.0, shortest_path=4.0):
    task = TaskSpec(instruction="test", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)
    actions = [ActionDecision(action="MOVE_FORWARD", reason="", policy_name="rule", latency_ms=50)
               for _ in range(steps)]
    return EpisodeResult(
        task=task, success=success, steps=steps,
        path_length=path_length, shortest_path=shortest_path,
        spl=shortest_path / max(path_length, shortest_path) if success else 0.0,
        actions=actions, frames=[], video_path=None
    )

def test_success_rate():
    results = [make_result(True, 5), make_result(True, 8), make_result(False, 20)]
    assert compute_success_rate(results) == pytest.approx(2/3, abs=0.01)

def test_spl():
    results = [make_result(True, 5, 5.0, 4.0)]
    spl = compute_spl(results)
    assert spl == pytest.approx(4.0 / 5.0, abs=0.01)

def test_avg_steps():
    results = [make_result(True, 5), make_result(True, 8)]
    assert compute_avg_steps(results) == 6.5

def test_classify_failure():
    result = make_result(False, 100)
    failure_type = classify_failure(result)
    assert failure_type  # returns some failure class string
```

- [ ] **Step 6: Implement metrics.py**

Create `src/evaluation/metrics.py` from spec section 4.10:
- `compute_success_rate(results) → float`
- `compute_spl(results) → float` — formula: Σ(S_i × L_i / max(P_i, L_i)) / N
- `compute_avg_path_length(results) → float`
- `compute_avg_steps(results) → float`
- `compute_avg_decision_time(results) → float`
- `classify_failure(result) → str` — return one of: NOT_FOUND, WRONG_TARGET, EARLY_STOP, LOOP, LLM_ERROR, UNREACHABLE based on heuristics (check if target was ever detected, if loop was detected in actions, etc.)

- [ ] **Step 7: Run tests**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_parser.py tests/test_episode_generator.py tests/test_metrics.py -v
```

Expected: All pass

- [ ] **Step 8: Commit**

```bash
git add src/task/ src/evaluation/metrics.py tests/test_parser.py tests/test_episode_generator.py tests/test_metrics.py
git commit -m "feat: task parser, episode generator, and evaluation metrics"
```

---

## Task 8: Batch Experiment & Comparison

**Files:**
- Create: `scripts/run_experiment.py`
- Modify: `src/perception/depth.py` — add DepthAnythingEstimator

- [ ] **Step 0: Add DepthAnythingEstimator to depth.py**

Add `DepthAnythingEstimator` class to `src/perception/depth.py`:
- Load Depth Anything V2 small model on GPU
- `estimate(image, detection)` — run depth inference on image, average depth values within detection bbox, map to NEAR/MEDIUM/FAR using thresholds
- Lazy-load model (only when first called) to save VRAM
- If model fails to load, log warning and fall back to HeuristicDepthEstimator

- [ ] **Step 1: Create run_experiment.py**

Create `scripts/run_experiment.py`:
1. Load config (strategy="rule" then strategy="llm")
2. Load episode specs from scenes.yaml
3. For each strategy:
   - Create components with appropriate pipeline:
     - **Rule:** `matcher=None`, `HeuristicDepthEstimator`, `RulePolicy`
     - **LLM:** `CLIPMatcher`, `DepthAnythingEstimator`, `LLMPolicy`
   - Run all episodes with same specs (same scene, seed, target)
   - Collect EpisodeResult list
4. Compute metrics for both strategies
5. Print comparison table
6. Save results to `outputs/` as JSON

Usage: `python scripts/run_experiment.py --config configs/default.yaml --scenes configs/scenes.yaml`

- [ ] **Step 2: Run small-scale experiment**

```bash
cd /mnt/d/Project4P/embodied-agent && python scripts/run_experiment.py --max-episodes 2
```

Expected: Runs 2 episodes with rule strategy, then 2 with LLM strategy, prints comparison table.

- [ ] **Step 3: Commit**

```bash
git add scripts/run_experiment.py
git commit -m "feat: batch experiment runner with rule vs LLM comparison"
```

**Milestone: Phase 3 complete — comparison experiments produce SPL and Success Rate.**

---

## Task 9: Visualization & Video Generation

**Files:**
- Create: `src/evaluation/visualizer.py`
- Create: `scripts/demo.py`

- [ ] **Step 1: Implement visualizer.py**

Create `src/evaluation/visualizer.py` from spec section 4.11:
- `draw_detections(image, perception) → image` — overlay bounding boxes, labels, clip scores, distance level
- `generate_trajectory_video(result, output_path) → path` — create MP4 from frames with overlaid detections and decisions
- `generate_comparison_table(rule_results, llm_results) → str` — markdown table with all metrics

- [ ] **Step 1b: Write visualizer test**

Create `tests/test_visualizer.py`:

```python
import numpy as np
from src.evaluation.visualizer import Visualizer
from src.common.schemas import Detection, PerceptionResult

def test_draw_detections():
    viz = Visualizer()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    det = Detection(label="chair", bbox=[50,50,150,150], confidence=0.9,
                    screen_position="center", clip_score=0.85)
    perception = PerceptionResult(detections=[det], target_found=True,
                                   target_detection=det, distance_level="NEAR")
    result_img = viz.draw_detections(img, perception)
    assert result_img.shape == (300, 300, 3)
    assert not np.array_equal(result_img, img)  # image was modified

def test_generate_comparison_table():
    viz = Visualizer()
    from src.common.schemas import TaskSpec, EpisodeResult
    task = TaskSpec(instruction="test", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)
    rule_results = [EpisodeResult(task=task, success=True, steps=10,
                                   path_length=5.0, shortest_path=4.0, spl=0.8,
                                   actions=[], frames=[], video_path=None)]
    llm_results = [EpisodeResult(task=task, success=True, steps=8,
                                  path_length=4.0, shortest_path=4.0, spl=1.0,
                                  actions=[], frames=[], video_path=None)]
    table = viz.generate_comparison_table(rule_results, llm_results)
    assert "rule" in table.lower() or "baseline" in table.lower()
    assert "llm" in table.lower() or "vision+language" in table.lower()
```

- [ ] **Step 1c: Run visualizer tests**

```bash
cd /mnt/d/Project4P/embodied-agent && python -m pytest tests/test_visualizer.py -v
```

Expected: 2 passed

- [ ] **Step 2: Create demo.py**

Create `scripts/demo.py` — interactive CLI:
1. Load config
2. Prompt user for scene name (or default)
3. Enter instruction loop:
   - Read NL instruction from stdin
   - Parse → TaskSpec
   - Run episode
   - Print step-by-step results
   - Save trajectory video
4. Type "quit" to exit

- [ ] **Step 3: Test demo manually**

```bash
cd /mnt/d/Project4P/embodied-agent && python scripts/demo.py
```

Try: "Go to the chair" and "Find the microwave"

- [ ] **Step 4: Commit**

```bash
git add src/evaluation/visualizer.py scripts/demo.py
git commit -m "feat: trajectory visualization, video generation, and interactive demo"
```

**Milestone: Phase 4 core complete — all deliverables functional.**

---

## Task 10: Final Polish & Failure Analysis

**Files:**
- Modify: various files for cleanup
- Create: `outputs/failure_analysis.md` (generated)

- [ ] **Step 1: Run full experiment (10+ episodes per strategy)**

```bash
cd /mnt/d/Project4P/embodied-agent && python scripts/run_experiment.py
```

Save outputs.

- [ ] **Step 2: Analyze failure cases**

From the experiment results, select ≥3 failure episodes. For each:
- Show the instruction, scene, and step-by-step actions
- Identify failure type using `classify_failure()`
- Describe what went wrong and why
- Suggest potential fix

Write analysis to `outputs/failure_analysis.md`.

- [ ] **Step 3: Final cleanup**

- Ensure all modules have minimal comments
- Verify `requirements.txt` versions
- Ensure all tests pass: `python -m pytest tests/ -v`
- Generate 10+ trajectory videos

- [ ] **Step 4: Commit**

```bash
git add .
git commit -m "feat: full experiment results, failure analysis, and final cleanup"
```

**Milestone: Project complete — all deliverables ready.**
