---
name: Embodied Agent System Design
date: 2026-04-25
status: approved
---
# 基于AI2-THOR的多模态具身智能Agent — 系统设计文档

## 1. 项目概述

**目标：** 在AI2-THOR三维室内环境中构建自然语言驱动的多模态导航智能体。

**项目性质：** 课程大作业，1-2个月周期。

**核心约束：**

- 环境：Windows + WSL2，NVIDIA GPU (8GB+ VRAM)
- 决策阶段禁止使用AI2-THOR metadata真值
- 至少10个episode，需要规则vs LLM对比实验

**设计策略：** B的接口设计（双策略热切换）+ C的开发顺序（先轻量跑通，再替换重模型）。

## 1.1 VRAM预算与性能分析

8GB VRAM需要同时运行AI2-THOR和多个模型：


| 组件                      | VRAM占用   | 说明                          |
| ------------------------- | ---------- | ----------------------------- |
| AI2-THOR (Unity渲染)      | ~1.5GB     | 不可压缩                      |
| YOLOv8n                   | ~0.3GB     | nano版，推理20-50ms           |
| CLIP ViT-B/32             | ~0.6GB     | 批量推理可优化                |
| Depth Anything V2 (small) | ~1.0GB     | 阶段3才启用                   |
| 系统预留                  | ~1.0GB     | CUDA上下文等                  |
| **阶段2总计**             | **~3.4GB** | ✅ 充裕                       |
| **阶段3总计**             | **~4.4GB** | ✅ 可行，但需按需加载深度模型 |

**延迟预算（单步<2秒目标）：**

- YOLOv8n推理：~30ms
- CLIP匹配（10个候选，批处理）：~100ms
- Depth Anything V2：~150ms
- GPT-5.2 API：~500-1500ms（主要瓶颈）
- **总计：~0.8-1.8秒** — 可达标，API延迟是变量

**优化策略：**

- 深度模型按需加载：仅在目标可见时运行
- CLIP批处理：所有候选区域一次前向传播
- 若API超时，设2秒超时自动降级到规则策略

## 1.2 WSL2环境要求

- WSL2 + Ubuntu 22.04
- NVIDIA驱动 ≥ 525（支持WSL2 GPU直通）
- 使用WSLg或VcXsrv处理AI2-THOR Unity窗口
- AI2-THOR版本需与Unity版本兼容（测试ai2thor>=5.0）

## 1.3 成功判定标准

**成功条件（全部满足）：**

1. 智能体在`max_steps`（默认100步）内执行了STOP动作
2. 目标物体在STOP时的AI2-THOR metadata中处于可见状态
3. 智能体与目标物体之间的欧式距离 < 成功阈值（默认1.5米）

**失败分类：**

- `NOT_FOUND`：整个episode中目标从未被检测到
- `WRONG_TARGET`：检测或匹配到了错误的物体
- `EARLY_STOP`：距离估计不准导致提前STOP
- `LOOP`：检测到动作循环模式
- `LLM_ERROR`：LLM连续输出非法动作
- `UNREACHABLE`：目标被遮挡或不可达

此判定使用AI2-THOR metadata（仅用于评估，不输入决策模块）。

## 2. 系统架构

### 2.1 文件结构

```
embodied-agent/
├── configs/
│   ├── default.yaml          # 默认实验配置
│   └── scenes.yaml           # 场景与episode定义
├── src/
│   ├── agent/
│   │   ├── runner.py          # Episode主循环
│   │   └── controllers.py     # AI2-THOR控制器封装
│   ├── perception/
│   │   ├── detector.py        # YOLO目标检测
│   │   ├── matcher.py         # CLIP语义匹配
│   │   ├── depth.py           # 深度/距离估计
│   │   └── pipeline.py        # 感知管线（组合以上三个模块）
│   ├── decision/
│   │   ├── base.py            # DecisionPolicy抽象接口
│   │   ├── rule_policy.py     # 规则Baseline
│   │   └── llm_policy.py      # LLM决策策略
│   ├── task/
│   │   ├── parser.py          # 自然语言→TaskSpec
│   │   └── episode_generator.py # Episode规格生成
│   ├── evaluation/
│   │   ├── metrics.py         # SPL, Success Rate等
│   │   └── visualizer.py      # 轨迹可视化+视频
│   └── common/
│       ├── schemas.py         # 核心数据结构
│       └── logger.py          # 统一日志
├── scripts/
│   ├── run_episode.py          # 运行单个episode
│   ├── run_experiment.py       # 批量实验+对比
│   └── demo.py                # 命令行交互demo
├── outputs/                    # 运行结果（自动生成）
├── requirements.txt
└── 需求文档.md
```

### 2.2 模块职责


| 模块        | 职责                            | 对外接口                                     |
| ----------- | ------------------------------- | -------------------------------------------- |
| agent/      | Episode主循环、AI2-THOR场景管理 | `run_episode()`, `reset_scene()`             |
| perception/ | YOLO检测、CLIP匹配、距离估计    | `detect()`, `match()`, `estimate_distance()` |
| decision/   | 规则策略、LLM策略               | `decide() -> ActionDecision`                 |
| task/       | 自然语言解析                    | `parse() -> TaskSpec`                        |
| evaluation/ | 指标计算、可视化                | `compute_metrics()`, `generate_video()`      |
| common/     | 数据结构、日志                  | dataclass定义                                |

### 2.3 数据流

```
用户NL指令 → parser → TaskSpec
                         ↓
AI2-THOR → Observation(rgb, step, heading, collision)
                         ↓
detector → detections[] → matcher → target_detection + clip_score
                         ↓
depth → distance_level (NEAR/MEDIUM/FAR)
                         ↓
              PerceptionResult
                         ↓
         DecisionPolicy.decide() → ActionDecision
                         ↓
         controllers.execute() → AI2-THOR action
                         ↓
                    循环直到STOP/成功/最大步数
                         ↓
              EpisodeResult(success, spl, ...)
```

## 3. 核心数据结构

### TaskSpec

```python
@dataclass
class TaskSpec:
    instruction: str              # 原始自然语言
    task_type: str                # "navigation" | "interaction"
    target_object: str            # "chair"
    target_attributes: list[str]  # ["red"]
    interact_action: str | None   # "open" | "pickup" | "toggle" | None
```

### Observation

```python
@dataclass
class Observation:
    rgb_image: np.ndarray         # H×W×3
    step: int
    scene_name: str               # "FloorPlan1"
    agent_position: dict          # {"x": ..., "y": ..., "z": ...}
    agent_heading: float          # 度数
    collision: bool               # 上一步是否碰撞
```

### PerceptionResult

```python
@dataclass
class Detection:
    label: str
    bbox: list[float]             # [x1, y1, x2, y2]
    confidence: float
    screen_position: str          # "left" | "center" | "right"
    clip_score: float             # 语义匹配分（0-1）

@dataclass
class PerceptionResult:
    detections: list[Detection]
    target_found: bool
    target_detection: Detection | None
    distance_level: str | None    # "NEAR" | "MEDIUM" | "FAR"
```

### ActionDecision

```python
@dataclass
class ActionDecision:
    action: str                   # MOVE_FORWARD / TURN_LEFT / TURN_RIGHT / STOP / INTERACT_*
    reason: str                   # 决策原因
    policy_name: str              # "rule" | "llm"
    latency_ms: float
```

### EpisodeResult

```python
@dataclass
class EpisodeResult:
    task: TaskSpec
    success: bool
    steps: int
    path_length: float
    shortest_path: float | None   # BFS估算
    spl: float | None
    actions: list[ActionDecision]
    frames: list[np.ndarray]      # 每步RGB帧
    video_path: str | None
```

## 4. 模块详细设计

### 4.1 agent/controllers.py — AI2-THOR封装

**职责：** 封装AI2-THOR Controller，提供场景管理、RGB采集和动作执行接口。

```python
class ThorController:
    def __init__(self, config): ...
    def reset_scene(self, scene_name: str, random_seed: int = None) -> Observation: ...
    def get_observation(self) -> Observation: ...
    def execute_action(self, action: str) -> Observation: ...
    def get_reachable_positions(self) -> list: ...   # 用于BFS最短路径
    def get_object_positions(self) -> dict: ...       # 仅评估用
```

**动作映射：**

- `MOVE_FORWARD` → `controller.step("MoveAhead")`
- `TURN_LEFT` → `controller.step("RotateLeft")`
- `TURN_RIGHT` → `controller.step("RotateRight")`
- `STOP` → 结束episode
- `INTERACT_OPEN` → `controller.step("OpenObject", objectId=...)`
- `INTERACT_PICKUP` → `controller.step("PickupObject", objectId=...)`
- `INTERACT_TOGGLE` → `controller.step("ToggleObjectOn/Off", objectId=...)`

### 4.2 perception/detector.py — YOLO目标检测

**职责：** 对RGB图像进行目标检测，输出候选物体列表。

```python
class YOLODetector:
    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.3): ...
    def detect(self, image: np.ndarray, target_classes: list[str] = None) -> list[Detection]: ...
```

**关键决策：**

- 默认使用YOLOv8n（nano版，最快），如精度不足可换s/m版本
- `target_classes`参数用于过滤只保留与任务相关的类别
- `screen_position`根据bbox中心x坐标划分：左1/3="left"，中1/3="center"，右1/3="right"

**YOLO类名与AI2-THOR物体类型映射：**
YOLOv8基于COCO数据集训练，类名可能与AI2-THOR物体类型不一致。定义映射表：

```python
YOLO_TO_THOR = {
    "tv": "Television", "tvmonitor": "Television",
    "couch": "Sofa", "sofa": "Sofa",
    "chair": "Chair", "dining table": "DiningTable",
    "refrigerator": "Fridge", "microwave": "Microwave",
    "oven": "StoveBurner", "toaster": "Toaster",
    "sink": "Sink", "toilet": "Toilet",
    "bed": "Bed", "potted plant": "HousePlant",
    "book": "Book", "cup": "Mug", "bowl": "Bowl",
    "bottle": "Bottle", "remote": "RemoteControl",
    "cell phone": "CellPhone", "laptop": "Laptop",
}
```

反向映射用于从用户指令中的AI2-THOR物体名找到YOLO可检测的类别。

### 4.3 perception/matcher.py — CLIP语义匹配

**职责：** 根据自然语言指令从候选物体中选择目标。

```python
class CLIPMatcher:
    def __init__(self, model_name: str = "ViT-B/32"): ...
    def match(self, instruction: str, image: np.ndarray, detections: list[Detection]) -> Detection | None: ...
```

**匹配策略：**

1. 对每个检测框裁剪图像区域
2. 计算CLIP文本-图像相似度
3. 更新每个Detection的`clip_score`
4. 返回得分最高的Detection作为目标

### 4.4 perception/depth.py — 距离估计

**职责：** 估计目标与智能体的相对距离等级。

```python
class DepthEstimator(ABC):
    def estimate(self, image: np.ndarray, detection: Detection | None) -> str | None: ...

class HeuristicDepthEstimator(DepthEstimator):
    """基于检测框面积和位置的启发式估计"""
    def estimate(self, image, detection) -> str | None: ...

class DepthAnythingEstimator(DepthEstimator):
    """基于Depth Anything V2的单目深度估计"""
    def estimate(self, image, detection) -> str | None: ...
```

**启发式规则（阶段2使用）：**

- 检测框面积占图像 >15% → NEAR
- 检测框面积占图像 5%-15% → MEDIUM
- 检测框面积占图像 <5% → FAR
- 目标未检测到 → None

**Depth Anything V2（阶段3替换）：**

- 使用相对深度值在目标bbox区域取平均
- 根据深度阈值映射为NEAR/MEDIUM/FAR

### 4.5 perception/pipeline.py — 感知管线

**职责：** 组合检测、匹配、距离估计三个模块，提供统一的`process()`接口。

```python
class PerceptionPipeline:
    def __init__(self, detector: YOLODetector, matcher: CLIPMatcher | None,
                 depth_estimator: DepthEstimator):
        self.detector = detector
        self.matcher = matcher       # None = 规则Baseline模式（不用CLIP）
        self.depth_estimator = depth_estimator

    def process(self, observation: Observation, task: TaskSpec) -> PerceptionResult:
        # 1. YOLO检测
        detections = self.detector.detect(observation.rgb_image, target_classes=[task.target_object])

        # 2. 目标匹配
        if self.matcher is not None:
            # LLM策略：使用CLIP语义匹配
            target = self.matcher.match(task.instruction, observation.rgb_image, detections)
        else:
            # 规则Baseline：仅按类别标签匹配，不用CLIP
            target = self._match_by_label(detections, task.target_object)

        # 3. 距离估计（目标可见时才计算）
        distance = self.depth_estimator.estimate(observation.rgb_image, target) if target else None

        return PerceptionResult(
            detections=detections,
            target_found=target is not None,
            target_detection=target,
            distance_level=distance
        )

    def _match_by_label(self, detections, target_object) -> Detection | None:
        """规则Baseline专用：按YOLO标签匹配，不使用CLIP"""
        for d in detections:
            thor_name = YOLO_TO_THOR.get(d.label, d.label)
            if target_object.lower() in (d.label.lower(), thor_name.lower()):
                return d
        return None
```

**关键设计：** 通过`matcher`是否为None来区分两种感知模式。规则Baseline只用标签匹配（公平对比），LLM策略使用CLIP语义匹配。

### 4.5 decision/base.py — 决策接口

```python
class DecisionPolicy(ABC):
    @abstractmethod
    def decide(self, task: TaskSpec, observation: Observation,
               perception: PerceptionResult, history: list[ActionDecision]) -> ActionDecision: ...
```

### 4.6 decision/rule_policy.py — 规则Baseline

**不使用CLIP匹配结果和LLM推理，仅依赖检测结果和启发式距离。**

```python
class RulePolicy(DecisionPolicy):
    def decide(self, task, observation, perception, history) -> ActionDecision:
        # 循环检测：最近5步有重复模式 → 随机扰动
        # 碰撞处理：上一步碰撞 → 优先转向
        # 核心规则：
        if not perception.target_found:
            return TURN_LEFT  # 旋转搜索
        if perception.target_detection.screen_position == "left":
            return TURN_LEFT
        if perception.target_detection.screen_position == "right":
            return TURN_RIGHT
        if perception.distance_level in ("FAR", "MEDIUM"):
            return MOVE_FORWARD
        if perception.distance_level == "NEAR":
            return STOP
```

**循环检测逻辑：**

- 记录最近6步动作
- 如果最近4步中有3次相同转向 → 改为前进或反向转
- 如果连续3次碰撞 → 随机动作打破僵局

### 4.7 decision/llm_policy.py — LLM决策

```python
class LLMPolicy(DecisionPolicy):
    def __init__(self, api_key: str, model: str = "gpt-5.2"): ...
    def decide(self, task, observation, perception, history) -> ActionDecision:
        prompt = self._build_prompt(task, perception, history)
        response = self._call_llm(prompt)
        action = self._parse_action(response)
        if not self._validate(action):
            return self._fallback(perception)  # 回退到规则
        return action
```

**LLM Prompt模板：**

```
你是一个室内导航智能体。根据以下信息选择下一步动作。

任务：{instruction}
目标物体：{target_object}
当前检测到的物体：{detections_summary}
目标是否可见：{target_found}
目标位置：{screen_position}
目标距离：{distance_level}
最近动作历史：{recent_actions}
是否碰撞：{collision}

可选动作：{available_actions}
请只输出一个动作。
```

`available_actions`根据任务类型动态生成：

- 导航任务：`MOVE_FORWARD, TURN_LEFT, TURN_RIGHT, STOP`
- 交互任务（目标NEAR时）：增加 `INTERACT_OPEN` / `INTERACT_PICKUP` / `INTERACT_TOGGLE`

**动作校验白名单：** `["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP", "INTERACT_OPEN", "INTERACT_PICKUP", "INTERACT_TOGGLE"]`

**降级逻辑：** LLM返回非法动作或API调用失败 → 自动回退到规则策略。

### 4.8 task/parser.py — 任务解析

```python
class TaskParser:
    def __init__(self, llm_client=None): ...   # 接受API key或LLM客户端，非LLMPolicy
    def parse(self, instruction: str) -> TaskSpec: ...
```

使用LLM从自然语言中提取任务类型、目标物体、属性和交互动作。如果LLM不可用，回退到正则匹配：

- 匹配 "go to / find / navigate to" → navigation
- 匹配 "open / pick up / toggle" → interaction
- 提取名词作为target_object

### 4.9 task/episode_generator.py — Episode生成

**职责：** 根据配置文件生成episode规格列表，确保对比实验公平性。

```python
@dataclass
class EpisodeSpec:
    episode_id: int
    scene_name: str           # "FloorPlan1"
    target_object: str        # "chair"
    task_type: str            # "navigation" | "interaction"
    instruction: str          # "Go to the red chair"
    interact_action: str | None
    random_seed: int          # 确保两种策略使用相同的初始状态

class EpisodeGenerator:
    def __init__(self, config_path: str): ...
    def generate(self) -> list[EpisodeSpec]: ...
```

**scenes.yaml格式：**

```yaml
scenes:
  - FloorPlan1    # 厨房
  - FloorPlan2    # 客厅
  - FloorPlan3    # 卧室
  - FloorPlan4    # 浴室

targets:
  navigation:
    - object: "chair"
      instructions: ["Go to the chair", "Find the chair", "Navigate to the chair"]
    - object: "sofa"
      instructions: ["Go to the sofa", "Find the sofa"]
    - object: "microwave"
      instructions: ["Go to the microwave", "Find the microwave"]
  interaction:
    - object: "fridge"
      action: "open"
      instructions: ["Open the fridge"]
    - object: "mug"
      action: "pickup"
      instructions: ["Pick up the mug"]

experiment:
  episodes_per_target: 3       # 每个目标3个episode
  max_steps: 100
  success_distance: 1.5        # 米
  strategies: ["rule", "llm"]  # 两种策略用相同的episode_specs
```

**公平对比保证：** 两种策略使用完全相同的EpisodeSpec列表（相同场景、相同起点、相同目标），仅决策策略不同。

### 4.10 evaluation/metrics.py — 评估指标

```python
def compute_success_rate(results: list[EpisodeResult]) -> float: ...
def compute_spl(results: list[EpisodeResult]) -> float: ...
def compute_avg_path_length(results: list[EpisodeResult]) -> float: ...
def compute_avg_steps(results: list[EpisodeResult]) -> float: ...
def compute_avg_decision_time(results: list[EpisodeResult]) -> float: ...
def classify_failure(result: EpisodeResult) -> str: ...
```

**SPL最短路径计算：**

- 使用AI2-THOR `get_reachable_positions()` 获取可通行网格
- 构建邻接图，BFS计算起点到目标附近的最短路径
- 此步骤仅用于评估，不输入决策模块

### 4.11 evaluation/visualizer.py — 可视化

```python
class Visualizer:
    def draw_detections(self, image: np.ndarray, perception: PerceptionResult) -> np.ndarray: ...
    def generate_trajectory_video(self, result: EpisodeResult, output_path: str) -> str: ...
    def generate_comparison_table(self, rule_results: list, llm_results: list) -> str: ...
```

视频生成：每帧叠加检测框、目标匹配高亮、距离等级、当前动作等信息。

### 4.12 agent/runner.py — Episode主循环

```python
class EpisodeRunner:
    def __init__(self, controller: ThorController, perception_pipeline: PerceptionPipeline,
                 decision_policy: DecisionPolicy, visualizer: Visualizer, config: dict): ...

    def run(self, task: TaskSpec, scene_name: str, seed: int = None) -> EpisodeResult:
        obs = self.controller.reset_scene(scene_name, random_seed=seed)
        history = []
        frames = [obs.rgb_image.copy()]

        for step in range(self.config["max_steps"]):
            perception = self.perception_pipeline.process(obs, task)
            decision = self.decision_policy.decide(task, obs, perception, history)
            history.append(decision)

            if decision.action == "STOP":
                break

            obs = self.controller.execute_action(decision.action)
            frames.append(obs.rgb_image.copy())

        return self._build_result(task, history, frames, obs)

    def _build_result(self, task, history, frames, final_obs) -> EpisodeResult:
        # 使用AI2-THOR metadata判定成功（仅评估用）
        success = self._check_success(final_obs, task)
        path_length = self._compute_path_length(history)
        shortest_path = self._compute_shortest_path(task)  # BFS
        spl = path_length / max(path_length, shortest_path) if success and shortest_path else 0.0

        return EpisodeResult(
            task=task, success=success, steps=len(history),
            path_length=path_length, shortest_path=shortest_path, spl=spl,
            actions=history, frames=frames, video_path=None
        )

    def _check_success(self, obs, task) -> bool:
        """使用AI2-THOR metadata检查成功条件"""
        metadata = self.controller.get_object_positions()
        target_pos = metadata.get(task.target_object)
        if target_pos is None:
            return False
        distance = euclidean(obs.agent_position, target_pos)
        return distance < self.config.get("success_distance", 1.5)
```

## 5. 渐进式开发阶段

### 阶段1：环境基础

- AI2-THOR安装验证（WSL2）
- controllers.py实现
- schemas.py数据结构定义
- 手动控制demo（键盘WASD操控）

### 阶段2：感知闭环

- YOLOv8检测（detector.py）
- 启发式距离估计（depth.py — HeuristicDepthEstimator）
- 规则策略（rule_policy.py）
- Episode主循环（runner.py）
- 命令行demo（demo.py）
- **里程碑：规则策略自动导航，输出Success Rate**

### 阶段3：LLM决策

- CLIP语义匹配（matcher.py）
- GPT-5.2决策策略（llm_policy.py）
- 自然语言任务解析（parser.py）
- Depth Anything V2（depth.py — DepthAnythingEstimator）
- 批量实验（run_experiment.py）
- 评估指标（metrics.py）
- **里程碑：规则vs LLM对比实验，完整SPL等指标**

### 阶段4：收尾完善

- 轨迹可视化+视频（visualizer.py）
- 失败案例分析（≥3个）
- 可选：交互任务扩展
- 可选：Gradio Web展示
- **里程碑：完整交付物**

## 6. 技术选型


| 模块     | 技术                  | 版本/说明           |
| -------- | --------------------- | ------------------- |
| Python   | 3.10+                 |                     |
| 仿真环境 | ai2thor               | 最新版              |
| 目标检测 | ultralytics (YOLOv8)  | yolov8n.pt (nano)   |
| 语义匹配 | openai-clip (CLIP)    | ViT-B/32            |
| 距离估计 | depth_anything_v2     | 启发式/深度模型可选 |
| 决策LLM  | OpenAI API (gpt-5.2)  |                     |
| 图像处理 | opencv-python, Pillow |                     |
| 可视化   | matplotlib, imageio   |                     |
| 数据     | numpy, pandas         |                     |
| 配置     | pyyaml                |                     |

## 7. 配置文件

### configs/default.yaml

```yaml
# 环境
thor:
  width: 300
  height: 300
  field_of_view: 90
  render_depth_image: false    # 不使用深度真值
  render_instance_segmentation: false

# 感知
perception:
  detector:
    model: "yolov8n.pt"
    confidence: 0.3
  matcher:
    model: "ViT-B/32"
    enabled: true              # false = 规则Baseline模式
  depth:
    mode: "heuristic"          # "heuristic" | "depth_anything"
    near_threshold: 0.15       # 检测框面积占比
    far_threshold: 0.05

# 决策
decision:
  strategy: "rule"             # "rule" | "llm"
  llm:
    model: "gpt-5.2"
    api_key_env: "OPENAI_API_KEY"
    timeout: 2.0               # 秒，超时降级到规则
    max_retries: 1

# Episode
episode:
  max_steps: 100
  success_distance: 1.5        # 米

# 可视化
output:
  dir: "outputs"
  save_frames: true
  save_video: true
  video_fps: 5
```

## 8. AI2-THOR metadata使用边界


| 用途         | 允许 | 说明                                 |
| ------------ | ---- | ------------------------------------ |
| 场景初始化   | ✅   | 加载场景、设置agent位置              |
| Episode生成  | ✅   | 随机选择场景、起点、目标             |
| 成功判定     | ✅   | 检查agent-目标距离是否<阈值          |
| SPL最短路径  | ✅   | reachable positions + BFS            |
| 失败分析     | ✅   | 事后对比真值与估计值                 |
| 实时决策输入 | ❌   | 禁止在决策阶段读取物体坐标、深度真值 |
