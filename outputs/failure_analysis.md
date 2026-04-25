# Failure Analysis Report

**Experiment:** `outputs/experiment_20260425_214450.json`
**Date:** 2026-04-25
**Episodes:** 10 per strategy (rule, llm)
**Environment:** WSL2 Ubuntu 22.04, RTX 4060 Laptop 8GB, AI2-THOR 5.0.0

## Overall Results

| Metric           | Rule | LLM (fallback) |
|------------------|------|----------------|
| Total Episodes   | 10   | 10             |
| Success Rate     | 0.30 | 0.30           |
| SPL              | 0.30 | 0.30           |
| Avg Steps        | 100  | 100            |
| Avg Decision (ms)| 0.005| 0.214          |

Note: LLM strategy fell back to rule policy because OPENAI_API_KEY was not set. Both strategies produce identical decision logic; the only difference is the ~0.2ms latency overhead from the failed OpenAI client instantiation attempt per step.

All 10 episodes target the "chair" object across 4 floor plans (FloorPlan1-4), with 3 episodes per scene for FloorPlan1-3 and 1 for FloorPlan4.

**Successes (6 total, 3 per strategy):** FloorPlan2 episodes (Episodes 4-6 in each strategy).
**Failures (14 total, 7 per strategy):** FloorPlan1 (3), FloorPlan3 (3), FloorPlan4 (1).

---

## Failure Case 1: FloorPlan1 -- Target Detection Intermittent, Agent Stuck in Loop

**Episode:** Rule strategy, Episode 1 ("Go to the chair" in FloorPlan1, seed=42)
**Failure Type:** `NOT_FOUND` (via classify_failure)

### Context
- Instruction: "Go to the chair"
- Scene: FloorPlan1
- Max steps: 100

### Step-by-step Actions (condensed pattern)
| Steps | Action       | Reason                                  |
|-------|-------------|------------------------------------------|
| 1     | TURN_LEFT   | Target not visible, searching            |
| 2     | TURN_LEFT   | Target on left side                      |
| 3     | TURN_LEFT   | Target not visible, searching            |
| 4     | TURN_RIGHT  | Breaking loop (repeated TURN_LEFT)       |
| 5-7   | TURN_LEFT   | Target not visible, searching            |
| 8     | TURN_RIGHT  | Breaking loop (repeated TURN_LEFT)       |
| 9-10  | TURN_LEFT   | Target not visible / Target on left side |
| 11    | TURN_LEFT   | Target not visible, searching            |
| 12    | TURN_RIGHT  | Breaking loop (repeated TURN_LEFT)       |
| ...   | ...         | Same 4-step pattern repeats through 100  |

### What Went Wrong
The agent detects the chair briefly (on "left side") approximately every 4 steps, but the detection is fleeting -- the chair appears at the edge of the viewport as the agent rotates, then disappears on the next turn. The agent never sees the chair centered or in the middle third of the screen, so it never gets a MOVE_FORWARD action. The loop-breaking mechanism (TURN_RIGHT after 3x TURN_LEFT) is too weak -- it just reverses direction momentarily, re-detecting the chair at the edge, and resuming the same cycle.

The core issue is that YOLO detects the chair only in the leftmost 1/3 of the 300x300 viewport. The rule policy turns toward it (TURN_LEFT), but a single left turn overshoots past the chair, losing it from view. The agent needs finer-grained angular control or a wider field of view.

### Suggested Fix
1. **Reduce turn angle**: AI2-THOR defaults to 90-degree turns, which is too coarse for narrow detections. Use `RotateDegree` with smaller angles (e.g., 30 or 45 degrees) when the target is on the edge of the viewport.
2. **Add "target was recently visible" state**: Track whether the target was seen in the last N steps and bias toward MOVE_FORWARD instead of pure turning when making incremental progress.
3. **Increase resolution**: The 300x300 viewport limits detection quality. Increasing to 600x600 would improve YOLO recall.

---

## Failure Case 2: FloorPlan3 -- Target Never Detected

**Episode:** Rule strategy, Episode 7 ("Go to the chair" in FloorPlan3, seed=48)
**Failure Type:** `NOT_FOUND` (via classify_failure)

### Context
- Instruction: "Go to the chair"
- Scene: FloorPlan3
- Max steps: 100

### Step-by-step Actions (condensed pattern)
| Steps | Action       | Reason                            |
|-------|-------------|-----------------------------------|
| 1     | TURN_LEFT   | Target not visible, searching     |
| 2     | TURN_LEFT   | Target not visible, searching     |
| 3     | TURN_LEFT   | Target not visible, searching     |
| 4     | TURN_RIGHT  | Breaking loop (repeated TURN_LEFT)|
| 5-7   | TURN_LEFT   | Target not visible, searching     |
| 8     | TURN_RIGHT  | Breaking loop (repeated TURN_LEFT)|
| ...   | ...         | Same 4-step pattern repeats       |

### What Went Wrong
In FloorPlan3, the chair is never detected by YOLO across all 100 steps. The agent performs a monotonous search pattern: 3x TURN_LEFT, 1x TURN_RIGHT (loop break), repeat. It never sees the target at all.

Possible causes:
1. **Chair not in YOLO COCO classes at this angle**: YOLOv8n may not detect the chair from certain viewpoints (e.g., only the back of the chair visible, or chair occluded by a table).
2. **Chair too far away**: In FloorPlan3, the agent's spawn point may be far from any chair, making it too small in the 300x300 viewport to exceed the 0.3 confidence threshold.
3. **No MOVE_FORWARD exploration**: The agent only rotates in place. Without ever moving forward, it cannot explore new areas of the scene. The search strategy is purely rotational.

### Suggested Fix
1. **Add exploratory MOVE_FORWARD**: When the target has not been found for N consecutive steps, the agent should MOVE_FORWARD into a new area rather than only rotating. A "explore" sub-policy could be triggered after e.g., 20 consecutive "not found" states.
2. **Use AI2-THOR semantic maps**: Query `controller.get_object_positions()` to get a coarse sense of direction, even if only for exploration heuristics.
3. **Lower confidence threshold for initial search**: When the target has not been seen for a while, temporarily lower the YOLO confidence threshold to catch distant/partial detections.

---

## Failure Case 3: FloorPlan4 -- Target Never Detected (Different Scene Layout)

**Episode:** Rule strategy, Episode 10 ("Go to the chair" in FloorPlan4, seed=51)
**Failure Type:** `NOT_FOUND` (via classify_failure)

### Context
- Instruction: "Go to the chair"
- Scene: FloorPlan4
- Max steps: 100

### Step-by-step Actions
Identical pattern to Failure Case 2: pure TURN_LEFT / TURN_RIGHT loop with zero detections.

### What Went Wrong
Same root cause as FloorPlan3: the chair is never detected. FloorPlan4 may have a layout where chairs are in adjacent rooms or behind walls from the agent's starting position. The agent has no ability to navigate between rooms since it cannot detect doorways or open passages.

The `shortest_path` is `null` for all failed FloorPlan1/3/4 episodes, indicating the BFS on reachable positions either failed or the target was not found in the object metadata.

### Suggested Fix
1. **Room-to-room navigation**: Implement a frontier-based exploration strategy that identifies and moves toward unexplored areas, rather than purely reactive object seeking.
2. **Map building**: Maintain a simple occupancy grid as the agent moves, enabling systematic exploration of the entire floor plan.
3. **Multi-phase approach**: Phase 1 -- explore the scene (rotate + move forward systematically). Phase 2 -- navigate to detected target. This decouples search from approach.

---

## Cross-Cutting Issues

### 1. Path Length Always Zero
All episodes (successful and failed) report `path_length: 0.0`. This is because `_compute_path_length()` counts MOVE_FORWARD actions, but the agent rarely moves forward -- it almost exclusively rotates. Even the "successful" FloorPlan2 episodes have path_length=0.0 with SPL=1.0, which is inconsistent (SPL=1.0 implies the agent reached the target via the shortest path, but 0 path length contradicts this).

**Root cause:** The success check uses AI2-THOR metadata (`get_object_positions()`) to compute distance to the target, independent of the agent's path. In FloorPlan2, the agent starts close enough to a chair (within 1.5m) that the episode succeeds despite the agent never actually navigating to it. The SPL formula uses `shortest_path / max(path_length, shortest_path)`, and since shortest_path=0.75 and path_length=0.0, it computes 0.75/max(0.0, 0.75) = 1.0.

**Fix:** The path_length computation should also account for displacement from the starting position to the final position, not just MOVE_FORWARD counts. Alternatively, track the actual Euclidean distance traveled using position deltas.

### 2. No Exploratory Forward Movement
The rule policy only issues MOVE_FORWARD when the target is found AND centered AND at MEDIUM/FAR distance. There is no mechanism for the agent to explore unknown areas. This means the agent is entirely reliant on YOLO detecting the target from its starting position and orientation.

### 3. Loop Breaking Is Insufficient
The current loop breaker triggers after 3 identical turns and reverses direction. This creates a 4-step oscillation (3x LEFT, 1x RIGHT) that repeats indefinitely without covering new ground. A better approach would be to MOVE_FORWARD after breaking a loop, or to randomize the break direction.

### 4. LLM Fallback Overhead
When OPENAI_API_KEY is not set, each step incurs ~0.2ms of overhead from the failed OpenAI client instantiation. This is negligible but should be cached (check once at init, set a flag).

---

## Recommendations (Priority Order)

1. **Add exploration behavior**: After N steps without target detection, switch to a MOVE_FORWARD + alternate turn pattern.
2. **Reduce turn granularity**: Use smaller rotation angles (30-45 degrees) for finer approach control.
3. **Fix path_length computation**: Track actual position deltas instead of counting MOVE_FORWARD actions.
4. **Increase viewport resolution**: 600x600 or higher for better YOLO detection on distant objects.
5. **Cache LLM availability check**: Avoid per-step exception handling for known-missing API key.
