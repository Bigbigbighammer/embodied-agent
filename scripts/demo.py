#!/usr/bin/env python3
"""Interactive demo: run embodied agent episodes from the command line.

Usage:
    python scripts/demo.py
    python scripts/demo.py --config configs/default.yaml
    python scripts/demo.py --scene FloorPlan1 --strategy rule
    python scripts/demo.py --scene FloorPlan22 --strategy llm

Commands:
    Type a natural language instruction to run an episode.
    Type 'quit' or 'exit' to stop.
"""

import argparse
import os
import sys
import time
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from src.common.schemas import TaskSpec
from src.common.logger import setup_logger
from src.task.parser import TaskParser
from src.agent.controllers import ThorController
from src.perception.detector import YOLODetector
from src.perception.matcher import CLIPMatcher
from src.perception.depth import HeuristicDepthEstimator, DepthAnythingEstimator
from src.perception.pipeline import PerceptionPipeline
from src.decision.rule_policy import RulePolicy
from src.decision.llm_policy import LLMPolicy
from src.agent.runner import EpisodeRunner
from src.evaluation.visualizer import Visualizer

logger = setup_logger("demo")


def build_pipeline_and_policy(config: dict, strategy: str):
    """Build perception pipeline and decision policy for the given strategy.

    Returns:
        Tuple of (pipeline, policy).
    """
    det_config = config["perception"]["detector"]
    detector = YOLODetector(
        model_name=det_config["model"],
        confidence=det_config["confidence"],
    )

    depth_config = config["perception"]["depth"]

    if strategy == "llm":
        # LLM strategy: CLIP matcher + DepthAnything estimator
        matcher_config = config["perception"]["matcher"]
        if matcher_config.get("enabled", True):
            matcher = CLIPMatcher(model_name=matcher_config["model"])
        else:
            matcher = None
        depth = DepthAnythingEstimator()

        llm_config = config["decision"]["llm"]
        api_key = os.environ.get(llm_config.get("api_key_env", "OPENAI_API_KEY"), "")
        policy = LLMPolicy(
            api_key=api_key,
            model=llm_config.get("model", "gpt-5.2"),
            timeout=llm_config.get("timeout", 2.0),
            max_retries=llm_config.get("max_retries", 1),
        )
    else:
        # Rule strategy: no CLIP, heuristic depth
        matcher = None
        depth = HeuristicDepthEstimator(
            near_threshold=depth_config.get("near_threshold", 0.15),
            far_threshold=depth_config.get("far_threshold", 0.05),
        )
        policy = RulePolicy()

    pipeline = PerceptionPipeline(detector=detector, matcher=matcher, depth_estimator=depth)
    return pipeline, policy


def run_episode_interactive(runner: EpisodeRunner, parser: TaskParser,
                             visualizer: Visualizer, config: dict,
                             instruction: str, scene_name: str):
    """Parse an instruction, run an episode, and display results.

    Args:
        runner: EpisodeRunner instance.
        parser: TaskParser instance.
        visualizer: Visualizer instance.
        config: Configuration dict.
        instruction: Natural language instruction.
        scene_name: AI2-THOR scene name.
    """
    print(f"\n  Parsing instruction: \"{instruction}\"")
    task = parser.parse(instruction)
    print(f"  Task type: {task.task_type} | Target: {task.target_object}"
          + (f" | Action: {task.interact_action}" if task.interact_action else ""))

    print(f"  Running episode in {scene_name}...")
    start_time = time.time()
    result = runner.run(task, scene_name)
    elapsed = time.time() - start_time

    # Print step-by-step results
    print(f"\n  --- Episode Complete ---")
    print(f"  Success: {result.success}")
    print(f"  Steps: {result.steps}")
    print(f"  Path length: {result.path_length:.2f} m")
    if result.spl is not None:
        print(f"  SPL: {result.spl:.3f}")
    print(f"  Elapsed: {elapsed:.1f}s")

    print(f"\n  Action history:")
    for i, action in enumerate(result.actions):
        print(f"    Step {i+1}: {action.action} ({action.policy_name}, {action.latency_ms:.1f}ms)"
              f" - {action.reason}")

    # Save trajectory video if frames available
    output_config = config.get("output", {})
    if output_config.get("save_video", True) and result.frames:
        output_dir = output_config.get("dir", "outputs")
        os.makedirs(output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        video_path = os.path.join(output_dir, f"demo_{timestamp}.mp4")
        fps = output_config.get("video_fps", 5)
        visualizer.generate_trajectory_video(result, video_path, fps=fps)
        print(f"\n  Video saved to: {video_path}")


def main():
    parser = argparse.ArgumentParser(description="Interactive embodied agent demo")
    parser.add_argument("--config", default="configs/default.yaml",
                        help="Config file path (default: configs/default.yaml)")
    parser.add_argument("--scene", default=None,
                        help="AI2-THOR scene name (default: prompt or FloorPlan1)")
    parser.add_argument("--strategy", default="rule", choices=["rule", "llm"],
                        help="Decision strategy (default: rule)")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Determine scene
    scene_name = args.scene
    if scene_name is None:
        scene_name = input("  Enter scene name (default: FloorPlan1): ").strip()
        if not scene_name:
            scene_name = "FloorPlan1"

    print(f"\n  Embodied Agent Interactive Demo")
    print(f"  Scene: {scene_name} | Strategy: {args.strategy}")
    print(f"  Type 'quit' or 'exit' to stop.\n")

    # Build components
    task_parser = TaskParser()
    controller = ThorController(config)
    pipeline, policy = build_pipeline_and_policy(config, args.strategy)
    runner = EpisodeRunner(controller, pipeline, policy, config)
    visualizer = Visualizer()

    # Instruction loop
    while True:
        try:
            instruction = input("  Instruction> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Exiting.")
            break

        if not instruction:
            continue
        if instruction.lower() in ("quit", "exit", "q"):
            print("  Exiting.")
            break

        try:
            run_episode_interactive(runner, task_parser, visualizer, config,
                                     instruction, scene_name)
        except Exception as e:
            logger.error(f"Episode failed: {e}")
            print(f"  Error: {e}")

    # Cleanup
    controller.stop()
    print("  Controller stopped. Goodbye!")


if __name__ == "__main__":
    main()
