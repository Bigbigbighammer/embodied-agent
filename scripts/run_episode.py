#!/usr/bin/env python3
"""Run a single episode with specified instruction and strategy."""

import argparse
import yaml
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from src.common.schemas import TaskSpec
from src.agent.controllers import ThorController
from src.perception.detector import YOLODetector
from src.perception.depth import HeuristicDepthEstimator
from src.perception.depth import DepthAnythingEstimator
from src.perception.matcher import CLIPMatcher
from src.perception.pipeline import PerceptionPipeline
from src.decision.rule_policy import RulePolicy
from src.decision.llm_policy import LLMPolicy
from src.task.parser import TaskParser
from src.agent.runner import EpisodeRunner
from src.common.logger import setup_logger

logger = setup_logger("run_episode")


def main():
    parser = argparse.ArgumentParser(description="Run a single episode")
    parser.add_argument("instruction", help="Natural language instruction")
    parser.add_argument("--scene", default="FloorPlan1", help="AI2-THOR scene name")
    parser.add_argument("--strategy", default="rule", choices=["rule", "llm"], help="Decision strategy")
    parser.add_argument("--max-steps", type=int, default=100, help="Maximum steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file path")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["episode"]["max_steps"] = args.max_steps

    # Create components based on strategy
    controller = ThorController(config)
    detector = YOLODetector(
        model_name=config["perception"]["detector"]["model"],
        confidence=config["perception"]["detector"]["confidence"]
    )

    if args.strategy == "llm":
        matcher = CLIPMatcher(model_name=config["perception"]["matcher"]["model"])
        depth = DepthAnythingEstimator()
        llm_config = config["decision"]["llm"]
        api_key = os.environ.get(llm_config.get("api_key_env", "OPENAI_API_KEY"), "")
        policy = LLMPolicy(
            api_key=api_key,
            model=llm_config.get("model", "gpt-5.2"),
            timeout=llm_config.get("timeout", 30.0),
            max_retries=llm_config.get("max_retries", 1),
        )
    else:
        matcher = None
        depth = HeuristicDepthEstimator()
        policy = RulePolicy()

    pipeline = PerceptionPipeline(detector=detector, matcher=matcher, depth_estimator=depth)
    runner = EpisodeRunner(controller, pipeline, policy, config)

    # Parse task
    parser = TaskParser()
    task = parser.parse(args.instruction)

    # Run
    logger.info(f"Running: '{args.instruction}' in {args.scene} with {args.strategy} strategy")
    result = runner.run(task, args.scene, seed=args.seed)

    # Print summary
    print(f"\n{'='*50}")
    print(f"Result: {'SUCCESS' if result.success else 'FAILED'}")
    print(f"Steps: {result.steps}")
    print(f"Path length: {result.path_length:.2f}m")
    print(f"SPL: {result.spl:.3f}" if result.spl else "SPL: N/A")
    print(f"{'='*50}")

    controller.stop()


if __name__ == "__main__":
    main()
