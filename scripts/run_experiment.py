#!/usr/bin/env python3
"""Batch experiment runner: compare rule-based vs LLM-based navigation strategies.

Usage:
    python scripts/run_experiment.py --config configs/default.yaml --scenes configs/scenes.yaml
    python scripts/run_experiment.py --config configs/default.yaml --scenes configs/scenes.yaml --max-episodes 5
"""

import argparse
import json
import os
import sys
import time
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from src.common.schemas import EpisodeResult
from src.common.logger import setup_logger
from src.task.episode_generator import EpisodeGenerator
from src.agent.controllers import ThorController
from src.perception.detector import YOLODetector
from src.perception.matcher import CLIPMatcher
from src.perception.depth import HeuristicDepthEstimator, DepthAnythingEstimator
from src.perception.pipeline import PerceptionPipeline
from src.decision.rule_policy import RulePolicy
from src.decision.llm_policy import LLMPolicy
from src.agent.runner import EpisodeRunner
from src.evaluation.metrics import (
    compute_success_rate,
    compute_spl,
    compute_avg_path_length,
    compute_avg_steps,
    compute_avg_decision_time,
    generate_summary,
)

logger = setup_logger("run_experiment")


def build_rule_pipeline(config: dict) -> PerceptionPipeline:
    """Build perception pipeline for rule-based strategy.

    Uses label matching (no CLIP) and heuristic depth estimation.
    """
    detector = YOLODetector(
        model_name=config["perception"]["detector"]["model"],
        confidence=config["perception"]["detector"]["confidence"],
    )
    depth_config = config["perception"]["depth"]
    depth = HeuristicDepthEstimator(
        near_threshold=depth_config.get("near_threshold", 0.15),
        far_threshold=depth_config.get("far_threshold", 0.05),
    )
    return PerceptionPipeline(detector=detector, matcher=None, depth_estimator=depth)


def build_llm_pipeline(config: dict) -> PerceptionPipeline:
    """Build perception pipeline for LLM-based strategy.

    Uses CLIP matching and Depth Anything V2 depth estimation.
    Falls back gracefully if Depth Anything cannot load.
    """
    detector = YOLODetector(
        model_name=config["perception"]["detector"]["model"],
        confidence=config["perception"]["detector"]["confidence"],
    )
    matcher = CLIPMatcher(
        model_name=config["perception"]["matcher"]["model"],
    )
    # Use DepthAnything defaults (0.4/0.7) — heuristic thresholds are not applicable
    depth = DepthAnythingEstimator()
    return PerceptionPipeline(detector=detector, matcher=matcher, depth_estimator=depth)


def run_strategy(
    strategy_name: str,
    episodes: list,
    config: dict,
    max_episodes: int | None = None,
) -> list[EpisodeResult]:
    """Run all episodes with a given strategy.

    Args:
        strategy_name: "rule" or "llm"
        episodes: List of EpisodeSpec to run
        config: Full config dict
        max_episodes: Limit number of episodes (for quick testing)

    Returns:
        List of EpisodeResult
    """
    episode_list = episodes[:max_episodes] if max_episodes else episodes
    logger.info(f"=== Running strategy: {strategy_name} ({len(episode_list)} episodes) ===")

    # Build components
    controller = ThorController(config)

    if strategy_name == "rule":
        pipeline = build_rule_pipeline(config)
        policy = RulePolicy()
    elif strategy_name == "llm":
        pipeline = build_llm_pipeline(config)
        llm_config = config["decision"]["llm"]
        api_key = os.environ.get(llm_config.get("api_key_env", "OPENAI_API_KEY"), "")
        policy = LLMPolicy(
            api_key=api_key,
            model=llm_config.get("model", "gpt-5.2"),
            timeout=llm_config.get("timeout", 2.0),
            max_retries=llm_config.get("max_retries", 1),
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    runner = EpisodeRunner(controller, pipeline, policy, config)

    results = []
    for i, ep_spec in enumerate(episode_list):
        logger.info(f"  [{strategy_name}] Episode {i+1}/{len(episode_list)}: {ep_spec}")
        try:
            task = ep_spec.to_task_spec()
            result = runner.run(task, ep_spec.scene_name, seed=ep_spec.random_seed)
            results.append(result)
        except Exception as e:
            logger.error(f"  Episode {ep_spec.episode_id} failed: {e}")
            # Record a failed result
            results.append(EpisodeResult(
                task=ep_spec.to_task_spec(),
                success=False,
                steps=0,
                path_length=0.0,
                shortest_path=None,
                spl=0.0,
                actions=[],
                frames=[],
                video_path=None,
            ))

    # Clean up controller
    controller.stop()
    logger.info(f"=== Strategy {strategy_name} done: {len(results)} episodes completed ===")
    return results


def print_comparison_table(rule_summary: dict, llm_summary: dict):
    """Print a side-by-side comparison table."""
    print("\n" + "=" * 70)
    print(f"{'Metric':<28} {'Rule':>18} {'LLM':>18}")
    print("-" * 70)

    metrics = [
        ("Total Episodes", "total_episodes", "d"),
        ("Success Rate", "success_rate", ".3f"),
        ("SPL", "spl", ".3f"),
        ("Avg Path Length (m)", "avg_path_length", ".2f"),
        ("Avg Steps", "avg_steps", ".1f"),
        ("Avg Decision Time (ms)", "avg_decision_time_ms", ".1f"),
    ]

    for label, key, fmt in metrics:
        rule_val = rule_summary.get(key, 0)
        llm_val = llm_summary.get(key, 0)
        if fmt == "d":
            print(f"{label:<28} {int(rule_val):>18} {int(llm_val):>18}")
        else:
            print(f"{label:<28} {rule_val:>{18}{fmt}} {llm_val:>{18}{fmt}}")

    print("=" * 70 + "\n")


def save_results(rule_summary: dict, llm_summary: dict,
                 rule_results: list, llm_results: list, output_dir: str):
    """Save experiment results to JSON."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"experiment_{timestamp}.json")

    # Convert EpisodeResult objects to serializable dicts
    def serialize_results(results):
        serialized = []
        for r in results:
            serialized.append({
                "instruction": r.task.instruction,
                "target_object": r.task.target_object,
                "task_type": r.task.task_type,
                "success": r.success,
                "steps": r.steps,
                "path_length": r.path_length,
                "shortest_path": r.shortest_path,
                "spl": r.spl,
                "num_actions": len(r.actions),
                "avg_latency_ms": (
                    sum(a.latency_ms for a in r.actions) / len(r.actions)
                    if r.actions else 0.0
                ),
            })
        return serialized

    data = {
        "timestamp": timestamp,
        "rule_summary": rule_summary,
        "llm_summary": llm_summary,
        "rule_results": serialize_results(rule_results),
        "llm_results": serialize_results(llm_results),
    }

    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)

    logger.info(f"Results saved to {filepath}")
    return filepath


def main():
    parser = argparse.ArgumentParser(description="Batch experiment: rule vs LLM comparison")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file path")
    parser.add_argument("--scenes", default="configs/scenes.yaml", help="Scenes config file path")
    parser.add_argument("--max-episodes", type=int, default=None,
                        help="Max episodes per strategy (for quick testing)")
    parser.add_argument("--output", default=None, help="Output directory (overrides config)")
    parser.add_argument("--strategies", nargs="+", default=None,
                        help="Strategies to run (default: from scenes.yaml)")
    args = parser.parse_args()

    # Load configs
    with open(args.config) as f:
        config = yaml.safe_load(f)

    episode_gen = EpisodeGenerator(args.scenes)
    episodes = episode_gen.generate()

    if not episodes:
        logger.error("No episodes generated. Check scenes.yaml config.")
        sys.exit(1)

    logger.info(f"Generated {len(episodes)} episode specifications")

    # Load scenes config once for strategies and experiment settings
    with open(args.scenes) as f:
        scenes_config = yaml.safe_load(f)

    # Determine strategies
    if args.strategies:
        strategies = args.strategies
    else:
        strategies = scenes_config.get("experiment", {}).get("strategies", ["rule", "llm"])

    # Override episode config with scenes.yaml experiment settings
    experiment = scenes_config.get("experiment", {})
    if "max_steps" in experiment:
        config.setdefault("episode", {})["max_steps"] = experiment["max_steps"]
    if "success_distance" in experiment:
        config.setdefault("episode", {})["success_distance"] = experiment["success_distance"]

    # Run each strategy
    all_results = {}
    for strategy in strategies:
        results = run_strategy(strategy, episodes, config, args.max_episodes)
        all_results[strategy] = results

    # Compute summaries
    summaries = {}
    for strategy, results in all_results.items():
        summaries[strategy] = generate_summary(results)

    # Print comparison
    if "rule" in summaries and "llm" in summaries:
        print_comparison_table(summaries["rule"], summaries["llm"])
    else:
        for strategy, summary in summaries.items():
            print(f"\n--- {strategy.upper()} Summary ---")
            for k, v in summary.items():
                print(f"  {k}: {v}")

    # Save results
    output_dir = args.output or config.get("output", {}).get("dir", "outputs")
    rule_results = all_results.get("rule", [])
    llm_results = all_results.get("llm", [])
    saved_path = save_results(
        summaries.get("rule", {}),
        summaries.get("llm", {}),
        rule_results,
        llm_results,
        output_dir,
    )
    print(f"Results saved to: {saved_path}")


if __name__ == "__main__":
    main()
