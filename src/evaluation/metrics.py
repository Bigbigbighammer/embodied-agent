from src.common.schemas import EpisodeResult, ActionDecision
from src.common.logger import setup_logger

logger = setup_logger("metrics")


def compute_success_rate(results: list[EpisodeResult]) -> float:
    if not results:
        return 0.0
    return sum(1 for r in results if r.success) / len(results)


def compute_spl(results: list[EpisodeResult]) -> float:
    """Success weighted by Path Length: (S_i * L_i / max(P_i, L_i)) / N"""
    if not results:
        return 0.0
    total = 0.0
    for r in results:
        if r.success and r.shortest_path is not None and r.shortest_path > 0:
            total += r.shortest_path / max(r.path_length, r.shortest_path)
    return total / len(results)


def compute_avg_path_length(results: list[EpisodeResult]) -> float:
    if not results:
        return 0.0
    return sum(r.path_length for r in results) / len(results)


def compute_avg_steps(results: list[EpisodeResult]) -> float:
    if not results:
        return 0.0
    return sum(r.steps for r in results) / len(results)


def compute_avg_decision_time(results: list[EpisodeResult]) -> float:
    """Average decision time in milliseconds across all steps in all episodes."""
    total_ms = 0.0
    total_actions = 0
    for r in results:
        for a in r.actions:
            total_ms += a.latency_ms
            total_actions += 1
    return total_ms / total_actions if total_actions > 0 else 0.0


def classify_failure(result: EpisodeResult) -> str:
    """Classify the type of failure for a failed episode."""
    if result.success:
        return ""

    actions = result.actions
    if not actions:
        return "UNKNOWN"

    action_names = [a.action for a in actions]

    # Check for loop pattern
    if len(action_names) >= 6:
        recent = action_names[-6:]
        turn_count = sum(1 for a in recent if a in ("TURN_LEFT", "TURN_RIGHT"))
        if turn_count >= 5:
            return "LOOP"

    # Check if target was ever detected (look at action reasons)
    target_seen = any("target" in a.reason.lower() or "found" in a.reason.lower() or
                      "center" in a.reason.lower() or "left" in a.reason.lower() or
                      "right" in a.reason.lower() or "NEAR" in a.reason or "FAR" in a.reason
                      for a in actions if a.reason)

    if not target_seen:
        return "NOT_FOUND"

    # Check if stopped too early
    if action_names[-1] == "STOP":
        return "EARLY_STOP"

    # Check for LLM errors
    if any("llm_fallback" in a.policy_name for a in actions[-3:]):
        return "LLM_ERROR"

    return "UNREACHABLE"


def generate_summary(results: list[EpisodeResult]) -> dict:
    """Generate a summary dict of all metrics."""
    return {
        "total_episodes": len(results),
        "success_rate": compute_success_rate(results),
        "spl": compute_spl(results),
        "avg_path_length": compute_avg_path_length(results),
        "avg_steps": compute_avg_steps(results),
        "avg_decision_time_ms": compute_avg_decision_time(results),
    }
