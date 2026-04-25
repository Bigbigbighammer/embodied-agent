"""Visualization utilities for embodied agent evaluation.

Provides:
- draw_detections: overlay bounding boxes, labels, clip scores, and distance levels
- generate_trajectory_video: create MP4 from frames with overlaid decisions
- generate_comparison_table: markdown table comparing rule vs LLM metrics
"""

import os
import numpy as np
import cv2

from src.common.schemas import PerceptionResult, EpisodeResult
from src.evaluation.metrics import (
    compute_success_rate,
    compute_spl,
    compute_avg_path_length,
    compute_avg_steps,
    compute_avg_decision_time,
)
from src.common.logger import setup_logger

logger = setup_logger("visualizer")

# Color constants (BGR format for OpenCV)
COLOR_TARGET = (0, 255, 0)       # green for target detection
COLOR_NON_TARGET = (0, 255, 255) # yellow for non-target detections
COLOR_TEXT_BG = (0, 0, 0)        # black background for text
COLOR_TEXT = (255, 255, 255)     # white text
COLOR_DISTANCE = (0, 165, 255)   # orange for distance level
COLOR_STEP = (255, 255, 255)     # white for step counter
COLOR_ACTION = (0, 200, 255)     # orange for action text


class Visualizer:
    """Draws detections on images, generates trajectory videos, and produces comparison tables."""

    def draw_detections(self, image: np.ndarray, perception: PerceptionResult) -> np.ndarray:
        """Overlay bounding boxes, labels, clip scores, and distance level on the image.

        Args:
            image: RGB image (HxWx3, uint8).
            perception: PerceptionResult containing detections and target info.

        Returns:
            Modified copy of the image with overlays drawn.
        """
        # Work on a copy so the original image is not modified
        canvas = image.copy()

        # OpenCV expects BGR, input is RGB — convert for drawing
        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

        target_det = perception.target_detection

        for det in perception.detections:
            is_target = (target_det is not None and det.bbox == target_det.bbox
                         and det.label == target_det.label)
            color = COLOR_TARGET if is_target else COLOR_NON_TARGET

            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            thickness = 2 if is_target else 1

            # Draw bounding box
            cv2.rectangle(canvas_bgr, (x1, y1), (x2, y2), color, thickness)

            # Build label line 1: label + confidence
            label_text = f"{det.label} {det.confidence:.2f}"

            # Build label line 2: clip score
            clip_text = f"clip: {det.clip_score:.2f}"

            # Position text above the bounding box
            text_y = max(y1 - 10, 15)

            # Draw text with background for readability
            self._draw_text_with_bg(canvas_bgr, label_text, (x1, text_y - 14), color, font_scale=0.4)
            self._draw_text_with_bg(canvas_bgr, clip_text, (x1, text_y), color, font_scale=0.35)

        # Draw distance level indicator in top-right corner
        if perception.distance_level:
            dist_text = f"Dist: {perception.distance_level}"
            h, w = canvas_bgr.shape[:2]
            self._draw_text_with_bg(canvas_bgr, dist_text, (w - 120, 20),
                                     COLOR_DISTANCE, font_scale=0.5)

        # Draw target found indicator
        found_text = f"Target: {'FOUND' if perception.target_found else 'NOT FOUND'}"
        found_color = COLOR_TARGET if perception.target_found else (0, 0, 255)
        self._draw_text_with_bg(canvas_bgr, found_text, (10, 20), found_color, font_scale=0.5)

        # Convert back to RGB
        result = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
        return result

    def generate_trajectory_video(self, result: EpisodeResult, output_path: str,
                                   fps: int = 5) -> str:
        """Create an MP4 video from episode frames with overlaid step numbers and actions.

        Each frame is annotated with:
        - Step number (top-left)
        - Action taken at that step (top-center)
        - Target/success info (bottom)

        Args:
            result: EpisodeResult containing frames and actions.
            output_path: Path to write the output MP4 file.
            fps: Frames per second for the output video.

        Returns:
            The output_path where the video was saved.
        """
        if not result.frames:
            logger.warning("No frames in EpisodeResult, cannot generate video")
            return None

        # Ensure output directory exists
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # Get frame dimensions from the first frame
        h, w = result.frames[0].shape[:2]

        # Use cv2.VideoWriter for MP4 output
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, float(fps), (w, h))

        if not writer.isOpened():
            logger.error(f"Failed to open VideoWriter for {output_path}")
            return None

        for i, frame in enumerate(result.frames):
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame.copy(), cv2.COLOR_RGB2BGR)

            # Overlay step number
            step_text = f"Step {i}"
            self._draw_text_with_bg(frame_bgr, step_text, (10, 25),
                                     COLOR_STEP, font_scale=0.6)

            # Overlay action for this step (actions are 0-indexed, frame 0 is before any action)
            if i > 0 and (i - 1) < len(result.actions):
                action = result.actions[i - 1]
                action_text = f"Action: {action.action}"
                reason_text = f"Reason: {action.reason}"
                self._draw_text_with_bg(frame_bgr, action_text, (10, 50),
                                         COLOR_ACTION, font_scale=0.5)
                self._draw_text_with_bg(frame_bgr, reason_text, (10, 72),
                                         COLOR_ACTION, font_scale=0.4)

            # Overlay result info at bottom
            success_text = f"Success: {result.success} | Steps: {result.steps} | SPL: {result.spl:.3f}" if result.spl is not None else f"Success: {result.success} | Steps: {result.steps}"
            self._draw_text_with_bg(frame_bgr, success_text, (10, h - 15),
                                     COLOR_TEXT, font_scale=0.45)

            writer.write(frame_bgr)

        writer.release()
        logger.info(f"Trajectory video saved to {output_path} ({len(result.frames)} frames)")
        return output_path

    def generate_comparison_table(self, rule_results: list[EpisodeResult],
                                   llm_results: list[EpisodeResult]) -> str:
        """Generate a markdown comparison table for rule-based vs LLM-based results.

        Args:
            rule_results: List of EpisodeResult from the rule-based policy.
            llm_results: List of EpisodeResult from the LLM-based policy.

        Returns:
            Markdown-formatted string with the comparison table.
        """
        rule_summary = self._compute_summary(rule_results)
        llm_summary = self._compute_summary(llm_results)

        lines = []
        lines.append("| Metric | Rule (Baseline) | Vision+Language (LLM) |")
        lines.append("|--------|-----------------|-----------------------|")

        rows = [
            ("Total Episodes", "total_episodes", "d"),
            ("Success Rate", "success_rate", ".3f"),
            ("SPL", "spl", ".3f"),
            ("Avg Path Length (m)", "avg_path_length", ".2f"),
            ("Avg Steps", "avg_steps", ".1f"),
            ("Avg Decision Time (ms)", "avg_decision_time_ms", ".1f"),
        ]

        for label, key, fmt in rows:
            rule_val = rule_summary.get(key, 0)
            llm_val = llm_summary.get(key, 0)
            if fmt == "d":
                lines.append(f"| {label} | {int(rule_val)} | {int(llm_val)} |")
            else:
                rule_str = f"{rule_val:{fmt}}"
                llm_str = f"{llm_val:{fmt}}"
                lines.append(f"| {label} | {rule_str} | {llm_str} |")

        return "\n".join(lines)

    def _compute_summary(self, results: list[EpisodeResult]) -> dict:
        """Compute summary metrics from a list of episode results."""
        return {
            "total_episodes": len(results),
            "success_rate": compute_success_rate(results),
            "spl": compute_spl(results),
            "avg_path_length": compute_avg_path_length(results),
            "avg_steps": compute_avg_steps(results),
            "avg_decision_time_ms": compute_avg_decision_time(results),
        }

    def _draw_text_with_bg(self, image: np.ndarray, text: str, position: tuple,
                            color: tuple, font_scale: float = 0.5):
        """Draw text with a dark background rectangle for readability.

        Args:
            image: BGR image to draw on (modified in-place).
            text: Text string to draw.
            position: (x, y) position for the text baseline.
            color: BGR color tuple for the text.
            font_scale: Font scale factor.
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 1

        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        x, y = position

        # Draw background rectangle
        cv2.rectangle(image, (x - 2, y - text_h - 2), (x + text_w + 2, y + baseline + 2),
                       COLOR_TEXT_BG, cv2.FILLED)

        # Draw text
        cv2.putText(image, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
