from __future__ import annotations
from typing import TYPE_CHECKING

from src.common.schemas import TaskSpec, Observation, PerceptionResult, Detection
from src.perception.detector import YOLO_TO_THOR
from src.perception.depth import DepthEstimator
from src.common.logger import setup_logger

if TYPE_CHECKING:
    from src.perception.detector import YOLODetector

logger = setup_logger("pipeline")


class PerceptionPipeline:
    def __init__(self, detector: YOLODetector, matcher, depth_estimator: DepthEstimator):
        """
        Args:
            detector: YOLODetector instance
            matcher: CLIPMatcher instance or None. If None, uses label matching (rule baseline mode).
            depth_estimator: DepthEstimator instance
        """
        self.detector = detector
        self.matcher = matcher
        self.depth_estimator = depth_estimator

    def process(self, observation: Observation, task: TaskSpec) -> PerceptionResult:
        # 1. YOLO detect all objects, then filter target candidates for matching
        raw_detections = self.detector.detect(observation.rgb_image)
        detections = self._filter_target_candidates(raw_detections, task.target_object)

        # 2. Match target
        if self.matcher is not None:
            target = self.matcher.match(task.instruction, observation.rgb_image, detections)
        else:
            target = self._match_by_label(detections, task.target_object)

        # 3. Estimate distance (only when target is visible)
        distance = self.depth_estimator.estimate(observation.rgb_image, target) if target else None

        return PerceptionResult(
            detections=detections,
            target_found=target is not None,
            target_detection=target,
            distance_level=distance,
            raw_detections=raw_detections
        )

    def _filter_target_candidates(self, detections: list[Detection], target_object: str) -> list[Detection]:
        """Keep detections whose YOLO label or THOR equivalent matches the task target."""
        result = []
        for d in detections:
            if self._matches_target(d, target_object):
                result.append(d)
        return result

    def _match_by_label(self, detections: list[Detection], target_object: str) -> Detection | None:
        """Rule baseline: match by YOLO label or THOR name, no CLIP"""
        for d in detections:
            if self._matches_target(d, target_object):
                return d
        return None

    def _matches_target(self, detection: Detection, target_object: str) -> bool:
        target = target_object.lower()
        label = detection.label.lower()
        thor_name = YOLO_TO_THOR.get(detection.label, detection.label).lower()
        return target in label or target in thor_name
