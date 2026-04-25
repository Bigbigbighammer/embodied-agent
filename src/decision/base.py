from abc import ABC, abstractmethod
from src.common.schemas import TaskSpec, Observation, PerceptionResult, ActionDecision


class DecisionPolicy(ABC):
    @abstractmethod
    def decide(self, task: TaskSpec, observation: Observation,
               perception: PerceptionResult, history: list[ActionDecision]) -> ActionDecision:
        ...
