import yaml
from src.common.schemas import TaskSpec
from src.common.logger import setup_logger

logger = setup_logger("episode_generator")


class EpisodeSpec:
    """Specification for a single episode to run."""
    def __init__(self, episode_id: int, scene_name: str, target_object: str,
                 task_type: str, instruction: str, interact_action: str = None,
                 random_seed: int = 0):
        self.episode_id = episode_id
        self.scene_name = scene_name
        self.target_object = target_object
        self.task_type = task_type
        self.instruction = instruction
        self.interact_action = interact_action
        self.random_seed = random_seed

    def to_task_spec(self) -> TaskSpec:
        return TaskSpec(
            instruction=self.instruction,
            task_type=self.task_type,
            target_object=self.target_object,
            target_attributes=[],
            interact_action=self.interact_action
        )

    def __repr__(self):
        return f"EpisodeSpec(id={self.episode_id}, scene={self.scene_name}, target={self.target_object}, seed={self.random_seed})"


class EpisodeGenerator:
    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        logger.info(f"Loaded episode config from {config_path}")

    def generate(self) -> list[EpisodeSpec]:
        """Generate list of episode specifications from config."""
        episodes = []
        ep_id = 0
        base_seed = 42

        scenes = self.config.get("scenes", [])
        targets = self.config.get("targets", {})
        experiment = self.config.get("experiment", {})
        episodes_per_target = experiment.get("episodes_per_target", 3)

        # Generate navigation episodes
        for target_config in targets.get("navigation", []):
            target_obj = target_config["object"]
            instructions = target_config["instructions"]

            for scene in scenes:
                for i in range(episodes_per_target):
                    instruction = instructions[i % len(instructions)]
                    episodes.append(EpisodeSpec(
                        episode_id=ep_id,
                        scene_name=scene,
                        target_object=target_obj,
                        task_type="navigation",
                        instruction=instruction,
                        interact_action=None,
                        random_seed=base_seed + ep_id
                    ))
                    ep_id += 1

        # Generate interaction episodes
        for target_config in targets.get("interaction", []):
            target_obj = target_config["object"]
            action = target_config["action"]
            instructions = target_config["instructions"]

            for scene in scenes:
                for i in range(episodes_per_target):
                    instruction = instructions[i % len(instructions)]
                    episodes.append(EpisodeSpec(
                        episode_id=ep_id,
                        scene_name=scene,
                        target_object=target_obj,
                        task_type="interaction",
                        instruction=instruction,
                        interact_action=action,
                        random_seed=base_seed + ep_id
                    ))
                    ep_id += 1

        logger.info(f"Generated {len(episodes)} episode specifications")
        return episodes
