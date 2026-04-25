from src.task.episode_generator import EpisodeGenerator

def test_generate_episodes():
    gen = EpisodeGenerator("configs/scenes.yaml")
    episodes = gen.generate()
    assert len(episodes) > 0
    for ep in episodes:
        assert ep.scene_name
        assert ep.target_object
        assert ep.task_type in ("navigation", "interaction")
        assert ep.instruction
        assert isinstance(ep.random_seed, int)

def test_same_seed_deterministic():
    gen = EpisodeGenerator("configs/scenes.yaml")
    eps1 = gen.generate()
    eps2 = gen.generate()
    # Same config should produce same episodes
    assert len(eps1) == len(eps2)
    for e1, e2 in zip(eps1, eps2):
        assert e1.random_seed == e2.random_seed
        assert e1.scene_name == e2.scene_name

def test_episode_to_task_spec():
    gen = EpisodeGenerator("configs/scenes.yaml")
    episodes = gen.generate()
    task = episodes[0].to_task_spec()
    assert task.instruction
    assert task.target_object
    assert task.task_type
