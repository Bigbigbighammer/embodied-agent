import numpy as np
from src.evaluation.visualizer import Visualizer
from src.common.schemas import Detection, PerceptionResult, TaskSpec, EpisodeResult, ActionDecision


def test_draw_detections():
    viz = Visualizer()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    det = Detection(label="chair", bbox=[50, 50, 150, 150], confidence=0.9,
                    screen_position="center", clip_score=0.85)
    perception = PerceptionResult(detections=[det], target_found=True,
                                   target_detection=det, distance_level="NEAR")
    result_img = viz.draw_detections(img, perception)
    assert result_img.shape == (300, 300, 3)
    assert not np.array_equal(result_img, img)  # image was modified


def test_draw_detections_no_target():
    viz = Visualizer()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    det = Detection(label="table", bbox=[20, 20, 80, 80], confidence=0.7,
                    screen_position="left", clip_score=0.3)
    perception = PerceptionResult(detections=[det], target_found=False,
                                   target_detection=None, distance_level=None)
    result_img = viz.draw_detections(img, perception)
    assert result_img.shape == (300, 300, 3)
    assert not np.array_equal(result_img, img)


def test_generate_comparison_table():
    viz = Visualizer()
    task = TaskSpec(instruction="test", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)
    rule_results = [EpisodeResult(task=task, success=True, steps=10,
                                   path_length=5.0, shortest_path=4.0, spl=0.8,
                                   actions=[], frames=[], video_path=None)]
    llm_results = [EpisodeResult(task=task, success=True, steps=8,
                                  path_length=4.0, shortest_path=4.0, spl=1.0,
                                  actions=[], frames=[], video_path=None)]
    table = viz.generate_comparison_table(rule_results, llm_results)
    assert "rule" in table.lower() or "baseline" in table.lower()
    assert "llm" in table.lower() or "vision+language" in table.lower()
    # Verify it has table formatting
    assert "|" in table
    assert "SPL" in table
    assert "Success Rate" in table


def test_generate_comparison_table_empty():
    viz = Visualizer()
    table = viz.generate_comparison_table([], [])
    assert "rule" in table.lower() or "baseline" in table.lower()
    assert "llm" in table.lower() or "vision+language" in table.lower()
    # Should have zeros for empty results
    assert "0" in table


def test_generate_trajectory_video():
    import tempfile
    import os

    viz = Visualizer()
    task = TaskSpec(instruction="go to the chair", task_type="navigation",
                    target_object="chair", target_attributes=[], interact_action=None)
    action = ActionDecision(action="MOVE_FORWARD", reason="Target centered",
                             policy_name="rule", latency_ms=5.0)
    frames = [np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8) for _ in range(3)]

    result = EpisodeResult(task=task, success=True, steps=1,
                            path_length=0.25, shortest_path=0.25, spl=1.0,
                            actions=[action], frames=frames, video_path=None)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "test_video.mp4")
        returned_path = viz.generate_trajectory_video(result, output_path, fps=5)
        assert returned_path == output_path
        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0
