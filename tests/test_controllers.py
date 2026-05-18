import pytest
from unittest.mock import MagicMock
from src.agent.controllers import ThorController


@pytest.fixture
def controller():
    config = {"thor": {"width": 300, "height": 300, "field_of_view": 90}}
    ctrl = ThorController(config)
    yield ctrl
    ctrl.stop()


def test_reset_scene(controller):
    obs = controller.reset_scene("FloorPlan1", random_seed=42)
    assert obs.rgb_image.shape == (300, 300, 3)
    assert obs.scene_name.startswith("FloorPlan1")
    assert obs.step == 0


def test_execute_move_forward(controller):
    controller.reset_scene("FloorPlan1", random_seed=42)
    obs = controller.execute_action("MOVE_FORWARD")
    assert obs.step == 1


def test_execute_turn(controller):
    controller.reset_scene("FloorPlan1", random_seed=42)
    obs1 = controller.execute_action("TURN_LEFT")
    assert obs1.step == 1
    obs2 = controller.execute_action("TURN_RIGHT")
    assert obs2.step == 2


def test_get_object_positions(controller):
    controller.reset_scene("FloorPlan1", random_seed=42)
    positions = controller.get_object_positions()
    assert isinstance(positions, dict)
    assert len(positions) > 0

def test_get_reachable_positions(controller):
    controller.reset_scene("FloorPlan1", random_seed=42)
    positions = controller.get_reachable_positions()
    assert isinstance(positions, list)
    assert len(positions) > 0



def test_find_target_object_id_prefers_target_object_over_earlier_pickupable_decoy():
    ctrl = ThorController({})
    ctrl._last_event = MagicMock()
    ctrl._last_event.metadata = {
        "objects": [
            {"objectId": "Mug|1", "visible": True, "objectType": "Mug", "pickupable": True},
            {"objectId": "HousePlant|1", "visible": True, "objectType": "HousePlant", "pickupable": True},
        ]
    }

    assert ctrl._find_target_object_id("pickupable", "plant") == "HousePlant|1"
