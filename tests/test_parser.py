from src.task.parser import TaskParser

def test_parse_navigation():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Go to the red chair")
    assert task.task_type == "navigation"
    assert task.target_object == "chair"

def test_parse_interaction_open():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Open the fridge")
    assert task.task_type == "interaction"
    assert task.target_object == "fridge"
    assert task.interact_action == "open"

def test_parse_find():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Find the microwave")
    assert task.task_type == "navigation"
    assert task.target_object == "microwave"

def test_parse_pickup():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Pick up the mug")
    assert task.task_type == "interaction"
    assert task.target_object == "mug"
    assert task.interact_action == "pickup"

def test_parse_toggle():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Toggle on the lamp")
    assert task.task_type == "interaction"
    assert task.target_object == "lamp"
    assert task.interact_action == "toggle"

def test_parse_navigate_to():
    parser = TaskParser(llm_client=None)
    task = parser.parse("Navigate to the dining table")
    assert task.task_type == "navigation"
    assert task.target_object == "table"
