"""Seams and flaps of the belt are learned from the empty belt, and white bricks on it stay whole."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import blank, with_boxes


@pytest.fixture
def client(sandbox):
    return TestClient(sandbox.load("main_api").app, raise_server_exceptions=False)


@pytest.fixture
def engine(client, sandbox):
    """Its embedding is the average colour of the picture."""
    e = sandbox.load("inference").get_inference_engine()

    def embed(images):
        v = np.array([cv2.resize(i, (9, 9), interpolation=cv2.INTER_AREA)[4, 4] - 100.0 for i in images])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    e._embed = e.belt_marks._embed = embed
    e.detector.calibrate(blank(200), save_to_disk=False)
    e.state.is_calibrated = e.state.is_running = True
    return e


def run_past(engine, y=200, color=(40, 40, 200), size=(100, 60)):
    before = len(engine.state.predictions)
    for x in range(-120, 660, 10):
        engine._process_frame(with_boxes((x, y), gray=200, color=color, size=size))
    for _ in range(12):
        engine._process_frame(blank(200))
    assert engine.state.error is None
    return len(engine.state.predictions) - before


def test_marks_of_the_belt_are_not_counted(client, engine, sandbox):
    assert run_past(engine) == 1
    assert client.post("/inference/belt/learn").json()["belt_marks"]["learning"]
    assert run_past(engine) == 0 and run_past(engine) == 0
    assert client.post("/inference/belt/learn/stop").json()["belt_marks"] == {"count": 1, "learning": False}
    assert run_past(engine) == 0  # the mark itself
    assert run_past(engine, y=300) == 1  # elsewhere on the belt
    assert run_past(engine, size=(200, 60)) == 1  # another size
    assert run_past(engine, color=(200, 40, 40)) == 1  # another look
    again = sandbox.load("belt_marks").BeltMarks(engine.belt_marks.path, engine._embed)
    assert len(again) == 1  # still known after a restart
    assert client.delete("/inference/belt/learn").json()["belt_marks"]["count"] == 0
    assert run_past(engine) == 1


def test_sorting_ends_the_lesson(engine, sandbox):
    engine.learn_belt(True)
    engine.start_sorting(None)
    assert not engine.belt_marks.learning


@pytest.mark.parametrize("belt,face", [(200, 203), (60, 62)])
def test_a_brick_of_the_belts_colour_is_one_object(sandbox, belt, face):
    """Its side is in shadow, its top is as bright as the belt, and only thin lines show where it ends."""
    detector = sandbox.load("background_diff_detector").BackgroundDiffDetector()
    detector.calibrate(blank(belt), save_to_disk=False)
    frame = blank(belt)
    cv2.rectangle(frame, (200, 200), (400, 270), (face,) * 3, -1)
    cv2.rectangle(frame, (200, 200), (400, 270), (belt - 25,) * 3, 2)
    cv2.rectangle(frame, (400, 200), (425, 270), (belt - 55,) * 3, -1)
    boxes = detector.detect(frame)[0]
    assert len(boxes) == 1
    assert boxes[0]["x"] == pytest.approx(200, abs=8) and boxes[0]["width"] == pytest.approx(226, abs=16)
