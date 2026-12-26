"""Does the live engine find each brick, and act on it exactly once?"""
import time

import cv2
import numpy as np
import pytest
from conftest import CENTRED, blank, known_defect, with_boxes

HOLD = 20


@pytest.fixture
def detector(sandbox):
    d = sandbox.load("background_diff_detector").BackgroundDiffDetector()
    d.calibrate(blank(), save_to_disk=False)
    return d


def feed(engine, frames):
    for f in frames:
        engine._process_frame(f)
    return len(engine.inputs)


def test_detector_finds_the_box(detector):
    boxes, centred, _ = detector.detect(with_boxes(CENTRED))
    assert centred and len(boxes) == 1
    b = boxes[0]
    assert (b["x"], b["y"], b["width"], b["height"]) == pytest.approx((270, 210, 100, 60), abs=3)


@pytest.mark.parametrize("corner,status", [((5, 210), "touching_edge"), ((40, 40), "not_centered")])
def test_detector_explains_rejections(detector, corner, status):
    boxes, centred, _ = detector.detect(with_boxes(corner))
    assert not centred and boxes[0]["validation_status"] == status


def test_detector_ignores_specks_and_whole_frame_changes(detector):
    assert detector.detect(with_boxes(CENTRED, size=(10, 10)))[0] == []
    assert detector.detect(blank(200))[0] == []


def test_detector_needs_calibration(sandbox):
    d = sandbox.load("background_diff_detector").BackgroundDiffDetector()
    assert d.detect(blank())[0] == []


def test_calibration_survives_a_restart(sandbox):
    cls = sandbox.load("background_diff_detector").BackgroundDiffDetector
    cls().calibrate(blank(90))
    fresh = cls()
    assert fresh.load_calibration() and fresh.bg_frame.mean() == 90


@pytest.mark.parametrize("belt,brick", [(20, (41, 42, 27)), (110, (100, 100, 100)), (240, (244, 244, 244))],
                         ids=["black-on-black", "grey-on-grey", "white-on-white"])
@known_defect("the detector cannot see bricks close to the belt colour")
def test_detector_sees_low_contrast_bricks(detector, belt, brick):
    detector.calibrate(blank(belt), save_to_disk=False)
    assert detector.detect(with_boxes(CENTRED, gray=belt, color=brick))[0]


def test_still_brick_is_classified_once(engine):
    assert feed(engine, [blank()] * 3 + [with_boxes(CENTRED)] * 60) == 1


def test_each_brick_in_a_sequence_is_classified_once(engine):
    assert feed(engine, ([with_boxes(CENTRED)] * HOLD + [blank()] * 3) * 5) == 5


def test_empty_belt_is_never_classified(engine):
    assert feed(engine, [blank()] * 60) == 0


def test_manual_mode_waits_for_the_button(engine):
    engine.set_mode("manual")
    assert feed(engine, [with_boxes(CENTRED)] * HOLD) == 0
    engine.trigger()
    assert feed(engine, [with_boxes(CENTRED)] * HOLD) == 1
    assert engine.set_mode("nonsense")[0] is False


@known_defect("the classifier receives the whole camera frame instead of the brick")
def test_classifier_receives_a_crop_of_the_brick(engine):
    frame = with_boxes(CENTRED)
    assert feed(engine, [frame] * HOLD) == 1
    assert engine.inputs[0].shape[0] < 240 and (engine.inputs[0] > 127).mean() > 0.2


@known_defect("a brick must sit still for 8 frames, so a moving belt is never classified")
def test_brick_on_a_moving_belt_is_classified(engine):
    assert feed(engine, [with_boxes((x, 210)) for x in range(-100, 640, 8)]) == 1


@known_defect("a second object in view resets the stability counter")
def test_second_brick_waiting_does_not_block_the_first(engine):
    assert feed(engine, [with_boxes(CENTRED, (500, 380))] * 60) == 1


@known_defect("one missed detection makes the engine count the same brick again")
def test_flickering_detection_counts_once(engine):
    assert feed(engine, ([with_boxes(CENTRED)] * HOLD + [blank()]) * 4) == 1


@known_defect("a saved calibration at another resolution breaks every frame")
def test_resolution_change_is_handled(engine):
    engine._process_frame(blank(h=720, w=1280))
    assert engine.state.error is None


@known_defect("there is no 'unknown' answer: the nearest part is returned however poor the match")
def test_poor_match_is_reported_as_unknown(sandbox):
    e = sandbox.load("inference").InferenceEngine()
    e.reference_db = {"part_ids": ["3001"], "embeddings": np.eye(128)[:1]}
    assert e._find_nearest_neighbor(np.eye(128)[1])[0] in (None, "Unknown")


@known_defect("predictions carry no colour (PRD FR-VIS-03)")
def test_prediction_includes_colour(sandbox):
    e = sandbox.load("inference").InferenceEngine()
    e._run_classifier(with_boxes(CENTRED))
    assert any("color" in k or "colour" in k for k in e.state.current_prediction)


class FakeCamera:
    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def get_frame(self):
        self.i += 1
        return True, self.frames[min(self.i - 1, len(self.frames) - 1)]


def test_threaded_loop_runs_and_stops(engine):
    cam = FakeCamera([blank()] * 2 + [with_boxes(CENTRED)] * 100)
    assert engine.start(cam)[0] and engine.start(cam)[0] is False
    deadline = time.time() + 15
    while not engine.inputs and time.time() < deadline:
        time.sleep(0.02)
    assert engine.stop()[0] and not engine.state.is_running
    assert len(engine.inputs) == 1 and engine.state.error is None


def test_video_file_camera_loops(sandbox, tmp_path):
    path = str(tmp_path / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 100, (64, 48))
    for _ in range(5):
        out.write(np.full((48, 64, 3), 128, np.uint8))
    out.release()
    cam = sandbox.load("camera").Camera(camera_type="video_file", video_file=path, playback_speed=5)
    cam.start()
    assert all(cam.get_frame()[0] for _ in range(12))
    cam.release()


@known_defect("webcam_client ignores WEBCAM_SERVER_URL")
def test_webcam_url_comes_from_the_environment(sandbox, monkeypatch):
    client, tried = sandbox.load("webcam_client"), []
    monkeypatch.setenv("WEBCAM_SERVER_URL", "http://camera.test:9")

    def get(url, **k):
        tried.append(url)
        raise client.requests.exceptions.ConnectionError

    monkeypatch.setattr(client.requests, "get", get)
    client.create_webcam_capture()
    assert tried[0].startswith("http://camera.test:9")
