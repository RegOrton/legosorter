"""Does the live engine find each brick, and act on it exactly once?"""
import time
from pathlib import Path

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
    # Half a second between bricks. A gap of a few frames is treated as flicker, not as a new brick.
    assert feed(engine, ([with_boxes(CENTRED)] * HOLD + [blank()] * 15) * 5) == 5


def test_empty_belt_is_never_classified(engine):
    assert feed(engine, [blank()] * 60) == 0


def test_manual_mode_waits_for_the_button(engine):
    engine.set_mode("manual")
    assert feed(engine, [with_boxes(CENTRED)] * HOLD) == 0
    engine.trigger()
    assert feed(engine, [with_boxes(CENTRED)] * HOLD) == 1
    assert engine.set_mode("nonsense")[0] is False


def test_classifier_receives_a_crop_of_the_brick(engine):
    frame = with_boxes(CENTRED)
    assert feed(engine, [frame] * HOLD) == 1
    assert engine.inputs[0].shape[0] < 240 and (engine.inputs[0] > 127).mean() > 0.2


def test_brick_on_a_moving_belt_is_classified(engine):
    assert feed(engine, [with_boxes((x, 210)) for x in range(-100, 640, 8)]) == 1


def test_second_brick_waiting_does_not_block_the_first(engine):
    assert feed(engine, [with_boxes(CENTRED, (500, 380))] * 60) == 1


def test_flickering_detection_counts_once(engine):
    assert feed(engine, ([with_boxes(CENTRED)] * HOLD + [blank()]) * 4) == 1


@pytest.mark.parametrize("step", [4, 8, 25, -8, -25])
def test_moving_brick_gives_two_views_far_apart(engine, step):
    path = range(-100, 660, step) if step > 0 else range(660, -100, step)
    assert feed(engine, [with_boxes((x, 210)) for x in path] + [blank()] * 12) == 1
    assert len(engine.more_views[0]) == 1


def test_bricks_following_each_other_are_each_classified_once(engine):
    def frame(t):
        return with_boxes(*[(t - 100 - 160 * i, 210) for i in range(6)])
    assert feed(engine, [frame(t) for t in range(0, 1700, 10)]) == 6


def test_two_bricks_side_by_side(engine):
    assert feed(engine, [with_boxes((x, 60), (x - 20, 300)) for x in range(-100, 660, 10)]) == 2


def test_moving_brick_survives_missed_detections(engine):
    frames = [blank() if i % 6 in (4, 5) else with_boxes((x, 210)) for i, x in enumerate(range(-100, 660, 10))]
    assert feed(engine, frames + [blank()] * 12) == 1


def test_brick_that_hugs_the_edge_is_still_classified(engine):
    assert feed(engine, [with_boxes((x, 430)) for x in range(-100, 660, 10)] + [blank()] * 12) == 1


def test_things_that_do_not_travel_are_not_bricks(engine):
    flash = [with_boxes(CENTRED)] * 5 + [blank()] * 12
    assert feed(engine, flash * 3) == 0


def test_belt_that_stops_and_starts_counts_once(engine):
    path = [*range(-100, 270, 40), *[270] * 30, *range(270, 660, 40)]
    assert feed(engine, [with_boxes((x, 210)) for x in path] + [blank()] * 12) == 1


@pytest.mark.parametrize("size", [(200, 25), (25, 200)], ids=["lengthwise", "crosswise"])
def test_long_bricks_are_classified(engine, size):
    path = range(-200, 660, 10)
    assert feed(engine, [with_boxes((x, 130), size=size) for x in path] + [blank()] * 12) == 1


def test_movement_outside_the_belt_and_seams_are_ignored(engine):
    engine.detector.belt_region = (0, 0.2, 1, 0.8)
    outside = [with_boxes((x, 5)) for x in range(-100, 660, 10)]
    seam = [with_boxes((x, 100), size=(8, 280)) for x in range(-10, 660, 10)]
    assert feed(engine, outside + seam) == 0


def test_two_views_are_averaged(sandbox):
    """One view points at part a, the other more strongly at part b: the average must decide."""
    e = sandbox.load("inference").InferenceEngine()
    refs = np.eye(128)[:2]
    e.reference_db = {"part_ids": ["a", "b"], "embeddings": refs}
    e._embed = lambda images: np.array([[0.6, 0.5] + [0] * 126, [0.1, 0.9] + [0] * 126])[:len(images)]
    e._run_classifier(blank())
    assert e.state.current_prediction["class_name"] == "a" and e.state.current_prediction["views"] == 1
    e._run_classifier(blank(), [blank()], 7)
    p = e.state.current_prediction
    assert (p["class_name"], p["views"], p["track_id"]) == ("b", 2, 7)


def test_manual_trigger_uses_the_brick_nearest_the_centre(engine):
    engine.set_mode("manual")
    engine.trigger()
    feed(engine, [with_boxes((40, 40), size=(150, 100))])
    engine.trigger()
    assert feed(engine, [with_boxes((40, 40), (270, 210))]) == 2
    assert engine.inputs[0].shape[0] > 170 and engine.inputs[1].shape[0] < 130


def test_resolution_change_is_handled(engine):
    engine._process_frame(blank(h=720, w=1280))
    assert engine.state.error is None
    assert not engine.state.is_calibrated and "another size" in engine.state.calibration_status
    assert engine.calibrate_background(blank(h=720, w=1280))[0]
    engine._process_frame(blank(h=720, w=1280))
    assert engine.state.is_calibrated and engine.state.error is None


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


def test_mock_conveyor_video_is_classified_once_per_pass(engine):
    path = Path(__file__).resolve().parent.parent / "input" / "mock_conveyor.mp4"
    video, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(frame)
    assert len(frames) == 150
    assert feed(engine, (frames + [blank()] * 12) * 2) == 2
