"""Capturing labelled photos: right label, one entry per brick, nothing saved that is not a brick."""
import time

import cv2
import numpy as np
import pytest
from conftest import CENTRED, blank, with_boxes
from fastapi.testclient import TestClient


@pytest.fixture
def capture(sandbox):
    return sandbox.load("photo_capture")


def feed(engine, frames):
    for f in frames:
        engine._process_frame(f)
    assert engine.state.error is None


def passing(step=20):
    return [with_boxes((x, 210)) for x in range(-100, 660, step)] + [blank()] * 12


def files(sandbox, split, part="3001"):
    return sorted((sandbox.data / "belt_photos" / split / part).glob("*.jpg"))


def test_each_pass_is_saved_once_and_never_split_between_sets(sandbox, engine, capture):
    run = capture.PhotoCapture("3001")
    engine.start_capture(run)
    feed(engine, passing() * 8)
    assert engine.stop_capture() is run and run.saved == 8 and engine.capture is None
    names = {s: {p.stem.rsplit("_", 1)[0] for p in files(sandbox, s)} for s in ("train", "test")}
    assert len(names["train"]) == 6 and len(names["test"]) == 2 and not names["train"] & names["test"]
    assert engine.inputs == []  # nothing was classified meanwhile
    counts = capture.count_photos()["3001"]
    assert counts["train"]["bricks"] == 6 and 4 * 6 <= counts["train"]["pictures"] <= 8 * 6


def test_pictures_are_what_the_live_engine_would_see(sandbox, engine, capture):
    engine.start_capture(capture.PhotoCapture("3001"))
    feed(engine, passing())
    engine.stop_capture()
    saved = [cv2.imread(str(p)) for p in files(sandbox, "train")]
    feed(engine, passing())
    live = engine.inputs[0]
    assert all(s.shape == live.shape for s in saved)
    assert min(np.abs(s.astype(int) - live).mean() for s in saved) < 6
    for s in saved:  # the brick fills the crop, whole and centred, also after it would have been classified
        ys, xs = np.where(s[..., 0] > 127)
        assert xs.mean() == pytest.approx(s.shape[1] / 2, abs=3) and np.ptp(xs) / s.shape[1] == pytest.approx(0.85, abs=0.05)


def test_flicker_and_partly_visible_bricks_are_not_saved(sandbox, engine, capture):
    run = capture.PhotoCapture("3001")
    engine.start_capture(run)
    feed(engine, [with_boxes(CENTRED)] * 4 + [blank()] * 12)
    feed(engine, [with_boxes((x, 440)) for x in range(-100, 660, 20)] + [blank()] * 12)
    engine.stop_capture()
    assert run.saved == 0 and run.skipped == 1 and capture.count_photos() == {}


def test_a_brick_laid_down_by_hand_is_saved_when_capture_stops(engine, capture):
    run = capture.PhotoCapture("3001", test_only=True)
    engine.start_capture(run)
    feed(engine, [with_boxes(CENTRED)] * 20)
    engine.stop_capture()
    assert run.saved == 1 and capture.count_photos()["3001"]["test"] == {"bricks": 1, "pictures": 1}
    feed(engine, [with_boxes(CENTRED)] * 20)  # and classifying works again
    assert len(engine.inputs) == 1


@pytest.mark.parametrize("args", [("train", "../..", "20260101-000000-000"), ("other", "3001", "20260101-000000-000"),
                                  ("train", "3001", "*"), ("train", "3001", "../x")])
def test_delete_cannot_leave_the_photo_folder(capture, args):
    with pytest.raises(ValueError):
        capture.delete_brick(*args)


def test_belt_photos_are_used_for_training_and_for_the_score(ctx, sandbox):
    data, (a, b) = sandbox.load("training_data"), ctx.parts[:2]
    for split, value in (("train", 10), ("test", 10)):
        for kind, level in (("belt_photos", value), ("real_photos", 240)):
            folder = sandbox.data / kind / split / a
            folder.mkdir(parents=True)
            cv2.imwrite(str(folder / "0.jpg"), np.full((80, 80, 3), level, np.uint8))
    source = data.RenderSource([a, b], views=14)
    assert source.count(a) == 4 and source.count(b) == 2
    source.views = {}
    rng, dark, bright = np.random.default_rng(0), 0, 0
    for _ in range(200):
        try:
            mean = source.sample(a, rng).mean()
        except KeyError:
            continue
        dark, bright = dark + (mean < 100), bright + (mean >= 100)
    assert dark > 30 and bright > 30
    model = sandbox.load("model").LegoEmbeddingNet().eval()
    _, tested_on = sandbox.load("train").Trainer._test(model, source, np.eye(128)[:2], "cpu")
    assert tested_on == "1 photos from your belt of 1 parts"


def test_capture_through_the_api(ctx, sandbox):
    api, part = sandbox.load("main_api"), ctx.parts[0]
    client = TestClient(api.app, raise_server_exceptions=False)
    engine = sandbox.load("inference").get_inference_engine()
    frames = iter(())

    class Camera:
        camera_type = "usb"

        def get_frame(self):
            return True, next(frames, blank())

    api.camera = Camera()
    assert client.post("/capture/start?part=no-such-part").status_code == 400
    assert "background" in client.post(f"/capture/start?part={part}").json()["detail"]
    engine.detector.calibrate(blank(), save_to_disk=False)
    engine.state.is_calibrated = True
    assert client.post("/capture/stop").status_code == 400
    try:
        started = client.post(f"/capture/start?part={part}").json()
        assert started["active"] and started["part"] == part
        frames = iter(passing(40))
        deadline = time.time() + 20
        while client.get("/capture/status").json()["saved"] < 1 and time.time() < deadline:
            time.sleep(0.05)
        stopped = client.post("/capture/stop").json()
    finally:
        engine.stop()
    assert stopped["active"] is False and "Saved 1" in stopped["message"] and stopped["in_training_parts"] is False
    [brick] = stopped["recent"]
    assert brick["split"] == "train" and brick["image"]
    url = f"/capture/train/{part}/{brick['brick']}"
    assert client.delete(url).status_code == 200 and client.delete(url).status_code == 404
    assert client.get(f"/capture/status?part={part}").json()["counts"] == {}


@pytest.fixture
def belt_video(tmp_path):
    """Two bricks pass, one after the other; the belt is never empty at the start."""
    path = tmp_path / "belt.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 200, (640, 480))
    for t in range(0, 1300, 10):
        out.write(with_boxes((300 + t % 1000 if t < 400 else t - 500, 210), gray=90, color=(30, 30, 220)))
    out.release()
    return str(path)


def test_empty_belt_is_worked_out_from_a_video(sandbox, belt_video):
    camera = sandbox.load("camera").Camera(camera_type="video_file", video_file=belt_video)
    empty = camera.empty_belt()
    assert empty.shape == (480, 640, 3) and np.abs(empty.astype(int) - 90).max() < 12


def test_a_video_is_captured_exactly_once(sandbox, capture, belt_video):
    engine = sandbox.load("inference").InferenceEngine()
    camera = sandbox.load("camera").Camera(camera_type="video_file", video_file=belt_video)
    camera.start()
    engine.detector.calibrate(camera.empty_belt(), save_to_disk=False)
    engine.state.is_calibrated = True
    for _ in range(60):
        camera.get_frame()  # it has already been playing for a while
    run = capture.PhotoCapture("3001")
    try:
        engine.start(camera)
        engine.start_capture(run)
        deadline = time.time() + 40
        while engine.capture and time.time() < deadline:
            time.sleep(0.05)
        assert engine.capture is None and run.saved == 2
    finally:
        engine.stop()
    assert engine.state.error is None


def test_live_preview_does_not_take_frames_from_the_engine(sandbox):
    api, inference = sandbox.load("main_api"), sandbox.load("inference")

    class Camera:
        camera_type, reads, last_frame = "usb", 0, blank(50)

        def get_frame(self):
            self.reads += 1
            return True, self.last_frame

    api.camera = Camera()
    stream = api.generate_video_stream()
    next(stream)
    assert api.camera.reads == 1
    inference.get_inference_engine().state.is_running = True
    assert next(stream).startswith(b"--frame") and api.camera.reads == 1
