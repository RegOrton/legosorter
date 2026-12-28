"""The second camera: it must look at the right brick, and what it sees must count."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import blank
from test_brick_geometry import PARTS, picture

MAIN = (160, 90, 60)
SIDE = (190, 45, 55)


class FakeCamera:
    """Plays pictures in step with the main camera."""
    camera_type = "video_file"

    def __init__(self):
        self.now, self.released = blank(200), False

    def get_frame(self):
        return True, self.now

    def empty_belt(self):
        return blank(200)

    def restart_video(self):
        pass

    def release(self):
        self.released = True


def scene(bricks, camera, turned=False, shift=(0, 0)):
    """Picture of [(shape, x, y, turn, colour)] on the belt. `turned`: from the other side of the belt."""
    frame = blank(200)
    for shape, x, y, turn, color in bricks:
        x, y, turn = (-x, -y, turn + 180) if turned else (x, y, turn)
        outline = picture(shape, *camera, (x + shift[0], y + shift[1]), turn)
        cv2.fillPoly(frame, [outline.round().astype(np.int32)], color)
    return frame


@pytest.fixture
def resting(ctx, sandbox):
    size, data, geometry = (sandbox.load(m) for m in ("brick_size", "training_data", "brick_geometry"))
    return [geometry.resting_shapes(*size.load_shape(data.find_part_files([p])[p], data.ldraw_dir())) for p in PARTS]


@pytest.fixture
def client(ctx, sandbox):
    return TestClient(sandbox.load("main_api").app, raise_server_exceptions=False)


@pytest.fixture
def engine(client, sandbox, resting):
    """The model finds all parts alike. Calibrated main camera, second one not calibrated yet."""
    e = sandbox.load("inference").get_inference_engine()
    side_camera = sandbox.load("side_camera")
    e.reference_db = {"part_ids": PARTS, "embeddings": np.ones((4, 128)), "sizes": None, "shapes": resting}
    e._embed = lambda images: np.ones((len(images), 128))
    e.detector.calibrate(blank(200), save_to_disk=False)
    e.state.is_calibrated = e.state.is_running = True
    e.camera_pose = sandbox.load("brick_geometry").CameraPose(*MAIN)
    detector = sandbox.load("background_diff_detector").BackgroundDiffDetector(calibration_file="side.npy")
    e.use_side_camera(side_camera.SideCamera(FakeCamera(), detector))
    assert e.side.calibrate()
    return e


def know_the_side(engine, sandbox, turned, shift=(0, 0)):
    side_camera = sandbox.load("side_camera")
    engine.side.use(sandbox.load("brick_geometry").CameraPose(*SIDE), side_camera.Link(np.pi if turned else 0, shift))


def run_past(engine, bricks, turned=False, shift=(0, 0)):
    """bricks: [(shape, how far behind the first in mm, y, turn, colour)]"""
    for x in range(-130, 260, 4):
        placed = [(shape, x - behind, y, turn, color) for shape, behind, y, turn, color in bricks]
        engine.side.camera.now = scene(placed, SIDE, turned, shift)
        engine._process_frame(scene(placed, MAIN))
    for _ in range(12):
        engine._process_frame(blank(200))
    assert engine.state.error is None


RED, BLUE = (40, 40, 200), (200, 60, 40)


@pytest.mark.parametrize("turned", [False, True])
def test_the_side_view_of_each_brick_counts_for_that_brick(engine, sandbox, resting, turned):
    """Two bricks close to each other, a 2x2 in front and a 2x4 behind it."""
    know_the_side(engine, sandbox, turned, (4, -3))
    seen, classify = [], engine._run_classifier

    def spy(image, more_views=(), *args, **kwargs):
        seen.append([v[v.shape[0] // 2, v.shape[1] // 2].argmax() for v in [image, *more_views]])
        return classify(image, more_views, *args, **kwargs)

    engine._run_classifier = spy
    run_past(engine, [(resting[0][0], 0, 12, 10, RED), (resting[1][0], 45, -12, 80, BLUE)], turned, (4, -3))
    predictions = engine.state.predictions
    assert [p["class_name"] for p in predictions] == [PARTS[0], PARTS[1]]
    assert all(p["side_views"] >= 1 and p["views"] >= 3 for p in predictions)
    assert [set(map(int, s)) for s in seen] == [{2}, {0}]  # only its own colour in each brick's pictures


def test_height_shows_from_the_side(sandbox, resting):
    """A 2x4 plate and a 2x4 brick right under the main camera cover the same belt."""
    geometry = sandbox.load("brick_geometry")
    main, side = (geometry.CameraPose(*c).at((480, 640)) for c in (MAIN, SIDE))
    belt = (0, 0, 640, 480)
    brick = resting[1][0]
    above = geometry.sightings([picture(brick, *MAIN, (x, 0), 20) for x in (-4, 0, 4)], belt, main)
    beside = geometry.sightings([picture(brick, *SIDE, (x, 0), 200) for x in (-40, 0, 40)], belt, side)
    alone = [geometry.mismatch(resting[i], above, main) for i in (1, 2)]
    both = [geometry.mismatch(resting[i], above, main, (beside, side, np.pi)) for i in (1, 2)]
    assert both[0] < 0.3 and both[1] > 1.2 * alone[1]


def test_link_between_the_cameras(sandbox):
    link = sandbox.load("side_camera").Link
    main = np.random.default_rng(0).uniform(-50, 50, (30, 2))
    truth = link(np.radians(170), (12, -5))
    found, error = link.fit(main, truth(main))
    assert error < 1e-6 and np.cos(found.turn - truth.turn) == pytest.approx(1) and found.shift == pytest.approx([12, -5])
    assert found(main) == pytest.approx(truth(main))


@pytest.mark.slow
@pytest.mark.parametrize("turned", [False, True])
def test_both_cameras_are_calibrated_with_the_same_three_bricks(engine, sandbox, resting, turned):
    geometry, side = sandbox.load("brick_geometry"), engine.side
    calibration = geometry.CameraCalibration(PARTS[1], resting[1])
    engine.start_camera_calibration(PARTS[1], resting[1])
    engine.camera_calibration = calibration
    calibration.side = side
    engine._solve_camera = lambda c: None  # solved below, without a thread
    for y, turn in ((5, 10), (-15, 75), (12, 130)):
        run_past(engine, [(resting[1][0], 0, y, turn, RED)], turned, (6, 2))
    assert len(calibration.bricks) == 3, calibration.message
    calibration.solve()
    assert calibration.link, calibration.message
    assert calibration.side_pose.frame_width_mm == pytest.approx(SIDE[0], rel=0.05)
    assert calibration.side_pose.elevation == pytest.approx(SIDE[1], abs=5)
    assert np.cos(calibration.link.turn - (np.pi if turned else 0)) > np.cos(np.radians(4))
    side.use(calibration.side_pose, calibration.link)
    pose, link = sandbox.load("side_camera").SideCamera.load(side.saved())
    assert pose.elevation == side.pose.elevation and link.turn == pytest.approx(side.link.turn, abs=1e-3)


def test_without_a_picture_the_main_camera_goes_on(engine, sandbox, resting):
    know_the_side(engine, sandbox, False)
    engine.side.camera.get_frame = lambda: (False, None)
    for x in range(-130, 260, 4):
        engine._process_frame(scene([(resting[1][0], x, 5, 20, RED)], MAIN))
    assert [p["class_name"] for p in engine.state.predictions] == [PARTS[1]]
    assert engine.state.predictions[0]["side_views"] == 0 and engine.state.error is None


def test_choosing_the_camera_through_the_api(client, sandbox, monkeypatch):
    api, settings = sandbox.load("main_api"), sandbox.load("settings_manager").get_settings_manager()
    made = []

    class Opened(FakeCamera):
        camera_type = "usb"

        def __init__(self, **kwargs):
            super().__init__()
            made.append(kwargs)

        def start(self):
            if made[-1]["source"] == 7:
                raise RuntimeError("no such camera")

    monkeypatch.setattr(api, "Camera", Opened)
    assert client.get("/side_camera").json()["running"] is False
    for bad in ("camera_type=csi", "camera_type=http", "camera_type=http&url=file:///etc", "camera_type=video_file",
                "camera_type=video_file&video_file=../settings.json", "camera_type=usb&source=0", "camera_type=usb&source=7"):
        assert client.post(f"/side_camera?{bad}").status_code == 400, bad
    status = client.post("/side_camera?camera_type=http&url=http://host.docker.internal:5001").json()
    assert status["running"] and not status["ready"] and made[-1]["server_url"] == "http://host.docker.internal:5001"
    settings.set("side_pose", [190, 45, 55, 180, 0, 0])
    assert client.post("/side_camera?camera_type=usb&source=1").json()["running"]
    assert settings.get("side_pose") is None  # another camera must be calibrated again
    assert client.post("/settings", json={"side_camera": None}).status_code == 400
    engine = sandbox.load("inference").get_inference_engine()
    camera = engine.side.camera
    assert client.delete("/side_camera").json()["running"] is False and camera.released and engine.side is None
