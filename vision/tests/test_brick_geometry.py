"""Telling parts apart by their outline along the belt."""

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import blank

PARTS = ["syn-brick-2x2", "syn-brick-2x4", "syn-plate-2x4", "syn-tile-2x4"]
SHAPE = (480, 640)
BELT = (0, 0, 640, 480)


@pytest.fixture
def geometry(ctx, sandbox):
    return sandbox.load("brick_geometry")


@pytest.fixture
def shapes(ctx, sandbox):
    size = sandbox.load("brick_size")
    data = sandbox.load("training_data")
    return lambda part: size.load_shape(data.find_part_files([part])[part], data.ldraw_dir())


@pytest.fixture
def resting(geometry, shapes):
    return [geometry.resting_shapes(*shapes(p)) for p in PARTS]


def picture(points, width_mm, elevation, field_of_view, place, turn):
    """Outline in pixels of points in mm lying on the belt. Written independently of the code under test."""
    e, t = np.radians(elevation), np.radians(turn)
    focal = 320 / np.tan(np.radians(field_of_view / 2))
    distance = width_mm / 640 * focal
    x = points[:, 0] * np.cos(t) - points[:, 1] * np.sin(t) + place[0]
    y = points[:, 0] * np.sin(t) + points[:, 1] * np.cos(t) + place[1]
    z = points[:, 2]
    depth = distance - y * -np.cos(e) - z * np.sin(e)
    pixels = np.stack([320 + focal * x / depth, 240 - focal * (y * np.sin(e) + z * np.cos(e)) / depth], axis=1)
    return cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2)


def passing(shape, camera, y=5, turn=20, reach=60, count=9):
    return [picture(shape, *camera, (x, y), turn) for x in np.linspace(-reach, reach, count)]


def test_the_camera_agrees_with_an_independent_one(geometry, resting):
    shape = resting[1][0]
    for camera in ((160, 90, 60), (200, 57, 50)):
        view = geometry.CameraPose(*camera).at(SHAPE)
        moved = shape + [12, -7, 0]
        ours = cv2.convexHull(view.project(moved).astype(np.float32)).reshape(-1, 2)
        theirs = picture(shape, *camera, (12, -7), 0)
        assert np.abs(ours.max(axis=0) - theirs.max(axis=0)).max() < 0.05
        assert np.abs(ours.min(axis=0) - theirs.min(axis=0)).max() < 0.05
        assert view.on_belt(view.project(np.array([12.0, -7, 9])), 9) == pytest.approx([12, -7])


def test_every_part_is_found_by_its_outline_alone(geometry, resting):
    """From straight above. A 2x4 brick and a 2x4 plate cover the same belt, but off-centre the brick shows its side."""
    camera = (160, 90, 60)
    view = geometry.CameraPose(*camera).at(SHAPE)
    for i, shapes in enumerate(resting[:3]):
        for turn in (0, 33, 90, 161):
            seen = geometry.sightings(passing(shapes[0], camera, turn=turn), BELT, view)
            off = [geometry.mismatch(s, seen, view) for s in resting[:3]]
            assert np.argmin(off) == i and off[i] < 0.25
            assert geometry.log_odds(off).argmax() == i


def test_a_brick_cut_off_by_the_edge_of_the_belt(geometry, resting):
    camera, belt = (160, 90, 60), (0, 0, 640, 250)
    view = geometry.CameraPose(*camera).at(SHAPE)
    cut = []
    for outline in passing(resting[1][0], camera, y=0):
        mask = np.zeros(SHAPE, np.uint8)
        cv2.fillPoly(mask, [outline.round().astype(np.int32)], 1)
        cut.append(cv2.convexHull(cv2.findNonZero(mask[:250])).reshape(-1, 2))
    seen = geometry.sightings(cut, belt, view)
    assert seen and all(s.whole < geometry.DIRECTIONS for s in seen)
    off = [geometry.mismatch(s, seen, view) for s in resting[:2]]
    assert off[1] < 0.3 < off[0]


def test_log_odds(geometry):
    clear = geometry.log_odds([0.3, 0.6, np.nan])
    assert clear[0] == 0 and clear[1] < -3 and clear[1] <= clear[2] <= 0
    assert geometry.log_odds([3.0, 3.3])[1] > clear[1] / 2  # nothing fits well: says less
    assert (geometry.log_odds([np.nan, np.nan]) == 0).all()


def test_shapes_survive_the_database(geometry, resting):
    back = geometry.unpack(*geometry.pack([resting[0], [], resting[1]]), 3)
    assert [len(s) for s in back] == [len(resting[0]), 0, len(resting[1])]
    assert all(np.array_equal(a, b) for a, b in zip(back[2], resting[1]))


@pytest.mark.slow
@pytest.mark.parametrize("camera", [(160, 90, 50), (180, 57, 60)])
def test_the_camera_is_worked_out_from_known_bricks(geometry, resting, camera):
    bricks = [passing(resting[1][0], camera, y, turn) for y, turn in ((5, 10), (-15, 75), (12, 130))]
    calibration = geometry.CameraCalibration("syn-brick-2x4", resting[1])
    assert not calibration.add(bricks[0][:3], BELT, SHAPE)  # hardly seen
    assert [calibration.add(b, BELT, SHAPE) for b in bricks] == [False, False, True]
    calibration.solve()
    assert calibration.finished and calibration.pose, calibration.message
    assert calibration.pose.frame_width_mm == pytest.approx(camera[0], rel=0.03)
    assert calibration.pose.elevation == pytest.approx(camera[1], abs=5)


@pytest.mark.slow
def test_bricks_that_turn_on_the_way_are_refused(geometry, resting):
    calibration = geometry.CameraCalibration("syn-brick-2x4", resting[1])
    for start in (10, 75, 130):
        rolling = [passing(resting[1][0], (160, 90, 50), turn=start + 25 * i)[i] for i in range(9)]
        calibration.add(rolling, BELT, SHAPE)
        last = rolling
    for _ in range(calibration.EXTRA):  # each time it asks for another brick
        calibration.solve()
        assert not calibration.finished and "one more" in calibration.message and calibration.add(last, BELT, SHAPE)
    calibration.solve()
    assert calibration.finished and calibration.pose is None, calibration.message
    assert "do not fit" in calibration.message


@pytest.mark.slow
def test_one_badly_seen_brick_is_replaced(geometry, resting):
    camera, calibration = (160, 90, 50), geometry.CameraCalibration("syn-brick-2x4", resting[1])
    bricks = [passing(resting[1][0], camera, y, turn) for y, turn in ((5, 10), (-15, 75), (12, 130))]
    spoiled = [o * [1.0, 1.0] + [0, 25] * (o[:, 1:] > o[:, 1].mean()) for o in bricks[1]]  # with its shadow
    for outlines in (bricks[0], spoiled, bricks[2]):
        calibration.add(outlines, BELT, SHAPE)
    calibration.solve()
    assert not calibration.finished and len(calibration.bricks) == 2
    assert calibration.bricks[0] is bricks[0] and calibration.bricks[1] is bricks[2]
    assert calibration.add(bricks[1], BELT, SHAPE)
    calibration.solve()
    assert calibration.pose.frame_width_mm == pytest.approx(160, rel=0.03)


@pytest.fixture
def client(ctx, sandbox):
    return TestClient(sandbox.load("main_api").app, raise_server_exceptions=False)


@pytest.fixture
def engine(client, sandbox, geometry, resting):
    """All parts look exactly the same to the model."""
    e = sandbox.load("inference").get_inference_engine()
    e.reference_db = {"part_ids": PARTS, "embeddings": np.ones((4, 128)), "sizes": None, "shapes": resting}
    e._embed = lambda images: np.ones((len(images), 128))
    e.detector.calibrate(blank(200), save_to_disk=False)
    e.state.is_calibrated = True
    return e


def run_past(engine, shape, camera, y=5, turn=20):
    for x in range(-130, 135, 4):
        frame = blank(200)
        cv2.fillPoly(frame, [picture(shape, *camera, (x, y), turn).round().astype(np.int32)], (40, 40, 200))
        engine._process_frame(frame)
    for _ in range(12):
        engine._process_frame(blank(200))
    assert engine.state.error is None


def test_the_engine_goes_by_the_outline(engine, geometry, resting):
    camera = (160, 90, 60)
    engine.camera_pose = geometry.CameraPose(*camera)
    for i in (0, 1, 2, 1):
        run_past(engine, resting[i][0], camera)
    # The model cannot tell these apart, so the names come from the outlines. A tile is as flat as a plate
    names = [p["class_name"] for p in engine.state.predictions]
    assert names[:2] == PARTS[:2] and names[3] == PARTS[1] and names[2] in PARTS[2:] and len(names) == 4


def test_a_brick_that_stops_is_classified_from_one_place(engine, geometry, resting):
    camera = (160, 90, 60)
    engine.camera_pose = geometry.CameraPose(*camera)
    frame = blank(200)
    cv2.fillPoly(frame, [picture(resting[0][0], *camera, (3, 2), 20).round().astype(np.int32)], (40, 40, 200))
    for _ in range(20):
        engine._process_frame(frame)
    assert [p["class_name"] for p in engine.state.predictions] == PARTS[:1]


@pytest.mark.slow
def test_calibration_through_the_api(client, engine, sandbox, resting):
    def camera():
        return client.get("/inference/calibration_status").json()["camera"]

    start = "/inference/camera/calibrate?part="
    assert client.post(start + PARTS[1]).status_code == 400  # not running
    engine.state.is_running = True
    assert client.post(start + "no-such-part").status_code == 400
    assert client.post(start + PARTS[1]).json()["camera"]["calibrating"]
    assert client.delete("/inference/camera/calibrate").json()["camera"]["calibrating"] is False
    client.post(start + PARTS[1])
    for y, turn in ((5, 10), (-15, 75), (12, 130)):
        run_past(engine, resting[1][0], (160, 90, 60), y, turn)
    assert engine.state.predictions == []  # known bricks are not classified
    for _ in range(600):
        if not camera()["calibrating"]:
            break
        time.sleep(0.1)
    assert camera()["frame_width_mm"] == pytest.approx(160, rel=0.05), camera()["message"]
    saved = sandbox.load("settings_manager").SettingsManager().get("camera_pose")
    assert saved[0] == camera()["frame_width_mm"]
    assert sandbox.load("inference").InferenceEngine().camera_pose.frame_width_mm == saved[0]  # after a restart
    client.delete("/inference/camera/calibrate")
    assert camera()["frame_width_mm"] is None
