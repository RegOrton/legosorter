"""Brick size: is it computed, measured, calibrated and used correctly?"""
import cv2
import numpy as np
import pytest
from conftest import blank, with_boxes
from fastapi.testclient import TestClient

LONG, SHORT = 160, 80  # px: a 2x4 brick (32 x 16 mm) at 0.2 mm per pixel


@pytest.fixture
def size(sandbox):
    return sandbox.load("brick_size")


@pytest.fixture
def shapes(ctx, size):
    def load(part):
        return size.load_shape(ctx.library / "parts" / f"{part}.dat", ctx.library)
    return load


def lying_brick(angle=0, shadow=True, color=(40, 40, 200), belt=200):
    """A flat brick in the centre with a soft shadow to its right."""
    frame = blank(belt).astype(np.float32)
    corners = cv2.boxPoints(((320, 240), (LONG, SHORT), angle)).astype(np.int32)
    if shadow:
        mask = np.zeros(frame.shape[:2], np.float32)
        cv2.fillPoly(mask, [corners + [35, 10]], 1)
        frame *= 1 - 0.5 * cv2.GaussianBlur(mask, (0, 0), 12)[..., None]
    frame = frame.astype(np.uint8)
    cv2.fillPoly(frame, [corners], color)
    return cv2.GaussianBlur(frame, (3, 3), 0)


def test_part_sizes_match_real_lego(size, shapes):
    assert size.flat_length(*shapes("syn-brick-2x4")) == pytest.approx(32, abs=0.3)
    assert size.flat_length(*shapes("syn-brick-1x1")) == pytest.approx(9.6, abs=2)  # 8 mm wide, 9.6 to 11.2 mm tall
    outlines = size.outline_sizes(*shapes("syn-tile-2x4"))
    assert outlines.shape == (size.SAMPLES, 3) and (outlines[:, 0] >= outlines[:, 1]).all()
    overhead = outlines[outlines[:, 2] > 80]
    assert np.median(overhead[:, :2], axis=0) == pytest.approx((32, 16), abs=1)


def test_flat_parts_mostly_lie_flat(size, shapes):
    downs, share = size.resting_directions(*shapes("syn-tile-2x4"))
    assert share.sum() == pytest.approx(1)
    flat = share[np.abs(downs[:, 1]) > 0.98].sum()  # y is the part's vertical axis
    assert flat > 0.7


@pytest.mark.parametrize("angle", [0, 30, 45, 90, 160])
def test_shadow_does_not_change_the_size(sandbox, size, angle):
    detector = sandbox.load("background_diff_detector").BackgroundDiffDetector()
    detector.calibrate(blank(200), save_to_disk=False)
    frame = lying_brick(angle)
    box = detector.detect(frame)[0][0]
    (long_side, short_side), tight = size.find_outline(frame, box)
    assert long_side == pytest.approx(LONG, rel=0.05) and short_side == pytest.approx(SHORT, rel=0.08)
    assert tight["width"] * tight["height"] < box["width"] * box["height"]  # the box had the shadow in it


def test_an_invisible_outline_gives_no_size(size):
    box = {"x": 200, "y": 200, "width": 200, "height": 100}
    assert size.find_outline(blank(200), box) is None
    assert size.find_outline(with_boxes((210, 210), gray=200, size=(20, 20)), box) is None


def test_scores_prefer_the_part_that_fits_but_never_rule_one_out(size, shapes):
    parts = ["syn-brick-1x1", "syn-brick-2x2", "syn-brick-2x4"]
    samples = np.stack([size.outline_sizes(*shapes(p)) for p in parts])
    assert size.size_scores((32, 16), samples).argmax() == 2
    assert size.size_scores((16.5, 16), samples).argmax() == 1
    impossible = size.size_scores((300, 200), samples)
    assert np.isfinite(impossible).all() and np.ptp(impossible) < 1e-6
    samples[2] = np.nan  # a part without an LDraw file is neither favoured nor excluded
    scores = size.size_scores((32, 16), samples)
    assert np.isfinite(scores).all() and scores[2] > scores[0]


@pytest.fixture
def engine(ctx, sandbox, size, shapes):
    """Two parts that look exactly the same to the model."""
    e = sandbox.load("inference").InferenceEngine()
    parts = ["syn-brick-2x2", "syn-brick-2x4"]
    e.reference_db = {"part_ids": parts, "embeddings": np.ones((2, 128)),
                      "sizes": np.stack([size.outline_sizes(*shapes(p)) for p in parts])}
    e._embed = lambda images: np.ones((len(images), 128))
    e.detector.calibrate(blank(200), save_to_disk=False)
    e.state.is_calibrated = True
    return e


def run_past(engine):
    for x in range(-200, 660, 10):
        engine._process_frame(with_boxes((x, 200), gray=200, color=(40, 40, 200), size=(LONG, SHORT)))
    assert engine.state.error is None and len(engine.state.predictions) == 1
    return engine.state.predictions[0]


def test_size_decides_between_parts_that_look_the_same(engine):
    engine.belt_camera.frame_width_mm = 128  # 0.2 mm per pixel: the brick is 32 x 16 mm
    p = run_past(engine)
    assert p["class_name"] == "syn-brick-2x4" and p["size_mm"] == pytest.approx([32, 16], abs=1.5)


def test_same_pixels_on_a_closer_camera_are_a_smaller_brick(engine):
    engine.belt_camera.frame_width_mm = 68
    assert run_past(engine)["class_name"] == "syn-brick-2x2"


def test_size_is_ignored_until_calibrated(engine):
    assert engine.belt_camera.frame_width_mm is None and run_past(engine)["size_mm"] is None


def test_an_old_reference_database_still_works(engine):
    engine.belt_camera.frame_width_mm, engine.reference_db["sizes"] = 128, None
    assert run_past(engine)["class_name"] in ("syn-brick-2x2", "syn-brick-2x4")


def test_calibration_through_the_api(ctx, sandbox):
    api = sandbox.load("main_api")
    client = TestClient(api.app, raise_server_exceptions=False)
    engine = sandbox.load("inference").get_inference_engine()
    frame = {"now": blank(200)}
    api.camera = type("Camera", (), {"get_frame": lambda self: (True, frame["now"]), "camera_type": "usb"})()

    def calibrate(part):
        return client.post(f"/inference/size/calibrate?part={part}")

    assert "background" in calibrate("syn-brick-2x4").json()["detail"]
    engine.detector.calibrate(blank(200), save_to_disk=False)
    engine.state.is_calibrated = True
    assert calibrate("syn-brick-2x4").status_code == 400  # no brick there
    frame["now"] = lying_brick()
    assert calibrate("no-such-part").status_code == 400
    assert calibrate("syn-brick-2x2").status_code == 400  # a different shape
    assert engine.belt_camera.frame_width_mm is None
    r = calibrate("syn-brick-2x4")
    assert r.status_code == 200 and r.json()["frame_width_mm"] == pytest.approx(128, rel=0.05)
    assert client.get("/inference/calibration_status").json()["frame_width_mm"] == r.json()["frame_width_mm"]
    assert sandbox.load("settings_manager").SettingsManager().get("frame_width_mm") == r.json()["frame_width_mm"]
    assert client.post("/inference/size/calibrate?part=syn-brick-2x4&elevation=5").status_code == 400
    assert client.post("/inference/size/calibrate?part=syn-brick-2x4&elevation=88").status_code == 200
    assert client.get("/inference/calibration_status").json()["camera_elevation"] == 88
    assert sandbox.load("inference").InferenceEngine().belt_camera.elevation == 88  # still there after a restart
    assert client.delete("/inference/size/calibrate").status_code == 200 and engine.belt_camera.frame_width_mm is None


class Pinhole:
    """An independent camera model: projects points on and above the belt, in mm, into a 640 x 480 picture."""

    def __init__(self, elevation, distance=250, field_of_view=60):
        e = np.radians(elevation)
        self.focal = 320 / np.tan(np.radians(field_of_view / 2))
        self.position = distance * np.array([0, -np.cos(e), np.sin(e)])  # looks at the origin; y runs away from it
        self.forward = -self.position / distance
        self.right = np.array([1.0, 0, 0])
        self.down = np.cross(self.forward, self.right)
        self.frame_width_mm = 640 / self.focal * distance

    def __call__(self, points):
        d = np.asarray(points, float) - self.position
        depth = d @ self.forward
        return np.stack([320 + self.focal * d @ self.right / depth, 240 + self.focal * d @ self.down / depth], axis=1)


@pytest.mark.parametrize("elevation", [90, 57, 40])
@pytest.mark.parametrize("x,y", [(0, 0), (-60, 0), (0, 40), (50, 50), (0, -35)])
def test_size_is_the_same_everywhere_in_a_tilted_picture(size, elevation, x, y):
    pinhole = Pinhole(elevation)
    camera = size.BeltCamera(pinhole.frame_width_mm, elevation)
    middle = pinhole([[x, y, 0]])[0]
    left, right = pinhole([[x - 8, y, 0], [x + 8, y, 0]])  # 16 mm across the picture, where nothing is foreshortened
    assert np.linalg.norm(right - left) * camera.mm_per_pixel(*middle, (480, 640)) == pytest.approx(16, rel=0.01)
    to_camera = pinhole.position - [x, y, 0]
    true_angle = np.degrees(np.arcsin(to_camera[2] / np.linalg.norm(to_camera)))
    assert camera.elevation_at(*middle, (480, 640)) == pytest.approx(true_angle, abs=0.1)


def test_unknown_tilt_means_one_scale(size):
    camera = size.BeltCamera(128)
    assert camera.mm_per_pixel(10, 470, (480, 640)) == 0.2 and camera.elevation_at(10, 470, (480, 640)) is None


def test_a_tilted_camera_tells_a_brick_from_a_plate(ctx, sandbox, size, shapes):
    """Both cover 32 x 16 mm of belt; only the height differs. Straight down they are the same."""
    parts = ["syn-brick-2x4", "syn-plate-2x4"]
    samples = np.stack([size.outline_sizes(*shapes(p)) for p in parts])
    points, _ = shapes("syn-brick-2x4")
    standing = points[:, [0, 2, 1]] * [1, 1, -1]
    standing[:, 2] -= standing[:, 2].min()

    def advantage(elevation, y):
        pinhole = Pinhole(elevation)
        camera = size.BeltCamera(pinhole.frame_width_mm, elevation)
        pixels = pinhole(standing + [0, y, 0])
        at = pixels.mean(axis=0)
        seen = np.multiply(size.rectangle(pixels), camera.mm_per_pixel(*at, (480, 640)))
        brick, plate = size.size_scores(seen, samples, camera.elevation_at(*at, (480, 640)))
        return brick - plate

    assert abs(advantage(90, 0)) < 0.5  # no evidence either way
    assert min(advantage(57, y) for y in (-40, 0, 40)) > 1


def test_calibration_with_a_tilted_camera(engine, size, shapes):
    pinhole = Pinhole(57)
    points, centre = shapes("syn-brick-2x4")
    standing = points[:, [0, 2, 1]] * [1, 1, -1]
    standing[:, 2] -= standing[:, 2].min()
    frame = blank(200)
    outline = cv2.convexHull(pinhole(standing + [5, 15, 0]).astype(np.float32)).astype(np.int32)
    cv2.fillPoly(frame, [outline], (40, 40, 200))
    ok, message = engine.calibrate_size([frame] * 3, size.flat_length(points, centre),
                                        size.outline_sizes(points, centre), 57)
    assert ok, message
    assert engine.belt_camera.elevation == 57
    assert engine.belt_camera.frame_width_mm == pytest.approx(pinhole.frame_width_mm, rel=0.08)
