"""Touching bricks must be counted separately, and a single brick must never be cut in two."""
import cv2
import numpy as np
import pytest
from conftest import blank

RED, BLUE = (30, 30, 190), (170, 90, 30)  # BGR
BELT = 215
TOUCHING = {  # (centre, size, angle) of each brick; they are in contact
    "at an angle": [((250, 240), (150, 70), 0), ((366, 285), (150, 70), 60)],
    "side by side, shifted": [((280, 205), (150, 70), 0), ((360, 277), (150, 70), 0)],
}
CORNER = np.array([[0, 0], [160, 0], [160, 80], [80, 80], [80, 160], [0, 160]])
CROSS = np.array([[60, 0], [100, 0], [100, 60], [160, 60], [160, 100], [100, 100], [100, 160], [60, 160], [60, 100],
                  [0, 100], [0, 60], [60, 60]])


def belt(scale=1.0):
    return blank(BELT, int(480 * scale), int(640 * scale))


def draw(frame, bricks, colors=(RED,), move=(0, 0), scale=1.0):
    shadow = np.zeros(frame.shape[:2], np.float32)
    corners = [((cv2.boxPoints(b) + move) * scale).astype(np.int32) for b in bricks]
    for c in corners:
        cv2.fillPoly(shadow, [c + int(12 * scale)], 1)
    out = (frame * (1 - 0.4 * cv2.GaussianBlur(shadow, (0, 0), 9 * scale)[..., None])).astype(np.uint8)
    for i, c in enumerate(corners):
        cv2.fillPoly(out, [c], colors[i % len(colors)])
    return cv2.GaussianBlur(out, (3, 3), 0)


@pytest.fixture
def pieces(sandbox):
    """Finds the bricks in a picture, as the engine does."""
    detector_cls = sandbox.load("background_diff_detector").BackgroundDiffDetector
    size, splitter = sandbox.load("brick_size"), sandbox.load("brick_splitter")

    def find(frame, background):
        detector = detector_cls()
        detector.calibrate(background, save_to_disk=False)
        [box] = detector.detect(frame)[0]
        return splitter.separate(frame, background, size.find_outline(frame, box)[1])

    return find


@pytest.mark.parametrize("scale", [0.6, 1, 2.5])
@pytest.mark.parametrize("name", TOUCHING)
def test_touching_bricks_of_one_colour_are_separated(pieces, name, scale):
    bricks = TOUCHING[name]
    parts = pieces(draw(belt(scale), bricks, scale=scale), belt(scale))
    assert len(parts) == len(bricks)
    for (centre, _, _), (_, box) in zip(bricks, parts):
        found = np.array([box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]) / scale
        assert np.linalg.norm(found - centre) < 12


@pytest.mark.parametrize("count,least", [(2, 0.85), (3, 0.7)])
def test_random_groups_are_mostly_counted_right(pieces, count, least):
    rng, right, groups = np.random.default_rng(3), 0, 40

    def mask(brick):
        return cv2.fillPoly(np.zeros((480, 640), np.uint8), [cv2.boxPoints(brick).astype(np.int32)], 1)

    for _ in range(groups):
        bricks, taken = [], np.zeros((480, 640), np.uint8)
        while len(bricks) < count:
            direction, turn, size = rng.uniform(0, 2 * np.pi), rng.uniform(0, 180), (float(rng.choice([60, 90, 120])), 60.0)
            for r in range(0, 300, 2):  # push it outwards until it only touches the others
                at = 320 + r * np.cos(direction), 240 + r * np.sin(direction)
                if not (taken & mask((at, size, turn))).any():
                    break
            bricks.append((at, size, turn))
            taken |= mask(bricks[-1])
        right += len(pieces(draw(belt(), bricks), belt())) == count
    assert right / groups >= least


def test_bricks_end_to_end_are_separated_by_colour(pieces):
    """There is a notch on one side only, which is not enough if they have the same colour."""
    row = [((205, 240), (130, 60), 20), ((336, 240), (130, 60), -20)]
    assert len(pieces(draw(belt(), row, (RED, BLUE)), belt())) == 2


def test_a_picture_of_one_brick_does_not_show_the_other(pieces):
    bricks = TOUCHING["at an angle"]
    red, blue = [p[0] for p in pieces(draw(belt(), bricks, (RED, BLUE)), belt())]

    def share(picture, color):
        return (np.abs(picture.astype(int) - color).max(axis=2) < 30).sum() / (150 * 70)

    assert share(red, RED) > 0.9 and share(red, BLUE) < 0.1
    assert share(blue, BLUE) > 0.85 and share(blue, RED) < 0.1


@pytest.mark.parametrize("turn", [0, 25, 70])
def test_one_brick_stays_whole(pieces, turn):
    assert pieces(draw(belt(), [((320, 240), (170, 80), turn)]), belt()) == []
    for shape in (CORNER, CROSS):
        spin = cv2.getRotationMatrix2D((80, 80), turn, 1)
        frame = belt()
        cv2.fillPoly(frame, [(shape @ spin[:, :2].T + spin[:, 2] + (240, 160)).astype(np.int32)], BLUE)
        assert pieces(cv2.GaussianBlur(frame, (3, 3), 0), belt()) == []


@pytest.fixture
def engine(sandbox):
    e = sandbox.load("inference").InferenceEngine()
    e.reference_db = {"part_ids": ["3001"], "embeddings": np.eye(128)[:1], "sizes": None}
    e._embed = lambda images: np.eye(128)[[0] * len(images)]
    e.detector.calibrate(belt(), save_to_disk=False)
    e.state.is_calibrated = True
    return e


def run_past(engine, bricks, colors=(RED,)):
    for x in range(-600, 660, 20):
        engine._process_frame(draw(belt(), bricks, colors, (x, 0)))
    for _ in range(12):
        engine._process_frame(belt())
    assert engine.state.error is None


def test_both_bricks_are_recorded_with_their_own_colour(sandbox, engine, tmp_path):
    inventory = sandbox.load("inventory")
    stock = inventory.Inventory(tmp_path / "stock.db")
    engine.start_sorting(inventory.Sorter(stock, 0.8))
    run_past(engine, TOUCHING["at an angle"], (RED, BLUE))
    run_past(engine, [((300, 240), (150, 70), 10)])
    engine.stop_sorting()
    first, second, single = reversed(stock.items())
    assert {first["color"], second["color"]} == {"Red", "Blue"} and single["color"] == "Red"
    assert first["unsure"] and second["unsure"] and not single["unsure"]  # a split is worth a look
    assert [p["touching"] for p in engine.state.predictions] == [2, 2, 1]
    assert all(p["views"] == 2 for p in engine.state.predictions)
    stock.close()


def test_touching_bricks_at_the_edge_of_the_belt_are_separated(engine):
    engine.detector.belt_region = (0, 0.2, 1, 1)  # hides 96 pixels at the top
    run_past(engine, [((250, 125), (150, 70), 0), ((366, 170), (150, 70), 60)], (RED, BLUE))
    assert [p["touching"] for p in engine.state.predictions] == [2, 2]
    assert {p["color"] for p in engine.state.predictions} == {"Red", "Blue"}


def test_the_manual_button_takes_the_brick_nearest_the_centre(engine):
    engine.set_mode("manual")
    engine.trigger()
    engine._process_frame(draw(belt(), [((180, 240), (150, 70), 0), ((296, 285), (150, 70), 60)], (RED, BLUE)))
    assert engine.state.error is None and engine.state.current_prediction["color"] == "Blue"


def test_a_few_mistaken_frames_do_not_split_a_brick(sandbox):
    track = sandbox.load("brick_tracker").Track(1, {"center_x": 0, "center_y": 0}, (0, 0))
    part = ((0, 0), None, (2, 1), None)
    track.frames, track.splits = 10, {2: [[part, part]] * 5}
    assert track.brick_count() == 1 and track.bricks() == [track]
    track.splits = {2: [[part, part]] * 4, 3: [[part] * 3] * 2}
    assert track.brick_count() == 2 and len(track.bricks()) == 2


def test_views_of_two_bricks_are_not_mixed_up(sandbox):
    track = sandbox.load("brick_tracker").Track(1, {"center_x": 0, "center_y": 0}, (0, 0))
    track.frames = 6
    # One above the other: which comes first from left to right changes from frame to frame
    track.splits = {2: [sorted([((x + w, 0), "top", (9, 1), None), ((x, 50), "bottom", (5, 1), None)], key=lambda p: p[0][0])
                        for x, w in zip(range(0, 600, 100), (2, -2) * 3)]}
    assert [{s[0][0] for s in b.sizes} for b in track.bricks()] in ([{9}, {5}], [{5}, {9}])
    assert all(b.first_view[1] == b.last_view[1] for b in track.bricks())


def test_a_photo_capture_leaves_out_bricks_that_touch(sandbox, engine):
    run = sandbox.load("photo_capture").PhotoCapture("3001")
    engine.start_capture(run)
    run_past(engine, TOUCHING["at an angle"])
    run_past(engine, [((300, 240), (150, 70), 10)])
    engine.stop_capture()
    assert run.saved == 1 and run.skipped == 1
