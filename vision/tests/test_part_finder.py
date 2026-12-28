"""Finding out what an unknown brick is: catalogue, drawings and the process in the background."""

import base64
import time

import cv2
import numpy as np
import pytest

from conftest import blank
from test_brick_geometry import PARTS, picture

CAMERA = (160, 90, 60)
SHAPE = (480, 640)


@pytest.fixture
def finder(ctx, sandbox):
    return sandbox.load("part_finder")


@pytest.fixture
def catalogue(ctx, finder, sandbox):
    path = sandbox.load("training_data").base_dir("output") / "catalogue.npz"
    assert finder.build(path, [(p, f"Name of {p}") for p in PARTS], workers=1) == len(PARTS)
    return finder.Catalogue(path)


@pytest.fixture
def view(sandbox, ctx):
    return sandbox.load("brick_geometry").CameraPose(*CAMERA).at(SHAPE)


def evidence(finder, catalogue, view, sandbox, part, pose=0, turn=20.0, size=96):
    """A brick going past, painted from its own edges, so that studs and hollows show."""
    geometry = sandbox.load("brick_geometry")
    number = catalogue.parts.index(part)
    pose = np.flatnonzero(catalogue.owner == number)[pose]
    shape, looks = catalogue.shapes[pose], []
    for x in (-45, -15, 15, 45):
        outline = picture(shape, *CAMERA, (x, 6), turn)
        left, top = outline.min(axis=0)
        side = float(max(np.ptp(outline, axis=0)) / 0.85)
        window = (int(left - side * 0.08), int(top - side * 0.08), int(side))
        place = geometry.place_under(shape, np.radians(turn), outline, view)
        edges, mask = finder._drawable(part).edges(catalogue.axes[pose], catalogue.offsets[pose], np.radians(turn), place,
                                                   view, window, size)
        gray = np.where(mask, 170 - 110 * edges, 205)
        looks.append((np.repeat(gray[..., None], 3, axis=2).astype(np.uint8), window, outline))
    seen = geometry.sightings([o for _, _, o in looks], (0, 0, SHAPE[1], SHAPE[0]), view)
    return {"seen": seen, "view": view, "more": [], "pictures": finder.pictures_of(looks, view)}


def test_ordinary_parts_only(finder, tmp_path):
    folder = tmp_path / "parts"
    folder.mkdir()
    for number, name in {"3001": "Brick  2 x  4", "3001p01": "Brick  2 x  4 with Print", "3437": "Duplo Brick  2 x  2",
                         "3040": "~Moved to 3040b", "973": "Minifig Torso", "3070d01": "Tile 1 x 1 with Sticker",
                         "u9001": "Brick with Unknown Number", "2420": "Plate  2 x  2 Corner"}.items():
        (folder / f"{number}.dat").write_text(f"0 {name}\n")
    assert finder.catalogue_parts(tmp_path) == [("2420", "Plate 2 x 2 Corner"), ("3001", "Brick 2 x 4")]


def test_the_right_part_comes_first(finder, catalogue, view, sandbox):
    for part in PARTS:
        found = finder.find(catalogue, **evidence(finder, catalogue, view, sandbox, part))
        # A plate and a tile have the same outline when they lie on their studs' side, so this needs the drawings
        assert found[0]["part"] == part and found[0]["mm"] < 0.4 and found[0]["likeness"] > 0.5, (part, found[0]["part"])
        assert found[0]["name"] == f"Name of {part}"
        kind, data = found[0]["image"].split(",")
        assert kind == "data:image/jpeg;base64" and cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), 1) is not None


def test_moulds_that_hardly_differ_are_named_once(finder, catalogue, view, sandbox):
    catalogue.parts = ["4085a", "3001", "4085c", "3068"]
    finder._drawable.cache_clear()
    drawable, finder._drawable = finder._drawable, lambda p: drawable(dict(zip(catalogue.parts, PARTS)).get(p, p))
    catalogue_parts = evidence(finder, catalogue, view, sandbox, "4085a")
    names = [f["part"] for f in finder.find(catalogue, **catalogue_parts)]
    assert len([n for n in names if n.startswith("4085")]) == 1


def test_likeness_ignores_small_shifts_but_not_other_shapes(finder, view):
    crop = np.full((96, 96, 3), 200, np.uint8)
    cv2.rectangle(crop, (20, 30), (70, 60), (60, 60, 60), 1)
    window, outline = (0, 0, 96), np.array([[20, 30], [70, 60]])
    p = finder.Picture(crop, window, outline, view)
    mask = np.zeros((96, 96), bool)
    mask[32:63, 22:73] = True
    same, other = np.zeros((96, 96), np.float32), np.zeros((96, 96), np.float32)
    cv2.rectangle(same, (22, 32), (72, 62), 1, 1)  # two pixels off
    cv2.circle(other, (47, 47), 14, 1, 1)
    assert finder.likeness(p, same, mask) > 0.8 > 0.4 > finder.likeness(p, other, mask)


@pytest.mark.slow
def test_the_background_process_answers(finder, catalogue, view, sandbox):
    answers = []
    f = finder.Finder(lambda brick, found: answers.append((brick, found)), finder.catalogue_path())
    f.add(7, evidence(finder, catalogue, view, sandbox, PARTS[0]))
    f.add(8, {**evidence(finder, catalogue, view, sandbox, PARTS[1]), "pictures": None})  # goes wrong
    f.add(9, evidence(finder, catalogue, view, sandbox, PARTS[1]))
    deadline = time.time() + 60
    while len(answers) < 2 and time.time() < deadline:
        time.sleep(0.05)
    f.close()
    assert [(b, a[0]["part"]) for b, a in answers] == [(7, PARTS[0]), (9, PARTS[1])]


def test_unsure_bricks_are_looked_up_and_the_answer_is_kept(sandbox, tmp_path):
    inventory = sandbox.load("inventory")
    records = inventory.Inventory(tmp_path / "i.db")
    asked = []
    sorter = inventory.Sorter(records, 0.8, type("F", (), {"add": lambda self, *a: asked.append(a)})())
    base = {"color": None, "alternatives": []}
    sorter.add({"class_name": "3001", "confidence": 0.95, **base}, b"x", {"seen": 1})  # sure
    unsure = sorter.add({"class_name": "3001", "confidence": 0.4, **base}, b"x", {"seen": 2})["item"]
    sorter.add({"class_name": "Unknown", "confidence": 0.0, **base}, b"x", None)  # its outline was not seen
    assert asked == [(unsure, {"seen": 2})]
    records.suggest(unsure, [{"part": "30236", "name": "Brick 1 x 2 with Handle", "image": "data:"}])
    item = next(i for i in records.items(unsure=True) if i["id"] == unsure)
    assert item["suggestions"][0]["part"] == "30236" and item["part"] == "3001"  # a person decides


def test_a_part_that_does_not_fit_its_outline_is_doubted(ctx, sandbox, catalogue):
    """The model is certain, but the brick is far larger than the part it names."""
    geometry = sandbox.load("brick_geometry")
    engine = sandbox.load("inference").InferenceEngine()
    shapes = [[s for s, o in zip(catalogue.shapes, catalogue.owner) if o == i] for i in (0, 1)]
    engine.reference_db = {"part_ids": PARTS[:2], "embeddings": np.eye(128)[:2], "sizes": None, "shapes": [shapes[0], []]}
    view = geometry.CameraPose(*CAMERA).at(SHAPE)

    def confidence(shape):
        seen = geometry.sightings([picture(shape, *CAMERA, (x, 5), 20) for x in (-40, 0, 40)], (0, 0, 640, 480), view)
        return engine._rank_parts(np.eye(128)[0], sightings=(seen, view))[0]

    assert confidence(shapes[0][0]) == (PARTS[0], pytest.approx(1, abs=0.01))
    part, doubtful = confidence(shapes[1][0])
    assert part == PARTS[0] and doubtful <= 0.5
