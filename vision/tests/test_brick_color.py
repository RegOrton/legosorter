"""Brick colour: is it right in any light, on any belt, and only given when the light is known?"""
import cv2
import numpy as np
import pytest
from conftest import blank
from fastapi.testclient import TestClient

BOX = (270, 190, 140, 90)  # left, top, width, height
LAMPS = {"neutral": (1, 1, 1), "dim": (0.4, 0.4, 0.4), "warm": (0.9, 0.62, 0.36), "cool": (0.5, 0.65, 0.9)}


@pytest.fixture
def color(sandbox):
    return sandbox.load("brick_color")


def photo(color, brick=None, lamp=(1, 1, 1), belt=(0.8, 0.8, 0.8), box=BOX):
    """What a camera sees: reflectance times light. `brick` is a colour name or a reflectance."""
    scene = np.ones((480, 640, 3)) * belt
    if brick is not None:
        x, y, w, h = box
        rgb = color.to_linear([int(color.PALETTE[brick][i:i + 2], 16) for i in (0, 2, 4)])
        shade = np.linspace(1.05, 0.9, w)[None, :, None]
        scene[y:y + h, x:x + w] = rgb * shade
        scene[y + 30:y + 60, x + 40:x + 100] *= 0.15  # the hollow of an upturned brick
        scene[y + 5:y + 9, x + 5:x + 20] = 0.9  # a reflection
    light = np.clip(scene * lamp, 0, 1)
    srgb = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.power(light, 1 / 2.4) - 0.055)
    return cv2.GaussianBlur((srgb * 255).round().astype(np.uint8)[..., ::-1].copy(), (3, 3), 0)


def outline_of(sandbox, frame):
    x, y, w, h = BOX
    return sandbox.load("brick_size").find_outline(frame, {"x": x - 4, "y": y - 4, "width": w + 8, "height": h + 8})[1]


@pytest.mark.parametrize("lamp", LAMPS)
def test_common_colours_in_any_light(sandbox, color, lamp):
    light = color.BeltLight(photo(color, lamp=LAMPS[lamp]), white=color.WHITE_BRICK / 0.8)  # the belt sends back 0.8
    wrong = {}
    for name in ("Black", "Dark Bluish Gray", "Light Bluish Gray", "Red", "Orange", "Yellow", "Lime", "Green", "Blue",
                 "Medium Azure", "Dark Purple", "Reddish Brown", "Dark Tan"):
        frame = photo(color, name, LAMPS[lamp])
        lab = color.measure(frame, light, outline_of(sandbox, frame))
        if color.name(lab)[0] != name:
            wrong[name] = color.name(lab)
    assert not wrong


def test_a_dark_belt_gives_no_colour_until_a_white_brick_is_shown(sandbox, color):
    belt = (0.05, 0.06, 0.09)
    background, frame = photo(color, belt=belt), photo(color, "Red", belt=belt)
    light = color.BeltLight(background)
    assert not light.known and color.measure(frame, light, outline_of(sandbox, frame)) is None
    white = photo(color, "White", (0.9, 0.9, 0.9), belt)
    ratio = color.white_ratio(white, photo(color, lamp=(0.9, 0.9, 0.9), belt=belt), outline_of(sandbox, white))
    assert ratio == pytest.approx(color.WHITE_BRICK / belt, rel=0.15)
    assert color.name(color.measure(frame, color.BeltLight(background, ratio), outline_of(sandbox, frame)))[0] == "Red"


def test_a_brick_darker_than_the_belt_is_not_taken_for_white(sandbox, color):
    for name, accepted in (("White", True), ("Light Bluish Gray", False), ("Tan", False)):
        frame = photo(color, name, belt=(0.6, 0.6, 0.6))
        ratio = color.white_ratio(frame, photo(color, belt=(0.6, 0.6, 0.6)), outline_of(sandbox, frame))
        assert (ratio is not None) == accepted, name


def test_margin_tells_clear_from_doubtful(color):
    red, tan, white = (color.PALETTE_LAB[color.NAMES.index(n)] for n in ("Red", "Tan", "White"))
    assert color.name(red) == ("Red", 1.0) and color.name((tan + white) / 2 + 0.1)[1] < 0.2


def test_colours_by_the_words_people_use(color):
    assert color.colors_called("red") == ["Red"] and color.colors_called("RED ") == ["Red"]
    assert set(color.colors_called("grey")) == {"Dark Bluish Gray", "Light Bluish Gray"}
    assert color.colors_called("light gray") == ["Light Bluish Gray"]
    assert "Dark Red" in color.colors_called("red", exact=False) and "Reddish Brown" not in color.colors_called("red", exact=False)
    assert color.colors_called("") == color.colors_called("see-through") == []


@pytest.fixture
def engine(sandbox, color):
    e = sandbox.load("inference").InferenceEngine()
    e.reference_db = {"part_ids": ["3001"], "embeddings": np.eye(128)[:1], "sizes": None}
    e._embed = lambda images: np.eye(128)[[0] * len(images)]
    e.detector.calibrate(photo(color), save_to_disk=False)
    e.state.is_calibrated = True
    return e


def test_a_passing_brick_gets_its_colour(engine, color):
    for name in ("Red", "Blue"):
        for x in range(20, 480, 20):
            engine._process_frame(photo(color, name, box=(x, *BOX[1:])))
        for _ in range(12):
            engine._process_frame(photo(color))
    assert engine.state.error is None
    assert [p["color"] for p in engine.state.predictions] == ["Red", "Blue"]


def test_a_brick_at_the_edge_of_the_belt_gets_its_colour(engine, color):
    """It is never fully visible, but most of it is, all along its way."""
    for x in range(20, 480, 20):
        engine._process_frame(photo(color, "Red", box=(x, 0, 140, 60)))
    for _ in range(12):
        engine._process_frame(photo(color))
    assert engine.state.error is None and [p["color"] for p in engine.state.predictions] == ["Red"]
    assert engine.state.predictions[0]["color_margin"] > 0.2


def test_the_manual_button_gives_the_colour_too(engine, color):
    engine.set_mode("manual")
    engine.trigger()
    engine._process_frame(photo(color, "Green"))
    assert engine.state.current_prediction["color"] == "Green"


def test_a_dark_belt_still_classifies_without_colour(engine, color):
    engine.detector.calibrate(blank(10), save_to_disk=False)
    engine._run_classifier(photo(color, "Red"))
    engine._classify_current(photo(color, "Red", belt=(0, 0, 0)), engine._detect_objects(photo(color, "Red", belt=(0, 0, 0)))[0])
    assert engine.state.error is None and engine.state.current_prediction["color"] is None


def test_white_brick_through_the_api(sandbox, color):
    api = sandbox.load("main_api")
    client = TestClient(api.app, raise_server_exceptions=False)
    inference = sandbox.load("inference")
    engine = inference.get_inference_engine()
    belt = (0.05, 0.06, 0.09)
    frame = {"now": photo(color, belt=belt)}
    api.camera = type("Camera", (), {"get_frame": lambda self: (True, frame["now"]), "camera_type": "usb"})()

    def status():
        return client.get("/inference/calibration_status").json()["color"]

    assert client.post("/inference/color/calibrate").status_code == 400 and status() == "off"
    engine.detector.calibrate(frame["now"], save_to_disk=False)
    engine.state.is_calibrated = True
    assert client.post("/inference/color/calibrate").status_code == 400  # nothing there
    frame["now"] = photo(color, "Red", belt=belt)
    assert client.post("/inference/color/calibrate").status_code == 400  # not white
    assert engine.white_brick is None and status() == "off"
    frame["now"] = photo(color, "White", belt=belt, lamp=(0.9, 0.9, 0.9))
    r = client.post("/inference/color/calibrate")
    assert r.status_code == 200 and r.json()["color"] == status() == "white_brick"
    assert inference.InferenceEngine().white_brick == engine.white_brick  # still there after a restart
    assert client.delete("/inference/color/calibrate").json()["color"] == "off"


def test_correcting_a_colour_through_the_api(sandbox):
    client = TestClient(sandbox.load("main_api").app, raise_server_exceptions=False)
    inventory = sandbox.load("inventory").get_inventory()
    item = inventory.add("3001", color="Tan")["item"]

    def correct(**body):
        return client.post(f"/inventory/items/{item}/correct", json=body)

    assert "Dark Bluish Gray" in correct(part="3001", color="gray").json()["detail"]
    assert correct(part="3001", color="see-through").status_code == 400
    assert correct(part="3001", color="white").status_code == 200 and inventory.items()[0]["color"] == "White"
    assert client.get("/inventory?q=white").json()["parts"][0]["color"] == "White"
    assert client.get("/inventory/items?color=Tan").json()["items"] == []
    assert "White" in client.get("/inventory/colors").json()["colors"]
    assert client.post("/inventory/plan", json={"parts": {"3001 see-through": 1}}).status_code == 400
    assert client.post("/inventory/plan", json={"parts": {"3001 white": 1}}).json()["missing"] == {}
