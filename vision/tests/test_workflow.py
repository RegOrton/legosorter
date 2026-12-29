"""The start page: does it always point to the right next step?"""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import blank


class FakeCamera:
    camera_type = "usb"
    last_frame = None

    def get_frame(self):
        return True, blank(200)

    def release(self):
        pass


@pytest.fixture
def api(ctx, sandbox):
    module = sandbox.load("main_api")
    module.camera = FakeCamera()
    return module


@pytest.fixture
def client(api):
    return TestClient(api.app)


@pytest.fixture
def engine(client, sandbox):
    return sandbox.load("inference").get_inference_engine()


def look(client):
    answer = client.get("/workflow").json()
    steps = {s["id"]: s for stage in answer["stages"] for s in stage["steps"]}
    return {k: s["state"] for k, s in steps.items()}, answer["next"] and answer["next"]["step"], steps


def test_from_nothing_to_sorting(client, engine, sandbox):
    settings = sandbox.load("settings_manager").get_settings_manager()
    states, now, _ = look(client)
    assert now == "background" and states["camera"] == "done" and states["sort"] == states["shape"] == "blocked"
    engine.detector.calibrate(blank(200), save_to_disk=False)
    engine.state.is_calibrated = True
    states, now, _ = look(client)
    assert now == "train" and states["edges"] == "recommended"  # without a model nothing else helps
    engine.reference_db = {"part_ids": settings.get("parts"), "embeddings": np.eye(128)[:24], "sizes": None, "shapes": None}
    # Edges and seams come before measuring, or they would be measured as bricks
    states, now, _ = look(client)
    assert now == "edges" and states["sort"] == "todo" and states["belt"] == states["shape"] == "blocked"
    assert client.post("/inference/detector/params?belt_region=0,0,1,1").status_code == 200  # it fills the picture
    states, now, _ = look(client)
    assert now == "belt" and states["edges"] == "done" and states["shape"] == "blocked"
    assert client.post("/settings", json={"belt_seams_checked": True}).status_code == 200
    states, now, _ = look(client)
    assert now == "shape" and states["belt"] == "done"
    engine.camera_pose = sandbox.load("brick_geometry").CameraPose(150)
    states, now, _ = look(client)
    assert now == "sort" and states["photos"] == "optional"  # it knows its parts already
    data = sandbox.load("training_data").base_dir("data")
    for folder in ("real_photos", "belt_videos"):
        (data / folder / "train" / "3001").mkdir(parents=True)
        (data / folder / "train" / "3001" / "a.jpg").write_bytes(b"x")
    states, now, steps = look(client)
    assert now == "sort" and steps["photos"]["detail"] == "1 of 24 parts have photos"


def test_watching_a_belt_without_seams_is_enough(client, engine):
    engine.detector.calibrate(blank(200), save_to_disk=False)
    engine.state.is_calibrated = engine.state.is_running = True
    client.post("/inference/detector/params?belt_region=0,0.1,1,0.9")
    assert client.get("/workflow").json()["belt_region"] == [0, 0.1, 1, 0.9]
    client.post("/inference/belt/learn/stop")  # nothing was watched
    assert look(client)[0]["belt"] == "recommended"
    client.post("/inference/belt/learn")
    states, now, _ = look(client)
    assert now == "belt" and states["belt"] == "running" and states["shape"] == "blocked"
    client.post("/inference/belt/learn/stop")
    states, _, steps = look(client)
    assert states["belt"] == "done" and "no seams" in steps["belt"]["detail"] and states["shape"] == "recommended"
    client.delete("/inference/belt/learn")
    assert look(client)[0]["shape"] == "blocked"


def test_after_sorting(client, engine, sandbox):
    settings, records = sandbox.load("settings_manager").get_settings_manager(), sandbox.load("inventory").get_inventory()
    test_from_nothing_to_sorting(client, engine, sandbox)
    item = records.add("3001", 0.4, unsure=True, image=b"x")["item"]
    states, now, steps = look(client)
    assert now == "check" and steps["check"]["detail"] == "1 brick to check" and states["find"] == "optional"
    client.post(f"/inventory/items/{item}/correct", json={"part": "3002"})
    assert look(client)[1] == "sort"
    assert client.post(f"/inventory/items/{item}/reopen").status_code == 200
    first = records.items(unsure=True)[0]
    assert first["part"] == "3001" and records.checked_count() == 0
    assert client.post("/inventory/items/999/reopen").status_code == 404
    for _ in range(20):
        records.correct(records.add("3001", image=b"x")["item"], "3001")
    client.post(f"/inventory/items/{item}/correct", json={"part": "3002"})
    states, now, steps = look(client)
    assert now == "train" and "21 bricks checked" in steps["train"]["detail"]
    settings.set("parts", [*settings.get("parts"), "3008"])
    assert "1 of the chosen parts" in look(client)[2]["train"]["detail"]


def test_what_is_running_comes_first(client, engine, sandbox):
    test_from_nothing_to_sorting(client, engine, sandbox)
    training = sandbox.load("train").state
    training.is_running, training.phase, training.epoch, training.total_epochs = True, "training", 5, 20
    states, now, steps = look(client)
    assert now == "train" and "25%" in steps["train"]["detail"]


def test_without_a_camera(api, client, engine):
    api.camera = type("Broken", (FakeCamera,), {"get_frame": lambda self: (False, None)})()
    states, now, _ = look(client)
    assert now == "camera" and states["background"] == "blocked"


def test_downloads_run_in_the_background(client, sandbox):
    flow = sandbox.load("workflow")
    script = flow.Path(flow.__file__).with_name("fake.py")
    script.write_text("import sys, time\nprint('Downloading: 5%')\ntime.sleep(0.6)\nsys.exit('no space left')")
    flow.DOWNLOADS["photos"] = flow.Download("fake.py")
    assert client.post("/downloads/nothing").status_code == 404
    assert client.post("/downloads/photos").json()["running"]
    assert client.post("/downloads/belt_videos").status_code == 400  # one at a time
    deadline = time.time() + 10
    while flow.DOWNLOADS["photos"].running and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.2)
    status = flow.DOWNLOADS["photos"].status()
    assert status["failed"] and status["message"] == "Did not finish: no space left"
    assert look(client)[2]["photos"]["detail"] == status["message"]


def test_choosing_another_video_reaches_a_running_sorter(api, client, engine, monkeypatch):
    made = []

    class Video(FakeCamera):
        camera_type = "video_file"
        released = False

        def __init__(self, video_file=None, **_):
            self.video_file = video_file
            made.append(self)

        def start(self):
            pass

        def release(self):
            self.released = True

    monkeypatch.setattr(api, "Camera", Video)
    monkeypatch.setattr(api, "camera", None)
    try:
        assert client.post("/settings", json={"camera_type": "video_file", "video_file": "one.mp4"}).status_code == 200
        engine.start(api.get_camera())
        client.post("/settings", json={"camera_type": "video_file", "video_file": "two.mp4"})
        assert engine.state.is_running
        assert engine.camera is api.camera and engine.camera.video_file.endswith("two.mp4")
        assert made[0].released

        client.post("/settings", json={"camera_type": "video_file", "video_file": "two.mp4", "epochs": 12})
        assert engine.camera is made[-1] and len(made) == 2, "saving other settings must leave the camera alone"
    finally:
        engine.stop()
