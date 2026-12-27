"""Does the HTTP API drive training and inference correctly?"""
import io

import numpy as np
import pytest
import torch
from conftest import CENTRED, blank, with_boxes
from fastapi.testclient import TestClient


class FakeCamera:
    camera_type = "usb"
    last_frame = None

    def __init__(self, frame):
        self.frame = frame

    def get_frame(self):
        return True, self.frame

    def release(self):
        pass


@pytest.fixture
def api(sandbox):
    module = sandbox.load("main_api")
    module.camera = FakeCamera(blank())
    yield module
    engine = sandbox.load("inference").inference_engine
    if engine:
        engine.stop()


@pytest.fixture
def client(api):
    return TestClient(api.app, raise_server_exceptions=False)


@pytest.mark.parametrize("path", ["/", "/health", "/train/status", "/inference/status", "/settings",
                                  "/inference/calibration_status", "/video/list", "/camera/resolution"])
def test_read_endpoints(client, path):
    assert client.get(path).status_code == 200


def test_history_shows_the_latest_bricks(sandbox, client):
    assert client.get("/inference/history").json() == {"history": []}
    engine = sandbox.load("inference").get_inference_engine()
    for _ in range(35):
        engine._run_classifier(with_boxes(CENTRED))
    history = client.get("/inference/history").json()["history"]
    assert len(history) == 30 and history[0]["part_id"] == "Unknown" and history[0]["thumbnail"]


def test_start_calibrate_classify_stop(sandbox, api, client):
    assert client.post("/inference/classify_now").status_code == 400  # not running yet
    assert client.post("/inference/start?mode=manual").status_code == 200
    assert client.post("/inference/start?mode=manual").status_code == 400
    assert client.post("/inference/calibrate").json()["is_calibrated"] is True
    api.camera.frame = with_boxes(CENTRED)
    assert client.post("/inference/classify_now").status_code == 200
    engine = sandbox.load("inference").inference_engine
    for _ in range(200):
        if engine.state.predictions:
            break
        engine.stop_event.wait(0.05)
    status = client.get("/inference/status").json()
    assert status["center_detected"] and status["current_prediction"]["class_name"] == "Unknown"
    assert client.post("/inference/stop").status_code == 200


def test_engine_uses_a_newly_trained_model(sandbox, client):
    client.get("/inference/status")  # the dashboard polls this, which creates the engine
    new = sandbox.load("model").LegoEmbeddingNet().state_dict()
    torch.save(new, sandbox.checkpoint)
    client.post("/inference/start?mode=manual")
    client.get("/inference/status")
    live = sandbox.load("inference").get_inference_engine().model.state_dict()
    key = "backbone.classifier.3.weight"
    assert torch.equal(live[key].cpu(), new[key])


@pytest.mark.parametrize("bad", [{"dataset": "x"}, {"camera_type": "x"}, {"epochs": 0}, {"batch_size": 65},
                                 {"video_playback_speed": 0}, {"parts": "3001"}, {"parts": ["3001"]},
                                 {"parts": ["3001", "../x"]}])
def test_bad_settings_are_rejected(client, bad):
    assert client.post("/settings", json=bad).status_code == 400


def test_settings_are_saved(sandbox, client):
    assert client.post("/settings", json={"epochs": 7}).status_code == 200
    fresh = sandbox.load("settings_manager").SettingsManager()
    assert fresh.get("epochs") == 7


def test_belt_region_can_be_set_and_is_checked(sandbox, client):
    assert client.post("/inference/detector/params?belt_region=0,0.1,1,0.9").status_code == 200
    assert sandbox.load("inference").get_inference_engine().detector.belt_region == (0, 0.1, 1, 0.9)
    assert client.get("/settings").json()["detector"]["belt_region"] == [0, 0.1, 1, 0.9]
    for bad in ("0,1", "a,b,c,d", "0.5,0,0.4,1", "0,0,1,2"):
        assert client.post(f"/inference/detector/params?belt_region={bad}").status_code == 400


def test_reset_restores_detector_settings(client):
    before = client.get("/settings").json()["detector"]["diff_threshold"]
    client.post(f"/inference/detector/params?diff_threshold={before + 40}")
    client.post("/settings/reset")
    assert client.get("/settings").json()["detector"]["diff_threshold"] == before


def test_video_upload_checks_type_and_can_be_deleted(client):
    def upload(name):
        return client.post("/video/upload", files={"file": (name, io.BytesIO(b"x"))}).status_code

    assert upload("clip.txt") == 400 and upload("clip.mp4") == 200
    assert [v["filename"] for v in client.get("/video/list").json()["videos"]] == ["clip.mp4"]
    assert client.delete("/video/clip.mp4").status_code == 200


def test_frame_endpoint_returns_a_jpeg(api, client):
    api.camera.frame = np.full((48, 64, 3), 90, np.uint8)
    r = client.get("/video/frame")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"


def test_training_uses_the_parts_from_settings(sandbox, client):
    client.post("/settings", json={"parts": ["3001", "3003"]})
    seen, manager = {}, sandbox.load("train").training_manager
    manager.start_training = lambda **k: seen.update(k) or (True, "ok")
    assert client.post("/train/start?epochs=2").status_code == 200
    assert seen["parts"] == ["3001", "3003"] and seen["dataset_type"] == "ldview"
    assert client.post("/train/start?dataset=nonsense").status_code == 400


def test_training_reports_missing_data_through_the_api(sandbox, client):
    assert client.post("/train/start?epochs=1&dataset=ldraw").status_code == 200
    sandbox.load("train").training_manager.thread.join(60)
    assert any("ERROR" in m for m in client.get("/train/status").json()["logs"])
