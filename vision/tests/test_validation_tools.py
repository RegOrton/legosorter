"""Tests of the test system: a wrong ruler is worse than none."""
import json
import shutil

import cv2
import numpy as np
import pytest

from validation import metrics, report
from validation.__main__ import parse
from validation.photos import load_photos, pairs
from validation.pipeline import color_rgb, make_context
from validation.render import FRAME_W, Belt, Camera, square_crop
from validation.sandbox import SRC, Sandbox


def test_retrieval_report_matches_hand_worked_answer():
    names, protos = ["a", "b", "c"], np.eye(3)
    queries = [[1, 0, 0], [0.9, 1, 0], [0, 1, 0], [0, 0, 1]]
    r = metrics.retrieval_report(queries, ["a", "a", "b", "c"], names, protos)
    assert r["top1"] == 0.75 and r["top3"] == 1.0
    assert r["per_part_recall"] == {"a": 0.5, "b": 1.0, "c": 1.0} and r["worst_part_recall"] == 0.5
    assert r["confusions"] == [{"actual": "a", "predicted": "b", "count": 1}]


def test_random_embeddings_score_near_chance():
    rng = np.random.default_rng(0)
    names, protos = metrics.prototypes(rng.normal(size=(80, 32)), [str(i % 8) for i in range(80)])
    r = metrics.retrieval_report(rng.normal(size=(800, 32)), [str(i % 8) for i in range(800)], names, protos)
    assert 0.07 < r["top1"] < 0.18


def test_event_report_counts_each_outcome():
    events = [
        {"truth": "a", "predictions": [("a", 0.9)]},
        {"truth": "a", "predictions": [("a", 0.9), ("a", 0.9)]},  # counted twice
        {"truth": "b", "predictions": []},  # missed
        {"truth": "b", "predictions": [("a", 0.5)]},  # wrong but unsure
        {"truth": None, "predictions": [("a", 0.95)]},  # unknown part accepted
        {"truth": None, "predictions": [("a", 0.2)]},
    ]
    r = metrics.event_report(events, 0.8)
    assert (r["classified"], r["counted_once"], r["double_counted"]) == (0.75, 0.5, 0.25)
    assert (r["accuracy"], r["accepted"], r["accuracy_when_accepted"]) == (0.5, 0.5, 1.0)
    assert r["unknown_accepted"] == 0.5


def test_wilson_interval():
    lo, hi = metrics.wilson(95, 100)
    assert lo == pytest.approx(0.888, abs=0.001) and hi == pytest.approx(0.978, abs=0.001)


def test_gates_fail_on_missing_values_and_respect_direction():
    gates = {"s": {"up": {"min": 0.9}, "down": {"max": 5}, "absent": {"min": 0}, "unmeasured": {"min": 1}}}
    rows = {r["check"]: r["passed"] for r in report.apply_gates(
        "s", {"up": 0.9, "down": 6, "unmeasured": None}, gates)}
    assert rows == {"up": True, "down": False, "absent": False, "unmeasured": None}


def test_report_files(tmp_path):
    rows = report.apply_gates("s", {"x": 0.1}, {"s": {"x": {"min": 1, "meaning": "<b>", "source": "ours"}}})
    data = report.write_report(tmp_path, {"title": "t", "evidence": "e", "notes": [], "sections": [
        {"name": "S", "gates": rows, "result": {"x": np.float64(0.1)}}]})
    assert data["passed"] is False
    assert json.loads((tmp_path / "report.json").read_text())["passed"] is False
    page = (tmp_path / "report.html").read_text()
    assert "FAIL" in page and "&lt;b&gt;" in page


@pytest.mark.parametrize("args", [["inference"], ["all", "--train-photos", "/tmp"], ["all", "--parts", "3001"],
                                  ["all", "--photos", "/no/such/place"]])
def test_command_line_rejects_bad_combinations(args):
    with pytest.raises(SystemExit) as e:
        parse(args)
    assert e.value.code == 2


def test_sandbox_never_points_at_live_files(tmp_path):
    before = {p.name: p.read_bytes() for p in SRC.glob("*.py")}
    with Sandbox(tmp_path / "box") as sb:
        for path in sb.src.glob("*.py"):
            assert '"/app/' not in path.read_text() and "'/app/" not in path.read_text(), path.name
        sb.load("settings_manager").get_settings_manager().set("epochs", 3)
        assert (sb.output / "settings.json").exists()
    assert before == {p.name: p.read_bytes() for p in SRC.glob("*.py")}


def test_reference_renderer_shows_the_top_and_real_size(ctx):
    r = ctx.renderer
    big = r.render("syn-brick-2x4.dat", (255, 0, 0), 90, 0, scale=1)
    small = r.render("syn-brick-1x1.dat", (255, 0, 0), 90, 0, scale=1)
    assert big.shape[1] == pytest.approx(80, abs=2) and big.shape[0] == pytest.approx(40, abs=2)
    assert small.shape[1] == pytest.approx(20, abs=2)
    # Studs make the top uneven in brightness; a tile's top is flat.
    tile = r.render("syn-tile-2x4.dat", (255, 0, 0), 60, 0, scale=2)
    brick = r.render("syn-brick-2x4.dat", (255, 0, 0), 60, 0, scale=2)
    assert len(np.unique(brick[20:50, 20:-20, 2])) > len(np.unique(tile[20:50, 20:-20, 2]))
    assert brick[..., 0].max() == 0 and brick[..., 2].max() > 100  # BGR, so red is last


def test_camera_sees_a_brick_from_two_sides():
    cam = Camera(elevation=50)
    el, az = zip(*(cam.view(x, 0) for x in (160, FRAME_W / 2, 480)))
    assert az[1] == 0 and az[0] == pytest.approx(-az[2]) and az[0] - az[2] > 40
    assert el[1] == pytest.approx(50) and el[0] < 50


def test_square_crop_fills_the_frame_even_at_the_edge():
    f = np.zeros((480, 640, 3), np.uint8)
    f[0:40, 0:80] = 255
    crop = square_crop(f, 0, 0, 80, 40)
    assert crop.shape == (224, 224, 3)
    f[:] = 0
    f[200:240, 300:380] = 255
    assert (square_crop(f, 300, 200, 80, 40)[112, :, 0] > 127).mean() == pytest.approx(0.85, abs=0.03)


def test_photos_are_loaded_and_paired(tmp_path):
    img = np.zeros((48, 64, 3), np.uint8)
    (tmp_path / "3001").mkdir()
    for name in ("background", "3001/solo", "3001/x_a", "3001/x_b", "3001/y_a"):
        cv2.imwrite(str(tmp_path / f"{name}.jpg"), img)
    _, shots = load_photos(tmp_path)
    assert len(shots) == 4 and [p for p, *_ in pairs(shots)] == ["3001"]
    cv2.imwrite(str(tmp_path / "3001" / "odd.jpg"), img[:20])
    with pytest.raises(ValueError, match="odd.jpg"):
        load_photos(tmp_path)


def test_colors():
    assert color_rgb(4) == (0xB4, 0, 0)


@pytest.mark.skipif(shutil.which("ldview") is None, reason="LDView is not installed")
def test_stand_in_matches_real_ldview(sandbox, monkeypatch):
    monkeypatch.setenv("LDRAWDIR", "")
    ctx = make_context(sandbox)
    module = sandbox.load("ldview_renderer")
    r = module.LDViewRenderer(ldraw_dir=str(ctx.library))
    from validation.ldview import FakeLDView
    dat = str(ctx.library / "parts" / "syn-slope-2x2.dat")
    for lat, lon in ((30, 20), (30, 110), (60, 45), (-30, 20)):
        monkeypatch.undo()
        real = r.render(dat, lat, lon)[..., 3] > 127
        monkeypatch.setattr(module, "subprocess", FakeLDView(ctx.renderer))
        fake = r.render(dat, lat, lon)[..., 3] > 127
        assert (real & fake).sum() / (real | fake).sum() > 0.93, (lat, lon)


def test_belt_noise_is_below_the_detection_threshold(sandbox):
    belt = Belt()
    d = sandbox.load("background_diff_detector").BackgroundDiffDetector()
    d.calibrate(belt.frame(), save_to_disk=False)
    assert all(d.detect(belt.frame())[0] == [] for _ in range(10))
