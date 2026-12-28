"""Preparing downloaded photos: labels must be right and train/test must not overlap."""
import zipfile

import cv2
import numpy as np
import pytest

from validation.__main__ import parse
from validation.photos import load_crops


@pytest.fixture
def tool(sandbox):
    return sandbox.load("get_real_photos")


@pytest.fixture
def pad_square(sandbox):
    return sandbox.load("training_data").pad_square


def test_split_keeps_a_burst_together(tool):
    names = [f"p/a_D3_16206393{i:02d}000.jpg" for i in range(10)]
    burst = [f"p/b_D3_16206393070{i:02d}.jpg" for i in (10, 20, 30)]  # right after photo 07
    train, test = tool.split_by_time(names + burst)
    assert not set(train) & set(test) and len(train) + len(test) == 13
    assert tool.taken_at(test[0]) - tool.taken_at(train[-1]) >= 1000


def test_thin_spreads_over_the_session(tool):
    assert tool.thin(list(range(100)), 3) == [0, 49, 99] and tool.thin([1, 2], 5) == [1, 2]


def test_extract_maps_merged_folders_to_the_first_part(tool, pad_square, tmp_path):
    ok, jpg = cv2.imencode(".jpg", np.full((700, 350, 3), 120, np.uint8))
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for i in range(10):
            z.writestr(f"Bricks/3003_6223/x_D3_16206393{i:02d}000.jpg", jpg.tobytes())
    counts = tool.extract(tmp_path / "a.zip", tmp_path / "out", ["3003", "3001"])
    assert counts == {"3003": {"train": 7, "test": 3}, "3001": {"train": 0, "test": 0}}
    images, labels = load_crops(tmp_path / "out" / "test", ["3003"], pad_square)
    assert labels == ["3003"] * 3 and images[0].shape == (224, 224, 3)
    with pytest.raises(ValueError, match="3001"):
        load_crops(tmp_path / "out" / "test", ["3001", "3003"], pad_square)


def test_padding_does_not_stretch(pad_square):
    image = np.full((100, 50, 3), 200, np.uint8)
    image[40:60, 15:35] = 0  # a 20 px square
    out = pad_square(image)
    dark = np.argwhere(out[..., 0] < 100)
    assert np.ptp(dark[:, 0]) == pytest.approx(np.ptp(dark[:, 1]), abs=2) and out[0, 0, 0] == 200


def test_scoring_on_the_training_photos_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        parse(["training", "--ldraw-dir", str(tmp_path), "--crops", str(tmp_path), "--train-photos", str(tmp_path)])


def test_folders_are_matched_to_the_parts_wanted(tool):
    parts = ["3003", "3068b", "95820", "3040b", "60475b"]
    assert [tool.folder_part(f, parts) for f in ("3003_6223", "3068", "30237b", "3040b", "60475b", "3001")] == [
        "3003", "3068b", "95820", "3040b", "60475b", None]
