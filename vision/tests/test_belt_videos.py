"""Pictures from belt videos: every single brick is saved once, under the right part."""
import cv2
import numpy as np
import pytest


@pytest.fixture
def tool(sandbox):
    return sandbox.load("get_belt_videos")


@pytest.fixture
def video(tool, tmp_path):
    """Three bricks passing one after the other, at about 1.6, 4.3 and 6.9 seconds."""
    path = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, tool.SIZE)
    for i in range(240):
        frame = np.full((720, 1280, 3), 200, np.uint8)
        x = 1280 - (i % 80) * 18
        cv2.rectangle(frame, (x, 300), (x + 160, 380), [(40, 40, 200), (200, 60, 40), (40, 160, 40)][i // 80], -1)
        out.write(frame)
    out.release()
    return path


def test_each_brick_gives_a_few_pictures(tool, video):
    bricks = tool.brick_pictures(video)
    assert len(bricks) == 3 and all(2 <= len(b) <= tool.PICTURES for b in bricks)
    main = [int(b[0][b[0].shape[0] // 2, b[0].shape[1] // 2].argmax()) for b in bricks]
    assert main == [2, 0, 1]  # red, blue, green (BGR)


def test_the_moments_on_the_list_are_left_out(tool, video):
    all_of_them = tool.brick_pictures(video)
    kept = [len(tool.brick_pictures(video, [t])) for t in np.arange(1, 3, 0.5)]
    assert len(all_of_them) == 3 and set(kept) == {2, 3}


def test_pictures_reach_training_under_the_right_part(tool, video, tmp_path, monkeypatch, sandbox):
    data = sandbox.load("training_data")
    monkeypatch.setitem(tool.VIDEOS, "Bricks_wide-01", ("3003", []))
    out = data.base_dir("data") / "belt_videos"
    assert tool.save_video(video, "Bricks_wide-01", out) == ("3003", 3)
    photos = data.load_photos("train", ["3003", "3001"], "belt_videos")
    assert list(photos) == ["3003"] and len(photos["3003"]) >= 6


def test_skipping(tool):
    skip = [5.0, (20, 30)]
    assert [tool.left_out(t, skip) for t in (4.8, 5.4, 19.9, 25, 31)] == [True, False, False, True, False]


def test_every_video_has_a_page(tool):
    assert {name.rsplit("-", 1)[0] for name in tool.VIDEOS} == set(tool.PAGES)
