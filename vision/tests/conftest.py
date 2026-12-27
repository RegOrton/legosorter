"""Shared fixtures. Every test runs a private copy of src/, never the live files."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from validation.pipeline import make_context  # noqa: E402
from validation.sandbox import Sandbox, use_offline_backbone  # noqa: E402


def known_defect(reason, raises=AssertionError):
    """A bug that exists today. When it is fixed the test 'fails' as XPASS: delete the marker then."""
    return pytest.mark.xfail(strict=True, reason=reason, raises=raises)


@pytest.fixture(scope="session", autouse=True)
def offline_backbone():
    undo = use_offline_backbone()
    yield
    undo()


@pytest.fixture
def sandbox(tmp_path):
    with Sandbox(tmp_path / "app") as sb:
        yield sb


@pytest.fixture
def ctx(sandbox, monkeypatch):
    monkeypatch.setenv("LDRAWDIR", "")  # restored afterwards; make_context sets it
    return make_context(sandbox, allow_real_ldview=False)


@pytest.fixture
def engine(sandbox):
    """An engine calibrated on a black belt whose classifier only records its input."""
    e = sandbox.load("inference").InferenceEngine()
    e.detector.calibrate(blank(), save_to_disk=False)
    e.state.is_calibrated = True
    e.inputs, e.more_views = [], []

    def record(image, more_views=(), track_id=None, size_mm=None, colors=(), sightings=None):
        e.inputs.append(image)
        e.more_views.append(list(more_views))

    e._run_classifier = record
    return e


def blank(gray=0, h=480, w=640):
    return np.full((h, w, 3), gray, np.uint8)


def with_boxes(*corners, gray=0, color=(255, 255, 255), size=(100, 60)):
    """A frame with solid rectangles at the given top-left corners."""
    f = blank(gray)
    for x, y in corners:
        f[max(y, 0):max(y + size[1], 0), max(x, 0):max(x + size[0], 0)] = color
    return f


CENTRED = (270, 210)
