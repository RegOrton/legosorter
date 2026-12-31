import cv2
import numpy as np
import pytest


@pytest.fixture
def labels(sandbox):
    return sandbox.load("box_labels")


@pytest.mark.parametrize("box", [1, 4, 30, 1999, 305678, 999999])
def test_a_reader_made_by_others_reads_the_labels(labels, box):
    stripes = np.array([255 * (bar == "0") for bar in "0" * 11 + labels.bars(labels.code_of(box)) + "0" * 11], np.uint8)
    picture = cv2.copyMakeBorder(np.tile(np.repeat(stripes, 4), (120, 1)), 40, 40, 0, 0, cv2.BORDER_CONSTANT, value=255)
    picture = cv2.GaussianBlur(picture, (5, 5), 0)  # as a camera would see it
    assert cv2.barcode.BarcodeDetector().detectAndDecode(picture)[0] == labels.code_of(box)
    assert labels.box_of(labels.code_of(box) + "\n") == box


@pytest.mark.parametrize("code", ["", "4", "20000043", "5702016", "96385074", "20000004", "2000004\u0665", "4006381333931"])
def test_other_codes_are_not_boxes(labels, code):
    assert labels.box_of(code) is None


def test_boxes_have_a_number_that_fits(labels):
    for box in (0, 1000000):
        with pytest.raises(ValueError):
            labels.code_of(box)
