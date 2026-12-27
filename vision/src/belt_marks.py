"""
Things that belong to the belt, such as a seam or a loose flap, and must not be counted as bricks.

They come round again with every turn of the belt: at the same height in the picture, in the same size and
with the same look. So the empty belt is watched for one turn, and whatever is found is remembered.
"""

import logging
import os
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SAME_HEIGHT = 0.06  # of the picture's height
SAME_SIZE = 1.6  # factor, for width and height
SAME_LOOK = 0.7  # similarity of the embeddings: 95% of the sightings of one flap are above 0.76
PICTURE = 224


class BeltMarks:
    """The marks known so far."""

    def __init__(self, path, embed):
        """
        Args:
            path: File to keep them in
            embed: Function from a list of BGR pictures to unit-length embeddings
        """
        self.path = Path(path)
        self._embed = embed
        self.learning = False
        self.places = np.zeros((0, 3), np.float32)  # centre from the top, width, height; all as shares of the picture's height
        self.pictures = np.zeros((0, PICTURE, PICTURE, 3), np.uint8)
        self._looks = None
        if self.path.exists():
            try:
                with np.load(str(self.path)) as saved:
                    self.places, self.pictures = saved["places"], saved["pictures"]
            except Exception as e:
                logger.error(f"Could not read the belt marks: {e}")

    def __len__(self):
        return len(self.places)

    def model_changed(self):
        self._looks = None

    def add(self, box, picture, frame_height):
        """Remember one. `box` is where it was, `picture` a square crop of it."""
        if self.matches(box, picture, frame_height):
            return
        small = cv2.resize(picture, (PICTURE, PICTURE), interpolation=cv2.INTER_AREA)
        self.places = np.vstack([self.places, self._place(box, frame_height)[None]]).astype(np.float32)
        self.pictures = np.concatenate([self.pictures, small[None]])
        self._looks = None
        self._save()

    def matches(self, box, picture, frame_height):
        """Whether this is one of the marks."""
        if not len(self):
            return False
        place = self._place(box, frame_height)
        near = np.abs(self.places[:, 0] - place[0]) < SAME_HEIGHT
        near &= (np.abs(np.log(self.places[:, 1:] / place[1:])) < np.log(SAME_SIZE)).all(axis=1)
        if not near.any():
            return False
        if self._looks is None:
            self._looks = np.concatenate([self._embed([p]) for p in self.pictures])
        return bool((self._looks[near] @ self._embed([picture])[0]).max() > SAME_LOOK)

    def clear(self):
        self.places, self.pictures, self._looks = self.places[:0], self.pictures[:0], None
        self.path.unlink(missing_ok=True)

    @staticmethod
    def _place(box, frame_height):
        return np.array([box["y"] + box["height"] / 2, max(box["width"], 1), max(box["height"], 1)], float) / frame_height

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = self.path.with_suffix(".part.npz")
        np.savez_compressed(str(unfinished), places=self.places, pictures=self.pictures)
        os.replace(unfinished, self.path)
