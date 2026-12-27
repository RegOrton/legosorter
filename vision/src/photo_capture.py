"""
Collect labelled photos of bricks on your own belt.

While a capture runs, every brick that passes the camera is saved under one part number
instead of being classified. The pictures are cropped exactly as the live engine crops them:

    data/belt_photos/<train or test>/<part>/<brick>_<picture>.jpg

All pictures of one pass go to the same split, so training and test never share a pass.
"""

import base64
import logging
import re
import threading
import time

import cv2
import numpy as np

from training_data import PART_ID, base_dir

logger = logging.getLogger(__name__)

SPLITS = ("train", "test")
TEST_EVERY = 4  # one pass in this many is kept for testing
MAX_PICTURES = 8  # per pass
MIN_STEP = 0.1  # distance between two pictures, as a fraction of the frame width
BRICK_NAME = re.compile(r"^\d{8}-\d{6}-\d{3}$")


def folder(split, part):
    if split not in SPLITS or not PART_ID.match(part):
        raise ValueError("Unknown split or part number")
    return base_dir("data") / "belt_photos" / split / part


def count_photos():
    """{part: {'train': {'bricks', 'pictures'}, 'test': {...}}} for everything saved so far."""
    counts = {}
    for split in SPLITS:
        for path in (base_dir("data") / "belt_photos" / split).glob("*/*.jpg"):
            entry = counts.setdefault(path.parent.name, {s: {"bricks": set(), "pictures": 0} for s in SPLITS})[split]
            entry["bricks"].add(path.stem.rsplit("_", 1)[0])
            entry["pictures"] += 1
    return {part: {s: {"bricks": len(e["bricks"]), "pictures": e["pictures"]} for s, e in by_split.items()}
            for part, by_split in sorted(counts.items())}


def recent_bricks(part, limit=12):
    """The newest passes of a part, each with one picture as base64 JPEG."""
    bricks = {}
    for split in SPLITS:
        for path in sorted(folder(split, part).glob("*.jpg")):
            bricks.setdefault((path.stem.rsplit("_", 1)[0], split), []).append(path)
    newest = sorted(bricks.items(), reverse=True)[:limit]
    return [{"brick": brick, "split": split, "pictures": len(paths),
             "image": base64.b64encode(paths[len(paths) // 2].read_bytes()).decode()}
            for (brick, split), paths in newest]


def delete_brick(split, part, brick):
    """Delete all pictures of one pass. Returns how many there were."""
    if not BRICK_NAME.match(brick):
        raise ValueError("Unknown brick")
    paths = list(folder(split, part).glob(f"{brick}_*.jpg"))
    for path in paths:
        path.unlink()
    return len(paths)


class PhotoCapture:
    """One capture run. `observe` is called for every frame by the inference thread."""

    def __init__(self, part, test_only=False):
        """
        Args:
            part: Part number of all bricks shown during this run
            test_only: Keep every pass for testing. Use bricks that were never used for training
        """
        folder("train", part)  # checks the part number
        self.part = part
        self.test_only = test_only
        self.saved = 0
        self.skipped = 0
        self._started = time.strftime("%Y%m%d-%H%M%S")
        self._pictures = {}  # track id: [(centre, crop)]
        self._tracks = {}
        self._lock = threading.Lock()
        self._finished = False

    def observe(self, tracker, frame_width):
        with self._lock:
            if self._finished:
                return
            for track in tracker.tracks:
                self._tracks[track.id] = track
                if track.missed or track.last_view is None:
                    continue
                centre, crop = track.last_view
                taken = self._pictures.setdefault(track.id, [])
                if not taken or (len(taken) < MAX_PICTURES and
                                 np.linalg.norm(centre - taken[-1][0]) >= MIN_STEP * frame_width):
                    taken.append((centre, crop))
            present = {t.id for t in tracker.tracks}
            for track_id in [i for i in self._tracks if i not in present]:
                self._save(track_id)

    def finish(self):
        """Save the bricks still in view and stop listening."""
        with self._lock:
            for track_id in list(self._tracks):
                self._save(track_id)
            self._finished = True

    def _save(self, track_id):
        track, taken = self._tracks.pop(track_id), self._pictures.pop(track_id, [])
        # `classified` means the engine would have counted this as a brick, not as flicker
        if not track.classified or track.is_belt:
            return
        if not taken or track.brick_count() > 1:
            self.skipped += 1  # never fully visible, or several bricks in one picture
            return
        number = self.saved
        split = "test" if self.test_only or number % TEST_EVERY == TEST_EVERY - 1 else "train"
        target = folder(split, self.part)
        target.mkdir(parents=True, exist_ok=True)
        for i, (_, crop) in enumerate(taken):
            cv2.imwrite(str(target / f"{self._started}-{number:03d}_{i}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.saved += 1
        logger.info(f"Saved {len(taken)} pictures of {self.part} ({split})")
