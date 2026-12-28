"""
A second camera, which looks at the same stretch of belt from the side.

From straight above, a tile and a cheese slope, or a 2x4 brick on its side and a 1x4 brick, look nearly the same.
A camera at about 45 degrees shows how tall they are. The main camera still finds, follows and counts the bricks. For
each one, this looks up where the second camera sees it, and hands its pictures and outlines to the classifier.
"""

import logging
import threading
import time

import cv2
import numpy as np

from brick_geometry import CameraPose
from brick_size import find_outline
from brick_tracker import crop_brick, crop_window

logger = logging.getLogger(__name__)

NEAR = 15.0  # mm; bricks further from where the main camera sees one are not that one
HEIGHT = 5.0  # mm above the belt; a typical height of the middle of a brick
OLD = 0.5  # seconds; an older picture shows the bricks elsewhere
FITS = 6.0  # mm; typical error of the places at calibration above which something is wrong


class Link:
    """How places on the belt as the main camera measures them become places as the second one measures them."""

    def __init__(self, turn=0.0, shift=(0.0, 0.0)):
        """
        Args:
            turn: Angle in radians from the main camera's directions on the belt to those of the second
            shift: Where the middle of the main camera's picture is for the second camera, in mm
        """
        self.turn = turn
        self.shift = np.array(shift, float)

    def __call__(self, place):
        cos, sin = np.cos(self.turn), np.sin(self.turn)
        x, y = np.asarray(place, float).T
        return np.stack([cos * x - sin * y, sin * x + cos * y], axis=-1) + self.shift

    @classmethod
    def fit(cls, main, side):
        """
        The link that fits places (n, 2) seen by both cameras at the same moments.

        Returns:
            Tuple of (Link, typical error in mm)
        """
        main, side = np.asarray(main, float), np.asarray(side, float)
        a, b = main - main.mean(axis=0), side - side.mean(axis=0)
        turn = float(np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()))
        link = cls(turn)
        link.shift = side.mean(axis=0) - link(main.mean(axis=0))
        return link, float(np.median(np.linalg.norm(link(main) - side, axis=1)))


class SideCamera:
    def __init__(self, camera, detector, pose=None, link=None):
        """
        Args:
            camera: Camera, already started
            detector: BackgroundDiffDetector of its own
            pose: CameraPose of the second camera, or None before calibration
            link: Link from the main camera, or None before calibration
        """
        self.camera = camera
        self.detector = detector
        self.pose, self.link = pose, link
        self.error = None
        self._newest = None  # (time, picture)
        self._stop = threading.Event()
        self._in_step = getattr(camera, "camera_type", None) == "video_file"  # one picture for each of the main camera's
        self._thread = None
        if not self._in_step:
            self._thread = threading.Thread(target=self._watch, daemon=True)
            self._thread.start()

    @property
    def ready(self):
        """Whether it helps to classify."""
        return self.pose is not None and self.link is not None and self.detector.is_calibrated

    @property
    def shape(self):
        """Shape of its pictures, or None before calibration."""
        return self.detector.bg_frame.shape if self.detector.is_calibrated else None

    def _watch(self):
        """Always keep the newest picture, so that the engine never waits for this camera."""
        while not self._stop.is_set():
            try:
                ok, frame = self.camera.get_frame()
            except Exception as e:
                ok, frame, self.error = False, None, f"Second camera: {e}"
            if ok and frame is not None:
                self._newest, self.error = (time.monotonic(), frame), None
            else:
                self.error = self.error or "Second camera: no picture"
                self._stop.wait(1.0)

    def next_frame(self):
        """The picture that belongs to the main camera's current one, or None. Call once for each of those."""
        if self._in_step:
            ok, frame = self.camera.get_frame()
            self._newest = (time.monotonic(), frame) if ok else None
        return self.frame()

    def frame(self):
        """The newest picture, or None if there is no recent one."""
        newest = self._newest
        return newest[1] if newest and (self._in_step or time.monotonic() - newest[0] < OLD) else None

    def calibrate(self, tries=10):
        """Learn the empty belt. Returns whether it worked."""
        if self._in_step:
            frame = self.camera.empty_belt()
        else:
            for _ in range(tries):
                frame = self.frame()
                if frame is not None:
                    break
                time.sleep(0.2)
        return frame is not None and self.detector.calibrate(frame)

    def restart(self):
        """Start a video file over."""
        if self._in_step:
            self.camera.restart_video()

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.camera.release()

    def observe(self, tracks, main_view, pairing=False):
        """
        Add what this camera sees now to the `side` of each track. Call once for each picture of the main camera.

        Args:
            tracks: The main camera's tracks
            main_view: Result of `CameraPose.at` for the main camera
            pairing: While calibrating, where the cameras are is not known yet, so the only brick in view is taken
        """
        frame = self.next_frame()
        if frame is None or not self.detector.is_calibrated or self.detector.bg_frame.shape != frame.shape:
            return
        wanted = [t for t in tracks if not t.classified_before and not t.missed and t.first_view is not None]
        if not wanted or not (pairing or self.ready and main_view):
            return
        height, width = frame.shape[:2]
        boxes = [b for b in self.detector.detect(frame)[0] if b["x"] > 2 and b["y"] > 2 and
                 b["x"] + b["width"] < width - 2 and b["y"] + b["height"] < height - 2]
        if pairing:
            if len(tracks) == 1 and len(boxes) == 1:
                self._add(wanted[0], frame, boxes[0])
            return
        if not boxes:
            return
        view = self.pose.at(frame.shape)
        expected = np.array([self.link(main_view.on_belt(t.center, HEIGHT)) for t in tracks if not t.missed])
        places = np.array([view.on_belt((b["center_x"], b["center_y"]), HEIGHT) for b in boxes])
        distance = np.linalg.norm(expected[:, None] - places[None], axis=2)
        for i, track in enumerate(t for t in tracks if not t.missed):
            j = int(distance[i].argmin())
            # Each must be the other's nearest, or the side view of a neighbour could be taken
            if track in wanted and distance[i, j] < NEAR and int(distance[:, j].argmin()) == i:
                self._add(track, frame, boxes[j])

    @staticmethod
    def _add(track, frame, box):
        found = find_outline(frame, box)
        if not found:
            return
        tight = found[1]
        center = (tight["x"] + tight["width"] / 2, tight["y"] + tight["height"] / 2)
        crop, outline = crop_brick(frame, tight), cv2.convexHull(np.concatenate(tight["shape"]).astype(np.int32)).reshape(-1, 2)
        track.side.add(center, crop)
        track.side.outlines.append(outline)
        track.side.looks.append((crop, crop_window(tight), outline))
        track.pairs.append((tuple(track.center), (box["center_x"], box["center_y"])))

    def sightings(self, track):
        """What this camera saw of a brick, as `brick_geometry.mismatch` needs it: (sightings, view, turn), or None."""
        from brick_geometry import sightings

        if not self.ready or not track.side.outlines:
            return None
        view = self.pose.at(self.shape)
        seen = sightings(track.side.outlines, self.detector.belt_box(self.shape[1], self.shape[0]), view)
        return (seen, view, self.link.turn) if seen else None

    def use(self, pose, link):
        self.pose, self.link = pose, link

    def saved(self):
        """What to keep in the settings, see `load`."""
        if not self.pose or not self.link:
            return None
        return [self.pose.frame_width_mm, self.pose.elevation, self.pose.field_of_view,
                round(float(np.degrees(self.link.turn)), 2), *(round(float(v), 1) for v in self.link.shift)]

    @staticmethod
    def load(saved):
        """(CameraPose, Link) from the settings, or (None, None)."""
        if not saved:
            return None, None
        return CameraPose(*saved[:3]), Link(np.radians(saved[3]), saved[4:6])
