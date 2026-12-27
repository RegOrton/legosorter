"""
Follow each brick across the camera's view, so it is classified exactly once.

Works on a belt that keeps moving and on one that stops. For every brick it keeps
two pictures taken far apart on the belt: the camera sees a different side each time.
"""

import cv2
import numpy as np

from brick_size import find_outline, rectangle


def crop_brick(frame, box, fill=0.85):
    """Square crop centred on a brick, whose long side covers `fill` of the crop."""
    x, y, w, h = box['x'], box['y'], box['width'], box['height']
    side = max(int(round(max(w, h) / fill)), 8)
    x0 = int(round(x + w / 2 - side / 2))
    y0 = int(round(y + h / 2 - side / 2))
    fh, fw = frame.shape[:2]
    left, top = max(-x0, 0), max(-y0, 0)
    right, bottom = max(x0 + side - fw, 0), max(y0 + side - fh, 0)
    crop = frame[max(y0, 0):y0 + side, max(x0, 0):x0 + side]
    if left or top or right or bottom:
        crop = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return crop.copy()


class Views:
    """What was seen of one brick."""

    def __init__(self, track_id):
        self.id = track_id
        self.first_view = None  # (center, crop)
        self.last_view = None
        self.sizes = []  # ((long side, short side) in pixels, (x, y) where it was), one per frame
        self.colors = []  # Lab colour in each frame in which it could be measured
        self.cut_off_view = None  # (area, crop, colour); only used if the brick is never fully visible

    def add(self, center, crop, size=None, color=None):
        """Add a frame in which the brick is fully visible."""
        view = (np.array(center, float), crop)
        if self.first_view is None:
            self.first_view = view
        self.last_view = view
        if size is not None:
            self.sizes.append((size, tuple(center)))
        if color is not None:
            self.colors.append(color)

    def separation(self):
        """How far apart the two views were taken, in pixels."""
        if self.first_view is None:
            return 0.0
        return float(np.linalg.norm(self.last_view[0] - self.first_view[0]))

    def best_colors(self):
        """Colours from the frames that show all of it, or else from the one that shows most."""
        if self.first_view is None and self.cut_off_view and self.cut_off_view[2] is not None:
            return [self.cut_off_view[2]]
        return self.colors

    def views(self, min_separation):
        """The best pictures of this brick: two if they were taken far enough apart, else one."""
        if self.first_view is None:
            return [self.cut_off_view[1]] if self.cut_off_view else []
        if self.separation() >= min_separation:
            return [self.first_view[1], self.last_view[1]]
        return [self.last_view[1]]


class Track(Views):
    """One brick, or several that touch each other, from entering the view to leaving it."""

    def __init__(self, track_id, box, velocity):
        super().__init__(track_id)
        self.box = box
        self.center = np.array([box['center_x'], box['center_y']], float)
        self.origin = self.center
        self.velocity = np.array(velocity, float)
        self.hits = 1
        self.missed = 0
        self.still_frames = 1
        self.still_since = self.center  # where it was when it last moved
        self.classified = False
        self.clean_frames = 0  # frames in which it was fully visible
        self.splits = {}  # number of bricks: [one list of (center, crop, size, colour) per frame]

    def predicted(self):
        return self.center + self.velocity * (self.missed + 1)

    def brick_count(self):
        """How many bricks this is. More than one only if most frames say so."""
        if 2 * sum(len(frames) for frames in self.splits.values()) <= self.clean_frames:
            return 1
        return max(self.splits, key=lambda n: len(self.splits[n]))

    def bricks(self):
        """What was seen of each brick: a list of Views, with only this track if it is a single brick."""
        count = self.brick_count()
        if count == 1:
            return [self]
        bricks, places = [Views(self.id) for _ in range(count)], None
        for parts in self.splits[count]:
            centers = np.array([p[0] for p in parts], float)
            offsets = centers - centers.mean(axis=0)
            if places is None:
                places = offsets
            # Bricks that touch travel together, so each keeps its place in the group
            distance = np.linalg.norm(offsets[:, None] - places[None], axis=2)
            for _ in range(count):
                part, brick = np.unravel_index(distance.argmin(), distance.shape)
                bricks[brick].add(*parts[part])
                distance[part], distance[:, brick] = np.inf, np.inf
        return bricks


class BrickTracker:
    """Matches detections between frames and says when a brick is ready to classify."""

    def __init__(self, min_hits=3, max_missed=8, max_jump=0.2, view_separation=0.35,
                 still_frames=8, still_tolerance=5, min_travel=0.1):
        """
        Args:
            min_hits: Detections needed before a track counts as a brick
            max_missed: Frames a brick may go undetected before it is considered gone
            max_jump: Largest move between frames that still matches, as a fraction of frame width
            view_separation: Distance between the two views, as a fraction of frame width
            still_frames: A centred brick that has not moved for this many frames is classified where it is
            still_tolerance: Pixels of jitter that still count as not moving
            min_travel: Least distance a brick must cover to be classified as it leaves, as a fraction of frame width
        """
        self.min_hits = min_hits
        self.max_missed = max_missed
        self.max_jump = max_jump
        self.view_separation = view_separation
        self.still_frames = still_frames
        self.still_tolerance = still_tolerance
        self.min_travel = min_travel
        self.crop_after_classifying = False  # photo capture wants good crops along the whole path
        self.measure_color = lambda frame, outline: None  # these two are set by the engine
        self.separate = lambda frame, outline: []  # see brick_splitter.separate
        self.reset()

    def reset(self):
        self.tracks = []
        self.belt_velocity = np.zeros(2)
        self._next_id = 1

    def update(self, boxes, frame, belt_box=None):
        """
        Advance by one frame. Adds 'track_id', 'is_stable', 'stability_counter',
        'classified' and 'bricks' (how many touch each other there) to each box.

        Args:
            boxes: Detections from BackgroundDiffDetector.detect
            frame: The frame they were found in (BGR)
            belt_box: Visible belt in pixels (left, top, right, bottom). Default: the whole frame

        Returns:
            List of tracks to classify now. Each track is returned at most once.
        """
        height, width = frame.shape[:2]
        belt = belt_box or (0, 0, width, height)
        pairs = self._match(boxes, width)
        matched_tracks = {t for t, _ in pairs}
        matched_boxes = {b for _, b in pairs}

        for t, b in pairs:
            self._follow(self.tracks[t], boxes[b])
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.missed += 1
        for i, box in enumerate(boxes):
            if i not in matched_boxes:
                self.tracks.append(Track(self._next_id, box, self.belt_velocity))
                self._next_id += 1

        moving = [t.velocity for t in self.tracks if t.hits >= self.min_hits and t.missed == 0]
        if moving:
            self.belt_velocity = np.median(moving, axis=0)

        ready, alive = [], []
        for track in self.tracks:
            if track.missed == 0:
                self._take_view(track, frame, belt)
                box = track.box
                box['track_id'] = track.id
                box['is_stable'] = track.still_frames >= self.still_frames
                box['stability_counter'] = min(track.still_frames, self.still_frames)
            gone = track.missed > self.max_missed or (track.missed and self._outside(track, belt))
            if not track.classified and self._ready(track, gone, width):
                track.classified = True
                ready.append(track)
            if track.missed == 0:
                track.box['classified'] = track.classified
                track.box['bricks'] = track.brick_count()
            if not gone:
                alive.append(track)
        self.tracks = alive
        return ready

    def _match(self, boxes, width):
        """Pair tracks with boxes, closest first."""
        options = []
        for t, track in enumerate(self.tracks):
            expected = track.predicted()
            for b, box in enumerate(boxes):
                distance = np.linalg.norm(expected - (box['center_x'], box['center_y']))
                if distance <= self.max_jump * width:
                    options.append((distance, t, b))
        pairs, used_t, used_b = [], set(), set()
        for _, t, b in sorted(options):
            if t not in used_t and b not in used_b:
                pairs.append((t, b))
                used_t.add(t)
                used_b.add(b)
        return pairs

    def _follow(self, track, box):
        center = np.array([box['center_x'], box['center_y']], float)
        step = (center - track.center) / (track.missed + 1)
        track.velocity = step if track.hits == 1 else 0.5 * track.velocity + 0.5 * step
        # Measured from a fixed point, so a slow belt does not look like a stopped one
        if np.abs(center - track.still_since).max() <= self.still_tolerance:
            track.still_frames += 1
        else:
            track.still_frames, track.still_since = 1, center
        track.center, track.box = center, box
        track.hits += 1
        track.missed = 0

    def _take_view(self, track, frame, belt):
        box, (left, top, right, bottom) = track.box, belt
        cut_off = (box['x'] <= left + 2 or box['y'] <= top + 2 or
                   box['x'] + box['width'] >= right - 2 or box['y'] + box['height'] >= bottom - 2)
        wanted = not track.classified or self.crop_after_classifying
        outline = find_outline(frame, box) if wanted else None
        crop = crop_brick(frame, outline[1] if outline else box)
        if cut_off:
            if track.first_view is None and (track.cut_off_view is None or box['area'] > track.cut_off_view[0]):
                track.cut_off_view = (box['area'], crop, self.measure_color(frame, outline[1]) if outline else None)
            return
        track.add(track.center, crop, outline and outline[0], outline and self.measure_color(frame, outline[1]))
        track.clean_frames += 1
        parts = self.separate(frame, outline[1]) if outline else []
        if parts:
            track.splits.setdefault(len(parts), []).append([
                ((b['x'] + b['width'] / 2, b['y'] + b['height'] / 2), crop_brick(picture, b),
                 rectangle(b['shape'][0].astype(np.float32)), self.measure_color(picture, b)) for picture, b in parts])

    def _ready(self, track, gone, width):
        if track.hits < self.min_hits:
            return False
        if gone:
            # Something that came and went without travelling is flicker, not a brick on the belt
            if np.linalg.norm(track.center - track.origin) < self.min_travel * width:
                return False
            return bool(track.first_view or track.cut_off_view)
        if track.missed or track.first_view is None:
            return False
        if track.separation() >= self.view_separation * width:
            return True
        # Stopped in front of the camera. Bricks waiting elsewhere get their second view once the belt moves on.
        return track.still_frames >= self.still_frames and track.box.get('is_centered', True)

    @staticmethod
    def _outside(track, belt):
        """The brick was heading out of view when it was last seen."""
        box, (dx, dy) = track.box, track.velocity * (track.missed + 1)
        left, top, right, bottom = belt
        return (box['x'] + dx <= left and dx < -1 or box['x'] + box['width'] + dx >= right and dx > 1 or
                box['y'] + dy <= top and dy < -1 or box['y'] + box['height'] + dy >= bottom and dy > 1)
