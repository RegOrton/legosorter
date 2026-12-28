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
    x0, y0, side = crop_window(box, fill)
    fh, fw = frame.shape[:2]
    left, top = max(-x0, 0), max(-y0, 0)
    right, bottom = max(x0 + side - fw, 0), max(y0 + side - fh, 0)
    crop = frame[max(y0, 0):y0 + side, max(x0, 0):x0 + side]
    if left or top or right or bottom:
        crop = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return crop.copy()


def crop_window(box, fill=0.85):
    """Where `crop_brick` cuts: (left, top, side) in pixels of the frame."""
    side = max(int(round(max(box['width'], box['height']) / fill)), 8)
    return (int(round(box['x'] + box['width'] / 2 - side / 2)), int(round(box['y'] + box['height'] / 2 - side / 2)), side)


def box_overlap(a, b):
    """Share of the smaller box that both have in common."""
    across = min(a['x'] + a['width'], b['x'] + b['width']) - max(a['x'], b['x'])
    down = min(a['y'] + a['height'], b['y'] + b['height']) - max(a['y'], b['y'])
    return max(across, 0) * max(down, 0) / max(min(a['width'] * a['height'], b['width'] * b['height']), 1)


class Views:
    """What was seen of one brick."""

    def __init__(self, track_id):
        self.id = track_id
        self.first_view = None  # (center, crop)
        self.last_view = None
        self.sizes = []  # ((long side, short side) in pixels, (x, y) where it was), one per frame
        self.colors = []  # Lab colour in each frame in which it could be measured
        self.outlines = []  # points (n, 2) around it in each frame, in pixels. None for bricks that touch another
        self.looks = []  # (crop, its `crop_window`, outline) for each of those

    def add(self, center, crop, size=None, color=None):
        """Add what one frame shows."""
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

    def views(self, min_separation):
        """The best pictures of this brick: two if they were taken far enough apart, else one."""
        if self.first_view is None:
            return []
        if self.separation() >= min_separation:
            return [self.first_view[1], self.last_view[1]]
        return [self.last_view[1]]


class Sightings(Views):
    """What was seen of one brick, or of several that touch each other."""

    def __init__(self, track_id):
        super().__init__(track_id)
        self.frames = 0
        self.splits = {}  # number of bricks: [one list of (center, crop, size, colour) per frame]

    def add_frame(self, whole, parts, outline=None, window=None):
        """
        Args:
            whole: (center, crop, size, colour) of everything together
            parts: The same for each brick, if several touch each other. Else an empty list
            outline: Points (n, 2) around everything together, in pixels
            window: `crop_window` of the crop of everything together
        """
        self.add(*whole)
        if outline is not None:
            self.outlines.append(outline)
            if window is not None:
                self.looks.append((whole[1], window, outline))
        self.frames += 1
        if parts:
            self.splits.setdefault(len(parts), []).append(parts)

    def brick_count(self):
        """How many bricks this is. More than one only if most frames say so."""
        if 2 * sum(len(frames) for frames in self.splits.values()) <= self.frames:
            return 1
        return max(self.splits, key=lambda n: len(self.splits[n]))

    def bricks(self):
        """What was seen of each brick: a list of Views, with only this object if it is a single brick."""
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
                self._give(bricks[brick], parts[part])
                distance[part], distance[:, brick] = np.inf, np.inf
        return bricks

    @staticmethod
    def _give(brick, part):
        brick.add(*part)


class CutOffSightings(Sightings):
    """
    The same for a brick that is never fully visible, such as one that hangs over the edge of the belt.

    Keeps the one view nearest the middle of the picture, where the belt's edge hides the least and the
    light has settled. Its size is not known.
    """

    def __init__(self, track_id, middle):
        super().__init__(track_id)
        self.middle = np.array(middle, float)
        self.sides = 5  # how many sides of the belt it reached in these frames; fewer is better

    def add_frame(self, whole, parts, outline=None, window=None, sides=1):
        if sides > self.sides:
            return
        if sides < self.sides:
            self.__init__(self.id, self.middle)
            self.sides = sides
        super().add_frame(whole, parts, outline, window)

    def add(self, center, crop, size=None, color=None):
        self._keep_nearest(self, center, crop, color)

    def _give(self, brick, part):
        center, crop, _, color = part
        self._keep_nearest(brick, center, crop, color)

    def _keep_nearest(self, brick, center, crop, color):
        center = np.array(center, float)
        if brick.last_view is None or (np.linalg.norm(center - self.middle) <
                                       np.linalg.norm(brick.last_view[0] - self.middle)):
            brick.first_view = brick.last_view = (center, crop)
        if color is not None:
            brick.colors.append(color)


class Track(Sightings):
    """One brick, or several that touch each other, from entering the view to leaving it."""

    def __init__(self, track_id, box, velocity, middle=(0, 0)):
        super().__init__(track_id)
        self.box = box
        self.center = np.array([box['center_x'], box['center_y']], float)
        self.origin = self.center
        self.velocity = np.array(velocity, float)
        self.hits = 1
        self.missed = 0
        self.unseen = 0  # steps since it was last seen; a step is the usual time between two frames
        self.still_frames = 1
        self.still_since = self.center  # where it was when it last moved
        self.classified = False
        self.is_belt = False  # set by the engine: a seam or flap of the belt, see belt_marks.py
        self.classified_before = False  # classified in an earlier frame, so that more views would come too late
        self.side = Views(track_id)  # what the second camera saw, see side_camera.py
        self.pairs = []  # (centre for the main camera, centre for the second one), for calibrating them
        self.cut_off = CutOffSightings(track_id, middle)  # only used while it was never fully visible

    def predicted(self):
        return self.center + self.velocity * self.unseen

    def overlap(self, box):
        """Share of the smaller one that this brick, where it should be by now, has in common with a box."""
        dx, dy = self.velocity * self.unseen
        return box_overlap({**self.box, 'x': self.box['x'] + dx, 'y': self.box['y'] + dy}, box)

    @property
    def best(self):
        """The Sightings to go by."""
        return self.cut_off if self.first_view is None else self

    @property
    def barely_seen(self):
        """Whether only a corner of it was visible, or only for a moment."""
        return self.first_view is None and (self.cut_off.sides > 1 or self.cut_off.frames < 3)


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

    def update(self, boxes, frame, belt_box=None, steps=1.0):
        """
        Advance by one frame. Adds 'track_id', 'is_stable', 'stability_counter',
        'classified' and 'bricks' (how many touch each other there) to each box.

        Args:
            boxes: Detections from BackgroundDiffDetector.detect
            frame: The frame they were found in (BGR)
            belt_box: Visible belt in pixels (left, top, right, bottom). Default: the whole frame
            steps: Time since the frame before, in units of the usual time between frames. More than 1
                after a delay, in which the bricks have moved on

        Returns:
            List of tracks to classify now. Each track is returned at most once.
        """
        height, width = frame.shape[:2]
        belt = belt_box or (0, 0, width, height)
        for track in self.tracks:
            track.unseen += steps
            track.classified_before = track.classified
        pairs = self._match(boxes, width)
        matched_tracks = {t for t, _ in pairs}
        matched_boxes = {b for _, b in pairs}
        counted = {b for b in range(len(boxes)) if b not in matched_boxes and self._came_apart(boxes[b], boxes, belt)}

        for t, b in pairs:
            self._follow(self.tracks[t], boxes[b])
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.missed += 1
        for i, box in enumerate(boxes):
            if i not in matched_boxes:
                self.tracks.append(Track(self._next_id, box, self.belt_velocity, (width / 2, height / 2)))
                self.tracks[-1].classified = i in counted
                self._next_id += 1

        # A flicker at the edge must not pass for the direction of the belt
        moving = [t.velocity for t in self.tracks if t.missed == 0 and
                  t.hits >= (self.min_hits if t.first_view is not None else 2 * self.min_hits)]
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
                track.box['bricks'] = track.best.brick_count()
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
                # A flash of light can stretch the box over the whole belt, and move its centre far off
                if distance <= self.max_jump * width or track.overlap(box) > 0.5:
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
        areas = sorted((box['width'] * box['height'], track.box['width'] * track.box['height']))
        if areas[1] < 2 * areas[0]:  # else the box has changed, rather than moved
            step = (center - track.center) / max(track.unseen, 1e-3)
            track.velocity = step if track.hits == 1 else 0.5 * track.velocity + 0.5 * step
        # Measured from a fixed point, so a slow belt does not look like a stopped one
        if np.abs(center - track.still_since).max() <= self.still_tolerance:
            track.still_frames += 1
        else:
            track.still_frames, track.still_since = 1, center
        track.center, track.box = center, box
        track.hits += 1
        track.missed = 0
        track.unseen = 0

    def _take_view(self, track, frame, belt):
        box, (left, top, right, bottom) = track.box, belt
        sides = ((box['x'] <= left + 2) + (box['y'] <= top + 2) +
                 (box['x'] + box['width'] >= right - 2) + (box['y'] + box['height'] >= bottom - 2))
        if track.classified and not self.crop_after_classifying or sides and track.first_view is not None:
            return
        outline = find_outline(frame, box)
        whole = track.center, crop_brick(frame, box), None, None
        parts, points, window = [], None, None
        if outline:
            size, tight = outline
            window = crop_window(tight)
            points = cv2.convexHull(np.concatenate(tight['shape']).astype(np.int32)).reshape(-1, 2)
            whole = track.center, crop_brick(frame, tight), size, self.measure_color(frame, tight)
            parts = [((b['x'] + b['width'] / 2, b['y'] + b['height'] / 2), crop_brick(picture, b),
                      rectangle(b['shape'][0].astype(np.float32)), self.measure_color(picture, b))
                     for picture, b in self.separate(frame, tight)]
        if sides:
            track.cut_off.add_frame(whole, parts, points, window, sides)
        else:
            track.add_frame(whole, parts, points, window)

    def _ready(self, track, gone, width):
        if track.hits < self.min_hits:
            return False
        if gone:
            # Something that came and went without travelling is flicker, not a brick on the belt
            if self._travel(track) < self.min_travel * width:
                return False
            return track.best.first_view is not None
        if track.missed or track.first_view is None:
            return False
        if track.separation() >= self.view_separation * width:
            return True
        # Stopped in front of the camera. Bricks waiting elsewhere get their second view once the belt moves on.
        return track.still_frames >= self.still_frames and track.box.get('is_centered', True)

    def _came_apart(self, box, boxes, belt):
        """
        Whether a box that no track accounts for belongs to bricks that are followed already.

        Bricks that touch may be found separately later on, and a stud may be found as a loose bit within
        its brick. A new brick differs in that it comes in from the side.
        """
        (dx, dy), (left, top, right, bottom) = self.belt_velocity, belt
        if max(abs(dx), abs(dy)) < 1:
            return False
        if abs(dx) >= abs(dy):
            entering = box['x'] + box['width'] >= right - 2 if dx < 0 else box['x'] <= left + 2
        else:
            entering = box['y'] + box['height'] >= bottom - 2 if dy < 0 else box['y'] <= top + 2
        if entering:
            return False
        inside = any(other is not box and other['area'] > box['area'] and box_overlap(box, other) > 0.5 for other in boxes)
        return inside or any(t.overlap(box) > 0.5 and (t.classified or t.best.brick_count() > 1) for t in self.tracks)

    def _travel(self, track):
        """How far a brick has come, along the belt if its direction is known."""
        way, speed = track.center - track.origin, np.linalg.norm(self.belt_velocity)
        return abs(way @ self.belt_velocity) / speed if speed > 1 else np.linalg.norm(way)

    @staticmethod
    def _outside(track, belt):
        """The brick was heading out of view when it was last seen."""
        box, (dx, dy) = track.box, track.velocity * track.unseen
        left, top, right, bottom = belt
        return (box['x'] + dx <= left and dx < -1 or box['x'] + box['width'] + dx >= right and dx > 1 or
                box['y'] + dy <= top and dy < -1 or box['y'] + box['height'] + dy >= bottom and dy > 1)
