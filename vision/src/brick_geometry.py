"""
Tell parts apart by their outline along the belt.

A brick travels without turning, and the shape of every part is known exactly. So for each part, each way
it can lie and each turn, the outline that the camera must see at every place on the belt can be worked
out, and compared with what it saw. Off-centre, a brick shows more of its side than a plate, and a 2x4
brick lying on its side more than a 1x4. From straight above those look the same.
"""

import numpy as np

FIELD_OF_VIEW = 60  # degrees across the picture, typical of webcams
DIRECTIONS = 48  # an outline is described by how far it reaches in this many directions
CORNERS = 300  # directions in which a part's corner points are looked for
TURNS = 24  # tried at first; the best are then refined to a degree
VIEWS = 6  # places along the belt that are compared
CLEAN_SHARE = 0.6  # of those views; the worst are left out, because shadows spoil some outlines
WORST = 1.5  # mm; a larger difference in one direction does not count more
RARE = 0.004  # ways to lie that happen less often than this are ignored
PROMISING = 3.0  # poses that fit so many times worse at first are not refined
WEIGHT = 12.0  # log-odds per mm of difference
GOOD_FIT = 0.8  # mm; if even the best part fits worse, the outline is spoiled and counts less

_angles = np.arange(DIRECTIONS) * 2 * np.pi / DIRECTIONS
_toward = np.stack([np.cos(_angles), np.sin(_angles)])


class CameraPose:
    """Where the camera is, and what it sees of things on the belt. Lengths in mm."""

    def __init__(self, frame_width_mm, elevation=90, field_of_view=FIELD_OF_VIEW):
        """
        Args:
            frame_width_mm: Width of belt shown at the middle of the picture
            elevation: Camera angle above the belt in degrees, 90 for straight down
            field_of_view: Angle the picture covers from left to right, in degrees
        """
        self.frame_width_mm = frame_width_mm
        self.elevation = elevation
        self.field_of_view = field_of_view

    def at(self, frame_shape):
        """The camera for pictures of this shape."""
        return _View(self, frame_shape)


class _View:
    def __init__(self, camera, frame_shape):
        self.height, self.width = frame_shape[:2]
        self.focal = self.width / 2 / np.tan(np.radians(camera.field_of_view / 2))
        self.mm_per_pixel = camera.frame_width_mm / self.width
        distance = self.mm_per_pixel * self.focal
        angle = np.radians(camera.elevation)
        # The belt is the plane z = 0, x runs along the picture and y away from the camera
        self.eye = np.array([0, -distance * np.cos(angle), distance * np.sin(angle)])
        self.ahead = -self.eye / distance
        self.right = np.array([1.0, 0, 0])
        self.down = np.cross(self.ahead, self.right)

    def project(self, points):
        """Pixels (..., 2) of points in mm (..., 3)."""
        rays = points - self.eye
        depth = rays @ self.ahead
        return np.stack([self.width / 2 + self.focal * (rays @ self.right) / depth,
                         self.height / 2 + self.focal * (rays @ self.down) / depth], axis=-1)

    def on_belt(self, pixel, height=0.0):
        """Place (x, y) in mm of a pixel that shows something this high above the belt."""
        ray = (self.ahead + (pixel[0] - self.width / 2) / self.focal * self.right +
               (pixel[1] - self.height / 2) / self.focal * self.down)
        return (self.eye + (height - self.eye[2]) / ray[2] * ray)[:2]


def resting_places(points, centre):
    """
    The ways a part can lie on the belt.

    Returns:
        List of (axes (3, 3), offset (3,), corner points (n, 3)). For each, `points @ axes - offset` stands on z = 0
        with its middle at x = y = 0
    """
    from brick_size import resting_directions

    i = np.arange(CORNERS) + 0.5
    polar, turn = np.arccos(1 - 2 * i / CORNERS), np.pi * (1 + 5 ** 0.5) * i
    outward = np.stack([np.sin(polar) * np.cos(turn), np.sin(polar) * np.sin(turn), np.cos(polar)])
    corners = points[np.unique((points @ outward).argmax(axis=0))]
    places = []
    for down, share in zip(*resting_directions(points, centre)):
        if share < RARE:
            continue
        side = np.cross(down, [1.0, 0, 0] if abs(down[0]) < 0.9 else [0, 1.0, 0])
        side /= np.linalg.norm(side)
        axes = np.stack([side, np.cross(-down, side), -down], axis=1)
        shape = corners @ axes
        low, high = shape.min(axis=0), shape.max(axis=0)
        offset = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
        places.append((axes, offset, (shape - offset).astype(np.float32)))
    return places


def resting_shapes(points, centre):
    """
    Corner points of a part in each way it can lie on the belt.

    Returns:
        List of float32 arrays (n, 3) in mm, standing on z = 0 with their middle at x = y = 0
    """
    return [shape for _, _, shape in resting_places(points, centre)]


def pack(shapes_by_part):
    """All shapes in two arrays that np.savez can store: rows of (part, pose), and the points."""
    rows = [(i, j) for i, shapes in enumerate(shapes_by_part) for j, s in enumerate(shapes) for _ in s]
    points = [s for shapes in shapes_by_part for s in shapes]
    return (np.array(rows, np.int32).reshape(-1, 2),
            np.concatenate(points) if points else np.zeros((0, 3), np.float32))


def unpack(rows, points, count):
    """Undo `pack` for `count` parts."""
    shapes = [[] for _ in range(count)]
    for i, j in np.unique(rows, axis=0):
        shapes[i].append(points[(rows[:, 0] == i) & (rows[:, 1] == j)])
    return shapes


class Sighting:
    """The outline of one brick at one place on the belt."""

    def __init__(self, outline, belt_box, view):
        """
        Args:
            outline: Points (n, 2) in pixels
            belt_box: The visible belt in pixels (left, top, right, bottom). Where the outline touches it, it was cut off
            view: Result of `CameraPose.at`
        """
        outline = np.asarray(outline, float)
        reach = outline @ _toward
        ends = outline[reach.argmax(axis=0)]
        left, top, right, bottom = belt_box
        near = 0.004 * view.width
        whole = ((ends[:, 0] > left + near) & (ends[:, 0] < right - near) &
                 (ends[:, 1] > top + near) & (ends[:, 1] < bottom - near))
        self.middle = (outline.max(axis=0) + outline.min(axis=0)) / 2
        self.toward = np.concatenate([_toward[:, whole], _toward[:, ~whole]], axis=1)
        self.reach = np.concatenate([reach.max(axis=0)[whole], reach.max(axis=0)[~whole]])
        self.whole = int(whole.sum())  # in the directions after these, the brick reaches at least that far
        self.usable = self.whole >= 0.3 * DIRECTIONS
        # Where exactly the brick lies is not known, so only what a shift cannot explain counts
        self.unshift = np.linalg.pinv(self.toward[:, :self.whole].T).T if self.usable else None


def sightings(outlines, belt_box, view):
    """Up to VIEWS sightings, spread evenly over the way the brick came."""
    if not outlines:
        return []
    middles = np.array([(o.max(axis=0) + o.min(axis=0)) / 2 for o in outlines], float)
    way = np.linalg.norm(middles - middles[0], axis=1)
    if way.max() < 0.02 * view.width:  # it has not moved: the median place stands for all
        chosen = [len(outlines) // 2]
    else:
        chosen = np.unique([np.abs(way - w).argmin() for w in np.linspace(0, way.max(), VIEWS)])
    return [s for s in (Sighting(outlines[i], belt_box, view) for i in chosen) if s.usable]


def _differences(shapes, seen, view):
    """Typical difference in mm squared between turned shapes (turns, n, 3) and what was seen, one per turn."""
    lift = shapes[0, :, 2].max() * 0.6
    each = []
    for s in seen:
        moved = shapes.copy()
        moved[..., :2] += view.on_belt(s.middle, lift)
        reach = (view.project(moved) @ s.toward).max(axis=1) + 0.0004 * view.width  # edges look a little wider
        off = s.reach - reach
        off -= (off[:, :s.whole] @ s.unshift) @ s.toward
        off[:, s.whole:] = np.maximum(off[:, s.whole:], 0)
        each.append(np.minimum((off * view.mm_per_pixel) ** 2, WORST ** 2).mean(axis=1))
    each = np.sort(each, axis=0)
    return each[:max(int(np.ceil(CLEAN_SHARE * len(each))), min(len(each), 2))].mean(axis=0)


def _turned(shape, angles):
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    x, y, z = shape.T
    return np.stack([cos * x - sin * y, sin * x + cos * y, np.broadcast_to(z, (len(angles), len(z)))], axis=-1)


def mismatch(shapes, seen, view, *more):
    """How far, in mm, the best pose and turn of a part is from what was seen. See `fit`."""
    return fit(shapes, seen, view, *more)[0]


def fit(shapes, seen, view, *more):
    """The best of `fits`."""
    return min(fits(shapes, seen, view, *more))


def fits(shapes, seen, view, *more, promising=PROMISING):
    """
    The poses and turns of a part that come closest to what was seen.

    Args:
        shapes: Result of `resting_shapes`
        seen: Result of `sightings`
        view: The camera it was seen with
        more: What other cameras saw of the same brick, each (seen, view, turn). `turn` is the angle in radians from
            the first camera's directions on the belt to those of the other
        promising: Poses that fit so many times worse than the best at first are left out

    Returns:
        List of (difference in mm, which of the shapes, turn in radians), up to two turns for each shape
    """
    cameras = [(seen, view, 0.0), *more]

    def _all(shape, angles):
        # A brick lies in one way only, so one pose and turn must explain what every camera saw
        return np.mean([_differences(_turned(shape, angles + turn), s, v) for s, v, turn in cameras], axis=0)

    step = 2 * np.pi / TURNS
    rough = [_all(shape, np.arange(TURNS) * step) for shape in shapes]
    limit = min(r.min() for r in rough) * promising
    found = []
    for pose, (shape, differences) in enumerate(zip(shapes, rough)):
        if differences.min() > limit:
            continue
        first = int(differences.argmin())
        # The runner-up may win when looked at closely, such as the same brick turned by half
        apart = np.abs((np.arange(TURNS) - first + TURNS // 2) % TURNS - TURNS // 2) > 2
        second = int(np.where(apart, differences, np.inf).argmin())
        for start in (k * step for k in (first, second) if differences[k] <= limit):
            for spread in (np.arange(-6, 7, 2), np.arange(-1, 2)):
                tried = start + np.radians(spread)
                off = _all(shape, tried)
                start = float(tried[off.argmin()])
            found.append((float(np.sqrt(off.min())), pose, start))
    return found


def place_under(shape, turn, outline, view):
    """Where on the belt (x, y) a shape with this turn must lie to appear where the outline is."""
    outline = np.asarray(outline, float)
    middle = (outline.max(axis=0) + outline.min(axis=0)) / 2
    turned, height = _turned(shape, np.array([turn]))[0], shape[:, 2].max() * 0.6
    aim = middle.copy()
    for _ in range(4):
        place = view.on_belt(aim, height)
        seen = view.project(turned + [*place, 0])
        aim += middle - (seen.max(axis=0) + seen.min(axis=0)) / 2
    return view.on_belt(aim, height)


def log_odds(mismatches):
    """What the mismatches say about the parts, to be added to other log-odds. NaN: nothing is known of that part."""
    found = np.asarray(mismatches, float)
    if np.isnan(found).all():
        return np.zeros(len(found))
    least = np.nanmin(found)
    odds = -WEIGHT * (found - least) * min(1.0, GOOD_FIT / max(least, 1e-6))
    return np.where(np.isnan(odds), np.nanmedian(odds), odds)


def fit_camera(bricks, shapes, belt_box, frame_shape, steps=60):
    """
    Work out the camera from bricks of one known part that went past it.

    Args:
        bricks: For each brick, its outlines (list of (n, 2) arrays in pixels)
        shapes: Result of `resting_shapes` for the part

    Returns:
        Tuple of (CameraPose, typical mismatch in mm)
    """
    def cost(values):
        width, elevation, field = values
        if not (20 < width < 2000 and 25 <= elevation <= 100 and 20 <= field <= 110):
            return 9.0
        view = CameraPose(width, elevation, field).at(frame_shape)
        seen = [sightings(outlines, belt_box, view) for outlines in bricks]
        return float(np.mean([mismatch(shapes, s, view) for s in seen if len(s) > 1] or [9.0]))

    # A first idea of the scale: the longest outline is the part's longest side
    longest = max(np.ptp(s[:, :2] @ [np.cos(a), np.sin(a)]) for s in shapes[:2] for a in np.linspace(0, np.pi, 60))
    pixels = np.median([np.median([np.ptp(o @ _toward, axis=0).max() for o in outlines]) for outlines in bricks])
    scale = longest / pixels * frame_shape[1]
    guesses = [(cost(g), g) for g in ((scale * k, e, f) for k in (0.95, 1.1) for e in (88, 60, 40) for f in (45, 65))]
    _, best = min(guesses)
    # Nelder-Mead: shrink a small cloud of guesses towards the best
    cloud = [np.array(best, float) + d for d in ([0, 0, 0], [0.04 * best[0], 0, 0], [0, -4, 0], [0, 0, 7])]
    values = [cost(p) for p in cloud]
    for _ in range(steps):
        order = np.argsort(values)
        cloud, values = [cloud[i] for i in order], [values[i] for i in order]
        middle, worst = np.mean(cloud[:-1], axis=0), cloud[-1]
        tried = 2 * middle - worst
        value = cost(tried)
        if value < values[0]:
            further = 3 * middle - 2 * worst
            other = cost(further)
            cloud[-1], values[-1] = (further, other) if other < value else (tried, value)
        elif value < values[-2]:
            cloud[-1], values[-1] = tried, value
        else:
            closer = (middle + (tried if value < values[-1] else worst)) / 2
            other = cost(closer)
            if other < min(value, values[-1]):
                cloud[-1], values[-1] = closer, other
            else:
                cloud = [cloud[0]] + [(p + cloud[0]) / 2 for p in cloud[1:]]
                values = [values[0]] + [cost(p) for p in cloud[1:]]
    i = int(np.argmin(values))
    return CameraPose(*(round(float(v), 1) for v in cloud[i])), values[i]


class CameraCalibration:
    """Collects bricks of one known part that go past the camera, and works out the camera from them."""

    BRICKS = 3
    MAX_MISMATCH = 0.7  # mm; the right part mostly gives 0.1 to 0.6 on real belt videos
    MAX_ONE = 0.9  # mm; for a single brick. An average can hide a bad one
    EXTRA = 3  # bricks asked for to replace ones that were seen badly

    def __init__(self, part, shapes):
        """
        Args:
            part: Part number of all bricks shown
            shapes: Result of `resting_shapes` for it
        """
        self.part = part
        self.shapes = shapes
        self.bricks = []
        self.replaced = 0
        self.pose = None  # CameraPose once finished successfully
        self.side = None  # SideCamera, if there is a second one to work out too
        self.side_bricks, self.pairs = [], []
        self.side_pose = self.link = None
        self.finished = False
        self.message = f"Run {self.BRICKS} bricks of {part} past the camera, one at a time"

    def add(self, outlines, belt_box, frame_shape, side_outlines=(), pairs=()):
        """
        Args:
            side_outlines: What the second camera saw of it
            pairs: Places where both saw it at the same moment, in pixels

        Returns:
            True when there are enough bricks and `solve` can be called
        """
        if self.finished or len(self.bricks) >= self.BRICKS:
            return False
        if len(outlines) < 4 or self._way(outlines) < 0.25 * frame_shape[1]:
            self.message = "That brick was not fully visible for long enough. Keep it away from the edge of the belt"
            return False
        if self.side and (len(side_outlines) < 4 or self._way(side_outlines) < 0.2 * self.side.shape[1]):
            self.message = ("The second camera did not see that brick for long enough. Both must see the same stretch "
                            "of belt, and nothing else may move in its picture")
            return False
        self.bricks.append(outlines)
        self.side_bricks.append(list(side_outlines))
        self.pairs.append(list(pairs))
        self.belt_box, self.frame_shape = belt_box, frame_shape
        self.message = f"{len(self.bricks)} of {self.BRICKS} bricks seen"
        return len(self.bricks) == self.BRICKS

    @staticmethod
    def _way(outlines):
        first, last = ((o.max(axis=0) + o.min(axis=0)) / 2 for o in (outlines[0], outlines[-1]))
        return np.linalg.norm(last - first)

    def _each(self, pose):
        """How far each brick is from what it should look like, in mm."""
        view = pose.at(self.frame_shape)
        seen = [sightings(outlines, self.belt_box, view) for outlines in self.bricks]
        return [mismatch(self.shapes, s, view) if s else np.inf for s in seen]

    def _leave_out(self, brick):
        """Drop a brick, so that the next one can take its place."""
        for kept in (self.bricks, self.side_bricks, self.pairs):
            del kept[brick]
        self.replaced += 1
        self.message = f"One brick was not seen well. Run one more {self.part} past"

    def solve(self):
        """
        Takes some 15 seconds for each camera.

        If the outlines do not fit well, `finished` stays False and the worst brick is dropped: go on with `add`.
        """
        self.message = "Working out where the camera is"
        pose, off = fit_camera(self.bricks, self.shapes, self.belt_box, self.frame_shape)
        each = self._each(pose)
        if (off > self.MAX_MISMATCH or max(each) > self.MAX_ONE) and self.replaced < self.EXTRA:
            self._leave_out(int(np.argmax(each)))
            return
        if off <= self.MAX_MISMATCH:
            self.pose = pose
            self.message = (f"The picture shows {pose.frame_width_mm:.0f} mm of belt, seen from {pose.elevation:.0f} "
                            f"degrees. The outlines fit to {off:.1f} mm. If the camera is somewhere else, check the part number")
        else:
            self.message = (f"The outlines do not fit {self.part} ({off:.1f} mm off). Check the part number, and that "
                            "the bricks do not turn while they travel")
        if self.pose and self.side:
            self.message += ". " + self._solve_side()
        self.finished = True

    def _solve_side(self):
        """The same for the second camera, and how its directions and places differ. Returns a message."""
        from side_camera import FITS, HEIGHT, Link

        self.message = "Working out where the second camera is"
        shape = self.side.shape
        pose, off = fit_camera(self.side_bricks, self.shapes, self.side.detector.belt_box(shape[1], shape[0]), shape)
        if off > self.MAX_MISMATCH:
            return f"The second camera's outlines do not fit ({off:.1f} mm off), so it is not used"
        main, side = self.pose.at(self.frame_shape), pose.at(shape)
        pairs = [pair for brick in self.pairs for pair in brick]
        link, error = Link.fit([main.on_belt(a, HEIGHT) for a, _ in pairs], [side.on_belt(b, HEIGHT) for _, b in pairs])
        if error > FITS:
            return f"The two cameras do not agree on where the bricks were ({error:.0f} mm off), so the second is not used"
        self.side_pose, self.link = pose, link
        return f"The second camera sees {pose.frame_width_mm:.0f} mm of belt from {pose.elevation:.0f} degrees"
