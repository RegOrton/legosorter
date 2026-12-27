"""
Use the real size of a brick to tell apart parts that look alike, such as 2x3 and 2x4 bricks.

Three steps:
1. `outline_sizes` works out, from the LDraw shape, how large a part can look on the belt.
2. `find_outline` finds a brick and its size in the camera picture, in pixels.
3. `size_scores` says how well a measured size fits each part.

Sizes are (long side, short side) of the tightest rectangle around the outline.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MM_PER_LDU = 0.4
SAMPLES = 600  # outlines per part
CAMERA_ELEVATION = (30, 90)  # degrees above the belt; 90 looks straight down
ELEVATION_TOLERANCE = 5  # degrees
FIELD_OF_VIEW = 60  # degrees across the picture, typical of webcams
TOLERANCE = 0.1  # typical relative error of a measured side
OUTLIER_SHARE = 0.02  # chance that a measurement is simply wrong, so size never has the last word


# --- 1. How large a part can look ---------------------------------------------------------------

def load_triangles(part_file, library):
    """Surface of a part as triangles, shape (n, 3, 3), in millimetres."""
    from ldraw_parser import LDrawParser, LDrawPart

    if library is None:
        raise ValueError("The LDraw library was not found")
    part = LDrawPart(name=part_file.name)
    LDrawParser(library)._parse_file(part_file, part, np.eye(4), 16, 10)
    triangles = [t.vertices for t in part.triangles]
    for q in part.quads:
        triangles += [q.vertices[[0, 1, 2]], q.vertices[[0, 2, 3]]]
    if not triangles:
        raise ValueError(f"No shape found for {part_file.stem}")
    return np.array(triangles) * MM_PER_LDU


def load_shape(part_file, library):
    """Corner points of a part, and the centre of its surface, in millimetres."""
    triangles = load_triangles(part_file, library)
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    centre = np.average(triangles.mean(axis=1), axis=0, weights=areas)
    return np.unique(triangles.reshape(-1, 3).round(3), axis=0), centre


def resting_directions(points, centre, count=3000):
    """
    Directions that can point down when the part lies still, and how often each happens.

    A dropped part rolls until its centre is as low as it can get. This follows that
    path from `count` evenly spread directions and sees where each one ends.
    """
    i = np.arange(count) + 0.5
    polar, turn = np.arccos(1 - 2 * i / count), np.pi * (1 + 5 ** 0.5) * i
    directions = np.stack([np.sin(polar) * np.cos(turn), np.sin(polar) * np.sin(turn), np.cos(polar)], axis=1)
    height = np.concatenate([((points - centre) @ d.T).max(axis=0) for d in np.array_split(directions, 10)])
    closeness = directions @ directions.T
    neighbours = np.argpartition(-closeness, 12, axis=1)[:, :13]
    lower = neighbours[np.arange(count), height[neighbours].argmin(axis=1)]
    while True:
        further = lower[lower]
        if np.array_equal(further, lower):
            break
        lower = further
    ends, weights = np.unique(lower, return_counts=True)
    # The grid leaves several end points around one resting face: merge them into the lowest
    merged = []
    for k in np.argsort(height[ends]):
        near = next((m for m in merged if closeness[ends[k], m[0]] > np.cos(np.radians(8))), None)
        if near:
            near[1] += weights[k]
        else:
            merged.append([ends[k], weights[k]])
    share = np.array([m[1] for m in merged], float)
    return directions[[m[0] for m in merged]], share / share.sum()


def viewpoints(points, centre, count, seed=0):
    """
    Random ways a camera above the belt can see a part lying on it.

    Yields:
        Tuples of (right, up, elevation in degrees). The first two are the axes of the picture,
        as directions in the part's own coordinates
    """
    rng = np.random.default_rng(seed)
    downs, share = resting_directions(points, centre)
    for pose in rng.choice(len(downs), count, p=share):
        vertical = -downs[pose]
        side = np.cross(vertical, [1.0, 0, 0] if abs(vertical[0]) < 0.9 else [0, 1.0, 0])
        side /= np.linalg.norm(side)
        turn, elevation = rng.uniform(0, 2 * np.pi), rng.uniform(*CAMERA_ELEVATION)
        right = np.cos(turn) * side + np.sin(turn) * np.cross(vertical, side)
        away = np.cross(vertical, right)
        sin, cos = np.sin(np.radians(elevation)), np.cos(np.radians(elevation))
        yield right, sin * away + cos * vertical, elevation


def outline_sizes(points, centre, samples=SAMPLES, seed=0):
    """
    Sizes in mm at which a camera above the belt can see the part.

    Returns:
        Array of shape (samples, 3): long side, short side, camera elevation in degrees
    """
    return np.array([(*rectangle(np.stack([points @ right, points @ up], axis=1)), elevation)
                     for right, up, elevation in viewpoints(points, centre, samples, seed)], np.float32)


def flat_length(points, centre):
    """Longest side in mm when the part lies the way it lands most often."""
    downs, share = resting_directions(points, centre)
    down = downs[share.argmax()]
    side = np.cross(down, [1.0, 0, 0] if abs(down[0]) < 0.9 else [0, 1.0, 0])
    side /= np.linalg.norm(side)
    return rectangle(np.stack([points @ side, points @ np.cross(down, side)], axis=1))[0]


def rectangle(points):
    """(long side, short side) of the tightest rectangle around 2D points."""
    _, sides, _ = cv2.minAreaRect(cv2.convexHull(np.asarray(points, np.float32)))
    return max(sides), min(sides)


# --- 2. How large a brick is in the picture -------------------------------------------------------

def find_outline(frame, box):
    """
    The brick inside a detected box, without its shadow.

    Returns:
        Tuple of ((long side, short side) in pixels, tight upright box, with its outlines as 'shape'), or None if there is no clear outline

    Uses sharp edges only: a brick has them and its shadow does not.
    """
    x, y, w, h = box["x"], box["y"], box["width"], box["height"]
    patch = frame[max(y, 0):y + h, max(x, 0):x + w]
    if min(patch.shape[:2]) < 5:
        return None
    strength = cv2.morphologyEx(patch, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(axis=2)
    sharp = strength > max(18, 0.45 * np.percentile(strength, 97))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(sharp.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas > max(12, 0.03 * areas[1:].max())
    keep[0] = False
    outline = cv2.findNonZero(keep[labels].astype(np.uint8))
    if outline is None:
        return None
    long_side, short_side = rectangle(outline.reshape(-1, 2))
    # Much smaller than the detected box means the outline was mostly invisible, as with white on white
    if long_side < 0.5 * max(w, h) or short_side < 3:
        return None
    bx, by, bw, bh = cv2.boundingRect(outline)
    closed = cv2.morphologyEx(keep[labels].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    shape = [c.reshape(-1, 2) + [max(x, 0), max(y, 0)] for c in contours]
    return (long_side, short_side), {"x": max(x, 0) + bx, "y": max(y, 0) + by, "width": bw, "height": bh, "shape": shape}


class BeltCamera:
    """Turns sizes in the picture into sizes on the belt, for a camera that may be tilted."""

    def __init__(self, frame_width_mm=None, elevation=None, field_of_view=FIELD_OF_VIEW):
        """
        Args:
            frame_width_mm: Width of belt shown at the middle of the picture. None: not calibrated
            elevation: Camera angle above the belt in degrees, 90 for straight down. None: not known
            field_of_view: Angle the picture covers from left to right, in degrees
        """
        self.frame_width_mm = frame_width_mm
        self.elevation = elevation
        self.field_of_view = field_of_view

    def _look(self, x, y, frame_shape):
        """How steeply the camera looks at a point, and how far off it is compared with the middle."""
        height, width = frame_shape[:2]
        focal = width / 2 / np.tan(np.radians(self.field_of_view / 2))
        u, v = (x - width / 2) / focal, (y - height / 2) / focal
        sin, cos = np.sin(np.radians(self.elevation)), np.cos(np.radians(self.elevation))
        steepness = max(sin + v * cos, 0.1)
        elevation = np.degrees(np.arcsin(min(steepness / np.sqrt(1 + u * u + v * v), 1)))
        return float(elevation), sin / steepness

    def mm_per_pixel(self, x, y, frame_shape):
        """Scale at a point of the picture. On a tilted camera, things near the top are further off."""
        distance = 1.0 if self.elevation is None else self._look(x, y, frame_shape)[1]
        return self.frame_width_mm / frame_shape[1] * distance

    def elevation_at(self, x, y, frame_shape):
        """Angle in degrees at which the camera sees this point, or None if its tilt is not known."""
        return None if self.elevation is None else self._look(x, y, frame_shape)[0]


# --- 3. How well a size fits each part --------------------------------------------------------------

def size_scores(size_mm, samples, elevation=None):
    """
    Log-likelihood of a measured size for each part.

    Args:
        size_mm: Measured (long side, short side)
        samples: Results of `outline_sizes` per part, shape (parts, samples, 3). A part with NaN has no known size
        elevation: Angle in degrees at which the camera saw the brick, if known
    """
    unknown = np.isnan(samples).any(axis=(1, 2))
    samples = np.where(unknown[:, None, None], 1.0, samples)
    distance = (np.log(np.asarray(size_mm, float)) - np.log(samples[..., :2])) / TOLERANCE
    weight = np.ones(samples.shape[:2])
    if elevation is not None:
        low, high = CAMERA_ELEVATION
        weight = np.exp(-0.5 * ((samples[..., 2] - np.clip(elevation, low, high)) / ELEVATION_TOLERANCE) ** 2) + 1e-9
    near = np.exp(-0.5 * (distance ** 2).sum(axis=2))
    fit = (near * weight).sum(axis=1) / weight.sum(axis=1) / (2 * np.pi * TOLERANCE ** 2)
    anything = 0.15  # density of sizes spread evenly over all bricks, about 5 to 70 mm per side
    return np.where(unknown, np.log(anything), np.log((1 - OUTLIER_SHARE) * fit + OUTLIER_SHARE * anything))
