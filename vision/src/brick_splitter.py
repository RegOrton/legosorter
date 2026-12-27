"""
Tell bricks that touch each other apart.

Seen as one shape, two touching bricks have notches where they meet. This looks for a short
cut between notches that leaves two pieces which are each much closer to a plain convex shape.
"""

import cv2
import numpy as np

WORK_SIZE = 160  # shapes are scaled to this many pixels, so that the camera's resolution does not matter
TINT = 1.35  # a pixel whose colours dim this unequally is not shadow
DARK = 0.3  # nor is one with less than this share of the belt's light
# What makes a cut the place where two bricks meet:
# - least share of the shape around it that is empty space at the notches
# - greatest length of the cut, compared with the size of the smaller piece
# - how well each piece must fill its own convex shape
# - least depth of the shallower notch, compared with the size of the shape
LIMITS = (0.04, 0.85, 0.9, 0.06)
LIMITS_OTHER_COLOR = (0.04, 1.3, 0.8, 0.04)  # if the pieces differ in hue by more than:
OTHER_COLOR = 25
MIN_SOLID = 0.9  # shapes that are apart count as bricks only if they fill their own convex shape this well
MIN_SHARE = 0.15  # smaller loose bits are not bricks
MAX_BRICKS = 4


def _hull_area(points):
    return cv2.contourArea(cv2.convexHull(points.astype(np.float32)))


def silhouette(frame, background, box):
    """
    The filled shape of whatever is in a box from `brick_size.find_outline`, without its shadow.

    Returns:
        Tuple of (mask scaled to about WORK_SIZE, the picture likewise as Lab, scale, (x, y) of its corner in the frame)
    """
    margin = 0.08 * max(box["width"], box["height"])
    height, width = frame.shape[:2]
    x0, y0 = int(max(box["x"] - margin, 0)), int(max(box["y"] - margin, 0))
    x1 = int(min(box["x"] + box["width"] + margin, width))
    y1 = int(min(box["y"] + box["height"] + margin, height))
    scale = WORK_SIZE / max(x1 - x0, y1 - y0)
    way = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    patch = cv2.resize(frame[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=way)
    belt = cv2.resize(background[y0:y1, x0:x1], (patch.shape[1], patch.shape[0]), interpolation=way)
    # The sharp edges, as found in the full picture
    solid = np.zeros(patch.shape[:2], np.uint8)
    lines = [((np.asarray(c) - [x0, y0]) * scale).round().astype(np.int32) for c in box["shape"]]
    cv2.drawContours(solid, lines, -1, 1, cv2.FILLED)
    # A shadow dims all three colours alike, and never by very much. Anything else is a brick
    light = (cv2.GaussianBlur(patch, (5, 5), 0).astype(np.float32) + 4) / (cv2.GaussianBlur(belt, (5, 5), 0).astype(np.float32) + 4)
    tint = light.max(axis=2) / np.maximum(light.min(axis=2), 0.02)
    solid[(tint > TINT) | (light.max(axis=2) < DARK)] = 1
    pad = 24
    solid = cv2.copyMakeBorder(solid, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # Close gaps in the outline, wider ones only if needed, and fill what it encloses
    for gap in (5, 9, 15, 23, 33):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))
        grown = cv2.dilate(solid, kernel)
        contours = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(grown, contours, -1, 1, cv2.FILLED)
        filled = cv2.erode(grown, kernel)
        inner = np.count_nonzero(cv2.erode(filled, np.ones((9, 9), np.uint8)))
        if inner > 0.4 * _hull_area(cv2.findNonZero(solid).reshape(-1, 2)):
            break
    # Smooth away studs, teeth and leftovers
    round_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, round_)
    return filled[pad:-pad, pad:-pad], cv2.cvtColor(patch.astype(np.float32) / 255, cv2.COLOR_BGR2Lab), scale, (x0, y0)


def best_cut(contour):
    """
    The cut that leaves the plainest pieces.

    Args:
        contour: Closed outline as an (n, 2) array

    Returns:
        Dict with the measurements of the cut and its two 'pieces' (outlines), or None if there is no notch
    """
    n = len(contour)
    if n < 20:
        return None
    points = contour.astype(np.int32).reshape(-1, 1, 2)
    hull = cv2.convexHull(points, returnPoints=False)
    hull[::-1].sort(axis=0)
    try:
        defects = cv2.convexityDefects(points, hull)
    except cv2.error:  # the outline crosses itself
        return None
    if defects is None:
        return None
    defects = defects.reshape(-1, 4)
    size = np.sqrt(_hull_area(contour))
    notches = [(int(d[2]), d[3] / 256 / size) for d in defects if d[3] / 256 > 0.03 * size]
    notches = sorted(notches, key=lambda d: -d[1])[:8]
    whole, outer = _hull_area(contour), cv2.convexHull(points)
    options = []
    for k, (i, depth) in enumerate(notches):
        ends = [j for j, _ in notches[k + 1:]]
        # Bricks lying flush on one side leave a single notch: cut to the nearest point across
        away = np.minimum(np.abs(np.arange(n) - i), n - np.abs(np.arange(n) - i))
        distance = np.linalg.norm(contour - contour[i], axis=1)
        distance[away < 0.15 * n] = np.inf
        ends.append(int(distance.argmin()))
        for j in ends:
            other = cv2.pointPolygonTest(outer, tuple(map(float, contour[j])), True) / size
            a, b = sorted((i, j))
            first, second = contour[a:b + 1], np.concatenate([contour[b:], contour[:a + 1]])
            areas = cv2.contourArea(first.astype(np.float32)), cv2.contourArea(second.astype(np.float32))
            if min(areas) < 0.08 * whole:
                continue
            length = float(np.linalg.norm(contour[i] - contour[j]))
            left = _hull_area(first), _hull_area(second)
            found = {"gain": 1 - (left[0] + left[1]) / whole,  # empty space that the cut removes
                     "neck": length / np.sqrt(min(left)),
                     "depths": (depth, other), "pieces": (first, second), "ends": (contour[i], contour[j])}
            found["score"] = found["gain"] - 0.1 * found["neck"]
            options.append(found)
    return max(options, key=lambda c: c["score"], default=None)


def _shapes(mask):
    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return sorted((c.reshape(-1, 2) for c in found), key=lambda c: -cv2.contourArea(c))


def _solidity(shape):
    return cv2.contourArea(shape.astype(np.float32)) / max(_hull_area(shape), 1)


def _hue(patch, shape):
    """Colour of a piece without its lightness, which also changes with shading: (a, b) of Lab."""
    mask = np.zeros(patch.shape[:2], np.uint8)
    cv2.fillPoly(mask, [shape.astype(np.int32)], 1)
    pixels = patch[cv2.erode(mask, np.ones((7, 7), np.uint8)) > 0]
    if len(pixels) < 20:
        return None
    return np.median(pixels[pixels[:, 0] >= np.median(pixels[:, 0])][:, 1:], axis=0)


def _bricks(shape, patch, most):
    """
    Cut a shape wherever two bricks meet.

    A cut counts only if every piece ends up plain, by itself or after further cuts. Otherwise it
    runs through one brick with an odd shape.
    """
    cut = best_cut(shape) if most > 1 else None
    if cut is None:
        return [shape]
    gain, neck, solidity, notch = LIMITS
    first, second = (_hue(patch, piece) for piece in cut["pieces"])
    if first is not None and second is not None and np.linalg.norm(first - second) > OTHER_COLOR:
        gain, neck, solidity, notch = LIMITS_OTHER_COLOR
    if cut["gain"] <= gain or cut["neck"] >= neck or min(cut["depths"]) <= notch:
        return [shape]
    found = []
    for piece in cut["pieces"]:
        bricks = _bricks(piece, patch, most - 1)
        if len(bricks) == 1 and _solidity(piece) <= solidity:
            return [shape]
        found += bricks
    return found if len(found) <= most else [shape]


def split(frame, background, box):
    """
    The bricks in a box from `brick_size.find_outline`.

    Returns:
        List of outlines in frame coordinates, one per brick, left to right. A single brick gives a list
        of one, and so does anything that is not clearly several bricks
    """
    mask, patch, scale, corner = silhouette(frame, background, box)
    shapes = _shapes(mask)
    if not shapes:
        return [np.concatenate(box["shape"])]
    whole = sum(cv2.contourArea(s) for s in shapes)
    waiting = [s for s in shapes if cv2.contourArea(s) > MIN_SHARE * whole]
    if len(waiting) > 1 and min(_solidity(s) for s in waiting) < MIN_SOLID:
        return [np.concatenate(box["shape"])]  # more likely one brick that is only partly seen
    done = [b for s in waiting for b in _bricks(s, patch, MAX_BRICKS)]
    if len(done) == 1:
        return [np.concatenate(box["shape"])]
    return sorted((s / scale + corner for s in done), key=lambda s: s[:, 0].mean())


def separate(frame, background, box):
    """
    One picture and one box for each brick.

    Returns:
        List of (frame with the belt painted over the other bricks, box like that of `find_outline`), left
        to right. Empty if there is only one brick
    """
    shapes = split(frame, background, box)
    if len(shapes) < 2:
        return []
    masks = []
    for shape in shapes:
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillPoly(mask, [shape.round().astype(np.int32)], 1)
        masks.append(mask)
    rim = np.ones((max(int(0.04 * max(box["width"], box["height"])), 3),) * 2, np.uint8)
    parts = []
    for i, shape in enumerate(shapes):
        others = np.maximum.reduce([m for k, m in enumerate(masks) if k != i])
        hidden = (cv2.dilate(others, rim) > 0) & (masks[i] == 0)
        picture = frame.copy()
        picture[hidden] = background[hidden]
        x, y, w, h = (int(v) for v in cv2.boundingRect(shape.astype(np.float32)))
        x0, y0 = max(x, 0), max(y, 0)
        parts.append((picture, {"x": x0, "y": y0, "width": min(x + w, frame.shape[1]) - x0,
                                "height": min(y + h, frame.shape[0]) - y0, "shape": [shape]}))
    return parts
