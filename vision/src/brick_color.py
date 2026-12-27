"""
Name the colour of a brick, whatever the light on the belt.

The camera sees brick colour times light. The light is known from something white: the belt
itself if it is white, or a white brick shown once (see `BeltLight`). Dividing by it gives
the brick's own colour, which is then compared with the official LEGO colours.
"""

import cv2
import numpy as np

# Solid colours in common use, with their values from LDraw's LDConfig.ldr.
# Except two, which are as real bricks measure: Black is neutral and not bluish, White is creamy and not pure
PALETTE = {
    "Black": "303030", "Dark Bluish Gray": "646464", "Light Bluish Gray": "969696", "White": "E6DCC6",
    "Red": "B40000", "Dark Red": "720012", "Dark Pink": "D3359D", "Magenta": "901F76", "Bright Pink": "FF9ECD",
    "Orange": "D67923", "Dark Orange": "91501C", "Bright Light Orange": "FCAC00",
    "Yellow": "FAC80A", "Bright Light Yellow": "FFEC6C",
    "Lime": "A5CA18", "Bright Green": "58AB41", "Green": "00852B", "Dark Green": "00451A", "Sand Green": "708E7C",
    "Blue": "1E5AA8", "Dark Blue": "19325A", "Medium Blue": "7396C8", "Bright Light Blue": "9DC3F7",
    "Dark Azure": "469BC3", "Medium Azure": "68C3E2", "Dark Turquoise": "069D9F",
    "Dark Purple": "441A91", "Medium Lavender": "A06EB9", "Lavender": "CDA4DE",
    "Tan": "D7BA8C", "Dark Tan": "897D62", "Reddish Brown": "5F3109", "Dark Brown": "352100",
    "Medium Nougat": "AA7D55", "Nougat": "BB805A",
}
WHITE_BELT = 0.85  # share of the light that white paper sends back
SKIP = 2.0  # pixels left out along the outline, where brick and belt blend
RIM = 0.25  # width of the rim that is measured, as a share of the brick's width
LIT = (65, 92)  # percentiles of brightness used: not the shaded sides, not the reflections
MIN_BELT_LEVEL = 120  # a belt darker than this (0 to 255) is not taken for white


def to_linear(rgb):
    """sRGB 0..255 to the amount of light, 0..1."""
    c = np.asarray(rgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_lab(linear):
    """Amounts of light to CIE Lab, where distances match what people see."""
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.asarray(linear, float) @ m.T / m.sum(axis=1)
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 0)), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


NAMES = list(PALETTE)
WHITE_BRICK = to_linear([int(PALETTE["White"][i:i + 2], 16) for i in (0, 2, 4)])
PALETTE_LAB = to_lab(to_linear([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in PALETTE.values()]))


def belt_level(background, box):
    """Light from the empty belt where a brick lies (RGB, linear)."""
    x, y, w, h = box["x"], box["y"], box["width"], box["height"]
    patch = background[max(y, 0):y + h, max(x, 0):x + w].reshape(-1, 3)
    return to_linear(np.median(patch, axis=0)[::-1])


class BeltLight:
    """How bright and what tint the light is at each point of the picture."""

    def __init__(self, background, white=None):
        """
        Args:
            background: Picture of the empty belt (BGR)
            white: How much brighter a white brick is than the belt, per channel (RGB, linear).
                None: take the belt itself for white, if it is bright enough
        """
        self.background = np.clip(background, 0, 255).astype(np.uint8)
        self.white = None if white is None else np.asarray(white, float)
        self.known = white is not None or np.median(self.background) >= MIN_BELT_LEVEL

    def at(self, box):
        """Light at a brick, from the belt around it (RGB, linear)."""
        belt = belt_level(self.background, box)
        return belt / WHITE_BELT if self.white is None else belt * self.white / WHITE_BRICK


def brick_pixels(frame, background, box):
    """
    The brick's own, well-lit pixels as linear RGB, or None if there are too few.

    Taken along the rim of its silhouette: the belt shows through holes further in, and
    the inside of an upturned brick is dark.
    """
    x, y, w, h = box["x"], box["y"], box["width"], box["height"]
    pad = 4  # the outline may lie just outside the box
    inside = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    outlines = [(np.asarray(c) - [x - pad, y - pad]).astype(np.int32) for c in box["shape"]]
    cv2.fillPoly(inside, outlines, 1)
    if inside.sum() < 0.5 * cv2.contourArea(cv2.convexHull(np.concatenate(outlines))):
        cv2.fillConvexPoly(inside, cv2.convexHull(np.concatenate(outlines)), 1)  # the outline has gaps
    depth = cv2.distanceTransform(inside, cv2.DIST_L2, 5)[pad:-pad, pad:-pad]
    rim = max(min(w, h) * RIM, 3)
    chosen = (depth > SKIP) & (depth <= SKIP + rim)
    patch = frame[y:y + h, x:x + w]
    # If nearly everything matches the belt, the brick has the belt's colour. Otherwise that is belt
    belt = cv2.absdiff(patch, background[y:y + h, x:x + w]).max(axis=2) < 25
    if (chosen & ~belt).sum() > 0.25 * chosen.sum():
        chosen &= ~belt
    if chosen.sum() < 20:
        return None
    pixels = to_linear(patch[chosen][:, ::-1])
    level = pixels @ [0.2126, 0.7152, 0.0722]
    low, high = np.percentile(level, LIT)
    return pixels[(level >= low) & (level <= high)]


def measure(frame, light, box):
    """
    Colour of a brick as Lab under neutral light, or None.

    Args:
        frame: Picture (BGR)
        light: BeltLight
        box: The box from brick_size.find_outline
    """
    if not light.known:
        return None
    pixels = brick_pixels(frame, light.background, box)
    if pixels is None or len(pixels) == 0:
        return None
    return to_lab(np.median(pixels, axis=0) / np.maximum(light.at(box), 1e-3))


def name(lab, light_weight=0.8):
    """
    The closest LEGO colour.

    Args:
        lab: Result of `measure`
        light_weight: How much lightness counts against hue. Less than 1, because shading changes it

    Returns:
        Tuple of (name, how much closer it is than the next colour: 0 is a tie, 1 is certain)
    """
    difference = (PALETTE_LAB - lab) * [light_weight, 1, 1]
    distance = np.linalg.norm(difference, axis=1)
    first, second = np.argsort(distance)[:2]
    return NAMES[first], float(1 - distance[first] / max(distance[second], 1e-9))


def colors_called(text, exact=True):
    """
    The colours that someone may mean: 'red' is Red alone, 'gray' both grays, 'orang' the oranges.

    Args:
        exact: Whether the full name of a colour means only that colour. If not, 'red' is Dark Red too

    Returns:
        List of names from the palette. Empty if nothing fits
    """
    words = text.lower().replace("grey", "gray").split()
    same = [n for n in NAMES if exact and n.lower().split() == words]
    whole = [n for n in NAMES if words and set(words) <= set(n.lower().split())]
    begun = [n for n in NAMES if words and all(any(c.startswith(w) for c in n.lower().split()) for w in words)]
    return same or whole or begun


def white_ratio(frame, background, box):
    """
    How much brighter a white brick is than the belt, for `BeltLight`. None if this cannot be white
    or is too bright to tell.
    """
    pixels = brick_pixels(frame, background, box)
    if pixels is None or len(pixels) == 0:
        return None
    white = np.median(pixels, axis=0)
    ratio = white / np.maximum(belt_level(background, box), 1e-3)
    # Nothing is much whiter than a white brick, so one that is clearly darker than the belt is not white
    if white.max() > 0.98 or white.max() < 0.08 or white.min() < white.max() / 4 or ratio.min() < 0.55:
        return None
    return ratio
