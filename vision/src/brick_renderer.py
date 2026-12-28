"""
Ray-traced pictures of a brick lying on a belt, for training.

Shows what a camera really sees: the part in the ways it can come to rest, with the belt's light
reaching into its hollows, soft shadows and gloss. Light and shape are kept apart from colour, so
that `paint` can turn one drawing into many pictures.
"""

import cv2
import numpy as np

import brick_size
from brick_color import PALETTE, to_linear

SIZE = 224
SKY_RAYS = 24
LAMP_RAYS = 6


def _around(axis):
    """Two directions at right angles to an axis and to each other."""
    side = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
    side /= np.linalg.norm(side)
    return side, np.cross(axis, side)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _window_rays(view, window, size):
    """Directions from a camera (`CameraPose.at`) through size x size points of a square (left, top, side) of its picture."""
    left, top, side = window
    grid = (np.arange(size) + 0.5) / size * side
    x, y = np.meshgrid(left + grid, top + grid)
    return _unit(view.ahead + (x.reshape(-1, 1) - view.width / 2) / view.focal * view.right +
                 (y.reshape(-1, 1) - view.height / 2) / view.focal * view.down).astype(np.float32)


class Part:
    """A part's shape, ready for drawing. All lengths in mm."""

    def __init__(self, part_file, library):
        self.triangles = brick_size.load_triangles(part_file, library)
        points, centre = brick_size.load_shape(part_file, library)
        self.downs, share = brick_size.resting_directions(points, centre)
        # Rare poses are drawn more often than they happen, or the model hardly sees them
        self.share = share ** 0.6 / (share ** 0.6).sum()

    def draw(self, rng, size=SIZE, pose=None, turn=None, elevation=None, distance=None):
        """
        One random view.

        Args:
            pose: Which of the ways it can lie. This and the following are random if not given
            turn: Angle in radians by which it is turned on the belt
            elevation: Camera angle above the belt in degrees
            distance: From the camera in mm

        Returns:
            uint8 array (size, size, 4): mask of the brick, sky light, lamp light, gloss.
            Outside the mask, the light is that on the belt around it
        """
        up = -self.downs[rng.choice(len(self.downs), p=self.share) if pose is None else pose]
        a, b = _around(up)
        turn = rng.uniform(0, 2 * np.pi) if turn is None else turn
        a, b = np.cos(turn) * a + np.sin(turn) * b, np.cos(turn) * b - np.sin(turn) * a
        shape = self.triangles @ np.stack([a, b, up], axis=1)
        low, high = shape.reshape(-1, 3).min(axis=0), shape.reshape(-1, 3).max(axis=0)
        shape = shape - [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]
        extent = np.linalg.norm((high - low)[:2])
        # The camera, looking at the brick from 45 degrees to straight above
        elevation = np.radians(rng.uniform(45, 90) if elevation is None else elevation)
        distance = rng.uniform(90, 300) + extent if distance is None else distance
        middle = np.array([0, 0, (high - low)[2] / 2])
        eye = middle + distance * np.array([0, -np.cos(elevation), np.sin(elevation)])
        ahead = _unit(middle - eye)
        right = np.array([1.0, 0, 0])
        above = np.cross(right, ahead)
        corners = shape.reshape(-1, 3) - eye
        depth = corners @ ahead
        u, v = corners @ right / depth, corners @ above / depth
        half = max(np.ptp(u), np.ptp(v)) / 2 * 1.35
        grid = (np.arange(size) + 0.5) / size * 2 - 1
        x, y = np.meshgrid((u.min() + u.max()) / 2 + grid * half, (v.min() + v.max()) / 2 - grid * half)
        rays = _unit(ahead + x.reshape(-1, 1) * right + y.reshape(-1, 1) * above).astype(np.float32)
        return self._shade(shape, eye, rays, rng, size)

    def _lying(self, axes, offset, turn, place):
        cos, sin = np.cos(turn), np.sin(turn)
        return (self.triangles @ axes - offset) @ np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]]) + [*place, 0]

    def edges(self, axes, offset, turn, place, view, window, size):
        """
        Only the edges that a camera sees, without light and shadow. Takes a few milliseconds.

        Args: See `look`

        Returns:
            Tuple of (how sharp the edge is at each pixel, 0 to 1; mask of the brick)
        """
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh

        shape = self._lying(axes, offset, turn, place).astype(np.float32)
        scene = rtcore_scene.EmbreeScene()
        TriangleMesh(scene, shape)
        rays = _window_rays(view, window, size)
        hit = scene.run(np.tile(view.eye.astype(np.float32), (len(rays), 1)), rays, output=1)
        on = hit["primID"] >= 0
        facing = _unit(np.cross(shape[:, 1] - shape[:, 0], shape[:, 2] - shape[:, 0]))[np.where(on, hit["primID"], 0)]
        facing = np.where((facing * rays).sum(axis=1, keepdims=True) > 0, -facing, facing) * on[:, None]
        far = np.where(on, hit["tfar"], 0).reshape(size, size).astype(np.float32)
        small = np.ones((2, 2), np.uint8)
        bend = sum(cv2.morphologyEx(facing[:, k].reshape(size, size).astype(np.float32), cv2.MORPH_GRADIENT, small)
                   for k in range(3)) / 2
        step = cv2.morphologyEx(far, cv2.MORPH_GRADIENT, small)
        return np.clip(np.maximum(bend, step / 1.5), 0, 1), on.reshape(size, size)

    def look(self, axes, offset, turn, place, view, window, rng, size=SIZE):
        """
        The part as a certain camera sees it lying in a certain way.

        Args:
            axes, offset: How it lies, from `brick_geometry.resting_places`
            turn, place: From `brick_geometry.fit` and `place_under`
            view: The camera, result of `CameraPose.at`
            window: Which square of the camera's picture to draw, in pixels: (left, top, side)

        Returns:
            Like `draw`
        """
        shape = self._lying(axes, offset, turn, place)
        return self._shade(shape, view.eye, _window_rays(view, window, size), rng, size)

    @staticmethod
    def _shade(shape, eye, rays, rng, size):
        """The four layers that `draw` describes, for triangles in place on the belt."""
        try:
            from embreex import rtcore_scene
            from embreex.mesh_construction import TriangleMesh
        except ImportError:
            raise RuntimeError("Drawing training images needs the package embreex, which exists for PCs but not for "
                               "the Raspberry Pi. Train on a PC and copy output/models and output/reference_db.npz")

        far = 400.0
        belt = np.array([[[-far, -far, 0], [far, -far, 0], [far, far, 0]], [[-far, -far, 0], [far, far, 0], [-far, far, 0]]])
        mesh = np.concatenate([belt, shape]).astype(np.float32)
        scene = rtcore_scene.EmbreeScene()
        TriangleMesh(scene, mesh)
        normals = _unit(np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0]))

        hit = scene.run(np.tile(eye.astype(np.float32), (len(rays), 1)), rays, output=1)
        seen = hit["primID"] >= 0
        first = np.where(seen, hit["primID"], 0)
        brick = seen & (first >= 2)
        normal = normals[first]
        normal = np.where((normal * rays).sum(axis=1, keepdims=True) > 0, -normal, normal)
        at = eye + rays * hit["tfar"][:, None] + normal * 0.05
        at[~seen] = [far, far, 1]

        def visible(directions):
            """Share of light from these directions (one per pixel) that is not blocked."""
            facing = (directions * normal).sum(axis=1)
            free = np.zeros(len(at), np.float32)
            ask = facing > 0
            if ask.any():
                blocked = scene.run(at[ask].astype(np.float32), directions[ask].astype(np.float32), query="OCCLUDED")
                free[ask] = (blocked != 0) if blocked.dtype == bool else (blocked < 0)
            return free * np.maximum(facing, 0)

        # Light from all sides, each pixel asking in its own random directions
        sky = np.zeros(len(at))
        for k in range(SKY_RAYS):
            d = _unit(rng.normal(size=(len(at), 3)))
            d = _unit(d * 0.999 + normal)  # more often where it counts, as the light falls off with the angle
            free = visible(d) > 0
            sky += free * (0.35 + 0.65 * np.clip(d[:, 2], 0, 1))  # brighter from above
        sky /= SKY_RAYS

        height, turn = rng.uniform(np.radians(25), np.radians(85)), rng.uniform(0, 2 * np.pi)
        lamp = np.array([np.cos(height) * np.cos(turn), np.cos(height) * np.sin(turn), np.sin(height)])
        spread = rng.uniform(0.03, 0.3)
        key = np.zeros(len(at))
        for k in range(LAMP_RAYS):
            key += visible(_unit(lamp + spread * _unit(rng.normal(size=(len(at), 3)))))
        key /= LAMP_RAYS
        halfway = _unit(lamp - rays)
        gloss = np.clip((normal * halfway).sum(axis=1), 0, 1) ** rng.uniform(20, 80) * (key > 0)
        layers = np.stack([brick, sky, key, gloss], axis=1).reshape(size, size, 4)
        return (np.clip(layers, 0, 1) * 255).round().astype(np.uint8)


def paint(layers, rng, background):
    """
    A picture from one drawing: random colour, light, gloss, exposure and turn.

    Args:
        layers: Result of `Part.draw`
        rng: numpy random generator
        background: Function (rng, side) -> BGR picture of an empty belt

    Returns:
        Tuple of (BGR picture, mask of the brick)
    """
    layers = np.rot90(layers, rng.integers(4))
    light = layers.astype(np.float32) / 255
    mask, sky, lamp, gloss = (light[..., i] for i in range(4))
    sky = cv2.medianBlur(np.ascontiguousarray(layers[..., 1]), 3).astype(np.float32) / 255
    if rng.random() < 0.7:
        code = list(PALETTE.values())[rng.integers(len(PALETTE))]
        color = to_linear([int(code[i:i + 2], 16) for i in (4, 2, 0)]) * rng.uniform(0.75, 1.25)
    else:
        color = rng.uniform(0.02, 0.9, 3)
    color = np.clip(color * rng.uniform(0.85, 1.15, 3), 0.01, 0.92).astype(np.float32)
    share = rng.uniform(0, 0.75)
    falling = ((1 - share) * sky + share * lamp)[..., None]
    # What does not get out of a hollow straight away is thrown back, tinted by the brick
    bounced = color * (1 - share * 0.5) * (1 - sky[..., None]) * rng.uniform(0.2, 0.6)
    brick = color * (falling + bounced) + gloss[..., None] * share * rng.uniform(0, 0.4)
    belt = to_linear(background(rng, layers.shape[0])).astype(np.float32)
    edge = np.concatenate([falling[0], falling[-1], falling[:, 0], falling[:, -1]])
    on_belt = belt * falling / max(float(np.median(edge)), 0.05)
    soft = cv2.GaussianBlur(mask, (3, 3), 0)[..., None]
    picture = soft * brick * rng.uniform(0.8, 1.8) + (1 - soft) * on_belt
    picture = picture * rng.uniform(0.85, 1.15, 3) * rng.uniform(0.6, 1.3)
    picture = np.where(picture < 0.0031308, picture * 12.92, 1.055 * np.maximum(picture, 1e-6) ** (1 / 2.4) - 0.055)
    return np.clip(picture * 255, 0, 255).astype(np.uint8), mask > 0.5
