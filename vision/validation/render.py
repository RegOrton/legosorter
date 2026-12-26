"""Reference renderer and camera-frame composer.

This is deliberately separate from the renderers in ``src/``. If the training
renderer draws a part wrongly, a test set made by the same code would hide it.
"""
from dataclasses import dataclass

import cv2
import numpy as np

FRAME_W, FRAME_H = 640, 480
PIXELS_PER_LDU = 1.2  # fixed, like a real camera: a 2x4 brick is about 100 px long
_LIGHT = np.array([-0.35, 0.75, 0.55]) / np.linalg.norm([-0.35, 0.75, 0.55])


class ReferenceRenderer:
    """Orthographic z-buffer renderer. Studs up, camera above, both face sides drawn."""

    def __init__(self, parser):
        self.parser = parser
        self._meshes = {}

    def mesh(self, part_file):
        if part_file not in self._meshes:
            part = self.parser.parse_part(part_file)
            tris = [t.vertices for t in part.triangles]
            for q in part.quads:
                tris += [q.vertices[[0, 1, 2]], q.vertices[[0, 2, 3]]]
            if not tris:
                raise ValueError(f"No geometry for {part_file}; is it in the LDraw library?")
            mesh = np.array(tris) * [1, -1, -1]  # LDraw is -Y up; turn to +Y up
            lo, hi = mesh.min((0, 1)), mesh.max((0, 1))
            self._meshes[part_file] = mesh - (lo + hi) / 2
        return self._meshes[part_file]

    def render(self, part_file, rgb, elevation, azimuth, scale=None, fit=None, supersample=2):
        """Return a tightly bounded BGRA image. Use `scale` (px per LDU) or `fit` (longest side, px)."""
        el, az = np.radians([elevation, azimuth])
        ry = np.array([[np.cos(az), 0, np.sin(az)], [0, 1, 0], [-np.sin(az), 0, np.cos(az)]])
        rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
        v = self.mesh(part_file) @ (rx @ ry).T
        v = v * [1, -1, 1]  # screen y points down; larger z is nearer the camera
        lo, hi = v[..., :2].min((0, 1)), v[..., :2].max((0, 1))
        if fit is not None:
            scale = fit / (hi - lo).max()
        s = scale * supersample
        w, h = np.maximum(np.ceil((hi - lo) * s).astype(int) + 2, 4)
        # Normals in y-up space so lighting comes from above.
        up = v * [1, -1, 1]
        n = np.cross(up[:, 1] - up[:, 0], up[:, 2] - up[:, 0])
        length = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(length, 1e-9)
        n = np.where(n[:, 2:] < 0, -n, n)  # face the camera; file winding is not reliable
        shade = 0.35 + 0.65 * np.clip(n @ _LIGHT, 0, 1)
        pts = np.dstack([(v[..., :2] - lo) * s + 1, v[..., 2:]])
        depth = np.full((h, w), -np.inf)
        light = np.zeros((h, w))
        for (a, b, c), sh in zip(pts, shade):
            x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)[:2]).astype(int)
            x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)[:2]).astype(int)
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-9:
                continue
            yy, xx = np.mgrid[max(y0, 0):min(y1 + 1, h), max(x0, 0):min(x1 + 1, w)]
            u = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / den
            t = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / den
            z = u * a[2] + t * b[2] + (1 - u - t) * c[2]
            hit = (u >= -1e-6) & (t >= -1e-6) & (u + t <= 1 + 1e-6) & (z > depth[yy, xx])
            depth[yy[hit], xx[hit]] = z[hit]
            light[yy[hit], xx[hit]] = sh
        alpha = np.isfinite(depth).astype(np.float32)
        color = np.array(rgb[::-1], np.float32) * light[..., None].astype(np.float32)
        out = np.dstack([color, alpha * 255])
        size = (max(w // supersample, 2), max(h // supersample, 2))
        # Average premultiplied colour, so edges do not pick up a dark halo.
        out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
        cover = np.maximum(out[..., 3:] / 255, 1e-3)
        out[..., :3] = out[..., :3] / cover
        return np.clip(out, 0, 255).astype(np.uint8)


class Camera:
    """One fixed camera above the belt, so the viewing angle depends on where a brick is."""

    def __init__(self, elevation=50, focal_px=554):  # 554 px = 60 degree field of view
        self.elevation, self.focal_px = elevation, focal_px

    def view(self, x, azimuth):
        """(elevation, azimuth) at which a brick at belt position `x` px is seen."""
        el = np.radians(self.elevation)
        side = x - FRAME_W / 2
        away, up = self.focal_px * np.cos(el), self.focal_px * np.sin(el)
        return float(np.degrees(np.arctan2(up, np.hypot(away, side)))), \
            azimuth - float(np.degrees(np.arctan2(side, away)))


def paste(frame, bgra, cx, cy):
    """Alpha-blend a sprite centred at (cx, cy), clipping at the frame edge. Returns the full box."""
    h, w = bgra.shape[:2]
    x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if x0 < x1 and y0 < y1:
        s = bgra[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
        a = s[..., 3:] / 255
        frame[y0:y1, x0:x1] = (a * s[..., :3] + (1 - a) * frame[y0:y1, x0:x1]).astype(np.uint8)
    return x, y, w, h


@dataclass
class Belt:
    """A static, slightly textured belt. Sensor noise changes per frame."""
    gray: int = 60
    noise: float = 2.0
    seed: int = 0

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        texture = cv2.GaussianBlur(rng.normal(0, 12, (FRAME_H, FRAME_W)).astype(np.float32), (0, 0), 3)
        ramp = np.linspace(-6, 6, FRAME_W, dtype=np.float32)[None]
        self.image = np.clip(self.gray + texture + ramp, 0, 255)[..., None].repeat(3, 2).astype(np.uint8)
        self._rng = rng

        self._noise = rng.normal(0, self.noise, (6, FRAME_H, FRAME_W, 3)).astype(np.float32)

    def frame(self, sprites=()):
        """A camera frame. `sprites` is a list of (bgra, cx, cy)."""
        out = self.image.copy()
        for sprite, cx, cy in sprites:
            paste(out, sprite, cx, cy)
        noise = np.roll(self._noise[self._rng.integers(6)], self._rng.integers(FRAME_W), axis=1)
        return np.clip(out + noise, 0, 255).astype(np.uint8)


def square_crop(frame, x, y, w, h, fill=0.85, size=224):
    """Square crop centred on a box, with the box's long side covering `fill` of it."""
    side = max(int(round(max(w, h) / fill)), 8)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    pad = side
    padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crop = padded[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)
