"""A small LDraw library for tests, plus loading of parts from a real one.

The generated parts use real LEGO proportions (stud pitch 20 LDU, brick height
24, plate height 8) but are simplified: solid, no tubes underneath. Their names
start with ``syn-`` so nobody mistakes a result on them for a result on real parts.
"""
from pathlib import Path

import numpy as np

COLORS = {
    0: ("Black", "1B2A34"), 1: ("Blue", "1E5AA8"), 2: ("Green", "00852B"), 4: ("Red", "B40000"),
    14: ("Yellow", "FAC80A"), 15: ("White", "F4F4F4"), 25: ("Orange", "D67923"),
    70: ("Reddish_Brown", "5F3109"), 71: ("Light_Bluish_Gray", "969696"), 72: ("Dark_Bluish_Gray", "646464"),
}
# name: (studs along x, studs along z, height in LDU, has studs, slope)
SYNTHETIC_PARTS = {
    "syn-brick-1x1": (1, 1, 24, True, False),
    "syn-brick-1x2": (2, 1, 24, True, False),
    "syn-brick-2x2": (2, 2, 24, True, False),
    "syn-brick-2x4": (4, 2, 24, True, False),
    "syn-plate-1x2": (2, 1, 8, True, False),
    "syn-plate-2x4": (4, 2, 8, True, False),
    "syn-tile-2x4": (4, 2, 8, False, False),
    "syn-slope-2x2": (2, 2, 24, True, True),
}
# Never trained on or put in the reference database: used to test rejection.
UNKNOWN_PARTS = {
    "syn-brick-1x6": (6, 1, 24, True, False),
    "syn-tile-1x1": (1, 1, 8, False, False),
}


def _face(points, inside):
    """An LDraw polygon line, wound counter-clockwise seen from outside."""
    pts = [np.asarray(p, float) for p in points]
    normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    if np.dot(normal, np.mean(pts, axis=0) - np.asarray(inside, float)) < 0:
        pts = pts[::-1]
    return f"{len(pts)} 16 " + " ".join(f"{c:g}" for p in pts for c in p)


def _box(x, z, y0, y1):
    c = [0, (y0 + y1) / 2, 0]
    quads = [[(-x, y, -z), (x, y, -z), (x, y, z), (-x, y, z)] for y in (y0, y1)]
    for s in (-1, 1):
        quads.append([(s * x, y0, -z), (s * x, y1, -z), (s * x, y1, z), (s * x, y0, z)])
        quads.append([(-x, y0, s * z), (x, y0, s * z), (x, y1, s * z), (-x, y1, s * z)])
    return [_face(q, c) for q in quads]


def _slope(x, z, h):
    """Studs on the back half (z > 0), sloping down to a 4 LDU lip at the front."""
    c = [0, h * 0.6, z / 3]
    lip = h - 4
    side = [(0, z), (h, z), (h, -z), (lip, -z), (0, 0)]  # (y, z) outline
    lines = []
    for s in (-1, 1):
        p = [(s * x, y, zz) for y, zz in side]
        lines += [_face([p[0], p[i], p[i + 1]], c) for i in range(1, 4)]
    for (y0, z0), (y1, z1) in zip(side, side[1:] + side[:1]):
        lines.append(_face([(-x, y0, z0), (x, y0, z0), (x, y1, z1), (-x, y1, z1)], c))
    return lines


def _stud(sides=12, radius=6, height=4):
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = [(radius * np.cos(t), radius * np.sin(t)) for t in a]
    lines, c = [], (0, -height / 2, 0)
    for (x0, z0), (x1, z1) in zip(ring, ring[1:] + ring[:1]):
        lines.append(_face([(x0, 0, z0), (x1, 0, z1), (x1, -height, z1), (x0, -height, z0)], c))
        lines.append(_face([(0, -height, 0), (x0, -height, z0), (x1, -height, z1)], c))
    return lines


def write_library(root):
    """Write a minimal LDraw library. Returns its path."""
    root = Path(root)
    for d in ("parts", "p"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "LDConfig.ldr").write_text("\n".join(
        f"0 !COLOUR {name} CODE {code} VALUE #{rgb} EDGE #333333" for code, (name, rgb) in COLORS.items()))
    header = "0 {0}\n0 Name: {0}.dat\n0 Author: legosorter validation\n0 BFC CERTIFY CCW\n"
    (root / "p" / "syn-stud.dat").write_text(header.format("syn-stud") + "\n".join(_stud()) + "\n")
    for name, (nx, nz, h, studs, slope) in {**SYNTHETIC_PARTS, **UNKNOWN_PARTS}.items():
        x, z = nx * 10, nz * 10
        lines = _slope(x, z, h) if slope else _box(x, z, 0, h)
        if studs:
            for i in range(nx):
                for k in range(nz):
                    sz = k * 20 - z + 10
                    if slope and sz < 0:
                        continue
                    lines.append(f"1 16 {i * 20 - x + 10} 0 {sz} 1 0 0 0 1 0 0 0 1 syn-stud.dat")
        (root / "parts" / f"{name}.dat").write_text(header.format(name) + "\n".join(lines) + "\n")
    return root
