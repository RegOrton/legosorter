"""Are the images the model learns from correct?"""
import inspect

import cv2
import numpy as np
import pytest
import torch
from conftest import known_defect


def write_box(ctx):
    """A box with a red top, blue underside and green sides (LDraw: -Y is up)."""
    def face(color, pts):
        n = np.cross(np.subtract(pts[1], pts[0]), np.subtract(pts[2], pts[0]))
        if np.dot(n, np.mean(pts, 0) - [0, 12, 0]) < 0:
            pts = pts[::-1]
        return f"4 {color} " + " ".join(str(c) for p in pts for c in p)

    x, z = 40, 20
    faces = [face(c, [(-x, y, -z), (x, y, -z), (x, y, z), (-x, y, z)]) for c, y in ((4, 0), (1, 24))]
    for s in (-1, 1):
        faces += [face(2, [(s * x, 0, -z), (s * x, 24, -z), (s * x, 24, z), (s * x, 0, z)]),
                  face(2, [(-x, 0, s * z), (x, 0, s * z), (x, 24, s * z), (-x, 24, s * z)])]
    (ctx.library / "parts" / "box.dat").write_text("0 box\n" + "\n".join(faces) + "\n")


@pytest.fixture
def software(ctx):
    write_box(ctx)
    r = ctx.sandbox.load("ldraw_renderer").LDrawRenderer(ctx.library)
    return r, r.parser.parse_part("box.dat")


def test_parser_reads_faces_subfiles_and_colours(ctx):
    parser = ctx.sandbox.load("ldraw_parser").LDrawParser(ctx.library)
    part = parser.parse_part("syn-brick-2x4.dat")
    assert len(part.quads) == 6 + 8 * 12 and len(part.triangles) == 8 * 12  # box, then 8 studs from a subfile
    lo, hi = parser.get_part_bounds(part)
    assert np.allclose(lo, [-40, -4, -20], atol=1e-6) and np.allclose(hi, [40, 24, 20], atol=1e-6)
    assert parser.get_color_rgb(16, 4) == (0xB4, 0, 0)


@known_defect("ldraw_renderer draws parts upside down (LDraw is -Y up)")
def test_software_renderer_shows_studs_side(software):
    r, part = software
    b, g, red = cv2.split(r.render(part, 4, elevation=60, azimuth=30))
    background = (b > 250) & (g > 250) & (red > 250)
    assert ((red > g) & (red > b) & ~background).sum() > ((b > red) & ~background).sum()


@known_defect("ldraw_renderer rotates normals twice, so it hides visible faces")
def test_software_renderer_keeps_every_visible_face(software):
    r, part = software
    for az in (20, 70, 120, 200):
        T = r._rotation_matrix(45, az)
        for v, _, n in r._transform_part(part, T)[1]:
            assert (np.cross(v[1] - v[0], v[2] - v[0])[2] > 0) == (n[2] >= 0), f"azimuth {az}"


@pytest.fixture
def ldview(ctx):
    r = ctx.sandbox.load("ldview_renderer").LDViewRenderer(ldraw_dir=str(ctx.library))
    return r, str(ctx.library / "parts" / "syn-brick-2x4.dat")


def test_ldview_sample_shape_and_visible_brick(ldview):
    r, dat = ldview
    img = r.generate_sample(dat, apply_augmentations=False)
    assert img.shape == (224, 224, 3) and img.dtype == np.uint8 and img.std() > 5


def test_ldview_uses_the_supplied_background(ctx, tmp_path):
    cv2.imwrite(str(tmp_path / "bg.png"), np.full((300, 300, 3), (0, 200, 0), np.uint8))
    r = ctx.sandbox.load("ldview_renderer").LDViewRenderer(
        ldraw_dir=str(ctx.library), background_path=str(tmp_path / "bg.png"))
    img = r.generate_sample(str(ctx.library / "parts" / "syn-brick-1x1.dat"), 60, 30, apply_augmentations=False)
    assert tuple(img[0, 0]) == (0, 200, 0)


@known_defect("ldview_renderer never sets a part colour, so every brick is grey")
def test_ldview_varies_brick_colour(ldview):
    r, dat = ldview
    hues = set()
    for _ in range(8):
        img = r.render(dat, 60, 30)
        rgb = np.median(img[img[..., 3] > 200][:, :3], axis=0)
        hues.add(tuple(np.round(rgb / 40)))
    assert len(hues) > 1


@known_defect("ldview_renderer ignores its distance argument")
def test_ldview_distance_changes_size(ldview):
    r, dat = ldview
    near, far = (int((r.render(dat, 60, 30, d)[..., 3] > 127).sum()) for d in (0.8, 1.5))
    assert near > far * 1.5


@known_defect("ldview_renderer picks latitudes from -30 to 30: half its views are from below")
def test_ldview_default_views_are_from_above(ldview):
    r, dat = ldview
    for _ in range(12):
        r.render(dat)
    commands = r.render.__globals__["subprocess"].commands
    latitudes = [float(a[3:].split(",")[0]) for c in commands for a in c if a.startswith("-cg")]
    assert len(latitudes) == 12 and min(latitudes) > 0


@pytest.fixture
def renders(sandbox):
    """Four parts, four views, each part a flat colour so an image reveals its label."""
    folder = sandbox.data / "ldraw_renders"
    folder.mkdir(parents=True)
    for p in range(4):
        for v in range(4):
            cv2.imwrite(str(folder / f"p-{p}_c1_v{v:02d}.jpg"), np.full((224, 224, 3), 30 + 60 * p, np.uint8))
    return folder


def test_ldraw_triplets_have_the_right_labels(sandbox, renders):
    ds = sandbox.load("ldraw_dataset").LDrawTripletDataset(renders, transform=lambda im: float(im.mean()))
    assert sorted(ds.parts) == ["p-0", "p-1", "p-2", "p-3"]
    for i in range(len(ds)):
        a, p, n = ds[i]
        assert abs(a - p) < 5 and abs(a - n) > 40


def test_ldraw_dataset_needs_two_parts(sandbox, renders):
    with pytest.raises(ValueError):
        sandbox.load("ldraw_dataset").LDrawTripletDataset(renders, limit=1)


def test_ldview_triplets(ctx):
    ds = ctx.sandbox.load("ldview_dataset").LDViewTripletDataset(ctx.sandbox.dat_dir, samples_per_epoch=2)
    assert len(ds) == 2 and len(ds.dat_files) == len(ctx.parts)
    used = []
    ds.renderer.generate_sample = lambda dat, **k: used.append(dat) or np.zeros((336, 336, 3), np.uint8)
    for _ in range(20):
        assert all(t.shape == (3, 224, 224) and t.dtype == torch.float32 for t in ds[0])
    for a, p, n in zip(used[::3], used[1::3], used[2::3]):
        assert a == p != n


@known_defect("the Rebrickable dataset labels by element (part + colour), so one part in two colours is a 'different' part")
def test_rebrickable_dataset_knows_part_ids(sandbox):
    source = inspect.getsource(sandbox.load("dataset")) + inspect.getsource(sandbox.load("ingest_rebrickable"))
    assert "part_num" in source
