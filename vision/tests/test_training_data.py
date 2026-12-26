"""Are the images the model learns from correct?"""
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


def test_software_renderer_shows_studs_side(software):
    r, part = software
    b, g, red = cv2.split(r.render(part, 4, elevation=60, azimuth=30))
    background = (b > 250) & (g > 250) & (red > 250)
    assert ((red > g) & (red > b) & ~background).sum() > ((b > red) & ~background).sum()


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


def test_ldview_varies_brick_colour(ldview):
    r, dat = ldview
    hues = set()
    for _ in range(8):
        img = r.render(dat, 60, 30)
        rgb = np.median(img[img[..., 3] > 200][:, :3], axis=0)
        hues.add(tuple(np.round(rgb / 40)))
    assert len(hues) > 1


def test_ldview_default_views_come_from_every_side(ldview):
    """Bricks land any way up, so the model must also see them from below."""
    r, dat = ldview
    for _ in range(40):
        r.render(dat)
    commands = r.render.__globals__["subprocess"].commands
    latitudes = [float(a[3:].split(",")[0]) for c in commands for a in c if a.startswith("-cg")]
    assert len(latitudes) == 40 and min(latitudes) < -30 and max(latitudes) > 30


@pytest.fixture
def data(ctx):
    return ctx.sandbox.load("training_data")


@pytest.fixture
def source(ctx, data):
    return data.RenderSource(ctx.parts[:3], views=16)


def add_photos(ctx, split, part, count, value=90):
    folder = ctx.sandbox.data / "real_photos" / split / part
    folder.mkdir(parents=True)
    for i in range(count):
        cv2.imwrite(str(folder / f"{i}.jpg"), np.full((60, 40, 3), value, np.uint8))


def test_training_images_vary_and_have_the_right_shape(source):
    rng = np.random.default_rng(0)
    images = [source.sample(source.parts[0], rng) for _ in range(6)]
    assert all(i.shape == (224, 224, 3) and i.dtype == np.uint8 for i in images)
    assert len({i.tobytes() for i in images}) == 6 and np.std([i.mean() for i in images]) > 5


def test_views_are_cached_and_some_are_kept_for_testing(ctx, data, source):
    part = source.parts[0]
    assert len(source.views[part]) == 4 and len(source.test_views[part]) == 12
    renderer = ctx.sandbox.load("ldview_renderer")
    before = len(renderer.subprocess.commands)
    again = data.RenderSource(source.parts, views=16)
    assert not [c for c in renderer.subprocess.commands[before:] if "-v" not in c]
    assert np.array_equal(again.views[part][0], source.views[part][0])


def test_real_photos_are_mixed_in_for_the_parts_that_have_them(ctx, data):
    a, b = ctx.parts[:2]
    add_photos(ctx, "train", a, 3)
    source = data.RenderSource([a, b], views=14)
    assert source.count(a) == 5 and source.count(b) == 2
    source.views = {}  # anything but a photo now raises KeyError
    rng, photos = np.random.default_rng(0), 0
    for _ in range(100):
        try:
            photos += source.sample(a, rng).shape == (224, 224, 3)
        except KeyError:
            pass
    assert 35 < photos < 65
    with pytest.raises(KeyError):
        source.sample(b, rng)


def test_calibrated_belt_is_used_as_background(data):
    belt, rng = np.full((400, 600, 3), (0, 200, 0), np.uint8), np.random.default_rng(0)
    green = [int(b[0, 0, 1]) > int(b[0, 0, 0]) + 60 for b in (data.random_background(rng, 100, belt) for _ in range(100))]
    assert 30 < sum(green) < 70


def test_missing_and_malformed_parts_are_named(data):
    with pytest.raises(ValueError, match="no-such-part"):
        data.find_part_files(["no-such-part"])
    with pytest.raises(ValueError, match="not a part number"):
        data.find_part_files(["../../etc/passwd"])


def test_software_renders_are_grouped_by_part(sandbox):
    data, folder = sandbox.load("training_data"), sandbox.data / "ldraw_renders"
    with pytest.raises(ValueError, match="generate_ldraw_dataset"):
        data.ldraw_source()
    folder.mkdir(parents=True)
    for name in ("3001_c1_v00", "3001_c4_v01", "3040b_c1_v00", "notes"):
        cv2.imwrite(str(folder / f"{name}.jpg"), np.zeros((50, 50, 3), np.uint8))
    source = data.ldraw_source()
    assert source.parts == ["3001", "3040b"] and source.count("3001") == 2


def test_rebrickable_groups_colours_of_one_part_together(sandbox):
    data, root = sandbox.load("training_data"), sandbox.data / "rebrickable"
    images, backgrounds = root / "images" / "elements", sandbox.data / "backgrounds"
    images.mkdir(parents=True)
    backgrounds.mkdir()
    cv2.imwrite(str(backgrounds / "b.jpg"), np.full((300, 300, 3), 50, np.uint8))
    for e in ("11", "12", "13"):
        cv2.imwrite(str(images / f"{e}.jpg"), np.full((80, 80, 3), 120, np.uint8))
    (root / "elements.csv").write_text("element_id,part_num,color_id\n11,3001,1\n12,3001,4\n13,3003,1\n14,3005,1\n")
    source = data.rebrickable_source()
    assert source.parts == ["3001", "3003"] and source.count("3001") == 2
    assert source.sample("3001", np.random.default_rng(0)).shape == (224, 224, 3)


def test_model_sees_the_same_numbers_in_training_and_live(sandbox, data):
    """Any difference in preparation between the two would quietly cost accuracy."""
    image = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    engine = sandbox.load("inference").InferenceEngine()
    live = engine.transform(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    assert torch.allclose(live, data.to_tensor([image])[0], atol=1e-5)
