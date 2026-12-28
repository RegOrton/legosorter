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


def test_drawings_are_cached_and_some_are_kept_for_testing(ctx, data, source, monkeypatch):
    part = source.parts[0]
    assert len(source.views[part]) == 4 and len(source.test_views[part]) == 12
    monkeypatch.setattr(ctx.sandbox.load("brick_renderer"), "Part", None)  # drawing again would fail
    again = data.RenderSource(source.parts, views=16)
    assert again.views[part] == source.views[part]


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
    assert 20 < photos < 50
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


def photo_of_a_brick(color=(40, 160, 60), background=205):
    """A brick with studs and a soft shadow on a plain background."""
    image = np.full((224, 224, 3), background, np.float32)
    shadow = cv2.GaussianBlur(cv2.rectangle(np.zeros((224, 224), np.float32), (75, 90), (185, 160), 1, -1), (0, 0), 6)
    image *= 1 - 0.3 * shadow[..., None]
    cv2.rectangle(image, (60, 80), (170, 145), color, -1)
    for x in (80, 115, 150):
        cv2.circle(image, (x, 112), 10, [c * 1.3 for c in color], -1)
    return np.clip(image, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("color,background", [((40, 160, 60), 205), ((25, 25, 25), 240), ((225, 225, 225), 120)])
def test_a_brick_is_cut_out_of_its_photo_without_the_shadow(data, color, background):
    cut = data.cut_out(photo_of_a_brick(color, background))
    assert cut.shape[2] == 4 and cut.shape[1] == pytest.approx(111, abs=6) and cut.shape[0] == pytest.approx(66, abs=6)
    assert (cut[..., 3] > 127).mean() > 0.93


def test_what_cannot_be_cut_out_is_used_as_it_is(data, ctx):
    assert data.cut_out(np.full((224, 224, 3), 90, np.uint8)) is None
    noise = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    data.cut_out(noise)  # whatever it finds, it must not fail


def test_photos_do_not_give_the_part_away_by_colour_or_background(data):
    """In the archive, each part has its own colours and background."""
    cut, rng = data.cut_out(photo_of_a_brick()), np.random.default_rng(0)
    images = [data.paste_photo(cut, rng) for _ in range(60)]
    corners = np.array([i[:12, :12].mean() for i in images])
    middles = np.array([i[100:124, 100:124].reshape(-1, 3).mean(axis=0) for i in images])
    assert all(i.shape == (224, 224, 3) for i in images) and corners.std() > 40
    greenest = (middles.argmax(axis=1) == 1).mean()
    assert greenest < 0.7


@pytest.fixture
def drawn(ctx, data):
    renderer = ctx.sandbox.load("brick_renderer")
    part = renderer.Part(data.find_part_files(["syn-brick-2x4"])["syn-brick-2x4"], ctx.library)
    return renderer, part


def test_drawings_show_bricks_the_way_they_lie(drawn):
    _, part = drawn
    assert part.share.sum() == pytest.approx(1)
    for seed in range(12):
        mask, sky, lamp, gloss = part.draw(np.random.default_rng(seed)).transpose(2, 0, 1)
        ys, xs = np.nonzero(mask > 127)
        assert 0.05 < (mask > 127).mean() < 0.7
        assert min(ys.min(), xs.min()) > 5 and max(ys.max(), xs.max()) < 218  # all of it, with belt around it
        corner = sky[:20, :20].mean()
        beside = sky[(cv2.dilate(mask, np.ones((9, 9))) > 0) & (mask == 0)].mean()
        assert corner > 100 and beside < corner  # it is darker right next to a brick


def test_a_painted_drawing_is_a_brick_on_the_belt(data, drawn):
    renderer, part = drawn
    rng, drawing = np.random.default_rng(1), part.draw(np.random.default_rng(3))
    green = lambda rng, side: np.full((side, side, 3), (0, 180, 0), np.uint8)
    pictures = [renderer.paint(drawing, rng, green) for _ in range(20)]
    for picture, mask in pictures:
        b, g, r = picture[:8, :8].reshape(-1, 3).mean(axis=0)
        assert picture.shape == (224, 224, 3) and mask.any() and g > b and g > r
    assert np.std([p[m].mean(axis=0) for p, m in pictures], axis=0).min() > 15  # the brick's colour varies
    image = data.paint_drawing(drawing, rng)
    assert image.shape == (224, 224, 3) and image.dtype == np.uint8


def test_bricks_checked_by_a_person_are_learned_from(ctx, data):
    a, b = ctx.parts[:2]
    inventory = ctx.sandbox.load("inventory").Inventory(ctx.sandbox.output / "inventory.db")
    jpeg = cv2.imencode(".jpg", photo_of_a_brick())[1].tobytes()
    wrong, unchecked = [inventory.add(b, image=jpeg)["item"] for _ in range(2)]
    inventory.correct(wrong, a)
    inventory.correct(inventory.add(a)["item"], a)  # has no picture
    assert {p: len(v) for p, v in data.load_checked_bricks([a, b]).items()} == {a: 1}
    source = data.RenderSource([a, b], views=14)
    assert source.checked == 1 and source.count(a) == 3 and source.count(b) == 2
    [(photo, brick)] = source.belt_photos[a]
    assert photo.shape == (224, 224, 3) and brick is not None
    inventory.close()


def test_training_works_without_or_with_an_old_inventory(ctx, data):
    assert data.load_checked_bricks(ctx.parts) == {}
    old = data.sqlite3.connect(ctx.sandbox.output / "inventory.db")
    old.execute("CREATE TABLE items (id INTEGER, part_id TEXT, image BLOB)")
    old.commit()
    old.close()
    assert data.load_checked_bricks(ctx.parts) == {}


def test_part_sets(data):
    """Every part in the lists must be a number that training accepts, and none may appear twice."""
    assert set(data.PART_SETS["common"]) < set(data.PART_SETS["common and special"])
    for parts in data.PART_SETS.values():
        assert len(set(parts)) == len(parts) and all(data.PART_ID.match(p) for p in parts)
    assert len(data.PART_SETS["common and special"]) == 100


def test_photos_in_memory_are_limited(ctx, data, monkeypatch):
    a, b = ctx.parts[:2]
    add_photos(ctx, "train", a, 9)
    assert len(data.load_photos("train", [a])[a]) == 9 and len(data.load_photos("train", [a], limit=4)[a]) == 4
