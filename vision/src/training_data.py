"""
Training images: ray-traced drawings and real photos, varied so the model learns shape.

A source has `parts` (list of part ids) and `sample(part, rng)`, which returns one
224x224 BGR training image. train.py and build_reference_db.py both use these.
"""

import csv
import logging
import os
import re
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from brick_tracker import crop_brick

logger = logging.getLogger(__name__)

SIZE = 224
VIEWS_PER_PART = 252
TEST_VIEWS = 12  # of those, never trained on
PHOTO_SHARE = 0.35  # of the images of a part that has photos
PHOTOS_AT_ONCE = 12000  # of all parts together, from each kind of photos. They stay in memory, some 0.4 MB each
CUT_OUT_SHARE = 0.85  # of the photos shown: with another background, and mostly another colour

# Common parts, all with photos in the public archive that get_real_photos.py reads
DEFAULT_PARTS = ("2357 3001 3002 3003 3004 3005 3009 3010 3020 3021 3022 3023 3024 3034 3039 3040b "
                 "3069b 3622 3710 3832 15068 15573 85984 87079").split()
# 76 more that turn up often: special bricks, small plates and tiles, slopes, brackets and Technic. See PART_SETS
SPECIAL_PARTS = (
    "3008 2456 3007 3941 3062b 4070 87087 47905 26604 11211 2458 6232 6249 30000 2653 30136 2877 98283 30236 95820 "
    "60475b 60476 2921 3623 3666 3460 3795 2420 6141 85861 4032a 18674 87580 60478 48336 63868 14704 14418 44302a "
    "44301a 60470b 11476 92280 61252 41740 3070b 63864 2431 3068b 2412b 98138 14769 3038 3298 54200 11477 60481a "
    "3665a 3660b 93273 50950 99780 44728 99207 3700 32000 3701 6541 3749 2780 32523 32316 32140 3659 4490 4589").split()
# Sets to choose from in Settings
PART_SETS = {"common": DEFAULT_PARTS, "common and special": DEFAULT_PARTS + SPECIAL_PARTS}
PART_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def base_dir(name):
    """The data, output or input folder, inside Docker or in a checkout."""
    docker = Path("/app") / name
    return docker if docker.exists() else Path(__file__).resolve().parent.parent / name


def ldraw_dir():
    """The LDraw parts library, or None."""
    for candidate in (os.environ.get("LDRAWDIR"), base_dir("data") / "ldraw"):
        if candidate and (Path(candidate) / "parts").is_dir():
            return Path(candidate)
    return None


def find_part_files(parts):
    """Map each part id to its .dat file: input/dat_files first, then the LDraw library."""
    library = ldraw_dir()
    folders = [base_dir("input") / "dat_files"] + ([library / "parts"] if library else [])
    found, missing = {}, []
    for part in parts:
        if not PART_ID.match(part):
            raise ValueError(f"'{part}' is not a part number")
        path = next((f / f"{part}.dat" for f in folders if (f / f"{part}.dat").exists()), None)
        if path:
            found[part] = path
        else:
            missing.append(part)
    if missing:
        raise ValueError(f"No LDraw file for: {', '.join(missing)}. Looked in {', '.join(map(str, folders))}")
    return found


# --- Drawing one training image ---------------------------------------------------------------

def turn(bgra, angle):
    """Rotate a cut-out in the image plane and trim it."""
    h, w = bgra.shape[:2]
    side = int(np.hypot(h, w)) + 2
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    m[:, 2] += [(side - w) / 2, (side - h) / 2]
    return trim(cv2.warpAffine(bgra, m, (side, side), flags=cv2.INTER_LINEAR))


def trim(bgra):
    ys, xs = np.where(bgra[..., 3] > 127)
    if len(ys) == 0:
        raise ValueError("The render is empty")
    return bgra[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def random_background(rng, side, belt=None):
    """
    A new background every time; with a few fixed ones the model memorises them.

    Args:
        belt: Picture of the empty belt. Half the backgrounds are cut from it if given
    """
    if belt is not None and min(belt.shape[:2]) > side and rng.random() < 0.5:
        y, x = rng.integers(belt.shape[0] - side), rng.integers(belt.shape[1] - side)
        patch = belt[y:y + side, x:x + side].astype(np.float32)
        return np.clip(patch * rng.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
    grain = rng.normal(0, 1, (side // 4 + 2, side // 4 + 2)).astype(np.float32)
    grain = cv2.resize(grain, (side, side), interpolation=cv2.INTER_CUBIC) * rng.uniform(0, 8)
    ramp = np.linspace(-1, 1, side, dtype=np.float32)
    ramp = ramp[None] * rng.uniform(-12, 12) + ramp[:, None] * rng.uniform(-12, 12)
    tint = rng.uniform(-8, 8, 3).astype(np.float32)
    return np.clip(rng.uniform(15, 245) + (grain + ramp)[..., None] + tint, 0, 255).astype(np.uint8)


def add_shadow(frame, bgra, x, y, rng):
    """A soft shadow on the belt beside the brick, whose top-left corner is at (x, y)."""
    h, w = bgra.shape[:2]
    mask = np.zeros(frame.shape[:2], np.float32)
    mask[y:y + h, x:x + w] = bgra[..., 3] / 255
    reach = max(h, w) * rng.uniform(0.03, 0.18)
    angle = rng.uniform(0, 2 * np.pi)
    move = np.float32([[1, 0, reach * np.cos(angle)], [0, 1, reach * np.sin(angle)]])
    mask = cv2.GaussianBlur(cv2.warpAffine(mask, move, mask.shape[::-1]), (0, 0), max(reach * 0.5, 0.5))
    return frame * (1 - rng.uniform(0.1, 0.6) * mask[..., None])


def compose(cut_out, rng, belt=None, tint=True):
    """
    One training image from a brick with transparency: random light, size, turn and belt.

    Args:
        cut_out: BGRA picture. White if it is to be tinted
        tint: Give it a random colour
    """
    bgra = turn(cut_out, rng.uniform(0, 360)).astype(np.float32)
    bgra[..., :3] = 255 * (bgra[..., :3] / 255) ** rng.uniform(0.6, 1.8)  # softer or harder lighting
    bgra[..., :3] *= rng.uniform(0.1, 1.0, 3).astype(np.float32) if tint else rng.uniform(0.7, 1.0)
    long_side = np.exp(rng.uniform(np.log(28), np.log(200)))  # a brick covers few pixels of a camera frame
    scale = long_side / max(bgra.shape[:2])
    bgra = cv2.resize(np.clip(bgra, 0, 255).astype(np.uint8), None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA)
    h, w = bgra.shape[:2]
    side = int(max(h, w) * 1.5) + 4
    x, y = (side - w) // 2, (side - h) // 2
    frame = add_shadow(random_background(rng, side, belt), bgra, x, y, rng)
    alpha = bgra[..., 3:].astype(np.float32) / 255
    frame[y:y + h, x:x + w] = alpha * bgra[..., :3] + (1 - alpha) * frame[y:y + h, x:x + w]
    if rng.random() < 0.3:
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
    frame = np.clip(frame + rng.normal(0, rng.uniform(0, 4), frame.shape), 0, 255).astype(np.uint8)
    dx, dy = rng.uniform(-0.05, 0.05, 2) * max(w, h)
    crop = crop_brick(frame, {"x": x + dx, "y": y + dy, "width": w, "height": h}, fill=rng.uniform(0.75, 0.92))
    return resize(crop)


def cut_out(image):
    """
    The brick in a square photo with a plain background.

    Photos of one part tend to share a colour and a background, and the model would learn those
    instead of the shape. Cut out, a brick can be given any other.

    Returns:
        BGRA picture trimmed to the brick, or None if it cannot be told from the background
    """
    work, rim = 128, 5
    small = cv2.resize(image, (work, work), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    border = np.ones((work, work), bool)
    border[rim:-rim, rim:-rim] = False
    # Colour counts more than lightness, because of the shadow
    differs = np.linalg.norm((lab - np.median(lab[border], axis=0)) * [0.5, 1.4, 1.4], axis=2)
    most = np.percentile(differs, 97)
    surely = differs > max(0.7 * most, 10)
    if surely.sum() < 50:
        return None
    labels = np.where(differs > max(0.35 * most, 6), cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[surely] = cv2.GC_FGD
    labels[border] = cv2.GC_BGD
    try:
        cv2.grabCut(small, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    mask = ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    outlines = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not outlines:
        return None
    outline = max(outlines, key=cv2.contourArea)
    mask = cv2.fillPoly(np.zeros_like(mask), [outline], 1)
    area = float(mask.sum())
    if not 0.08 * work ** 2 < area < 0.8 * work ** 2 or area < 0.7 * cv2.contourArea(cv2.convexHull(outline)):
        return None
    soft = cv2.resize(cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0), image.shape[1::-1])
    return trim(np.dstack([image, (soft * 255).astype(np.uint8)]))


def whiten(bgra):
    """The same brick in white, keeping its light and shade."""
    gray = cv2.cvtColor(bgra[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    brightest = max(np.percentile(gray[bgra[..., 3] > 127], 92), 20)
    gray = np.clip(gray / brightest * 235, 0, 255).astype(np.uint8)
    return np.dstack([gray, gray, gray, bgra[..., 3]])


def paste_photo(bgra, rng, belt=None):
    """One training image from a cut-out photo: on another background, and mostly in another colour."""
    if rng.random() < 0.6:
        return compose(whiten(bgra), rng, belt)
    if rng.random() < 0.5:
        bgra = np.dstack([bgra[..., rng.permutation(3)], bgra[..., 3]])
    return compose(bgra, rng, belt, tint=False)


def paint_drawing(drawing, rng, belt=None):
    """One training image from a ray-traced drawing (see brick_renderer.py)."""
    from brick_renderer import paint

    image, brick = paint(drawing, rng, lambda rng, side: random_background(rng, side, belt))
    ys, xs = np.nonzero(brick)
    box = {"x": xs.min(), "y": ys.min(), "width": np.ptp(xs) + 1, "height": np.ptp(ys) + 1}
    long_side = max(box["width"], box["height"])
    scale = np.exp(rng.uniform(np.log(45), np.log(SIZE))) / long_side  # a brick covers few pixels of a camera frame
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        box = {k: v * scale for k, v in box.items()}
        long_side *= scale
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    image = np.clip(image + rng.normal(0, rng.uniform(0, 4), image.shape), 0, 255).astype(np.uint8)
    for side in ("x", "y"):
        box[side] += rng.uniform(-0.05, 0.05) * long_side
    return resize(crop_brick(image, box, fill=rng.uniform(0.75, 0.92)))


def resize(image):
    shrink = image.shape[0] > SIZE
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def pad_square(image):
    """Pad to a square with the colour of the image border, without stretching the brick."""
    h, w = image.shape[:2]
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    side = max(h, w)
    out = np.empty((side, side, 3), np.uint8)
    out[:] = np.median(border, axis=0)
    y, x = (side - h) // 2, (side - w) // 2
    out[y:y + h, x:x + w] = image
    return resize(out)


def vary_photo(image, rng):
    """Vary a square photo: turn, zoom, light, colour and blur."""
    border = [float(c) for c in np.median(image[:4].reshape(-1, 3), axis=0)]
    m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), rng.uniform(0, 360), rng.uniform(0.75, 1.1))
    out = cv2.warpAffine(image, m, (SIZE, SIZE), borderValue=border).astype(np.float32)
    out = 255 * (out / 255) ** rng.uniform(0.6, 1.6) * rng.uniform(0.75, 1.0, 3).astype(np.float32)
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (5, 5), 0)
    if rng.random() < 0.3:
        out = out[..., rng.permutation(3)]  # swap channels: shape must not depend on colour
    return np.clip(out + rng.normal(0, rng.uniform(0, 4), out.shape), 0, 255).astype(np.uint8)


# --- Sources ----------------------------------------------------------------------------------

def drawing_path(cache_dir, part, seed, i):
    return Path(cache_dir) / part / f"{seed}_{i:03d}.png"


def draw_views(part_files, count, seed, cache_dir, progress=None):
    """
    Files with `count` ray-traced drawings of each part lying on a belt, seen from above: {part: [paths]}.

    They are kept in `cache_dir`, so only new ones take time on the next run.

    Args:
        progress: Called with (drawings done, drawings needed, part) after each part
    """
    from brick_renderer import Part

    views = {part: [drawing_path(cache_dir, part, seed, i) for i in range(count)] for part in part_files}
    missing = {part: [i for i, path in enumerate(paths) if not path.exists() or not path.stat().st_size]
               for part, paths in views.items()}
    done, total = 0, sum(map(len, missing.values()))
    with ThreadPoolExecutor(4) as pool:
        for part, numbers in missing.items():
            if numbers:
                shape = Part(part_files[part], ldraw_dir())
                (Path(cache_dir) / part).mkdir(parents=True, exist_ok=True)

                def draw(i):
                    unfinished = views[part][i].with_suffix(".part.png")
                    cv2.imwrite(str(unfinished), shape.draw(np.random.default_rng([seed, i])))
                    os.replace(unfinished, views[part][i])

                for start in range(0, len(numbers), 50):
                    chunk = numbers[start:start + 50]
                    list(pool.map(draw, chunk))
                    done += len(chunk)
                    if progress:
                        progress(done, total, part)
    return views


def missing_drawings(parts, count, seed=1):
    """How many drawings are still to be made."""
    folder = base_dir("data") / "drawings"
    return sum(not drawing_path(folder, part, seed, i).exists() for part in parts for i in range(count))


def drawing_seconds(part_file, tries=12):
    """How long one drawing takes on this machine when many are made."""
    from brick_renderer import Part

    shape = Part(part_file, ldraw_dir())
    with ThreadPoolExecutor(4) as pool:
        started = time.time()
        list(pool.map(lambda i: shape.draw(np.random.default_rng(i)), range(tries)))
        return (time.time() - started) / tries


def read_drawing(path):
    drawing = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if drawing is None:
        raise ValueError(f"Cannot read {path}. Delete it, and it is drawn again")
    return drawing


def load_photos(split, parts, folder="real_photos", limit=None):
    """
    Real photos of the given parts, as {part: [square images]}.

    Args:
        split: 'train' or 'test'
        folder: 'real_photos', 'belt_videos' (both downloaded) or 'belt_photos' (made with photo_capture.py)
        limit: Photos per part, spread evenly over all there are. Default: all
    """
    root = base_dir("data") / folder
    photos = {}
    for part in parts:
        paths = sorted((root / split / part).glob("*.jpg"))
        if limit and len(paths) > limit:
            paths = [paths[i] for i in np.linspace(0, len(paths) - 1, limit).astype(int)]
        images = [cv2.imread(str(p)) for p in paths]
        images = [pad_square(i) for i in images if i is not None]
        if images:
            photos[part] = images
    return photos


def load_checked_bricks(parts, limit=200):
    """
    Pictures of bricks whose part a person confirmed or corrected on the Inventory page: {part: [square images]}.

    Args:
        limit: Pictures per part, the newest first
    """
    path = base_dir("output") / "inventory.db"
    if not path.exists():
        return {}
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        photos = {}
        for part in parts:
            rows = db.execute("SELECT image FROM items WHERE checked AND part_id = ? AND image IS NOT NULL "
                              "ORDER BY id DESC LIMIT ?", (part, limit)).fetchall()
            images = [cv2.imdecode(np.frombuffer(row[0], np.uint8), cv2.IMREAD_COLOR) for row in rows if row[0]]
            images = [pad_square(i) for i in images if i is not None]
            if images:
                photos[part] = images
        return photos
    except sqlite3.OperationalError as e:  # records of an earlier version, not opened by the app yet
        logger.warning(f"Could not read the checked bricks: {e}")
        return {}
    finally:
        db.close()


def load_belt():
    """The part of the calibrated background that shows the belt, or None."""
    path = base_dir("output") / "calibration_bg.npy"
    if not path.exists():
        return None
    from settings_manager import get_settings_manager

    belt = np.clip(np.load(str(path)), 0, 255).astype(np.uint8)
    h, w = belt.shape[:2]
    left, top, right, bottom = get_settings_manager().get("detector", {}).get("belt_region", (0, 0, 1, 1))
    return belt[int(top * h):int(np.ceil(bottom * h)), int(left * w):int(np.ceil(right * w))]


class RenderSource:
    """Ray-traced drawings, mixed with real photos and pictures from belts for the parts that have them."""

    def __init__(self, parts, views=None, seed=1, progress=None):
        self.parts = list(dict.fromkeys(parts))
        self.belt = load_belt()
        limit = max(PHOTOS_AT_ONCE // len(self.parts), 40)
        self.photos = self._with_cut_outs(load_photos("train", self.parts, limit=limit))
        self.belt_videos = self._with_cut_outs(load_photos("train", self.parts, "belt_videos", limit))
        belt_photos, checked = load_photos("train", self.parts, "belt_photos", limit), load_checked_bricks(self.parts)
        self.checked = sum(map(len, checked.values()))
        self.belt_photos = self._with_cut_outs({p: belt_photos.get(p, []) + checked.get(p, [])
                                                for p in self.parts if p in belt_photos or p in checked})
        views = draw_views(find_part_files(self.parts), views or VIEWS_PER_PART, seed,
                           base_dir("data") / "drawings", progress)
        self.views = {p: v[:-TEST_VIEWS] for p, v in views.items()}
        self.test_views = {p: v[-TEST_VIEWS:] for p, v in views.items()}

    @staticmethod
    def _with_cut_outs(photos):
        """{part: [(photo, its cut-out or None)]}"""
        with ThreadPoolExecutor(4) as pool:
            return {part: list(zip(images, pool.map(cut_out, images))) for part, images in photos.items()}

    def sample(self, part, rng):
        kinds = [k[part] for k in (self.photos, self.belt_videos, self.belt_photos) if part in k]
        if kinds and rng.random() < PHOTO_SHARE:
            photos = kinds[rng.integers(len(kinds))]
            photo, brick = photos[rng.integers(len(photos))]
            if brick is not None and rng.random() < CUT_OUT_SHARE:
                return paste_photo(brick, rng, self.belt)
            return vary_photo(photo, rng)
        views = self.views[part]
        return paint_drawing(read_drawing(views[rng.integers(len(views))]), rng, self.belt)

    def test_images(self, part, rng):
        """Images made from drawings the model has not been trained on."""
        return [paint_drawing(read_drawing(view), rng, self.belt) for view in self.test_views[part]]

    def count(self, part):
        return len(self.views[part]) + sum(len(k.get(part, [])) for k in (self.photos, self.belt_videos, self.belt_photos))


class ImageSource:
    """Ready-made pictures on a plain background, as {part: [paths]}."""

    def __init__(self, images, load=None):
        self.images = {p: i for p, i in sorted(images.items()) if i}
        self.parts = list(self.images)
        self.load = load

    def sample(self, part, rng):
        path = self.images[part][rng.integers(len(self.images[part]))]
        if self.load:
            return resize(self.load(path))
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        return vary_photo(pad_square(image), rng)

    def test_images(self, part, rng):
        """New variations. These datasets have too few pictures to keep some back."""
        return [self.sample(part, rng) for _ in range(TEST_VIEWS)]

    def count(self, part):
        return len(self.images[part])


def ldraw_source():
    """Pictures made by generate_ldraw_dataset.py, named {part}_c{color}_v{view}.jpg."""
    folder = base_dir("data") / "ldraw_renders"
    images = defaultdict(list)
    for path in sorted(folder.glob("*.jpg")):
        match = re.match(r"^(.+?)_c\d+_v\d+\.jpg$", path.name)
        if match:
            images[match.group(1)].append(path)
    if not images:
        raise ValueError("LDraw renders not found. Run generate_ldraw_dataset.py first.")
    return ImageSource(images)


def rebrickable_source():
    """Pictures from ingest_rebrickable.py, grouped by part number whatever their colour."""
    from synthesizer import LegoSynthesizer

    root = base_dir("data")
    table = root / "rebrickable" / "elements.csv"
    if not table.exists():
        raise ValueError("Rebrickable data not found. Run ingest_rebrickable.py first.")
    files = {p.stem: p for p in (root / "rebrickable" / "images" / "elements").glob("*.jpg")}
    images = defaultdict(list)
    with open(table, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["element_id"] in files:
                images[row["part_num"]].append(files[row["element_id"]])
    if not images:
        raise ValueError("No Rebrickable pictures found. Run ingest_rebrickable.py first.")
    return ImageSource(images, LegoSynthesizer(root / "backgrounds", output_size=(SIZE, SIZE)).generate_sample)


# --- Preparing images for the model -------------------------------------------------------------

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(images):
    """BGR images to a normalised batch, the same way inference.py prepares them."""
    import torch

    batch = (np.stack(images)[..., ::-1].astype(np.float32) / 255 - _MEAN) / _STD
    return torch.from_numpy(batch.transpose(0, 3, 1, 2).copy())


def embed(model, images, device, batch=64):
    import torch

    with torch.no_grad():
        return np.concatenate([model(to_tensor(images[i:i + batch]).to(device)).cpu().numpy()
                               for i in range(0, len(images), batch)])
