"""
Finds out what a brick is that the model was never taught, without asking anyone.

1. Narrow down: compare the outline along the belt with every part in a catalogue of some 3000 LDraw shapes.
2. Draw the best ones exactly as the brick lies under the camera: same place, turn and distance.
3. Compare those drawings with the pictures, edge by edge: studs, holes, ribs and clips.

Needs the calibrated camera, see brick_geometry.py. A person has the last word on the Inventory page.
"""

import base64
import logging
import os
import pickle
import re
import struct
import subprocess
import sys
import threading
from collections import deque
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import brick_geometry
import brick_size
from training_data import base_dir, ldraw_dir

logger = logging.getLogger(__name__)

LONGEST = 140  # mm; longer parts are left out
# First words of the names of parts that go on a belt. Left out: Duplo, minifigures, animals, electrics and the like
KINDS = set("Antenna Arch Ball Bar Boat Bracket Brick Car Cockpit Cone Crane Cylinder Dish Door Fence Flag Gate Hinge "
            "Lever Magnet Panel Plant Plate Propeller Rack Rock Roof Round Slope Staircase Support Tail Tap Technic "
            "Tile Turntable Wedge Wheel Window Wing".split())
# Prints, assemblies, unknown and unofficial numbers
SPECIAL = re.compile(r"p[0-9a-z]{2,}$|d\w{2}$|c\d\d[a-z]?$|^[us]\d")

VIEWS = 3  # places along the belt that are compared at first
KEEP = 60  # parts whose outlines fit best are drawn
WAYS = 4  # ways of lying that are drawn for each
SIZE = 96  # of those drawings
SHIFT = 4  # pixels by which picture and drawing may be apart
PICTURES = 3  # of the brick that are compared
OUTLINE_WEIGHT = 0.6  # what a mm of difference between the outlines counts, compared with the match of the edges


# --- The catalogue -------------------------------------------------------------------------------

def catalogue_parts(library):
    """[(part, name)] of the ordinary parts in the LDraw library."""
    found = []
    for path in sorted((Path(library) / "parts").glob("*.dat")):
        if SPECIAL.search(path.stem):
            continue
        with open(path, encoding="utf-8", errors="ignore") as f:
            name = " ".join(f.readline().split()[1:])
        if name[:1] not in "~=_|" and name.split()[0] in KINDS and "Sticker" not in name:
            found.append((path.stem, name))
    return found


def _places(job):
    library, part = job
    try:
        points, centre = brick_size.load_shape(Path(library) / "parts" / f"{part}.dat", Path(library))
        if np.ptp(points, axis=0).max() > LONGEST:
            return None
        return brick_geometry.resting_places(points, centre)
    except Exception as e:
        logger.warning(f"No shape for {part}: {e}")
        return None


def build(path, parts=None, workers=None, progress=None):
    """Work out how every part can lie, and save it. Takes some 5 minutes for 3000 parts, once."""
    from concurrent.futures import ProcessPoolExecutor

    library = ldraw_dir()
    if library is None:
        raise ValueError("The LDraw library was not found")
    parts = parts or catalogue_parts(library)
    numbers, names, owner, axes, offsets, sizes, points = [], [], [], [], [], [], []
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        for i, places in enumerate(pool.map(_places, [(str(library), p) for p, _ in parts], chunksize=8)):
            if progress and i % 100 == 0:
                progress(i, len(parts))
            if not places:
                continue
            for a, o, corners in places:
                owner.append(len(numbers))
                axes.append(a)
                offsets.append(o)
                sizes.append(len(corners))
                points.append(corners)
            numbers.append(parts[i][0])
            names.append(parts[i][1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part.npz")
    np.savez(str(unfinished), parts=numbers, names=names, owner=np.array(owner, np.int32), axes=np.array(axes),
             offsets=np.array(offsets), sizes=np.array(sizes, np.int32), points=np.concatenate(points))
    os.replace(unfinished, path)
    return len(numbers)


class Catalogue:
    def __init__(self, path):
        with np.load(str(path)) as saved:
            self.parts, self.names = saved["parts"].tolist(), saved["names"].tolist()
            self.owner, self.axes, self.offsets = saved["owner"], saved["axes"], saved["offsets"]
            self.shapes = np.split(saved["points"], np.cumsum(saved["sizes"])[:-1])
        self.flat = np.array([brick_size.rectangle(s[:, :2].copy()) for s in self.shapes])  # long and short side from above
        self.height = np.array([s[:, 2].max() for s in self.shapes])


@lru_cache(maxsize=300)
def _drawable(part):
    from brick_renderer import Part

    library = ldraw_dir()
    return Part(library / "parts" / f"{part}.dat", library)


# --- Finding a part ------------------------------------------------------------------------------

class Picture:
    """One picture of the brick, and where in the camera's picture it was cut out."""

    def __init__(self, crop, window, outline, view, turn=0.0):
        """
        Args:
            crop: Square BGR picture
            window: (left, top, side) in pixels of the camera's picture
            outline: Points (n, 2) around the brick there
            view: Result of `CameraPose.at`
            turn: From the main camera's directions on the belt to this one's, in radians
        """
        self.window, self.outline, self.view, self.turn = window, outline, view, turn
        gray = cv2.cvtColor(cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        # Logarithms, because an edge in the shade is as good as one in the light
        sharp = cv2.morphologyEx(np.log(gray.astype(np.float32) + 12), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
        self.edges = np.minimum(sharp / max(float(np.percentile(sharp, 95)), 0.05), 1.0)


def likeness(picture, edges, mask):
    """
    How well a drawing's edges match those of a picture: 1 for the same, 0 for no relation.

    Only the brick and its rim count, because the drawing has no shadow.
    """
    near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    inner = slice(SHIFT, -SHIFT)
    drawn, weight = cv2.GaussianBlur(edges.astype(np.float32), (0, 0), 1.0)[inner, inner], near[inner, inner]
    real = cv2.GaussianBlur(picture.edges, (0, 0), 1.0)
    total = max(float(weight.sum()), 1.0)

    def correlate(a, b):
        return cv2.matchTemplate(a, b.astype(np.float32), cv2.TM_CCORR)

    # Normalised correlation within the mask, for all small shifts at once
    drawn = (drawn - (drawn * weight).sum() / total) * weight
    spread = np.sqrt((drawn ** 2).sum())
    mean = correlate(real, weight) / total
    variance = np.maximum(correlate(real ** 2, weight) / total - mean ** 2, 1e-6) * total
    return float((correlate(real, drawn) / (spread * np.sqrt(variance) + 1e-6)).max())


def narrow_down(catalogue, seen, view, *more, keep=KEEP):
    """
    Parts whose outlines fit, best first: [(mm, number of the part, [(mm, number of the pose, turn)])].

    Args: See `brick_geometry.fits`
    """
    # Quick check with a ruler. From above, a brick looks at least as large as what it covers, and its height adds some
    sizes = []
    for s in seen:
        if s.whole == brick_geometry.DIRECTIONS:
            half = brick_geometry.DIRECTIONS // 2
            across = (s.reach[:half] + s.reach[half:]) * view.mm_per_pixel
            sizes.append((across.max(), across.min()))
    possible = np.arange(len(catalogue.shapes))
    if sizes:
        long_side, short_side = np.median(sizes, axis=0)
        diagonal = np.hypot(*catalogue.flat.T)
        possible = np.flatnonzero((diagonal < long_side * 1.15 + 1.5) & (diagonal + catalogue.height > long_side * 0.87 - 1.5) &
                                  (catalogue.flat[:, 1] < short_side * 1.2 + 1.5) &
                                  (catalogue.flat[:, 1] + catalogue.height > short_side * 0.8 - 1.5))
    few = seen[::max(len(seen) // VIEWS, 1)][:VIEWS]
    step = 2 * np.pi / brick_geometry.TURNS
    angles = np.arange(brick_geometry.TURNS) * step
    cameras = [(few, view, 0.0), *((s[::max(len(s) // VIEWS, 1)][:VIEWS], v, t) for s, v, t in more)]
    rough = np.array([np.mean([brick_geometry._differences(brick_geometry._turned(catalogue.shapes[i], angles + t), s, v)
                               for s, v, t in cameras], axis=0).min() for i in possible])
    by_part = {}
    for i in possible[np.argsort(rough)][:keep * 6]:
        by_part.setdefault(int(catalogue.owner[i]), []).append(int(i))
    found = []
    for part, poses in list(by_part.items())[:keep * 2]:
        ways = [(mm, poses[k], turn) for mm, k, turn in
                brick_geometry.fits([catalogue.shapes[i] for i in poses], seen, view, *more, promising=9.0)]
        found.append((min(ways)[0], part, sorted(ways)[:WAYS]))
    return sorted(found, key=lambda f: f[0])[:keep]


def compare(catalogue, candidates, pictures):
    """
    Rank candidates by how well their drawings match.

    Args:
        candidates: Result of `narrow_down`
        pictures: Picture objects

    Returns:
        [(score, number of the part, (mm, number of the pose, turn), likeness)], best first
    """
    ranked = []
    for _, part, ways in candidates:
        drawing = _drawable(catalogue.parts[part])
        best = None
        for mm, pose, turn in ways:
            match = []
            for p in pictures:
                place = brick_geometry.place_under(catalogue.shapes[pose], turn + p.turn, p.outline, p.view)
                edges, mask = drawing.edges(catalogue.axes[pose], catalogue.offsets[pose], turn + p.turn, place, p.view,
                                            p.window, SIZE)
                match.append(likeness(p, edges, mask) if mask.any() else 0.0)
            alike = float(np.mean(match))
            score = alike - OUTLINE_WEIGHT * mm
            if best is None or score > best[0]:
                best = (score, part, (mm, pose, turn), alike)
        ranked.append(best)
    return sorted(ranked, key=lambda r: -r[0])


def draw(catalogue, found, picture, color=(150, 150, 150), size=160):
    """A candidate drawn with light and shadow just as in a picture, to show beside it (BGR)."""
    _, part, (_, pose, turn), _ = found
    place = brick_geometry.place_under(catalogue.shapes[pose], turn + picture.turn, picture.outline, picture.view)
    layers = _drawable(catalogue.parts[part]).look(catalogue.axes[pose], catalogue.offsets[pose], turn + picture.turn, place,
                                                   picture.view, picture.window, np.random.default_rng(0), size)
    mask, sky, lamp = (layers[..., i].astype(np.float32) / 255 for i in range(3))
    light = (0.65 * cv2.GaussianBlur(sky, (3, 3), 0) + 0.5 * lamp)[..., None]
    surface = np.where(mask[..., None] > 0.5, np.float32(color), np.float32((215, 215, 215)))
    return np.clip(surface * light, 0, 255).astype(np.uint8)


def catalogue_path():
    return base_dir("output") / "catalogue.npz"


def find(catalogue, seen, view, more, pictures, color=(150, 150, 150), count=5):
    """
    The parts a brick could be.

    Args:
        seen, view, more: See `brick_geometry.fits`
        pictures: Picture objects
        color: BGR colour to draw them in

    Returns:
        [{'part', 'name', 'mm', 'likeness', 'image': drawing as JPEG data URI}], best first
    """
    ranked = compare(catalogue, narrow_down(catalogue, seen, view, *more), pictures)
    found, moulds = [], set()
    for candidate in ranked:
        _, part, (mm, _, _), alike = candidate
        mould = catalogue.parts[part].rstrip("abcdefghijklmnopqrstuvwxyz")  # 4085a and 4085c hardly differ
        if mould in moulds or len(found) == count:
            continue
        moulds.add(mould)
        jpeg = cv2.imencode(".jpg", draw(catalogue, candidate, pictures[len(pictures) // 2], color))[1].tobytes()
        found.append({"part": catalogue.parts[part], "name": catalogue.names[part], "mm": round(mm, 2),
                      "likeness": round(alike, 2), "image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()})
    return found


def pictures_of(looks, view, turn=0.0, count=PICTURES):
    """Picture objects from the `looks` of a brick (see brick_tracker.Views), spread over the way."""
    if len(looks) > count + 1:  # not the first and last, which are the most likely to be blurred or cut off
        looks = [looks[i] for i in np.unique(np.linspace(0, len(looks) - 1, count + 2).astype(int))[1:-1]]
    return [Picture(crop, window, outline, view, turn) for crop, window, outline in looks[:count]]


# --- In the background ----------------------------------------------------------------------------

WAITING = 200  # bricks at most


class Finder:
    """
    Looks up bricks one after another in a process of its own, so that counting the bricks is never disturbed.

    A search takes some seconds of one processor core.
    """

    def __init__(self, found, path=None):
        """
        Args:
            found: Called with (brick, result of `find`) for each brick
            path: Catalogue file. It is made when it is first needed
        """
        self.found = found
        self.message = None  # what it is doing or what went wrong
        self.asked = 0
        self.path = Path(path or catalogue_path())
        self._waiting = deque(maxlen=WAITING)
        self._wake = threading.Condition()
        self._thread = self._process = None
        self._broken = False

    @property
    def waiting(self):
        return len(self._waiting)

    def add(self, brick, evidence):
        """
        Look up a brick when its turn comes.

        Args:
            evidence: Arguments for `find`, after the catalogue
        """
        if self._broken:
            return
        with self._wake:
            self._waiting.append((brick, evidence))
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
            self._wake.notify()

    def _run(self):
        while not self._broken:
            with self._wake:
                while not self._waiting:
                    self._wake.wait()
                brick, evidence = self._waiting.popleft()
            try:
                answer = self._ask(evidence)
                self.asked += 1
                self.found(brick, answer)
            except EOFError:
                self._broken = True
                self.message = self.message or "The part finder stopped. Restart the vision service to try again"
                self._waiting.clear()
            except Exception as e:
                self.message = f"Could not look up a brick: {e}"
                logger.exception("Part finder")

    def _ask(self, evidence):
        if self._process is None:
            if not self.path.exists():
                self.message = "Preparing the catalogue of parts. This takes some minutes, once"
            self._process = subprocess.Popen([sys.executable, __file__, str(self.path)], stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE)
        _send(self._process.stdin, evidence)
        kind, answer = _receive(self._process.stdout)
        if kind == "unavailable":
            self.message = answer
            raise EOFError
        self.message = None
        if kind == "error":
            raise RuntimeError(answer)
        return answer

    def close(self):
        if self._process:
            self._process.kill()


def _send(stream, thing):
    data = pickle.dumps(thing)
    stream.write(struct.pack("<Q", len(data)) + data)
    stream.flush()


def _receive(stream):
    size = stream.read(8)
    if len(size) < 8:
        raise EOFError
    return pickle.loads(stream.read(struct.unpack("<Q", size)[0]))


def serve(path):
    """The process behind Finder: reads evidence from standard input and writes the answers to standard output."""
    answers, sys.stdout = sys.stdout.buffer, sys.stderr
    if hasattr(os, "nice"):
        os.nice(10)
    catalogue = None
    while True:
        try:
            evidence = _receive(sys.stdin.buffer)
        except EOFError:
            return
        try:
            if catalogue is None:
                import embreex  # noqa: F401
                if not Path(path).exists():
                    build(path)
                catalogue = Catalogue(path)
        except ImportError:
            _send(answers, ("unavailable", "Unknown bricks cannot be looked up here: the package embreex does not exist "
                                           "for the Raspberry Pi"))
            return
        except Exception as e:
            _send(answers, ("unavailable", f"Unknown bricks cannot be looked up: {e}"))
            return
        try:
            _send(answers, ("found", find(catalogue, **evidence)))
        except Exception as e:
            logger.exception("Part finder")
            _send(answers, ("error", str(e)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    serve(sys.argv[1] if len(sys.argv) > 1 else catalogue_path())
