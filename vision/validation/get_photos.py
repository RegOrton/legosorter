"""Turn the public "Images of LEGO bricks" archive into train and test photo folders.

Source: T. M. Boinski, "Images of LEGO bricks", Gdansk University of Technology,
https://mostwiedzy.pl/en/open-research-data/images-of-lego-bricks,621102628628263-0
(1.6 GB, licence CC BY: credit the author if you publish anything made with it).

    curl -L -o photos.zip "https://mostwiedzy.pl/en/open-research-data/images-of-lego-bricks,621102628628263-0/download"
    python -m validation.get_photos photos.zip data/real_photos

Writes <out>/train/<part>/*.jpg and <out>/test/<part>/*.jpg. The photos are split by
the time they were taken, so near-identical shots do not land on both sides. The same
physical brick can still appear in both, which flatters scores a little.
"""
import argparse
import re
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

# Common parts with enough photos. Archive folders that merge two part numbers use the first.
DEFAULT_PARTS = ("2357 3001 3002 3003 3004 3005 3009 3010 3020 3021 3022 3023 3024 3034 3039 3040b "
                 "3069b 3622 3710 3832 15068 15573 85984 87079").split()
MAX_SIDE = 320


def taken_at(name):
    """Milliseconds from names such as lwEh_D3_1620639332132.jpg."""
    found = re.search(r"(\d{12,})", PurePosixPath(name).stem)
    return int(found.group(1)) if found else 0


def split_by_time(names, test_share=0.3):
    """Earlier photos for training, later ones for testing, never cutting inside one second."""
    names = sorted(names, key=lambda n: (taken_at(n), n))
    cut = int(len(names) * (1 - test_share))
    while 0 < cut < len(names) and taken_at(names[cut]) - taken_at(names[cut - 1]) < 1000:
        cut += 1
    return names[:cut], names[cut:]


def thin(names, limit):
    """At most `limit` names, spread evenly over the session."""
    if len(names) <= limit:
        return names
    return [names[i] for i in np.linspace(0, len(names) - 1, limit).astype(int)]


def extract(archive, out, parts=DEFAULT_PARTS, train_limit=150, test_limit=40):
    counts = {}
    with zipfile.ZipFile(archive) as z:
        by_part = defaultdict(list)
        for name in z.namelist():
            if name.lower().endswith(".jpg"):
                by_part[PurePosixPath(name).parent.name.split("_")[0]].append(name)
        for part in parts:
            train, test = split_by_time(by_part.get(part, []))
            if not train or not test:
                raise ValueError(f"The archive has too few photos of {part}")
            chosen = {"train": thin(train, train_limit), "test": thin(test, test_limit)}
            for split, names in chosen.items():
                folder = Path(out) / split / part
                folder.mkdir(parents=True, exist_ok=True)
                for i, name in enumerate(names):
                    image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Cannot read {name}")
                    k = MAX_SIDE / max(image.shape[:2])
                    if k < 1:
                        image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(folder / f"{i:04d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            counts[part] = {k: len(v) for k, v in chosen.items()}
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--parts", help="comma-separated part ids (default: 24 common parts)")
    a = p.parse_args()
    for part, n in extract(a.archive, a.out, a.parts.split(",") if a.parts else DEFAULT_PARTS).items():
        print(f"{part}: {n['train']} train, {n['test']} test")
