"""Turn the public "Images of LEGO bricks" archive into train and test photo folders.

Source: T. M. Boinski, "Images of LEGO bricks", Gdansk University of Technology,
https://mostwiedzy.pl/en/open-research-data/images-of-lego-bricks,621102628628263-0
(1.6 GB, licence CC BY: credit the author if you publish anything made with it).

    python3 src/get_real_photos.py                       # download, then use the parts in your settings
    python3 src/get_real_photos.py --archive photos.zip  # if you downloaded it yourself

Writes data/real_photos/train/<part>/*.jpg, which training uses by itself, and
data/real_photos/test/<part>/*.jpg, which it is scored on. The photos are split by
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
import requests

from training_data import base_dir

URL = "https://mostwiedzy.pl/en/open-research-data/images-of-lego-bricks,621102628628263-0/download"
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


# Folders whose number means another part in the LDraw library
OTHER_NUMBERS = {"30237b": "95820", "3673_2780": "2780"}


def folder_part(folder, parts):
    """
    Which of `parts` a folder of the archive shows, or None.

    Folders such as 3003_6223 hold two part numbers that look alike; the first is used. The archive leaves out letters
    that LDraw adds for the mould, as in 3068 for 3068b.
    """
    number = OTHER_NUMBERS.get(folder) or folder.split("_")[0]
    if number in parts:
        return number
    return next((p for p in parts if p[:-1] == number and p[-1].isalpha()), None)


def extract(archive, out, parts, train_limit=400, test_limit=40):
    counts = {}
    with zipfile.ZipFile(archive) as z:
        by_part = defaultdict(list)
        for name in z.namelist():
            if name.lower().endswith(".jpg"):
                by_part[folder_part(PurePosixPath(name).parent.name, parts)].append(name)
        for part in parts:
            train, test = split_by_time(by_part.get(part, []))
            if not train or not test:
                counts[part] = {"train": 0, "test": 0}
                continue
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


def download(path, url=URL):
    """Fetch an archive, by default the photos (1.6 GB)."""
    unfinished = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total, done, shown = int(r.headers.get("Content-Length", 0)), 0, -1
        with open(unfinished, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and done * 20 // total > shown:
                    shown = done * 20 // total
                    print(f"Downloading: {shown * 5}%", flush=True)
    unfinished.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archive", type=Path, help="the zip file, if you already have it")
    p.add_argument("--out", type=Path, default=base_dir("data") / "real_photos")
    p.add_argument("--parts", help="comma-separated part ids (default: the parts in your settings)")
    a = p.parse_args()
    if a.parts:
        parts = a.parts.split(",")
    else:
        from settings_manager import get_settings_manager
        parts = get_settings_manager().get("parts")
    archive = a.archive or a.out.parent / "real_photos.zip"
    if not archive.exists():
        if a.archive:
            p.error(f"{archive} does not exist")
        archive.parent.mkdir(parents=True, exist_ok=True)
        download(archive)
    for part, n in extract(archive, a.out, parts).items():
        print(f"{part}: {n['train']} train, {n['test']} test" if n["train"] else f"{part}: no photos in the archive")


if __name__ == "__main__":
    main()
