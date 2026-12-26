"""Real camera frames for validation.

    <dir>/background.jpg          the empty belt
    <dir>/<part id>/<name>.jpg    full, uncropped frames of one brick
    <dir>/<part id>/<name>_a.jpg  optional pair: the same brick at two belt positions
    <dir>/<part id>/<name>_b.jpg
"""
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_crops(root, parts):
    """Photos already cropped to one brick: <dir>/<part id>/*.jpg. Returns square images and labels."""
    images, labels = [], []
    for part in parts:
        for path in sorted((Path(root) / part).glob("*")):
            if path.suffix.lower() in EXTENSIONS:
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Cannot read {path}")
                images.append(pad_square(image))
                labels.append(part)
    missing = sorted(set(parts) - set(labels))
    if missing:
        raise ValueError(f"No photos in {root} for: {', '.join(missing)}")
    return images, labels


def pad_square(image, size=224):
    """Pad to a square with the colour of the image border, without stretching the brick."""
    h, w = image.shape[:2]
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    side = max(h, w)
    out = np.empty((side, side, 3), np.uint8)
    out[:] = np.median(border, axis=0)
    y, x = (side - h) // 2, (side - w) // 2
    out[y:y + h, x:x + w] = image
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)


def load_photos(root):
    root = Path(root)
    background = next((cv2.imread(str(p)) for p in sorted(root.glob("background.*"))), None)
    if background is None:
        raise ValueError(f"{root}/background.jpg (the empty belt) is missing")
    shots = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS):
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Cannot read {path}")
            if frame.shape != background.shape:
                raise ValueError(f"{path} is {frame.shape[1]}x{frame.shape[0]}; the background is not")
            view = path.stem[-1] if path.stem[-2:] in ("_a", "_b") else None
            shots.append({"part": folder.name, "frame": frame, "view": view,
                          "name": path.stem[:-2] if view else path.stem, "path": str(path)})
    if not shots:
        raise ValueError(f"No photos found under {root}")
    return background, shots


def pairs(shots):
    grouped = {}
    for s in shots:
        if s["view"]:
            grouped.setdefault((s["part"], s["name"]), {})[s["view"]] = s["frame"]
    return [(part, g["a"], g["b"]) for (part, _), g in grouped.items() if len(g) == 2]
