"""Shared steps: choosing parts, training with the production code, building test images."""
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from .ldview import FakeLDView, ldview_installed
from .parts import COLORS, SYNTHETIC_PARTS, UNKNOWN_PARTS, write_library
from .render import FRAME_H, FRAME_W, PIXELS_PER_LDU, Belt, Camera, ReferenceRenderer, square_crop

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class Context:
    sandbox: object
    library: Path
    parts: list
    unknown: list
    synthetic: bool
    renderer: ReferenceRenderer = None
    notes: list = field(default_factory=list)
    real_ldview: bool = False


def make_context(sandbox, ldraw_dir=None, parts=None, unknown=None, allow_real_ldview=True):
    """Set up the parts library and the LDView program (or its stand-in)."""
    if ldraw_dir:
        library, synthetic = Path(ldraw_dir).resolve(), False
        parts = parts or sorted(p.stem for p in (sandbox.original_src.parent / "input" / "dat_files").glob("*.dat"))
        unknown = unknown or []
    else:
        if parts:
            raise ValueError("--parts needs --ldraw-dir (the built-in parts are fixed)")
        library, synthetic = write_library(sandbox.root / "ldraw"), True
        parts, unknown = list(SYNTHETIC_PARTS), list(UNKNOWN_PARTS)
    os.environ["LDRAWDIR"] = str(library)
    parser = sandbox.load("ldraw_parser").LDrawParser(library)
    ctx = Context(sandbox, library, list(parts), list(unknown), synthetic, ReferenceRenderer(parser))
    for p in ctx.parts + ctx.unknown:
        ctx.renderer.mesh(f"{p}.dat")  # fail early if a part is missing
    for old in sandbox.dat_dir.glob("*.dat"):
        old.unlink()
    for p in ctx.parts:
        shutil.copy(library / "parts" / f"{p}.dat", sandbox.dat_dir)
    ctx.real_ldview = allow_real_ldview and ldview_installed()
    if not ctx.real_ldview:
        sandbox.load("ldview_renderer").subprocess = FakeLDView(ctx.renderer)
        ctx.notes.append("LDView is not installed; a stand-in renderer drew its images.")
    return ctx


def color_rgb(code):
    return tuple(bytes.fromhex(COLORS[code][1]))


def train_production(ctx, dataset="ldview", epochs=10, batch_size=48, images_per_part=None, photos=None, timeout=7200):
    """Run the app's own training in the sandbox. `photos`: folder of real crops, <part>/*.jpg."""
    sb = ctx.sandbox
    if photos:
        shutil.copytree(photos, sb.data / "real_photos" / "train", dirs_exist_ok=True)
    if dataset == "ldraw":
        sb.load("ldraw_renderer").generate_training_images(
            ctx.library, sb.data / "ldraw_renders", [f"{p}.dat" for p in ctx.parts], [4, 1, 14, 15], 30)
    train = sb.load("train")
    ok, message = train.training_manager.start_training(
        epochs=epochs, batch_size=batch_size, dataset_type=dataset, parts=ctx.parts,
        limit=images_per_part and images_per_part * len(ctx.parts))
    if not ok:
        raise RuntimeError(message)
    thread = train.training_manager.thread
    thread.join(timeout)
    if thread.is_alive():
        train.training_manager.stop_training()
        raise TimeoutError(f"Training was still running after {timeout}s")
    errors = [m for m in train.state.logs if m.startswith("ERROR")]
    if errors or not sb.checkpoint.exists():
        raise RuntimeError("Training failed: " + "; ".join(errors or train.state.logs[-3:]))
    losses = [h["loss"] for h in train.state.loss_history]
    return {"dataset": dataset, "epochs": epochs, "loss_per_epoch": losses, "loss_drop": losses[0] - losses[-1],
            "own_test": train.state.result,
            "real_training_photos": sum(1 for _ in (sb.data / "real_photos" / "train").glob("*/*.jpg"))}


def load_model(ctx, checkpoint=None):
    net = ctx.sandbox.load("model").LegoEmbeddingNet(embedding_dim=128, pretrained=False)
    if checkpoint:
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return net.eval()


def embed(model, images, batch=32):
    """Embed BGR images, preprocessed as src/inference.py does it."""
    out = []
    for i in range(0, len(images), batch):
        x = np.stack([(cv2.resize(im, (224, 224))[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD
                      for im in images[i:i + batch]])
        with torch.no_grad():
            out.append(model(torch.from_numpy(x.transpose(0, 3, 1, 2))).cpu().numpy())
    return np.concatenate(out)


def part_sprite(ctx, part, color, azimuth, x=FRAME_W / 2, camera=None):
    """A brick as the camera sees it when it is at belt position x."""
    elevation, az = (camera or Camera()).view(x, azimuth)
    return ctx.renderer.render(f"{part}.dat", color_rgb(color), elevation, az, scale=PIXELS_PER_LDU)


def held_out_crops(ctx, per_part, seed, belt_gray=60):
    """Tight crops of bricks on a belt, at random angles, colours and camera heights."""
    rng = np.random.default_rng(seed)
    belt, images, labels, shown = Belt(gray=belt_gray, seed=seed), [], [], []
    colors = list(COLORS)
    for part in ctx.parts:
        for i in range(per_part):
            cx, cy = FRAME_W / 2 + rng.uniform(-60, 60), FRAME_H / 2 + rng.uniform(-40, 40)
            sprite = part_sprite(ctx, part, colors[i % len(colors)], rng.uniform(0, 360), cx,
                                 Camera(rng.uniform(40, 60)))
            frame = belt.frame([(sprite, cx, cy)])
            h, w = sprite.shape[:2]
            images.append(square_crop(frame, cx - w / 2, cy - h / 2, w, h))
            labels.append(part)
            shown.append(COLORS[colors[i % len(colors)]][0])
    return images, labels, shown


def jpeg_grid(rows, size=112):
    """Contact sheet from rows of BGR images."""
    width = max(len(r) for r in rows)
    blank = np.full((size, size, 3), 255, np.uint8)
    return np.vstack([np.hstack([cv2.resize(i, (size, size)) for i in r] + [blank] * (width - len(r)))
                      for r in rows])


