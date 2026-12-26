"""Positive control: can anything pass these checks?

Trains the same network with the known problems fixed: varied colours and
lighting, studs-up views, tight crops and a classification loss. If this passes
and the production model does not, production is at fault, not the test.

Training images come from LDView alone; the test images come from a different
renderer. camera_share mixes in images from the simulated camera itself (at other
angles than the test images), standing in for photos from your own camera.
"""
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from .ldview import FakeLDView
from .photos import load_crops
from .pipeline import MEAN, STD, load_model
from .render import paste, square_crop


def random_latitude(ctx, rng):
    """Real bricks land any way up, so real parts are drawn from every side; the simulated ones sit studs up."""
    return rng.uniform(25, 75) if ctx.synthetic else np.degrees(np.arcsin(rng.uniform(-1, 1)))


def ldview_sprites(ctx, per_part, seed):
    """Tight BGRA LDView renders per part, in light grey so any colour can be applied."""
    rng = np.random.default_rng(seed)
    folder = ctx.sandbox.root / "control"
    folder.mkdir(exist_ok=True)
    run = subprocess.run if ctx.real_ldview else FakeLDView(ctx.renderer).run
    jobs = [(p, i, random_latitude(ctx, rng), rng.uniform(0, 360)) for p in ctx.parts for i in range(per_part)]

    def render(job):
        part, i, lat, lon = job
        out = folder / f"{seed}_{part}_{i}.png"
        run(["ldview", str(ctx.library / "parts" / f"{part}.dat"), f"-SaveSnapshot={out}", "-SaveWidth=224",
             "-SaveHeight=224", f"-cg{lat},{lon}", "-ca0.1", "-SaveAlpha=1", "-AutoCrop=0",
             "-DefaultColor3=0xFFFFFF", f"-LDrawDir={ctx.library}"], capture_output=True, timeout=60)
        image = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape[2] != 4:
            raise RuntimeError(f"LDView produced no usable image for {part}")
        ys, xs = np.where(image[..., 3] > 0)
        return part, image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    with ThreadPoolExecutor(4) as pool:
        done = list(pool.map(render, jobs))
    return {p: [im for q, im in done if q == p] for p in ctx.parts}


def camera_sprites(ctx, per_part, seed):
    """The same, drawn by the simulated camera's renderer."""
    rng = np.random.default_rng(seed)
    return {p: [ctx.renderer.render(f"{p}.dat", (255, 255, 255), random_latitude(ctx, rng), rng.uniform(0, 360), fit=200)
                for _ in range(per_part)] for p in ctx.parts}


def sprite_set(ctx, per_part, seed, camera_share):
    n = round(per_part * camera_share)
    a = ldview_sprites(ctx, per_part - n, seed) if n < per_part else {p: [] for p in ctx.parts}
    b = camera_sprites(ctx, n, seed)
    return {p: a[p] + b[p] for p in ctx.parts}


def random_background(rng, side):
    """A new belt every time; with a few fixed ones the network memorises them."""
    grain = rng.normal(0, 1, (side // 4 + 2, side // 4 + 2)).astype(np.float32)
    grain = cv2.resize(grain, (side, side), interpolation=cv2.INTER_CUBIC) * rng.uniform(0, 8)
    ramp = np.linspace(-1, 1, side, dtype=np.float32)
    ramp = ramp[None] * rng.uniform(-12, 12) + ramp[:, None] * rng.uniform(-12, 12)
    tint = rng.uniform(-8, 8, 3).astype(np.float32)
    return np.clip(rng.uniform(15, 245) + (grain + ramp)[..., None] + tint, 0, 255).astype(np.uint8)


def turn(bgra, angle):
    """Rotate a sprite in the image plane and trim it."""
    h, w = bgra.shape[:2]
    side = int(np.hypot(h, w)) + 2
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    m[:, 2] += [(side - w) / 2, (side - h) / 2]
    out = cv2.warpAffine(bgra, m, (side, side), flags=cv2.INTER_LINEAR)
    ys, xs = np.where(out[..., 3] > 127)
    return out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def augment_photo(image, rng):
    """Vary a real, already square photo: turn, zoom, light, colour, blur."""
    border = [float(c) for c in np.median(image[:4].reshape(-1, 3), axis=0)]
    m = cv2.getRotationMatrix2D((112, 112), rng.uniform(0, 360), rng.uniform(0.75, 1.1))
    out = cv2.warpAffine(image, m, (224, 224), borderValue=border).astype(np.float32)
    out = 255 * (out / 255) ** rng.uniform(0.6, 1.6) * rng.uniform(0.75, 1.0, 3).astype(np.float32)
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (5, 5), 0)
    if rng.random() < 0.3:
        out = out[..., rng.permutation(3)]  # swap channels: brick shape must not depend on colour
    return np.clip(out + rng.normal(0, rng.uniform(0, 4), out.shape), 0, 255).astype(np.uint8)


def shadow(frame, bgra, cx, cy, rng):
    """A soft shadow on the belt beside the brick."""
    h, w = bgra.shape[:2]
    mask = np.zeros(frame.shape[:2], np.float32)
    x, y = int(cx - w / 2), int(cy - h / 2)
    mask[y:y + h, x:x + w] = bgra[..., 3] / 255
    reach = max(h, w) * rng.uniform(0.03, 0.18)
    angle = rng.uniform(0, 2 * np.pi)
    mask = cv2.warpAffine(mask, np.float32([[1, 0, reach * np.cos(angle)], [0, 1, reach * np.sin(angle)]]),
                          mask.shape[::-1])
    mask = cv2.GaussianBlur(mask, (0, 0), max(reach * 0.5, 0.5))
    return (frame * (1 - rng.uniform(0.1, 0.6) * mask[..., None])).astype(np.uint8)


def compose(sprite, rng, any_pose=False):
    """One training image: random lighting, colour, size, belt, crop jitter, blur and noise."""
    bgra = (turn(sprite, rng.uniform(0, 360)) if any_pose else sprite).astype(np.float32)
    bgra[..., :3] = 255 * (bgra[..., :3] / 255) ** rng.uniform(0.6, 1.8)  # softer or harder lighting
    bgra[..., :3] *= rng.uniform(0.1, 1.0, 3).astype(np.float32)
    long_side = np.exp(rng.uniform(np.log(28), np.log(200)))  # bricks cover few pixels in a real frame
    scale = long_side / max(bgra.shape[:2])
    bgra = cv2.resize(np.clip(bgra, 0, 255).astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = bgra.shape[:2]
    side = int(max(h, w) * 1.5) + 4
    frame = random_background(rng, side)
    if any_pose:
        frame = shadow(frame, bgra, side / 2, side / 2, rng)
    paste(frame, bgra, side / 2, side / 2)
    if rng.random() < 0.3:
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
    frame = np.clip(frame + rng.normal(0, rng.uniform(0, 4), frame.shape), 0, 255).astype(np.uint8)
    dx, dy = rng.uniform(-0.05, 0.05, 2) * max(w, h)
    return square_crop(frame, (side - w) / 2 + dx, (side - h) / 2 + dy, w, h, fill=rng.uniform(0.75, 0.92))


def _tensor(images):
    x = (np.asarray(images)[..., ::-1].astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def train_control(ctx, steps=800, views=120, batch=None, seed=7, camera_share=0.0,
                  photos=None, photo_share=0.5):
    """`photos`: folder of real training crops, <part>/*.jpg, used for `photo_share` of each batch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sprites = sprite_set(ctx, views, seed, camera_share)
    n = len(ctx.parts)
    batch = batch or max(32, 2 * n)
    real = {}
    if photos:
        for image, part in zip(*load_crops(photos, ctx.parts)):
            real.setdefault(part, []).append(image)

    def example(part, sprite=None):
        if real and sprite is None and rng.random() < photo_share:
            return augment_photo(real[part][rng.integers(len(real[part]))], rng)
        return compose(sprites[part][rng.integers(views)] if sprite is None else sprite, rng, not ctx.synthetic)

    model = load_model(ctx)
    try:
        import torchvision.models as models
        weights = models.MobileNet_V3_Small_Weights.DEFAULT.get_state_dict(progress=False)
        own = model.backbone.state_dict()
        model.backbone.load_state_dict({k: weights[k] if weights[k].shape == v.shape else v for k, v in own.items()})
    except Exception:
        ctx.notes.append("ImageNet weights were unavailable, so the control started from random weights.")
    model.train()
    for m in model.modules():  # the default momentum of 0.01 needs thousands of steps to settle
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = 0.1
    centres = torch.nn.Parameter(torch.randn(n, 128))
    opt = torch.optim.AdamW([*model.parameters(), centres], lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    losses = []
    for _ in range(steps):
        which = rng.permutation(np.arange(max(batch, n)) % n)[:batch]
        images = [example(ctx.parts[k]) for k in which]
        cosine = model(_tensor(images)) @ torch.nn.functional.normalize(centres, dim=1).T
        loss = torch.nn.functional.cross_entropy(cosine * 16, torch.from_numpy(which))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    torch.save(model.state_dict(), ctx.sandbox.checkpoint)
    # A reference database in the production format, from fresh views.
    model.eval()
    fresh, refs = sprite_set(ctx, 12, seed + 1, camera_share), []
    for p in ctx.parts:
        with torch.no_grad():
            views_of_part = [example(p, s) for s in fresh[p] for _ in range(4)]
            views_of_part += [example(p) for _ in range(48)] if real else []
            refs.append(model(_tensor(views_of_part)).mean(0).numpy())
    np.savez(ctx.sandbox.reference_db, part_ids=ctx.parts, embeddings=np.array(refs), metadata=[{} for _ in ctx.parts])
    k = max(steps // 10, 1)
    return {"dataset": f"control ({camera_share:.0%} camera-like images)", "steps": steps, "real_training_photos": sum(map(len, real.values())),
            "loss_drop": float(np.mean(losses[:k]) - np.mean(losses[-k:])), "loss_per_epoch": losses[::k]}
