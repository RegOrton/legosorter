"""Does the trained model tell parts apart?

Tests the embedding model alone, on clean crops, away from the detector, the
reference-database builder and the tracker.
"""
import numpy as np

from . import metrics
from .photos import load_crops, load_photos
from .pipeline import embed, held_out_crops, load_model
from .render import square_crop


def photo_crops(ctx, photo_dir):
    background, shots = load_photos(photo_dir)
    detector = ctx.sandbox.load("background_diff_detector").BackgroundDiffDetector()
    detector.calibrate(background, save_to_disk=False)
    images, labels, missed = [], [], 0
    for s in shots:
        if s["part"] not in ctx.parts:
            continue
        boxes = detector.detect(s["frame"])[0]
        if not boxes:
            missed += 1
            continue
        b = max(boxes, key=lambda b: b["area"])
        images.append(square_crop(s["frame"], b["x"], b["y"], b["width"], b["height"]))
        labels.append(s["part"])
    if not images:
        raise ValueError("The detector found no brick in any photo of a tested part")
    return images, labels, missed


def check_training(ctx, checkpoint, per_part=20, photo_dir=None, crop_dir=None, reference_db=None):
    model, untrained = load_model(ctx, checkpoint), load_model(ctx)
    """`reference_db`: compare against these stored embeddings instead of fresh simulated views."""
    gallery, gallery_labels, _ = held_out_crops(ctx, 12, seed=101)
    result, colors = {}, None
    if crop_dir:
        queries, labels = load_crops(crop_dir, ctx.parts, ctx.sandbox.load("training_data").pad_square)
    elif photo_dir:
        queries, labels, missed = photo_crops(ctx, photo_dir)
        result["photos_without_detection"] = missed
    else:
        queries, labels, colors = held_out_crops(ctx, per_part, seed=202)
    embedded = {}
    for key, net in (("model", model), ("untrained", untrained)):
        if key == "model" and reference_db:
            saved = np.load(reference_db, allow_pickle=True)
            names, protos = saved["part_ids"].tolist(), metrics.normalize(saved["embeddings"])
        else:
            names, protos = metrics.prototypes(embed(net, gallery), gallery_labels)
        result[key] = metrics.retrieval_report(embedded.setdefault(key, embed(net, queries)), labels, names, protos)
    if colors:
        names, protos = metrics.prototypes(embed(model, gallery), gallery_labels)
        ranked, _ = metrics.rank(embedded["model"], names, protos)
        result["per_colour_recall"] = {c: float(np.mean([r[0] == t for r, t, k in zip(ranked, labels, colors) if k == c]))
                                       for c in dict.fromkeys(colors)}
    result["top1"] = result["model"]["top1"]
    result["top1_ci95"] = metrics.wilson(round(result["top1"] * len(labels)), len(labels))
    result["worst_part_recall"] = result["model"]["worst_part_recall"]
    result["gain_over_untrained"] = result["top1"] - result["untrained"]["top1"]
    return result
