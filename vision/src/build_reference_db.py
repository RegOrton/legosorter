"""
Build the reference database: one averaged embedding per part, and how large the part can look.

Training does this by itself when it finishes. Run this script only to rebuild the
database for an existing model, for example after adding photos.
"""

import json
import logging
import os
from pathlib import Path

import numpy as np

import brick_size
from training_data import RenderSource, base_dir, embed, find_part_files, ldraw_dir

logger = logging.getLogger(__name__)

SAMPLES_PER_PART = 96


def reference_embeddings(model, source, device, samples_per_part=SAMPLES_PER_PART, seed=2):
    """Average embedding of `samples_per_part` fresh training images, for each part."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    rows = [embed(model, [source.sample(p, rng) for _ in range(samples_per_part)], device).mean(axis=0)
            for p in source.parts]
    model.train(was_training)
    return np.array(rows)


def part_sizes(parts):
    """How large each part can look, in mm: shape (parts, samples, 2). NaN for parts without an LDraw file."""
    sizes = np.full((len(parts), brick_size.SAMPLES, 2), np.nan, np.float32)
    for i, part in enumerate(parts):
        try:
            sizes[i] = brick_size.outline_sizes(*brick_size.load_shape(find_part_files([part])[part], ldraw_dir()))
        except ValueError as e:
            logger.warning(f"No size for {part}: {e}")
    return sizes


def save_reference_db(path, parts, embeddings, samples_per_part=SAMPLES_PER_PART):
    """Write the database in one step, so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part.npz")
    np.savez(str(unfinished), part_ids=list(parts), embeddings=embeddings, sizes=part_sizes(parts),
             metadata=[{"num_views": samples_per_part} for _ in parts])
    os.replace(unfinished, path)


def build_reference_database(parts, model_path, output_path, samples_per_part=SAMPLES_PER_PART):
    """Build and save the database for an existing model. Returns {'part_ids', 'embeddings'}."""
    import torch
    from model import LegoEmbeddingNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LegoEmbeddingNet(embedding_dim=128, pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    source = RenderSource(parts, progress=lambda n, total, part: logger.info(f"Rendered {part} ({n}/{total})"))
    embeddings = reference_embeddings(model, source, device, samples_per_part)
    save_reference_db(output_path, source.parts, embeddings, samples_per_part)
    logger.info(f"Saved {len(source.parts)} parts to {output_path}")
    return {"part_ids": source.parts, "embeddings": embeddings}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    models = base_dir("output") / "models"
    info = models / "lego_embedder_final.json"
    if info.exists():
        trained_parts = json.loads(info.read_text())["parts"]
    else:
        from settings_manager import get_settings_manager
        trained_parts = get_settings_manager().get("parts")
    build_reference_database(trained_parts, models / "lego_embedder_final.pth", base_dir("output") / "reference_db.npz")
