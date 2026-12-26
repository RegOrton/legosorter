"""Does the network, the training loop and the reference database behave?"""
import threading
import time

import cv2
import numpy as np
import pytest
import torch
from conftest import known_defect

from validation.pipeline import train_production


@pytest.fixture
def renders(sandbox):
    folder = sandbox.data / "ldraw_renders"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for p in range(3):
        for v in range(2):
            cv2.imwrite(str(folder / f"p{p}_c1_v{v:02d}.jpg"), rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
    return folder


def finish(train, timeout=200):
    train.training_manager.thread.join(timeout)
    assert not train.training_manager.thread.is_alive()


def test_embeddings_are_unit_length_and_repeatable(sandbox):
    m = sandbox.load("model").LegoEmbeddingNet().eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a, b = m(x), m(x)
    assert a.shape == (2, 128) and torch.allclose(a.norm(dim=1), torch.ones(2), atol=1e-5) and torch.equal(a, b)


def test_every_layer_learns(sandbox):
    m = sandbox.load("model").LegoEmbeddingNet().train()
    e = m(torch.randn(6, 3, 64, 64))
    torch.nn.TripletMarginLoss()(e[:2], e[2:4], e[4:]).backward()
    assert not [n for n, p in m.named_parameters() if p.grad is None]


@pytest.mark.slow
def test_training_saves_a_changed_model(sandbox, renders):
    train = sandbox.load("train")
    train.training_manager.start_training(epochs=2, batch_size=6, dataset_type="ldraw")
    assert train.training_manager.start_training()[0] is False  # one run at a time
    finish(train)
    saved = {p.name for p in (sandbox.output / "models").iterdir()}
    assert saved == {"lego_embedder_epoch_1.pth", "lego_embedder_epoch_2.pth", "lego_embedder_final.pth"}
    one, two = (torch.load(sandbox.output / "models" / f"lego_embedder_epoch_{i}.pth") for i in (1, 2))
    assert any(not torch.equal(one[k], two[k]) for k in one)
    assert [h["epoch"] for h in train.state.loss_history] == [1, 2]
    assert all(np.isfinite(h["loss"]) for h in train.state.loss_history)
    assert train.state.is_running is False
    # A second run continues from the saved model.
    train.training_manager.start_training(epochs=1, batch_size=6, dataset_type="ldraw")
    finish(train)
    assert train.state.checkpoint_loaded is True


def test_training_without_data_reports_an_error(sandbox):
    train = sandbox.load("train")
    train.training_manager.start_training(epochs=1, dataset_type="ldraw")
    finish(train)
    assert any("ERROR" in m for m in train.state.logs) and train.state.is_running is False


@pytest.mark.slow
def test_ldview_training_runs_end_to_end(ctx):
    done = train_production(ctx, "ldview", epochs=1, batch_size=4, samples=4)
    assert len(done["loss_per_epoch"]) == 1 and ctx.sandbox.checkpoint.exists()


@pytest.mark.slow
@known_defect("each training batch leaves a preview thread running until training ends")
def test_training_does_not_pile_up_threads(sandbox, renders):
    train = sandbox.load("train")
    train.training_manager.start_training(epochs=2, batch_size=5, dataset_type="ldraw")
    peak, start = 0, threading.active_count()
    while train.training_manager.thread.is_alive():
        peak = max(peak, threading.active_count())
        time.sleep(0.02)
    assert peak - start <= 2


@pytest.mark.slow
@known_defect("stopping training early never saves lego_embedder_final.pth")
def test_stopping_early_keeps_the_work(sandbox, renders):
    train = sandbox.load("train")
    train.training_manager.start_training(epochs=100, batch_size=6, dataset_type="ldraw")
    deadline = time.time() + 120
    while not train.state.loss_history and time.time() < deadline:
        time.sleep(0.05)
    train.training_manager.stop_training()
    finish(train)
    if not (sandbox.output / "models" / "lego_embedder_epoch_1.pth").exists():
        pytest.fail("no epoch finished, so this test measured nothing", pytrace=False)
    assert sandbox.checkpoint.exists()


@known_defect("per-part statistics ignore shuffling, so they credit the wrong part")
def test_part_statistics_follow_the_shuffled_order(sandbox, renders):
    ds_module, train = sandbox.load("ldraw_dataset"), sandbox.load("train")
    torch.manual_seed(1)
    loader = ds_module.get_ldraw_dataloader(renders, batch_size=1)
    ds, actual = loader.dataset, []
    original = type(ds).__getitem__
    type(ds).__getitem__ = lambda self, i: actual.append(self.parts[i % len(self.parts)]) or original(self, i)
    reported = [train.training_manager._get_anchor_part_id(loader, i) for i, _ in enumerate(loader)]
    assert len(actual) == len(reported) == 30
    assert reported == actual


@pytest.fixture
def built(ctx):
    model = ctx.sandbox.load("model").LegoEmbeddingNet()
    torch.save(model.state_dict(), ctx.sandbox.checkpoint)
    db = ctx.sandbox.load("build_reference_db").build_reference_database(
        ctx.sandbox.dat_dir, ctx.sandbox.checkpoint, ctx.sandbox.reference_db, samples_per_part=2)
    return ctx, db


def test_reference_database_covers_every_part(built):
    ctx, db = built
    assert sorted(db["part_ids"]) == sorted(ctx.parts)
    saved = np.load(ctx.sandbox.reference_db, allow_pickle=True)
    assert saved["embeddings"].shape == (len(ctx.parts), 128) and np.isfinite(saved["embeddings"]).all()


def test_engine_loads_the_database_and_finds_exact_matches(sandbox):
    embeddings = np.random.default_rng(0).normal(size=(5, 128))
    names = [f"p{i}" for i in range(5)]
    np.savez(sandbox.reference_db, part_ids=names, embeddings=embeddings, metadata=[{} for _ in names])
    e = sandbox.load("inference").InferenceEngine(sandbox.checkpoint, sandbox.reference_db)
    for part, embedding in zip(names, embeddings):
        name, score = e._find_nearest_neighbor(embedding * 3)  # length must not matter
        assert name == part and score == pytest.approx(1, abs=1e-5)


@known_defect("the reference database only covers input/dat_files, not the parts the ldraw dataset trains on")
def test_every_trained_part_can_be_recognised(ctx):
    trained = {p.removesuffix(".dat") for p in ctx.sandbox.load("ldraw_parser").POPULAR_PARTS[:100]}
    recognisable = {p.stem for p in (ctx.sandbox.original_src.parent / "input" / "dat_files").glob("*.dat")}
    assert trained <= recognisable
