"""Does the network, the training loop and the reference database behave?"""
import json
import threading
import time

import cv2
import numpy as np
import pytest
import torch


PARTS = 3


def start(ctx, epochs=1, **kwargs):
    train = ctx.sandbox.load("train")
    ctx.sandbox.load("training_data").VIEWS_PER_PART = 14
    kwargs = {"limit": 64, "batch_size": 32, "parts": ctx.parts[:PARTS], **kwargs}
    assert train.training_manager.start_training(epochs=epochs, **kwargs)[0]
    return train


def finish(train, timeout=250):
    train.training_manager.thread.join(timeout)
    assert not train.training_manager.thread.is_alive()
    return train.state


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
def test_training_run_from_start_to_live_engine(ctx):
    sb = ctx.sandbox
    engine = sb.load("inference").get_inference_engine()
    untrained = engine.model
    train = start(ctx, epochs=2)
    assert train.training_manager.start_training()[0] is False  # one run at a time
    state = finish(train)
    assert not [m for m in state.logs if m.startswith("ERROR")]
    assert [h["epoch"] for h in state.loss_history] == [1, 2] and not state.is_running
    assert all(np.isfinite(h["loss"]) for h in state.loss_history)
    # Every image is credited to the part it shows, and all parts are seen equally often
    samples = {p: v["samples"] for p, v in state.parts_stats.items()}
    assert set(samples) == set(ctx.parts[:PARTS]) and sum(samples.values()) == 128
    assert max(samples.values()) - min(samples.values()) <= 4
    assert len(state.latest_images) == 6 and state.latest_images[0]["part"] in samples
    # Model, database and description belong together
    info = json.loads(sb.checkpoint.with_suffix(".json").read_text())
    assert info["parts"] == ctx.parts[:PARTS] and "made-up" in info["tested_on"] and 0 <= info["accuracy"] <= 1
    saved = np.load(sb.reference_db, allow_pickle=True)
    assert saved["part_ids"].tolist() == ctx.parts[:PARTS] and saved["embeddings"].shape == (PARTS, 128)
    assert saved["sizes"].shape == (PARTS, 600, 3) and np.isfinite(saved["sizes"]).all()
    # The running engine picks them up by itself
    assert sb.load("inference").get_inference_engine() is engine and engine.model is not untrained
    assert engine.reference_db["part_ids"] == ctx.parts[:PARTS]
    # A second run continues, and keeps the old model as a backup
    first = sb.checkpoint.read_bytes()
    state = finish(start(ctx))
    assert state.checkpoint_loaded and state.result["previous_accuracy"] is not None
    assert (sb.output / "models" / "lego_embedder_previous.pth").read_bytes() == first != sb.checkpoint.read_bytes()


def test_new_parts_can_be_added_to_a_trained_model(ctx):
    sb = ctx.sandbox
    old = np.eye(128)[:2]
    np.savez(sb.reference_db, part_ids=ctx.parts[:2], embeddings=old, metadata=[{}, {}])
    trainer = sb.load("train").Trainer
    source = type("S", (), {"parts": ctx.parts[:3]})
    centres = trainer._starting_centres(source, {"recipe": 3}, sb.reference_db, "cpu").detach().numpy()
    assert np.allclose(centres[:2], old, atol=1e-6) and np.linalg.norm(centres[2]) == pytest.approx(1, abs=1e-5)


def test_a_model_trained_the_old_way_is_replaced(ctx):
    sb = ctx.sandbox
    torch.save(sb.load("model").LegoEmbeddingNet().state_dict(), sb.checkpoint)
    train = sb.load("train")
    model = sb.load("model").LegoEmbeddingNet()
    assert train.Trainer()._load_previous(model, sb.output / "models", "cpu") is None
    assert not train.state.checkpoint_loaded


@pytest.mark.parametrize("dataset,message", [("ldraw", "generate_ldraw_dataset"), ("rebrickable", "ingest_rebrickable")])
def test_missing_data_is_explained(ctx, dataset, message):
    state = finish(start(ctx, dataset_type=dataset))
    assert any(m.startswith("ERROR") and message in m for m in state.logs) and not state.is_running
    assert not ctx.sandbox.checkpoint.exists()


@pytest.mark.slow
def test_training_does_not_pile_up_threads(ctx):
    before = threading.active_count()
    train, peak = start(ctx, limit=128), 0
    while train.training_manager.thread.is_alive():
        if train.state.batch_number:  # rendering uses a few threads of its own first
            peak = max(peak, threading.active_count())
        time.sleep(0.05)
    assert 0 < peak - before <= 8
    assert threading.active_count() <= before + 1


@pytest.mark.slow
def test_stopping_early_keeps_the_work(ctx):
    train = start(ctx, epochs=100)
    deadline = time.time() + 200
    while not train.state.batch_number and time.time() < deadline:
        time.sleep(0.05)
    assert train.training_manager.stop_training()[0]
    state = finish(train)
    assert state.epoch < 100 and ctx.sandbox.checkpoint.exists() and ctx.sandbox.reference_db.exists()


@pytest.mark.slow
def test_real_photos_are_used_for_the_score(ctx):
    for split in ("train", "test"):
        for part in ctx.parts[:PARTS]:
            folder = ctx.sandbox.data / "real_photos" / split / part
            folder.mkdir(parents=True)
            cv2.imwrite(str(folder / "0.jpg"), np.full((60, 40, 3), 90, np.uint8))
    state = finish(start(ctx, limit=32))
    assert state.result["tested_on"] == "3 real photos in changed colours of 3 parts"


def test_reference_database_can_be_rebuilt_for_an_existing_model(ctx):
    sb = ctx.sandbox
    torch.save(sb.load("model").LegoEmbeddingNet().state_dict(), sb.checkpoint)
    sb.load("training_data").VIEWS_PER_PART = 14
    db = sb.load("build_reference_db").build_reference_database(ctx.parts, sb.checkpoint, sb.reference_db, 2)
    saved = np.load(sb.reference_db, allow_pickle=True)
    assert db["part_ids"] == saved["part_ids"].tolist() == ctx.parts
    assert saved["embeddings"].shape == (len(ctx.parts), 128) and np.isfinite(saved["embeddings"]).all()


def test_engine_loads_the_database_and_finds_exact_matches(sandbox):
    embeddings = np.random.default_rng(0).normal(size=(5, 128))
    names = [f"p{i}" for i in range(5)]
    np.savez(sandbox.reference_db, part_ids=names, embeddings=embeddings, metadata=[{} for _ in names])
    e = sandbox.load("inference").InferenceEngine(sandbox.checkpoint, sandbox.reference_db)
    for part, embedding in zip(names, embeddings):
        name, score = e._find_nearest_neighbor(embedding * 3)  # length must not matter
        assert name == part and score > 0.99


def test_a_damaged_model_file_does_not_replace_the_working_one(sandbox):
    model = sandbox.load("model").LegoEmbeddingNet().state_dict()
    torch.save(model, sandbox.checkpoint)
    engine = sandbox.load("inference").InferenceEngine(sandbox.checkpoint, sandbox.reference_db)
    working = engine.model
    sandbox.checkpoint.write_bytes(b"not a model")
    engine.reload_if_changed(sandbox.checkpoint, sandbox.reference_db)
    assert engine.model is working


def test_default_parts_are_valid(sandbox):
    data = sandbox.load("training_data")
    assert len(set(data.DEFAULT_PARTS)) == len(data.DEFAULT_PARTS) == 24
    assert all(data.PART_ID.match(p) for p in data.DEFAULT_PARTS)


@pytest.fixture
def ranking(sandbox):
    """An engine that knows three parts, two of them hard to tell apart."""
    e = sandbox.load("inference").InferenceEngine()
    vectors = np.eye(128)[:3].copy()
    vectors[1] = vectors[0] * 0.95 + vectors[1] * (1 - 0.95 ** 2) ** 0.5
    e.reference_db = {"part_ids": ["2x4", "1x4", "plate"], "embeddings": vectors, "sizes": None}
    e._embed = lambda images: np.repeat(e.seen[None], len(images), axis=0)
    e.seen = vectors[0]
    return e


def test_confidence_says_how_clearly_a_part_leads(ranking):
    [(first, close), (second, _), (_, least)] = ranking._rank_parts(ranking.reference_db["embeddings"][0])
    assert (first, second) == ("2x4", "1x4") and 0.5 < close < 0.8 and least < 0.01  # as similar as can be, yet unsure
    assert ranking._rank_parts(np.eye(128)[2])[0][1] > 0.99
    ranking._run_classifier(np.zeros((9, 9, 3), np.uint8))
    p = ranking.state.current_prediction
    assert (p["class_name"], p["alternatives"]) == ("2x4", ["1x4"]) and p["confidence"] == pytest.approx(close)


def test_a_brick_that_looks_like_nothing_taught_is_unknown(ranking):
    ranking.seen = np.eye(128)[50]
    ranking._run_classifier(np.zeros((9, 9, 3), np.uint8))
    p = ranking.state.current_prediction
    assert (p["class_name"], p["confidence"], p["alternatives"]) == ("Unknown", 0, [])
    half_known = np.eye(128)[2] * 0.62 + np.eye(128)[50] * 0.78  # leads clearly, but is not much like it
    [(part, confidence), *_] = ranking._rank_parts(half_known)
    assert part == "plate" and confidence < 0.6


def test_parts_that_turn_up_often_win_close_calls_only(ranking):
    ranking.part_weights = {"1x4": np.log(5)}
    assert ranking._rank_parts(ranking.reference_db["embeddings"][0])[0][0] == "1x4"
    assert ranking._rank_parts(np.eye(128)[2])[0][0] == "plate"


@pytest.fixture
def small_hardcore(ctx):
    """The hardcore level with few drawings and the small network, so that it takes seconds."""
    train = ctx.sandbox.load("train")
    train.LEVELS["hardcore"] = train.Level("small", 16, 2, hard_pairs=True, average=True)
    return train


@pytest.mark.slow
def test_hardcore_training_goes_on_after_an_interruption(ctx, small_hardcore):
    train, saved = small_hardcore, ctx.sandbox.output / "models" / "training_state.pt"
    start(ctx, epochs=30, level="hardcore", limit=64)
    deadline = time.time() + 200
    while train.state.epoch < 3 and time.time() < deadline:
        time.sleep(0.02)
    train.training_manager.stop_training()
    state = finish(train)
    done = len(state.loss_history)
    assert done >= 2 and saved.exists() and ctx.sandbox.checkpoint.exists()
    train.LEVELS["hardcore"].epochs = 30
    state = finish(start(ctx, epochs=30, level="hardcore", limit=64))
    assert any(f"interrupted after epoch {done}" in m for m in state.logs)
    assert [h["epoch"] for h in state.loss_history] == list(range(done + 1, 31))
    assert any(m.startswith("So far:") for m in state.logs) and not saved.exists()
    assert json.loads(ctx.sandbox.checkpoint.with_suffix(".json").read_text())["level"] == "hardcore"


def test_the_engine_reads_either_network(sandbox, tmp_path):
    model = sandbox.load("model")
    for network in ("small", "large"):
        net = model.LegoEmbeddingNet(pretrained=False, network=network).eval()
        torch.save(net.state_dict(), tmp_path / "m.pth")
        again = model.load_model(tmp_path / "m.pth")
        x = torch.randn(1, 3, 224, 224)
        assert again.network == network and torch.allclose(net(x), again(x), atol=1e-5)


def test_estimate(ctx, small_hardcore):
    train = small_hardcore
    before = train.estimate("hardcore", parts=ctx.parts[:3])
    assert before["drawings"] == 48 and before["drawing"] > 0 and before["training"] > 0 and before["epochs"] == 2
    assert before["text"].startswith("About ") and "48 drawings" in before["text"]
    twice = train.estimate("hardcore", epochs=200, parts=ctx.parts[:3])
    assert twice["training"] > 20 * before["training"]
    assert train.duration(12000) == "3 h 20 min" and train.duration(5) == "1 min"
