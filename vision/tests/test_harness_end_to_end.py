"""The harness must fail a bad model, pass a perfect one, and find where accuracy goes."""
import numpy as np
import pytest
import torch

from validation import inference_check, report
from validation.inference_check import check_inference
from validation.training_check import check_training


@pytest.fixture
def bad_model(ctx):
    sb = ctx.sandbox
    torch.save(sb.load("model").LegoEmbeddingNet().state_dict(), sb.checkpoint)
    np.savez(sb.reference_db, part_ids=ctx.parts, embeddings=np.random.default_rng(0).normal(size=(len(ctx.parts), 128)),
             metadata=[{} for _ in ctx.parts])
    return ctx


@pytest.mark.slow
def test_an_untrained_model_fails(bad_model):
    # The gain over another untrained model is not checked: on this few images it can pass 0.1 by luck
    r = check_training(bad_model, bad_model.sandbox.checkpoint, per_part=4)
    r["loss_drop"] = None
    assert {g["check"] for g in report.failed(report.apply_gates("training", r))} >= {"top1", "worst_part_recall"}


@pytest.mark.slow
def test_engine_check_with_a_perfect_classifier(bad_model, monkeypatch):
    """Replace only the network with an oracle: whatever still fails is the engine's or the harness's doing."""
    sb, truth = bad_model.sandbox, {}
    refs = np.eye(128)[:len(bad_model.parts)]
    np.savez(sb.reference_db, part_ids=bad_model.parts, embeddings=refs, metadata=[{} for _ in refs])
    original = inference_check.part_sprite

    def remember(ctx, part, *a, **k):
        truth["part"] = part
        return original(ctx, part, *a, **k)

    def oracle(images):
        known = truth["part"] in bad_model.parts
        e = refs[bad_model.parts.index(truth["part"])] if known else np.eye(128)[100]
        return np.repeat(e[None], len(images), 0)

    monkeypatch.setattr(inference_check, "part_sprite", remember)
    engine_cls = sb.load("inference").InferenceEngine
    init = engine_cls.__init__

    def patched(self, *a, **k):
        init(self, *a, **k)
        self.model = lambda x: torch.tensor(oracle(x))

    monkeypatch.setattr(engine_cls, "__init__", patched)
    r, _ = check_inference(bad_model, sb.checkpoint, sb.reference_db, bricks=8, belt_gray=150)
    seen = [e for e in r["events"] if e["truth"] and e["predictions"]]
    assert len(seen) >= 6 and all(e["predictions"][0][0] == e["truth"] for e in seen)
    assert r["unknown_accepted"] == 0 and r["double_counted"] == 0
