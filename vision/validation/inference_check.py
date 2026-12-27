"""Does the live engine name each brick correctly, once, and fast enough?

Frames go through the real InferenceEngine: detector, tracker, classifier
and reference database, once on a belt that stops for each brick and once on a belt
that never stops. The same bricks are then scored step by step, to show which stage
loses accuracy.
"""
import time

import numpy as np

from . import metrics
from .parts import COLORS
from .photos import load_photos, pairs
from .pipeline import embed, part_sprite
from .render import FRAME_H, FRAME_W, PIXELS_PER_LDU, Belt, square_crop

VIEW_A, CENTRE, VIEW_B = 160, FRAME_W // 2, 480  # belt positions, px
HOLD_FRAMES = 14
STEP = 80  # px per frame while a stop-and-go belt runs
MOVING_STEP = 20  # px per frame on a belt that never stops
FRAME_WIDTH_MM = FRAME_W / PIXELS_PER_LDU * 0.4  # 1 LDU is 0.4 mm
GAP = 12  # empty frames after a brick, so it counts as gone


def make_engine(ctx, checkpoint, reference_db, background):
    inference = ctx.sandbox.load("inference")
    engine = inference.InferenceEngine(model_path=checkpoint, reference_db_path=reference_db)
    if engine.reference_db is None:
        raise RuntimeError(f"The engine could not load {reference_db}")
    engine.detector.calibrate(background, save_to_disk=False)
    engine.state.is_calibrated = True
    return engine


def record_looks(engine):
    """Also keep what the engine would have said without brick size. Returns the growing list."""
    rank, looks = engine._rank_parts, []

    def both(embedding, size_mm=None, **more):
        looks.append((rank(embedding) or [(None, 0)])[0][0])
        return rank(embedding, size_mm, **more)

    engine._rank_parts = both
    return looks


def show(engine, frames):
    """Feed frames and return the predictions they caused."""
    engine.state.predictions.clear()
    engine.state.error = None
    for f in frames:
        engine._process_frame(f)
    if engine.state.error:
        raise RuntimeError(f"Engine error: {engine.state.error}")
    return [(p["class_name"], p["confidence"]) for p in engine.state.predictions]


def _similarities(engine, crops):
    refs = metrics.normalize(engine.reference_db["embeddings"])
    return metrics.normalize(embed(engine.model, crops)) @ refs.T


def _box(engine, frame, near_x=None):
    boxes = engine.detector.detect(frame)[0]
    if not boxes:
        return None
    b = min(boxes, key=lambda b: abs(b["center_x"] - near_x)) if near_x is not None \
        else max(boxes, key=lambda b: b["area"])
    return b["x"], b["y"], b["width"], b["height"]


def _two_view_scores(engine, trials):
    """Compare one look at a brick with two. `trials`: (truth, {view: frame or None})."""
    names = np.array(engine.reference_db["part_ids"])
    right, detected_both = {}, 0
    for truth, views in trials:
        sims = {}
        for key, (frame, x) in views.items():
            box = _box(engine, frame, x)
            if box:
                sims[key] = _similarities(engine, [square_crop(frame, *box)])[0]
        both = [sims[k] for k in ("view_a", "view_b") if k in sims]
        detected_both += len(both) == 2
        if both:
            sims["two_views"] = np.mean(both, axis=0)
        # Same number of pictures without a new angle, to separate the two effects.
        same = [sims[k] for k in ("centre", "centre_again") if k in sims]
        if same:
            sims["same_pose_twice"] = np.mean(same, axis=0)
        for key in (*views, "two_views", "same_pose_twice"):
            if key == "centre_again" or (key == "same_pose_twice" and "centre" not in views):
                continue
            right.setdefault(key, []).append(key in sims and names[np.argmax(sims[key])] == truth)
    if not trials:
        return None
    out = {k: float(np.mean(v)) for k, v in right.items()}
    single = max(out["view_a"], out["view_b"])
    a, b, two = (np.array(right[k]) for k in ("view_a", "view_b", "two_views"))
    return {"bricks": len(trials), "accuracy": out, "seen_in_both_views": detected_both / len(trials),
            "gain_over_best_single_view": out["two_views"] - single,
            "fixed_by_two_views": int((two & ~(a & b)).sum()), "broken_by_two_views": int((~two & (a | b)).sum())}


def _latency(engine, frame, runs=30):
    times = []
    for _ in range(runs + 3):
        t = time.perf_counter()
        engine._detect_objects(frame)
        engine._run_classifier(frame)
        times.append((time.perf_counter() - t) * 1000)
    engine.state.predictions.clear()
    return float(np.percentile(times[3:], 95))


BELTS = {"black": 30, "dark grey": 60, "mid grey": 110, "white": 235}


def check_contrast(ctx, part):
    """Brick colours the detector cannot see, for a few belt colours."""
    detector_cls = ctx.sandbox.load("background_diff_detector").BackgroundDiffDetector
    out = {}
    for name, gray in BELTS.items():
        belt, detector = Belt(gray=gray, seed=5), detector_cls()
        detector.calibrate(belt.frame(), save_to_disk=False)
        hidden = []
        for code, (color, _) in COLORS.items():
            sprite = part_sprite(ctx, part, code, 30)
            h, w = sprite.shape[:2]
            boxes = detector.detect(belt.frame([(sprite, CENTRE, FRAME_H // 2)]))[0]
            # Count it as seen only if one box covers most of the brick.
            if not any(b["width"] * b["height"] > 0.6 * w * h for b in boxes):
                hidden.append(color)
        out[name] = hidden
    return out


def check_inference(ctx, checkpoint, reference_db, bricks=40, threshold=0.8, belt_gray=60, photo_dir=None, seed=303):
    rng = np.random.default_rng(seed)
    events, moving, crops, truths, trials, sheet = [], [], [], [], [], []
    cy = FRAME_H // 2
    if photo_dir:
        background, shots = load_photos(photo_dir)
        engine = make_engine(ctx, checkpoint, reference_db, background)
        in_db = set(engine.reference_db["part_ids"])
        for s in shots:
            truth = s["part"] if s["part"] in in_db else None
            if s["view"] is None:
                events.append({"truth": truth, "shown": s["part"], "predictions": show(
                    engine, [background] * 2 + [s["frame"]] * HOLD_FRAMES + [background] * GAP)})
            box = _box(engine, s["frame"])
            if truth and box:
                crops.append(square_crop(s["frame"], *box))
                truths.append(truth)
        trials = [(p, {"view_a": (a, None), "view_b": (b, None)}) for p, a, b in pairs(shots) if p in in_db]
        sample = shots[0]["frame"]
    else:
        belt = Belt(gray=belt_gray, seed=seed)
        engine = make_engine(ctx, checkpoint, reference_db, belt.frame())
        engine.belt_camera.frame_width_mm = FRAME_WIDTH_MM
        looks, without_size = record_looks(engine), []
        in_db = set(engine.reference_db["part_ids"])
        lineup = [ctx.parts[i % len(ctx.parts)] for i in range(bricks)]
        lineup += [ctx.unknown[i % len(ctx.unknown)] for i in range(bricks // 4)] if ctx.unknown else []
        colors = list(COLORS)
        for i in rng.permutation(len(lineup)):
            part, color, az = lineup[i], colors[rng.integers(len(colors))], rng.uniform(0, 360)
            truth = part if part in in_db else None

            def at(x):
                return belt.frame([(part_sprite(ctx, part, color, az, x), x, cy)])

            # The belt carries the brick in, stops for the camera, and carries it out.
            path_in, path_out = range(-80, CENTRE, STEP), range(CENTRE + STEP, FRAME_W + 81, STEP)
            held = [at(CENTRE) for _ in range(3)]
            frames = [at(x) for x in path_in] + [held[k % 3] for k in range(HOLD_FRAMES)]
            events.append({"truth": truth, "shown": part, "color": COLORS[color][0],
                           "predictions": show(engine, frames + [at(x) for x in path_out] + [belt.frame()] * GAP)})
            looks.clear()
            moving.append({"truth": truth, "shown": part, "color": COLORS[color][0], "predictions": show(
                engine, [at(x) for x in range(-80, FRAME_W + 81, MOVING_STEP)] + [belt.frame()] * GAP)})
            if truth is None:
                continue
            without_size.append(looks[:1] == [truth])
            h, w = part_sprite(ctx, part, color, az, CENTRE).shape[:2]
            crops.append(square_crop(held[0], CENTRE - w / 2, cy - h / 2, w, h))
            truths.append(truth)
            trials.append((truth, {"view_a": (at(VIEW_A), VIEW_A), "view_b": (at(VIEW_B), VIEW_B),
                                   "centre": (held[1], CENTRE), "centre_again": (held[2], CENTRE)}))
            if len(sheet) < 8:
                sheet.append((held[0], crops[-1], at(VIEW_A), at(VIEW_B)))
        sample = sheet[0][0]
    result = metrics.event_report(events, threshold)
    names = engine.reference_db["part_ids"]
    if crops:
        best = np.argmax(_similarities(engine, crops), axis=1)
        result["accuracy_if_cropped"] = float(np.mean([names[j] == t for j, t in zip(best, truths)]))
    result.update(
        parts_in_database=len(names), threshold=threshold,
        latency_p95_ms=_latency(engine, sample),
        two_view=_two_view_scores(engine, trials),
        hidden_colours=check_contrast(ctx, ctx.parts[0]),
        events=events)
    if moving:
        result["moving_belt"] = {**metrics.event_report(moving, threshold), "events": moving}
        result["moving_counted_once"] = result["moving_belt"]["counted_once"]
        result["moving_accuracy"] = result["moving_belt"]["accuracy"]
        result["moving_accuracy_without_size"] = float(np.mean(without_size))
    else:
        result["moving_counted_once"] = result["moving_accuracy"] = None
    return result, sheet
