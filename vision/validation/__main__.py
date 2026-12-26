"""Command line: python -m validation {all,training,inference,control}"""
import argparse
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

VISION = Path(__file__).resolve().parent.parent


def parse(argv=None):
    p = argparse.ArgumentParser(prog="python -m validation", description="Validate the LEGO vision models.")
    p.add_argument("what", choices=["all", "training", "inference", "control"],
                   help="all: train, then check model and engine. training: model only. inference: engine only "
                        "(needs --checkpoint). control: prove the checks can be passed")
    p.add_argument("--checkpoint", type=Path, help="test this model instead of training a new one")
    p.add_argument("--reference-db", type=Path, help="use this database instead of building one")
    p.add_argument("--ldraw-dir", type=Path, help="real LDraw library; without it, simplified built-in parts are used")
    p.add_argument("--parts", help="comma-separated part ids (with --ldraw-dir; default: input/dat_files)")
    p.add_argument("--unknown-parts", default="", help="ids that must be rejected, e.g. 3010,3023")
    p.add_argument("--photos", type=Path, help="folder of real camera frames; see validation/README.md")
    p.add_argument("--crops", type=Path, help="score the model on photos already cropped to one brick: <dir>/<part>/*.jpg")
    p.add_argument("--train-photos", type=Path, help="control only: real crops to mix into training; never the --crops folder")
    p.add_argument("--skip-engine", action="store_true", help="check the model only")
    p.add_argument("--dataset", choices=["ldview", "ldraw"], default="ldview")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--samples", type=int, default=64, help="LDView triplets per epoch")
    p.add_argument("--steps", type=int, default=800, help="control training steps")
    p.add_argument("--camera-share", type=float, default=0.0,
                   help="control only: share of camera-like training images; the rest come from LDView")
    p.add_argument("--bricks", type=int, default=80, help="simulated bricks for the engine check")
    p.add_argument("--belt", type=int, default=60, help="belt grey level, 0-255")
    p.add_argument("--threshold", type=float, default=0.8, help="confidence needed to accept a brick")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.what == "inference" and not a.checkpoint:
        p.error("inference needs --checkpoint (for example output/models/lego_embedder_final.pth)")
    if a.what == "control" and (a.checkpoint or a.reference_db):
        p.error("control trains its own model; drop --checkpoint and --reference-db")
    if a.reference_db and not a.checkpoint:
        p.error("--reference-db only makes sense with the --checkpoint it was built from")
    if a.parts and not a.ldraw_dir:
        p.error("--parts needs --ldraw-dir")
    if a.crops and not a.ldraw_dir:
        p.error("--crops needs --ldraw-dir, because the photos show real parts")
    if a.train_photos and a.what != "control":
        p.error("--train-photos only works with control")
    if a.train_photos and a.crops and a.train_photos.resolve() == a.crops.resolve():
        p.error("--train-photos and --crops must differ, or the score means nothing")
    for path in (a.checkpoint, a.reference_db, a.ldraw_dir, a.photos, a.crops, a.train_photos):
        if path and not path.exists():
            p.error(f"{path} does not exist")
    return a


def run(a):
    from . import report
    from .inference_check import check_inference
    from .pipeline import jpeg_grid, load_model, make_context, train_production
    from .sandbox import Sandbox, pretrained_available, use_offline_backbone
    from .training_check import check_training

    out = a.out or VISION / "output" / "validation" / time.strftime("%Y%m%d-%H%M%S")
    undo = (lambda: None)
    notes = []
    if not pretrained_available():
        undo = use_offline_backbone()
        if a.what in ("all", "training") and not a.checkpoint:
            notes.append("ImageNet weights could not be downloaded, so training started from random weights. "
                         "Production starts from ImageNet weights and should do better.")
    try:
        with tempfile.TemporaryDirectory(prefix="lego-validation-") as tmp, Sandbox(tmp) as sb:
            split = lambda s: [x.strip() for x in (s or "").split(",") if x.strip()]
            ctx = make_context(sb, a.ldraw_dir, split(a.parts), split(a.unknown_parts))
            sections, trained = [], None
            if a.what == "control":
                from .control import train_control
                print("Training the control model...", flush=True)
                trained = train_control(ctx, a.steps, camera_share=a.camera_share, photos=a.train_photos)
            elif a.checkpoint:
                shutil.copy(a.checkpoint, sb.checkpoint)
                load_model(ctx, sb.checkpoint)  # the engine would silently carry on with an unreadable file
            else:
                print(f"Training with the production code ({a.dataset})...", flush=True)
                trained = train_production(ctx, a.dataset, a.epochs, samples=a.samples)
            if a.what != "inference":
                print("Checking the model...", flush=True)
                result = check_training(ctx, sb.checkpoint, photo_dir=a.photos, crop_dir=a.crops,
                                        reference_db=sb.reference_db if a.what == "control" and a.crops else None)
                result["loss_drop"] = trained["loss_drop"] if trained else None
                result["training_run"] = trained
                sections.append({"name": "Training model", "gates": report.apply_gates("training", result),
                                 "result": result})
            if a.what != "training" and not a.skip_engine:
                if a.reference_db:
                    shutil.copy(a.reference_db, sb.reference_db)
                elif a.what != "control":
                    print("Building the reference database with the production code...", flush=True)
                    sb.load("build_reference_db").build_reference_database(sb.dat_dir, sb.checkpoint, sb.reference_db)
                print("Checking the live engine...", flush=True)
                result, sheet = check_inference(ctx, sb.checkpoint, sb.reference_db, a.bricks, a.threshold,
                                                a.belt, a.photos)
                images = [("Rows: what the engine sends the model now, a tight crop, view A, view B",
                           jpeg_grid(list(zip(*sheet))))] if sheet else []
                sections.append({"name": "Inference engine", "gates": report.apply_gates("inference", result),
                                 "result": result, "images": images})
            if trained:  # keep the model so checks can be repeated without retraining
                (out / "model").mkdir(parents=True, exist_ok=True)
                for path in (sb.checkpoint, sb.reference_db):
                    if path.exists():
                        shutil.copy(path, out / "model")
            evidence = "real photos" if a.photos else ("real photos" if a.skip_engine else "real photos for the model; simulated belt for the engine") if a.crops else "simulated images only; says nothing certain about your camera"
            evidence += "; simplified built-in parts" if ctx.synthetic else "; real LDraw parts"
            data = report.write_report(out, {
                "title": "Control" if a.what == "control" else "Vision validation", "evidence": evidence,
                "notes": list(dict.fromkeys(notes + ctx.notes)), "sections": sections})
    finally:
        undo()
    for s in sections:
        print(f"\n{s['name']}")
        for g in s["gates"]:
            need = f">= {g['min']}" if "min" in g else f"<= {g['max']}"
            mark = {True: "pass", False: "FAIL", None: "n/a "}[g["passed"]]
            print(f"  {mark}  {g['check']:<22}{report.fmt(g['value']):>13}  needs {need:<9} {g['meaning']}")
        r = s["result"]
        if "accuracy_if_cropped" in r:
            print(f"  info  accuracy with a tight crop instead of the engine's input: {r['accuracy_if_cropped']:.3f}")
        if r.get("two_view"):
            t = r["two_view"]
            print("  info  one view vs two: " + ", ".join(f"{k} {v:.3f}" for k, v in t["accuracy"].items()))
        if r.get("classified_on_moving_belt") is not None:
            print(f"  info  classified while the belt keeps moving: {r['classified_on_moving_belt']:.3f}")
    print(f"\nEvidence: {evidence}")
    for n in data["notes"]:
        print(f"Note: {n}")
    print(f"{'PASS' if data['passed'] else 'FAIL'}. Report: {out / 'report.html'}")
    return 0 if data["passed"] else 1


def main(argv=None):
    a = parse(argv)
    logging.disable(logging.WARNING)
    try:
        return run(a)
    except Exception as e:
        logging.disable(logging.NOTSET)
        logging.getLogger("validation").exception("Validation could not finish")
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
