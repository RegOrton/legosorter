"""
What to do next: the state of the whole system, in the order in which a person works with it.

Set up the cameras, teach the parts, sort, check the doubtful bricks, find parts again. The start page of the web app
shows this. It only reads; every step is done through the endpoints that exist for it.
"""

import json
import logging
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

from fastapi import APIRouter, HTTPException

logger = logging.getLogger(__name__)

router = APIRouter()
get_camera = None  # set by main_api, which owns the camera

# How far a step is. 'optional' and 'recommended' are not done either, but nothing waits for them
DONE, TODO, RECOMMENDED, OPTIONAL, RUNNING, BLOCKED = "done", "todo", "recommended", "optional", "running", "blocked"


# --- Downloads ------------------------------------------------------------------------------------

class Download:
    """Runs one of the download scripts in the background."""

    def __init__(self, script):
        self.script = script
        self.message = None  # its last line
        self.failed = False
        self._process = None
        self._lines = deque(maxlen=20)

    @property
    def running(self):
        return self._process is not None and self._process.poll() is None

    def start(self):
        if self.running:
            return False
        self.message, self.failed = "Starting", False
        self._lines.clear()
        self._process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).with_name(self.script))],
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._read, args=(self._process,), daemon=True).start()
        return True

    def stop(self):
        if self.running:
            self._process.terminate()

    def _read(self, process):
        for line in process.stdout:
            if line.strip():
                self._lines.append(line.strip())
                if process is self._process:
                    self.message = line.strip()[:200]
        if process.wait() and process is self._process:
            self.failed = True
            self.message = f"Did not finish: {self.message}"
            logger.error("\n".join(self._lines))

    def status(self):
        return {"running": self.running, "message": self.message, "failed": self.failed}


DOWNLOADS = {"photos": Download("get_real_photos.py"), "belt_videos": Download("get_belt_videos.py")}


@router.post("/downloads/{name}")
def start_download(name: str):
    """Fetch training pictures of the parts in the settings: "photos" (1.6 GB) or "belt_videos" (up to 2.2 GB)."""
    if name not in DOWNLOADS:
        raise HTTPException(status_code=404, detail=f"There is no download {name}")
    if any(d.running for d in DOWNLOADS.values()):
        raise HTTPException(status_code=400, detail="One download at a time")
    DOWNLOADS[name].start()
    return DOWNLOADS[name].status()


@router.delete("/downloads/{name}")
def stop_download(name: str):
    if name not in DOWNLOADS:
        raise HTTPException(status_code=404, detail=f"There is no download {name}")
    DOWNLOADS[name].stop()
    return DOWNLOADS[name].status()


# --- The state of everything ----------------------------------------------------------------------

def bricks(count):
    return f"{count} brick" if count == 1 else f"{count} bricks"


def step(id, state, detail):
    return {"id": id, "state": state, "detail": detail}


def with_pictures(folder, parts):
    """How many of the parts have training pictures in this folder of data/."""
    from training_data import base_dir

    root = base_dir("data") / folder / "train"
    return sum(any((root / part).glob("*.jpg")) for part in parts)


def setup_steps(engine, camera_works, settings):
    calibrating, belt = engine.camera_calibration, engine.belt_marks
    yield step("camera", DONE if camera_works else TODO,
               "The camera gives a picture" if camera_works else "No picture. Choose the right camera in Settings")
    if not camera_works:
        blocked = "The camera comes first"
        yield step("background", BLOCKED, blocked)
        for later in ("edges", "belt", "shape"):
            yield step(later, BLOCKED, blocked)
        return
    ready = engine.state.is_calibrated
    yield step("background", DONE if ready else TODO,
               "The sorter knows the empty belt" if ready else
               "Take all bricks off the belt, so that the sorter learns what it looks like empty")
    # Edges and seams come before measuring: a seam, or what is beside the belt, would be measured as a brick
    edges = bool(settings.get("belt_edges_set")) or tuple(engine.detector.belt_region) != (0, 0, 1, 1)
    yield step("edges", DONE if edges else RECOMMENDED,
               "Only what is on the belt is looked at" if edges else
               "Show where the belt is in the picture, so that nothing beside it is taken for a brick")
    seams = len(belt) > 0 or bool(settings.get("belt_seams_checked"))
    if belt.learning:
        yield step("belt", RUNNING, "Watching the empty belt. Stop after one full turn")
    else:
        yield step("belt", DONE if seams else RECOMMENDED if ready and edges else BLOCKED,
                   f"{len(belt)} seams or flaps will not be counted" if len(belt) else
                   "The belt has no seams that look like bricks" if seams else
                   "Let the empty belt go round once, so that its seams and flaps are not counted as bricks" if ready and edges else
                   "The empty belt and its edges come first")
    if calibrating:
        yield step("shape", RUNNING, calibrating.message)
    elif engine.camera_pose:
        side = engine.side
        yield step("shape", DONE, "Outlines are compared" + (
            ", from both cameras" if side and side.ready else ". The second camera is not calibrated yet" if side else ""))
    elif not (ready and edges and seams) or belt.learning:
        yield step("shape", BLOCKED, "The empty belt, its edges and its seams come first")
    else:
        yield step("shape", RECOMMENDED,
                   engine.last_camera_message or "Run three bricks of one kind past. Many more bricks get the right name")


def teach_steps(engine, training, settings, info):
    parts = settings.get("parts") or []
    known = (engine.reference_db or {}).get("part_ids", [])
    new = [p for p in parts if p not in known]
    yield step("parts", DONE if parts else TODO, f"{len(parts)} parts chosen")
    for name, folder, about in (("photos", "real_photos", "photos"), ("belt_videos", "belt_videos", "pictures from a belt")):
        download = DOWNLOADS[name]
        have = with_pictures(folder, parts)
        if download.running:
            yield step(name, RUNNING, download.message)
        elif download.failed:
            yield step(name, RECOMMENDED, download.message)
        else:
            # Pictures only help at the next training
            yield step(name, DONE if have else RECOMMENDED if new or not known else OPTIONAL,
                       f"{have} of {len(parts)} parts have {about}" if have else f"No {about} yet. They make the sorter more reliable")
    if training.is_running:
        percent = round(100 * training.epoch / max(training.total_epochs, 1))
        yield step("train", RUNNING, "Making drawings" if training.phase == "drawing" else f"Training, {percent}% done")
    elif not known:
        yield step("train", TODO, "The sorter does not know any part yet")
    elif new:
        yield step("train", RECOMMENDED, f"{len(new)} of the chosen parts are not learned yet")
    else:
        from inventory import get_inventory

        lessons = max(get_inventory().checked_count() - info.get("checked", 0), 0)
        score = f", {info['accuracy']:.0%} right in its test" if info.get("accuracy") is not None else ""
        if lessons >= 20:
            yield step("train", RECOMMENDED, f"Knows {len(known)} parts. {lessons} bricks checked since it last learned")
        else:
            yield step("train", DONE, f"Knows {len(known)} parts{score}")


def sort_steps(engine, inventory):
    ready = engine.state.is_calibrated and engine.reference_db is not None
    box = inventory.current_box()
    if box and box["count"] >= box["capacity"] and (ready or engine.sorter):
        yield step("sort", RUNNING if engine.sorter else TODO,
                   f"Box {box['id']} is full. Put box {inventory.next_box()} under the belt")
    elif engine.sorter:
        yield step("sort", RUNNING, f"{bricks(engine.sorter.added)} recorded")
    else:
        count = sum(box["count"] for box in inventory.boxes())
        yield step("sort", TODO if ready else BLOCKED,
                   (f"{bricks(count)} in stock. Ready for more" if count else "Ready for the first bricks") if ready else
                   "Needs the empty belt and a trained sorter first")


def check_steps(inventory):
    unsure = inventory.unsure_count()
    yield step("check", TODO if unsure else DONE, f"{bricks(unsure)} to check" if unsure else "Nothing to check")


def find_steps(inventory):
    count = sum(box["count"] for box in inventory.boxes())
    yield step("find", OPTIONAL if count else BLOCKED,
               f"{bricks(count)} in stock" if count else "No bricks in stock yet")


def next_step(stages):
    """
    The step to do now: (stage, step), or None.

    What is running comes first, because it needs watching. Then what must be done, in order; then what is recommended.
    """
    flat = [(stage["id"], s) for stage in stages for s in stage["steps"]]
    must = [(a, s) for a, s in flat if s["state"] == TODO]
    before_sorting = [(a, s) for a, s in must if a in ("setup", "teach")]
    recommended = [(a, s) for a, s in flat if s["state"] == RECOMMENDED]
    running = [(a, s) for a, s in flat if s["state"] == RUNNING and s["id"] not in DOWNLOADS]
    checking = [(a, s) for a, s in must if a == "check"]
    for options in (running, before_sorting, recommended, checking, must):
        if options:
            stage, found = options[0]
            return {"stage": stage, "step": found["id"]}
    return None


def camera_works():
    """Whether there is a picture, without taking one away from the engine."""
    camera = get_camera()
    if camera is None:
        return False
    if camera.last_frame is not None:
        return True
    ok, frame = camera.get_frame()
    return bool(ok and frame is not None)


@router.get("/workflow")
def workflow():
    """Every step of working with the sorter with its state, and which one to do next."""
    from inference import get_inference_engine
    from inventory import get_inventory
    from settings_manager import get_settings_manager
    from train import state as training
    from training_data import base_dir

    engine, inventory, settings = get_inference_engine(), get_inventory(), get_settings_manager()
    path = base_dir("output") / "models" / "lego_embedder_final.json"
    try:
        info = json.loads(path.read_text())
    except (OSError, ValueError):
        info = {}
    stages = [
        {"id": "setup", "steps": list(setup_steps(engine, camera_works(), settings))},
        {"id": "teach", "steps": list(teach_steps(engine, training, settings, info))},
        {"id": "sort", "steps": list(sort_steps(engine, inventory))},
        {"id": "check", "steps": list(check_steps(inventory))},
        {"id": "find", "steps": list(find_steps(inventory))},
    ]
    return {"stages": stages, "next": next_step(stages), "belt_region": engine.detector.belt_region,
            "running": engine.state.is_running, "error": engine.state.error}
