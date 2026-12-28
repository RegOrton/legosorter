"""
Train the brick recognition model.

The network learns to sort training images into parts. The layer that does the
sorting is thrown away afterwards; what is kept is the 128-number embedding before it,
which inference compares with the reference database built at the end of training.
"""

import base64
import json
import logging
import os
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import training_data
from build_reference_db import reference_embeddings, save_reference_db
from inference import SCALE
from model import LegoEmbeddingNet, load_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Dataset types
DATASET_REBRICKABLE = "rebrickable"
DATASET_LDRAW = "ldraw"
DATASET_LDVIEW = "ldview"

RECIPE = 3  # a model trained with another recipe is not continued, but replaced
IMAGES_PER_PART = 160  # per epoch
MIN_BATCH = 32  # smaller batches make the network's running averages too noisy
PEAK_LR = 3e-3
PEAK_LR_CONTINUE = 1e-3


@dataclass
class Level:
    """How much effort training takes."""
    network: str  # see model.py
    views: int  # drawings per part; None for training_data.VIEWS_PER_PART
    epochs: int
    hard_pairs: bool = False  # show parts that are mixed up more often, and next to each other
    average: bool = False  # keep the average of the weights over the last steps, which is steadier than the last ones


LEVELS = {
    "standard": Level("small", None, 30),
    "hardcore": Level("large", 1500, 150, hard_pairs=True, average=True),
}
CHECKS = 10  # times during a hardcore run that the model is tested


class TrainingState:
    def __init__(self):
        self.is_running = False
        self.logs = []
        self.reset()

    def reset(self):
        self.epoch = 0
        self.total_epochs = 0
        self.loss = 0.0
        self.latest_images = None  # [{'part': id, 'image': base64 JPEG}]
        self.loss_history = []  # [{'epoch', 'loss'}]
        self.timing_stats = {'data_generation': 0.0, 'forward_pass': 0.0, 'backward_pass': 0.0, 'total_time': 0.0}
        self.batch_number = 0
        self.total_batches = 0
        self.parts_stats = {}  # {part_id: {'views', 'epochs', 'samples', 'loss_sum'}}
        self.checkpoint_loaded = False
        self.checkpoint_path = None
        self.phase = None  # 'drawing', 'training' or 'finishing'
        self.seconds_left = None  # estimate for this run, once it can be made
        self.result = None  # {'accuracy', 'tested_on', 'previous_accuracy'}

    def log(self, message):
        logger.info(message)
        self.logs.append(message)
        if len(self.logs) > 100:
            self.logs.pop(0)


state = TrainingState()


def to_b64(image):
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')


def duration(seconds):
    """Such as '3 h 20 min'."""
    minutes = max(int(round(seconds / 60)), 1)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def step_seconds(level, batch_size, device, tries=3):
    """How long one training step takes on this machine, measured with made-up images."""
    model = LegoEmbeddingNet(embedding_dim=128, pretrained=False, network=level.network)
    model = model.to(device, memory_format=torch.channels_last).train()
    images = torch.randn(batch_size, 3, 224, 224).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters())
    times = []
    for _ in range(tries + 1):
        started = time.time()
        optimizer.zero_grad()
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
            embeddings = model(images)
        embeddings.float()[:, 0].sum().backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - started)
    computing = float(np.median(times[1:]))
    # Making a batch of images takes some 12 ms per image and thread
    making = 0.012 * batch_size / (min(os.cpu_count() or 1, 8) if device.type == "cuda" else 1)
    return max(computing, making) * 1.2  # keeping the books, tests in between and saving


def estimate(level_name="standard", epochs=None, batch_size=48, parts=None):
    """
    How long training would take on this machine. Measures for some 15 seconds.

    Returns:
        {'drawing', 'training', 'total': seconds, 'drawings': how many are still to be made, 'device', 'epochs', 'text'}
    """
    level = LEVELS[level_name]
    epochs, batch_size = epochs or level.epochs, max(batch_size, MIN_BATCH)
    parts = list(dict.fromkeys(parts or training_data.DEFAULT_PARTS))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = training_data.find_part_files(parts)
    missing = training_data.missing_drawings(parts, level.views or training_data.VIEWS_PER_PART)
    drawing = missing * training_data.drawing_seconds(files[parts[0]]) if missing else 0.0
    steps = max(len(parts) * IMAGES_PER_PART // batch_size, 1) * epochs
    training = steps * step_seconds(level, batch_size, device)
    return {"drawing": drawing, "training": training, "total": drawing + training, "drawings": missing,
            "device": device.type, "epochs": epochs,
            "text": (f"About {duration(drawing + training)} on this machine" +
                     (f", of which {duration(drawing)} for {missing} drawings that are made only once" if missing else ""))}


class Resumable:
    """Saves a long run after every epoch, so that it can go on after an interruption."""

    def __init__(self, path, key, enabled, **things):
        """
        Args:
            key: What the run is. Only a run with the same key goes on
            things: Everything with a state_dict that must be restored
        """
        self.path, self.key, self.enabled, self.things = path, key, enabled, things

    def load(self, centres, mixed_up, device):
        """Restore everything. Returns how many epochs were done, 0 if there is nothing to go on with."""
        if not self.enabled or not self.path.exists():
            return 0
        try:
            saved = torch.load(self.path, map_location=device)
            if saved["key"] != self.key:
                return 0
            for name, thing in self.things.items():
                thing.load_state_dict(saved[name])
        except Exception as e:
            raise RuntimeError(f"Could not go on with the interrupted training. Delete {self.path} to start again. {e}")
        with torch.no_grad():
            centres.copy_(saved["centres"])
        mixed_up[:] = saved["mixed_up"].cpu().numpy()
        return saved["epoch"]

    def save(self, epoch, centres, mixed_up):
        if self.enabled:
            unfinished = self.path.with_suffix(".part")
            torch.save({"key": self.key, "epoch": epoch, "centres": centres.detach(), "mixed_up": torch.from_numpy(mixed_up),
                        **{name: thing.state_dict() for name, thing in self.things.items()}}, unfinished)
            os.replace(unfinished, self.path)

    def forget(self):
        self.path.unlink(missing_ok=True)


class Trainer:
    def __init__(self):
        self.stop_event = threading.Event()
        self.thread = None

    def start_training(self, epochs=None, batch_size=48, limit=None, dataset_type=DATASET_LDVIEW, parts=None,
                       level="standard"):
        """
        Start training in the background.

        Args:
            epochs: Passes; each shows IMAGES_PER_PART images of every part. Default: what the level says
            batch_size: Images per step (at least MIN_BATCH are used)
            limit: Images per epoch, to make a short test run
            dataset_type: Where the images come from
            parts: Part numbers to learn (LDView only; the other datasets use the parts they hold)
            level: One of LEVELS
        """
        if self.thread and self.thread.is_alive():
            return False, "Training already running"
        epochs = epochs or LEVELS[level].epochs

        self.stop_event.clear()
        state.reset()
        state.is_running = True
        state.total_epochs = epochs
        self.thread = threading.Thread(target=self._run, args=(epochs, batch_size, limit, dataset_type, parts, level),
                                       daemon=True)
        self.thread.start()
        return True, f"Training started with {dataset_type} dataset"

    def stop_training(self):
        """Stop early. What was learned so far is still saved."""
        if not self.thread or not self.thread.is_alive():
            return False, "Training not running"

        self.stop_event.set()
        state.log("Stopping after this step, then saving the model...")
        return True, "Stopping training and saving the model..."

    def _run(self, *args):
        try:
            self._train(*args)
        except Exception as e:
            logger.exception("Training failed")
            state.log(f"ERROR: {e}")
        finally:
            state.is_running, state.phase, state.seconds_left = False, None, None

    def _make_source(self, dataset_type, parts, views, training_seconds):
        if dataset_type == DATASET_LDRAW:
            return training_data.ldraw_source()
        if dataset_type == DATASET_REBRICKABLE:
            return training_data.rebrickable_source()

        started = time.time()

        def progress(done, total, part):
            if self.stop_event.is_set():
                raise RuntimeError("Stopped before training began. The drawings made so far are kept")
            drawing = (time.time() - started) / done * (total - done)
            state.seconds_left = drawing + training_seconds
            if done == total or done % 1000 < 50:
                state.log(f"Drew {done} of {total} pictures, now {part}. {duration(drawing)} to go before training starts")

        state.phase = "drawing"
        source = training_data.RenderSource(parts or training_data.DEFAULT_PARTS, views=views, progress=progress)
        photos = sum(map(len, source.photos.values()))
        if photos:
            state.log(f"Using {photos} real photos of {len(source.photos)} parts")
        belt_videos = sum(map(len, source.belt_videos.values()))
        if belt_videos:
            state.log(f"Using {belt_videos} pictures from belt videos of {len(source.belt_videos)} parts")
        belt_photos = sum(map(len, source.belt_photos.values()))
        if belt_photos:
            state.log(f"Using {belt_photos} photos from your belt of {len(source.belt_photos)} parts" +
                      (f", {source.checked} of them checked on the Inventory page" if source.checked else ""))
        if not photos and not belt_photos and not belt_videos:
            state.log("No real photos found. Drawings alone are weaker on a real camera: see get_real_photos.py and get_belt_videos.py")
        return source

    def _load_previous(self, model, models_dir, device):
        """Continue from the last model if it has this recipe and network. Returns its info, or None."""
        checkpoint, info_path = models_dir / "lego_embedder_final.pth", models_dir / "lego_embedder_final.json"
        if not checkpoint.exists():
            state.log("No model yet: starting from ImageNet weights")
            return None
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        if info.get("recipe") != RECIPE:
            state.log("The saved model was trained the old way: starting again from ImageNet weights")
            return None
        previous = load_model(checkpoint, device)
        if previous.network != model.network:
            state.log(f"The saved model uses the {previous.network} network: starting the {model.network} one from ImageNet weights")
            return None
        model.load_state_dict(previous.state_dict())
        state.checkpoint_loaded, state.checkpoint_path = True, checkpoint.name
        state.log(f"Continuing from {checkpoint.name}")
        return info

    @staticmethod
    def _starting_centres(source, previous, db_path, device):
        """One direction per part. Known parts start where the last model put them."""
        centres = F.normalize(torch.randn(len(source.parts), 128), dim=1)
        if previous and db_path.exists():
            saved = np.load(str(db_path), allow_pickle=True)
            known = dict(zip(saved["part_ids"].tolist(), saved["embeddings"]))
            for i, part in enumerate(source.parts):
                if part in known:
                    centres[i] = F.normalize(torch.tensor(known[part], dtype=torch.float32), dim=0)
        return torch.nn.Parameter(centres.to(device))

    def _train(self, epochs, batch_size, limit, dataset_type, parts, level_name):
        level = LEVELS[level_name]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state.log(f"Preparing {dataset_type} images ({level_name} training on {device})...")
        if batch_size < MIN_BATCH:
            state.log(f"Using a batch size of {MIN_BATCH}; {batch_size} is too small to train well")
            batch_size = MIN_BATCH
        expected = len(parts or training_data.DEFAULT_PARTS) * IMAGES_PER_PART // batch_size * epochs * \
            step_seconds(level, batch_size, device) if level.views else 0
        source = self._make_source(dataset_type, parts, level.views, expected)
        if len(source.parts) < 2:
            raise ValueError("Training needs at least 2 parts")
        n = len(source.parts)
        images_per_epoch = min(limit or n * IMAGES_PER_PART, n * IMAGES_PER_PART)
        steps = max(images_per_epoch // batch_size, 1)
        state.log(f"{n} parts, {steps} steps of {batch_size} images per epoch, {epochs} epochs")

        models_dir = training_data.base_dir("output") / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        db_path = models_dir.parent / "reference_db.npz"
        model = LegoEmbeddingNet(embedding_dim=128, network=level.network).to(device, memory_format=torch.channels_last)
        previous = self._load_previous(model, models_dir, device)
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.momentum = 0.1  # MobileNet's 0.01 needs thousands of steps to settle
        centres = self._starting_centres(source, previous, db_path, device)
        optimizer = torch.optim.AdamW([*model.parameters(), centres], lr=1e-3, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, PEAK_LR_CONTINUE if previous else PEAK_LR, total_steps=max(epochs * steps, 2))
        average = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998), use_buffers=True) if level.average else None
        mixed_up = np.full((n, n), 1.0 / n)  # how much of its probability each part gives to each other part
        run = Resumable(models_dir / "training_state.pt",
                        [level_name, dataset_type, epochs, steps, batch_size, source.parts], enabled=level.average,
                        model=model, average=average, optimizer=optimizer, scheduler=scheduler)
        first_epoch = run.load(centres, mixed_up, device)
        if first_epoch:
            state.log(f"Going on with the training that was interrupted after epoch {first_epoch}")

        state.parts_stats = {p: {'views': source.count(p), 'epochs': 0.0, 'samples': 0, 'loss_sum': 0.0}
                             for p in source.parts}
        state.total_batches = steps
        state.phase = "training"

        def make_batch(rng):
            which = np.concatenate([rng.permutation(n) for _ in range(batch_size // n + 1)])[:batch_size]
            if level.hard_pairs:
                # Every other pair of images shows two parts that the model takes for each other
                rows = mixed_up + mixed_up.T
                np.fill_diagonal(rows, 0)
                pairs = rng.choice(n * n, batch_size // 4, p=(rows / rows.sum()).ravel())
                which[:len(pairs) * 2] = np.concatenate([pairs // n, pairs % n])
            return which, [source.sample(source.parts[k], rng) for k in which]

        model.train()
        done_steps = first_epoch * steps
        epoch_times = deque(maxlen=5)
        # Helper threads prepare the next batches while the network works on this one. A graphics card is much
        # faster than one of them
        helpers = min(os.cpu_count() or 1, 8) if device.type == "cuda" else 1
        with ThreadPoolExecutor(helpers) as pool:
            upcoming = deque(pool.submit(make_batch, np.random.default_rng()) for _ in range(helpers))
            for epoch in range(first_epoch, epochs):
                state.epoch = epoch + 1
                losses, spent, started = [], np.zeros(3), time.time()
                for step in range(steps):
                    if self.stop_event.is_set():
                        break
                    t0 = time.time()
                    which, images = upcoming.popleft().result()
                    upcoming.append(pool.submit(make_batch, np.random.default_rng()))
                    t1 = time.time()
                    batch = training_data.to_tensor(images).to(device, memory_format=torch.channels_last)
                    with torch.autocast("cuda", torch.bfloat16,
                                        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                        embeddings = model(batch)
                    similarity = embeddings.float() @ F.normalize(centres, dim=1).T
                    each = F.cross_entropy(similarity * SCALE, torch.from_numpy(which).to(device), reduction='none')
                    t2 = time.time()
                    optimizer.zero_grad()
                    each.mean().backward()
                    optimizer.step()
                    scheduler.step()
                    if average is not None:
                        average.update_parameters(model)
                    if level.hard_pairs:
                        for k, chances in zip(which, (similarity.detach() * SCALE).softmax(dim=1).cpu().numpy()):
                            mixed_up[k] = 0.95 * mixed_up[k] + 0.05 * chances
                    done_steps += 1
                    losses.append(each.mean().item())
                    spent += (t1 - t0, t2 - t1, time.time() - t2)
                    self._report_step(step, which, images, each.tolist(), source.parts, images_per_epoch / n, spent)
                    seconds = np.mean(epoch_times) if epoch_times else (time.time() - started) / (step + 1) * steps
                    state.seconds_left = seconds * (epochs - epoch - (step + 1) / steps)
                if self.stop_event.is_set():
                    break
                epoch_times.append(time.time() - started)
                loss = float(np.mean(losses))
                state.loss_history.append({'epoch': epoch + 1, 'loss': loss})
                state.log(f"Epoch {epoch + 1}: loss {loss:.3f} in {epoch_times[-1]:.0f}s, "
                          f"{duration(state.seconds_left)} to go")
                torch.save((average.module if average else model).state_dict(), models_dir / "lego_embedder_latest.pth")
                run.save(epoch + 1, centres, mixed_up)
                if level.average and epoch + 1 < epochs and (epoch + 1) % max(epochs // CHECKS, 1) == 0:
                    average.eval()
                    accuracy, tested_on = self._test(average.module, source, centres.detach().cpu().numpy(), device)
                    state.log(f"So far: {accuracy:.0%} of {tested_on}")
            for batch in upcoming:
                batch.cancel()

        if done_steps == 0:
            state.log("Stopped before anything was learned. The previous model is unchanged.")
            return
        state.phase, state.seconds_left = "finishing", None
        self._finish(average.module if average else model, source, device, models_dir, db_path, previous, done_steps,
                     dataset_type, level_name)
        if self.stop_event.is_set():
            if level.average:
                state.log("Start the same training again to go on from here")
        else:
            run.forget()

    @staticmethod
    def _report_step(step, which, images, losses, parts, per_part, spent):
        state.batch_number = step + 1
        state.loss = float(np.mean(losses))
        for k, loss in zip(which, losses):
            stats = state.parts_stats[parts[k]]
            stats['samples'] += 1
            stats['loss_sum'] += loss
            stats['epochs'] = stats['samples'] / per_part
        total = max(spent.sum(), 1e-9)
        state.timing_stats = {'data_generation': spent[0] / total * 100, 'forward_pass': spent[1] / total * 100,
                              'backward_pass': spent[2] / total * 100, 'total_time': float(spent.sum())}
        if step % 2 == 0:
            state.latest_images = [{'part': parts[k], 'image': to_b64(i)} for k, i in zip(which[:6], images[:6])]

    def _finish(self, model, source, device, models_dir, db_path, previous, steps, dataset_type, level):
        """Build the reference database, test the model, and put both in place."""
        model.eval()
        state.log("Building the reference database...")
        references = reference_embeddings(model, source, device)
        accuracy, tested_on = self._test(model, source, references, device)
        before = previous.get("accuracy") if previous and previous.get("tested_on") == tested_on else None
        state.result = {'accuracy': accuracy, 'tested_on': tested_on, 'previous_accuracy': before}

        final, info_path = models_dir / "lego_embedder_final.pth", models_dir / "lego_embedder_final.json"
        if final.exists():
            shutil.copy(final, models_dir / "lego_embedder_previous.pth")
        unfinished = models_dir / "lego_embedder_final.part"
        torch.save(model.state_dict(), unfinished)
        info_path.unlink(missing_ok=True)
        os.replace(unfinished, final)
        save_reference_db(db_path, source.parts, references)
        info_path.write_text(json.dumps({"recipe": RECIPE, "dataset": dataset_type, "level": level, "parts": source.parts,
                                         "steps": steps, "checked": getattr(source, "checked", 0), "accuracy": accuracy, "tested_on": tested_on}, indent=2))
        state.log(f"Right part first time: {accuracy:.0%} of {tested_on}" +
                  (f" (last model: {before:.0%})" if before is not None else ""))
        state.log("Training complete. The new model is in use.")

    @staticmethod
    def _test(model, source, references, device):
        """Accuracy on photos kept out of training: from the belt if there are any, else downloaded, else made up."""
        belt_photos = training_data.load_photos("test", source.parts, "belt_photos")
        photos = belt_photos or training_data.load_photos("test", source.parts)
        if photos:
            images = [i for p in photos for i in photos[p]]
            labels = [p for p in photos for _ in photos[p]]
            if belt_photos:
                kind = "photos from your belt"
            else:
                # In the archive, colour and background give many parts away. Changing both makes the test honest
                rng = np.random.default_rng(3)
                bricks = [training_data.cut_out(i) for i in images]
                images = [i if b is None else training_data.paste_photo(b, rng) for i, b in zip(images, bricks)]
                kind = "real photos in changed colours"
            tested_on = f"{len(images)} {kind} of {len(photos)} parts"
        else:
            rng = np.random.default_rng(3)
            by_part = {p: source.test_images(p, rng) for p in source.parts}
            images = [i for p in by_part for i in by_part[p]]
            labels = [p for p in by_part for _ in by_part[p]]
            tested_on = f"{len(images)} made-up images of {len(source.parts)} parts (no real photos to test on)"
        unit = references / np.linalg.norm(references, axis=1, keepdims=True)
        best = np.argmax(training_data.embed(model, images, device) @ unit.T, axis=1)
        return float(np.mean([source.parts[b] == label for b, label in zip(best, labels)])), tested_on


# Global instance
training_manager = Trainer()
