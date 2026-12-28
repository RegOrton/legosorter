"""
Real-time inference engine for Lego piece classification.

This module provides real-time classification of Lego pieces from the webcam stream.
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from model import LegoEmbeddingNet, load_model
from background_diff_detector import BackgroundDiffDetector
import brick_color
import brick_geometry
import brick_splitter
from belt_marks import BeltMarks
from brick_size import FIELD_OF_VIEW, BeltCamera, find_outline, rectangle, size_scores
from brick_tracker import BrickTracker, crop_brick
from settings_manager import get_settings_manager
from training_data import base_dir
import cv2
import numpy as np
from pathlib import Path
import base64
import logging
import threading
import time
from collections import deque
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LegoClassifier(nn.Module):
    """Classifier built on top of the embedding model."""
    
    def __init__(self, embedding_dim=128, num_classes=10):
        super(LegoClassifier, self).__init__()
        self.embedder = LegoEmbeddingNet(embedding_dim=embedding_dim, pretrained=False)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        embeddings = self.embedder(x)
        logits = self.classifier(embeddings)
        return logits, embeddings


# Training compares embeddings at this scale, so similarity * SCALE is a log-probability up to a constant
SCALE = 16.0
# Best similarity of parts the model was taught: below UNKNOWN_BELOW for 1 to 4 in 100. Of gears and wheels it was not
# taught, a quarter are below that and two thirds below FAMILIAR_FROM
UNKNOWN_BELOW, FAMILIAR_FROM = 0.55, 0.7
OUTLINE_CANDIDATES = 8  # only the likeliest parts are compared by outline, which takes some 20 ms each
DOUBTFUL = 0.5  # highest confidence for a part whose outline does not really fit
WORTH_NAMING = 0.03  # least confidence of an alternative that is offered


class InferenceMode(Enum):
    MANUAL = "manual"
    AUTO = "auto"

class AutoState(Enum):
    WAITING = "waiting"         # No brick in view
    STABILIZING = "stabilizing" # Following a brick that is not classified yet
    CLASSIFIED = "classified"   # Every brick in view has been classified
    COOLDOWN = "cooldown"     # Short cooldown after classification

class InferenceState:
    """Shared state for inference results."""

    def __init__(self):
        self.is_running = False
        self.predictions = []  # List of recent predictions
        self.history = deque(maxlen=30)  # the latest bricks with their pictures, for the dashboard
        self.current_prediction = None  # Latest prediction
        self.fps = 0.0
        self.frame_count = 0
        self.error = None
        self.bounding_boxes = []  # List of detected bounding boxes
        self.center_detected = False  # True if object detected in center

        # New State Machine fields
        self.mode = InferenceMode.AUTO.value
        self.auto_state = AutoState.WAITING.value
        self.last_classification_time = 0.0

        # Calibration state
        self.is_calibrated = False
        self.calibration_status = "Not calibrated"


class InferenceEngine:
    """Real-time inference engine for webcam stream."""

    def __init__(self, model_path=None, reference_db_path=None, num_classes=10, class_names=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]

        # Embedding model and reference database, reloaded whenever training replaces them
        self.model = LegoEmbeddingNet(embedding_dim=128, pretrained=False).to(self.device).eval()
        self.reference_db = None
        self._loaded_files = None
        self.reload_if_changed(model_path, reference_db_path)
        if self.reference_db is None:
            logger.warning("No reference database found. Bricks will be reported as Unknown until a model is trained.")

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        # Seams and flaps of the belt, which are not counted
        self.belt_marks = BeltMarks(base_dir("output") / "belt_marks.npz", self._embed)

        self.state = InferenceState()
        self.stop_event = threading.Event()
        self.trigger_event = threading.Event() # For manual trigger

        self.thread = None
        self.camera = None
        self._sorting_lock = threading.RLock()  # a frame is processed completely before sorting stops
        self._frame_shape = None

        # FPS tracking
        self.frame_times = deque(maxlen=30)
        self._last_frame_at = None
        self._frame_gaps = deque(maxlen=90)  # seconds between frames

        # Load detector settings from settings manager
        settings_manager = get_settings_manager()
        detector_settings = settings_manager.get("detector", {})

        # Fast background differencing detector (replaces MOG2)
        self.detector = BackgroundDiffDetector(
            min_area_percent=detector_settings.get("min_area_percent", 0.001),
            max_area_percent=detector_settings.get("max_area_percent", 0.5),
            diff_threshold=detector_settings.get("diff_threshold", 30),
            center_tolerance=detector_settings.get("center_tolerance", 0.15),
            edge_margin=detector_settings.get("edge_margin", 20),
            min_aspect_ratio=detector_settings.get("min_aspect_ratio", 0.08),
            max_aspect_ratio=detector_settings.get("max_aspect_ratio", 12.0),
            belt_region=detector_settings.get("belt_region", (0.0, 0.0, 1.0, 1.0)),
            min_side_percent=detector_settings.get("min_side_percent", 0.035)
        )

        # Try to load saved calibration
        if self.detector.load_calibration():
            self.state.is_calibrated = True
            self.state.calibration_status = "Loaded from disk"
            logger.info("Loaded saved calibration on startup")
        else:
            logger.info("No saved calibration found - calibration required")

        # Converts sizes in the picture to mm. Brick size is ignored until this has been calibrated
        self.belt_camera = BeltCamera(settings_manager.get("frame_width_mm"), settings_manager.get("camera_elevation"),
                                      settings_manager.get("camera_field_of_view", FIELD_OF_VIEW))

        self.side = None  # SideCamera, if there is a second camera
        self.capture = None  # PhotoCapture while labelled photos are being collected
        self.part_weights = {}  # {part: how much more likely it is, as a logarithm}, see Inventory.part_weights
        self.sorter = None  # Sorter while bricks are being recorded in the inventory
        self._stop_at_loop = None  # a video file is captured or sorted only once

        # Follows each brick so it is classified once, from two views where possible
        self.tracker = BrickTracker()

        # Where the camera is (CameraPose), for comparing outlines. None: not calibrated, outlines are ignored
        self.camera_calibration = None  # CameraCalibration while known bricks are run past
        self.last_camera_message = None  # how the last one ended
        self.camera_pose = None
        if settings_manager.get("camera_pose"):
            self.camera_pose = brick_geometry.CameraPose(*settings_manager.get("camera_pose"))

        # Light on a white brick compared with the belt (RGB). None: the belt itself is taken for white
        self.white_brick = settings_manager.get("white_brick")
        self._light = None  # (background, white_brick, BeltLight) it was made for
        self.tracker.measure_color = self._measure_color
        self.tracker.separate = self._separate

    def reload_if_changed(self, model_path, reference_db_path):
        """
        Load the model and reference database if their files are new. Safe while running.

        Returns:
            True if something was loaded
        """
        def stamp(path):
            path = Path(path) if path else None
            return (str(path), path.stat().st_mtime_ns) if path and path.exists() else None

        files = (stamp(model_path), stamp(reference_db_path))
        if files == self._loaded_files:
            return False
        self._loaded_files = files  # also when loading fails, so a bad file is not retried on every call
        if files[0]:
            try:
                self.model = load_model(model_path, self.device)
                if hasattr(self, "belt_marks"):
                    self.belt_marks.model_changed()
                logger.info(f"Loaded embedding model from {model_path}")
            except Exception as e:
                logger.error(f"Could not load model, keeping the current one: {e}")
        if files[1]:
            self._load_reference_db(reference_db_path)
        return any(files)

    def _load_reference_db(self, db_path):
        """Load reference embedding database for nearest-neighbor classification."""
        try:
            data = np.load(str(db_path), allow_pickle=True)
            self.reference_db = {
                'part_ids': data['part_ids'].tolist(),
                'embeddings': data['embeddings'],
                'metadata': data['metadata'].tolist() if 'metadata' in data else [],
                # Databases from before the camera could be tilted hold two numbers per outline, not three
                'sizes': data['sizes'] if 'sizes' in data and data['sizes'].shape[-1] == 3 else None,
                'shapes': (brick_geometry.unpack(data['shape_rows'], data['shape_points'], len(data['part_ids']))
                           if 'shape_rows' in data else None)
            }
            logger.info(f"Loaded reference database with {len(self.reference_db['part_ids'])} parts")
            logger.info(f"Parts: {', '.join(self.reference_db['part_ids'][:10])}...")
        except Exception as e:
            logger.error(f"Failed to load reference database: {e}")
            self.reference_db = None

    def _size_mm(self, measurements, frame_shape):
        """
        Combine measurements of one brick, each ((long side, short side) in pixels, (x, y)).

        Returns:
            Tuple of (long side in mm, short side in mm, camera elevation or None), or None if there is
            no measurement or calibration
        """
        if not measurements or not self.belt_camera.frame_width_mm:
            return None
        sizes = [np.multiply(size, self.belt_camera.mm_per_pixel(x, y, frame_shape)) for size, (x, y) in measurements]
        elevations = [self.belt_camera.elevation_at(x, y, frame_shape) for _, (x, y) in measurements]
        long_side, short_side = np.median(sizes, axis=0)
        return float(long_side), float(short_side), None if elevations[0] is None else float(np.median(elevations))

    def use_side_camera(self, side):
        """Use this SideCamera from now on, or none. The one before is closed."""
        with self._sorting_lock:
            before, self.side = self.side, side
            if self.camera_calibration:
                self.stop_camera_calibration()
        if before:
            before.close()

    def start_camera_calibration(self, part, shapes):
        """Work out where the camera is from the next few bricks, all of this part. They are not classified."""
        self.camera_calibration = brick_geometry.CameraCalibration(part, shapes)
        if self.side and self.side.detector.is_calibrated:
            self.camera_calibration.side = self.side
        self.set_mode(InferenceMode.AUTO.value)

    def stop_camera_calibration(self):
        self.camera_calibration = None

    def _solve_camera(self, calibration):
        try:
            calibration.solve()
        except Exception as e:
            logger.error(f"Camera calibration failed: {e}")
            calibration.message, calibration.finished = f"Camera calibration failed: {e}", True
        if self.camera_calibration is not calibration or not calibration.finished:
            return  # cancelled meanwhile, or it needs another brick
        self.camera_calibration = None
        if calibration.pose:
            pose = self.camera_pose = calibration.pose
            get_settings_manager().set("camera_pose", [pose.frame_width_mm, pose.elevation, pose.field_of_view])
            if self.side and calibration.side is self.side:
                self.side.use(calibration.side_pose, calibration.link)
                get_settings_manager().set("side_pose", self.side.saved())
        self.last_camera_message = calibration.message
        logger.info(calibration.message)

    def _sightings(self, outlines, frame_shape):
        """The outlines of one brick as `brick_geometry.mismatch` needs them: (sightings, view), or None."""
        if not outlines or self.camera_pose is None or not (self.reference_db or {}).get('shapes'):
            return None
        view = self.camera_pose.at(frame_shape)
        belt = self.detector.belt_box(frame_shape[1], frame_shape[0])
        seen = brick_geometry.sightings(outlines, belt, view)
        return (seen, view) if seen else None

    def _rank_parts(self, embedding, size_mm=None, count=3, sightings=None):
        """
        The parts this could be, most likely first.

        Args:
            embedding: Embedding of the brick
            size_mm: Result of `_size_mm`. If given, parts that cannot look that size lose out
            count: How many to return
            sightings: Result of `_sightings`, and what a second camera saw as (sightings, view, turn). If given, it is
                used instead of the size, which it includes

        Returns:
            List of (part id, confidence). The confidence says how clearly a part leads over all others, and is
            lowered for a brick that looks little like any part the model was taught. Empty without a database, or if
            the brick looks like none of them
        """
        if self.reference_db is None:
            return []
        references = self.reference_db['embeddings']
        references = references / (np.linalg.norm(references, axis=1, keepdims=True) + 1e-8)
        similarities = references @ (embedding / (np.linalg.norm(embedding) + 1e-8))
        familiar = (similarities.max() - UNKNOWN_BELOW) / (FAMILIAR_FROM - UNKNOWN_BELOW)
        if familiar < 0:
            return []
        parts, misfit = self.reference_db['part_ids'], False
        scores = similarities * SCALE + [self.part_weights.get(p, 0.0) for p in parts]
        if sightings is not None:
            off = np.full(len(parts), np.nan)
            for i in np.argsort(-scores)[:OUTLINE_CANDIDATES]:
                if self.reference_db['shapes'][i]:
                    off[i] = brick_geometry.mismatch(self.reference_db['shapes'][i], *sightings)
            scores = scores + brick_geometry.log_odds(off)
            # Of special bricks that the model was not taught, 46 in 100 got a confident wrong name, and 28 with this
            misfit = off[int(np.argmax(scores))] > brick_geometry.GOOD_FIT
        elif size_mm is not None and self.reference_db.get('sizes') is not None:
            scores = scores + size_scores(size_mm[:2], self.reference_db['sizes'], size_mm[2])
        chances = np.exp(scores - scores.max())
        chances *= min(familiar, 1, DOUBTFUL if misfit else 1) / chances.sum()
        return [(parts[i], float(chances[i])) for i in np.argsort(-chances)[:count]]

    def _find_nearest_neighbor(self, embedding, size_mm=None):
        """The most likely part as (part id, confidence), or (None, 0.0)."""
        return next(iter(self._rank_parts(embedding, size_mm, 1)), (None, 0.0))

    def calibrate_background(self, frame):
        """
        Calibrate background from current frame.

        Call this when frame shows only the background (no objects).

        Args:
            frame: Input frame (BGR)

        Returns:
            Tuple of (success, message)
        """
        success = self.detector.calibrate(frame)
        self.state.is_calibrated = success

        if success:
            self.state.calibration_status = "Calibrated"
            logger.info("Background calibration successful")
            return True, "Background calibrated successfully"
        else:
            self.state.calibration_status = "Calibration failed"
            return False, "Failed to calibrate background"

    def calibrate_size(self, frames, length_mm, samples, elevation=None, field_of_view=FIELD_OF_VIEW):
        """
        Learn how much belt the picture shows, from a brick of known size.

        The brick must lie flat near the centre, with its long side running across the picture.

        Args:
            frames: A few pictures of it (BGR)
            length_mm: Its real long side
            samples: Outline sizes of the part, to check that this is the right brick
            elevation: Camera angle above the belt in degrees (90 is straight down), if known
            field_of_view: Angle the picture covers from left to right, in degrees

        Returns:
            Tuple of (success, message)
        """
        if not self.state.is_calibrated:
            return False, "Calibrate the background first"
        found = []
        for frame in frames:
            boxes = [b for b in self.detector.detect(frame)[0] if not b['touches_edge']]
            if len(boxes) == 1:
                outline = find_outline(frame, boxes[0])
                if outline:
                    found.append((*outline[0], boxes[0]['center_x'], boxes[0]['center_y']))
        if len(found) < max(len(frames) // 2, 1):
            return False, "Could not measure the brick. Put exactly one near the centre, in a colour that stands out"
        long_side, short_side, x, y = np.median(found, axis=0)
        shape = frames[0].shape
        mm_per_pixel = length_mm / long_side
        camera = BeltCamera(1.0, elevation, field_of_view)
        seen = (length_mm, short_side * mm_per_pixel)
        if size_scores(seen, samples[None], camera.elevation_at(x, y, shape))[0] < np.log(1.0):
            return False, ("That does not look like this part lying flat. Check the part number and the camera angle, "
                           "and turn the brick so that its long side runs left to right")
        camera.frame_width_mm = float(mm_per_pixel / camera.mm_per_pixel(x, y, shape))
        self.belt_camera = camera
        logger.info(f"Size calibrated: {camera.frame_width_mm:.0f} mm across, elevation {elevation}")
        return True, f"The picture shows {camera.frame_width_mm:.0f} mm of belt across its middle"

    @property
    def belt_light(self):
        """The light on the belt (BeltLight), or None before the background is calibrated."""
        background, white = self.detector.bg_frame, self.white_brick
        if background is None:
            return None
        if self._light is None or self._light[0] is not background or self._light[1] is not white:
            self._light = (background, white, brick_color.BeltLight(background, white))
        return self._light[2]

    def _measure_color(self, frame, outline):
        light = self.belt_light
        return brick_color.measure(frame, light, outline) if light and light.background.shape == frame.shape else None

    def _separate(self, frame, outline):
        """Pictures of the bricks in an outline if several touch each other, else an empty list."""
        light = self.belt_light
        if light is None or light.background.shape != frame.shape:
            return []
        return brick_splitter.separate(frame, light.background, outline)

    def calibrate_color(self, frames):
        """
        Learn the light from a white brick, for a belt that is not white.

        Args:
            frames: A few pictures of one white brick (BGR)

        Returns:
            Tuple of (success, message)
        """
        light = self.belt_light
        if light is None:
            return False, "Calibrate the background first"
        found = []
        for frame in frames:
            boxes = [b for b in self.detector.detect(frame)[0] if not b['touches_edge']]
            outline = find_outline(frame, boxes[0]) if len(boxes) == 1 else None
            ratio = brick_color.white_ratio(frame, light.background, outline[1]) if outline else None
            if ratio is not None:
                found.append(ratio)
        if len(found) < max(len(frames) // 2, 1):
            return False, ("Could not see one white brick. Put exactly one in view, on an otherwise empty belt, "
                           "and dim the light if the brick looks washed out")
        self.white_brick = [float(v) for v in np.median(found, axis=0)]
        return True, "Colours are now judged by that white brick"

    def recalibrate_background(self):
        """Reset calibration."""
        self.detector.reset_calibration()
        self.state.is_calibrated = False
        self.state.calibration_status = "Not calibrated"
        self.tracker.reset()
        logger.info("Background calibration reset")
        return True, "Calibration reset"

    def get_calibration_status(self):
        """Get detailed calibration status."""
        return self.detector.get_calibration_status()

    def start_capture(self, capture):
        """
        Save every brick with `capture` (a PhotoCapture) instead of classifying it.

        A video file is played once from its beginning, so that no brick is saved twice.
        """
        self.stop_capture()
        self.stop_camera_calibration()
        self.learn_belt(False)
        self._play_video_once()
        self.tracker.reset()
        self.tracker.crop_after_classifying = True
        self.capture = capture

    def _play_video_once(self):
        """If the camera is a video file, start it over and stop capturing or sorting when it ends."""
        self._stop_at_loop = None
        if self.camera is not None and getattr(self.camera, 'camera_type', None) == 'video_file':
            self.camera.restart_video()
            if self.side:
                self.side.restart()
            self._stop_at_loop = self.camera.loops + 1

    def start_sorting(self, sorter):
        """Hand every classified brick to `sorter` (an inventory.Sorter)."""
        with self._sorting_lock:
            self.stop_camera_calibration()
            self.learn_belt(False)
            self.set_mode(InferenceMode.AUTO.value)
            self._play_video_once()
            self.sorter = sorter

    def stop_sorting(self):
        """Record the bricks still in view and stop. Returns the Sorter, or None if none was running."""
        with self._sorting_lock:
            sorter = self.sorter
            if sorter:
                for track in self.tracker.tracks:
                    if not track.classified and track.hits >= self.tracker.min_hits and track.best.views(0):
                        track.classified = True
                        if not self._is_belt(track, self._frame_shape[0]):
                            self._classify_track(track, self._frame_shape)
                self.sorter = None
                sorter.inventory.back_up()
        return sorter

    def learn_belt(self, on):
        """Start or stop remembering everything that passes as part of the empty belt."""
        if on:
            self.stop_capture()
            self.stop_camera_calibration()
            self.set_mode(InferenceMode.AUTO.value)
        self.belt_marks.learning = on

    def _is_belt(self, track, frame_height):
        """Whether a track is a seam or flap of the belt. While learning, everything is."""
        view = track.best.last_view
        if view is None or not (len(self.belt_marks) or self.belt_marks.learning):
            return False
        corners = [(*o.min(axis=0), *o.max(axis=0)) for o in track.best.outlines]
        box = track.box
        if corners:
            left, top, right, bottom = np.median(corners, axis=0)
            box = {"x": left, "y": top, "width": right - left, "height": bottom - top}
        if self.belt_marks.learning:
            self.belt_marks.add(box, view[1], frame_height)
            return True
        return self.belt_marks.matches(box, view[1], frame_height)

    def _classify_track(self, track, frame_shape):
        """Classify a track: usually one brick, more if several touch each other."""
        bricks = track.best.bricks()
        calibration = self.camera_calibration
        if calibration:
            belt = self.detector.belt_box(frame_shape[1], frame_shape[0])
            if len(bricks) == 1 and calibration.add(track.outlines, belt, frame_shape, track.side.outlines, track.pairs):
                threading.Thread(target=self._solve_camera, args=(calibration,), daemon=True).start()
            return
        for brick in bricks:
            # The second camera does not tell bricks that touch apart
            self._classify_brick(brick, len(bricks), track.barely_seen, frame_shape, track if len(bricks) == 1 else None)

    def _classify_brick(self, brick, touching, barely_seen, frame_shape, track=None):
        first, *others = brick.views(self.tracker.view_separation * frame_shape[1])
        from_side = track.side.views(self.tracker.view_separation * frame_shape[1]) if track and self.side else []
        sightings = self._sightings(brick.outlines, frame_shape)
        seen_from_side = self.side.sightings(track) if from_side and sightings else None
        if seen_from_side:
            sightings = (*sightings, seen_from_side)
        ok = self._run_classifier(first, [*others, *from_side], brick.id, self._size_mm(brick.sizes, frame_shape), brick.colors,
                                  sightings)
        if ok and self.state.current_prediction:
            self.state.current_prediction['side_views'] = len(from_side)  # from the second camera
            self.state.current_prediction['touching'] = touching  # how many bricks were in contact, itself included
        if ok and barely_seen and self.state.current_prediction['color']:
            self.state.current_prediction['color_margin'] = 0.0  # such colours were often wrong on real belt videos
        if self.sorter:
            _, jpeg = cv2.imencode('.jpg', cv2.resize(first, (224, 224), interpolation=cv2.INTER_AREA))
            # A brick that could not be classified still falls into the box, so it is recorded too
            self.sorter.add(self.state.current_prediction if ok else None, jpeg.tobytes(),
                            self._evidence(brick, track, sightings))

    def _evidence(self, brick, track, sightings):
        """What part_finder.find needs to find out what a brick is, or None if its outline could not be compared."""
        if not sightings or not brick.looks:
            return None
        from part_finder import pictures_of

        seen, view, *more = sightings
        pictures = pictures_of(brick.looks, view)
        if more:
            pictures += pictures_of(track.side.looks, more[0][1], more[0][2])
        code = brick_color.PALETTE.get((self.state.current_prediction or {}).get('color'))
        color = tuple(int(code[i:i + 2], 16) for i in (4, 2, 0)) if code else (150, 150, 150)
        return {'seen': seen, 'view': view, 'more': more, 'pictures': pictures, 'color': color}

    def stop_capture(self):
        """Back to classifying. Returns the finished PhotoCapture, or None if none was running."""
        capture, self.capture = self.capture, None
        if capture:
            capture.finish()
            self.tracker.crop_after_classifying = False
            self.tracker.reset()
        return capture

    def set_mode(self, mode_str):
        """Set inference mode (auto/manual)."""
        try:
            new_mode = InferenceMode(mode_str)
            self.state.mode = new_mode.value
            logger.info(f"Switched inference mode to: {new_mode.value}")

            # Reset internal state on mode switch
            self.state.auto_state = AutoState.WAITING.value
            self.tracker.reset()
            return True, f"Mode set to {mode_str}"
        except ValueError:
            return False, f"Invalid mode: {mode_str}"

    def trigger(self):
        """Manually trigger classification."""
        if self.state.mode != InferenceMode.MANUAL.value:
             # Even in auto mode, we might want to force a trigger? 
             # For now let's allow it but log a warning if it's weird.
             logger.info("Manual trigger received (in Auto mode)")
        else:
             logger.info("Manual trigger received")
        
        self.trigger_event.set()
        return True

    def start(self, camera):
        """Start inference on the camera stream."""
        if self.thread and self.thread.is_alive():
            return False, "Inference already running"
        
        self.camera = camera
        self.stop_event.clear()
        self.state.is_running = True
        self.state.error = None
        
        self.thread = threading.Thread(target=self._inference_loop)
        self.thread.daemon = True
        self.thread.start()
        
        return True, "Inference started"
    
    def stop(self):
        """Stop inference."""
        if not self.thread or not self.thread.is_alive():
            return False, "Inference not running"
        
        self.stop_event.set()
        self.thread.join(timeout=5)
        self.state.is_running = False
        self.stop_camera_calibration()
        self.learn_belt(False)
        self.stop_capture()
        self.stop_sorting()
        
        return True, "Inference stopped"
    
    def _detect_objects(self, frame):
        """Detect objects in frame using fast background differencing."""
        if not self.state.is_calibrated:
            return [], False
        if self.detector.bg_frame is not None and self.detector.bg_frame.shape != frame.shape:
            self.state.is_calibrated = False
            self.state.calibration_status = "Calibrate again: the picture has another size now"
            logger.warning(self.state.calibration_status)
            return [], False

        bounding_boxes, center_detected, _ = self.detector.detect(frame)
        return bounding_boxes, center_detected

    def _embed(self, images):
        """Unit-length embeddings for a list of BGR images."""
        batch = torch.stack([self.transform(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)) for i in images])
        with torch.no_grad():
            return self.model(batch.to(self.device)).cpu().numpy()

    def _run_classifier(self, image, more_views=(), track_id=None, size_mm=None, colors=(), sightings=None):
        """
        Classify one brick by nearest-neighbor search in embedding space.

        Args:
            image: Crop of the brick (BGR)
            more_views: Further crops of the same brick, seen from other angles
            track_id: The tracker's number for this brick
            size_mm: Result of `_size_mm`, if the brick could be measured
            colors: Lab colours measured in the frames that showed this brick
            sightings: Result of `_sightings`, if outlines can be compared
        """
        try:
            # Averaging the unit-length embeddings averages each part's similarity over the views
            embedding = self._embed([image, *more_views]).mean(axis=0)

            color, color_margin = brick_color.name(np.median(colors, axis=0)) if len(colors) else (None, None)

            ranked = self._rank_parts(embedding, size_mm, sightings=sightings)
            part, confidence = ranked[0] if ranked else ("Unknown", 0.0)
            prediction = {
                'class_name': part,
                'confidence': confidence,
                'alternatives': [p for p, chance in ranked[1:] if chance >= WORTH_NAMING],  # what else it could be
                'views': 1 + len(more_views),
                'track_id': track_id,
                'size_mm': [round(s, 1) for s in size_mm[:2]] if size_mm else None,
                'color': color,  # LEGO colour name, or None if the light is not known
                'color_margin': color_margin,  # 0: tied with another colour, 1: certain
                'timestamp': time.time()
            }

            self.state.current_prediction = prediction
            self.state.predictions.append(prediction)
            _, jpeg = cv2.imencode('.jpg', cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA))
            self.state.history.append({'part_id': part, 'color': color, 'confidence': confidence,
                                       'thumbnail': base64.b64encode(jpeg).decode()})
            
            # Keep only last 100 predictions
            if len(self.state.predictions) > 100:
                self.state.predictions.pop(0)
            
            self.state.last_classification_time = time.time()
            logger.info(f"Classified: {prediction['class_name']} ({prediction['confidence']:.2f})")
            return True
            
        except Exception as e:
            logger.error(f"Classifier error: {e}")
            self.state.error = str(e)
            return False

    def _classify_current(self, frame, bounding_boxes):
        """Classify the brick nearest the centre of the frame (manual mode)."""
        if not bounding_boxes:
            logger.warning("No brick detected, classifying the whole frame")
            return self._run_classifier(frame)
        cx, cy = frame.shape[1] / 2, frame.shape[0] / 2
        box = min(bounding_boxes, key=lambda b: (b['center_x'] - cx) ** 2 + (b['center_y'] - cy) ** 2)
        outline = find_outline(frame, box)
        parts = self._separate(frame, outline[1]) if outline else []
        if parts:  # of several that touch, take the one nearest the centre
            frame, part = min(parts, key=lambda p: (p[1]['x'] + p[1]['width'] / 2 - cx) ** 2 +
                                                   (p[1]['y'] + p[1]['height'] / 2 - cy) ** 2)
            outline = rectangle(part['shape'][0].astype(np.float32)), part
        size_mm = self._size_mm([(outline[0], (box['center_x'], box['center_y']))], frame.shape) if outline else None
        color = self._measure_color(frame, outline[1]) if outline else None
        points = [np.concatenate(outline[1]['shape'])] if outline and not parts else []
        return self._run_classifier(crop_brick(frame, outline[1] if outline else box), track_id=box.get('track_id'),
                                    size_mm=size_mm, colors=[] if color is None else [color],
                                    sightings=self._sightings(points, frame.shape))

    def _steps_since_last_frame(self):
        """Time since the frame before, in units of the usual time. A video file waits, so there it is always 1."""
        now, before = time.monotonic(), self._last_frame_at
        self._last_frame_at = now
        if before is None or getattr(self.camera, 'camera_type', None) == 'video_file':
            return 1.0
        self._frame_gaps.append(now - before)
        return float(np.clip(self._frame_gaps[-1] / max(np.median(self._frame_gaps), 1e-3), 0.5, 60))

    def _process_frame(self, frame, steps=1.0):
        """
        Process a single frame for inference logic.

        Args:
            steps: Result of `_steps_since_last_frame`
        """
        try:
            self._frame_shape = frame.shape
            # Preprocess / Detect objects (ALWAYS RUN for UI feedback)
            bounding_boxes, center_detected = self._detect_objects(frame)
            self.state.bounding_boxes = bounding_boxes
            self.state.center_detected = center_detected
            self.state.frame_count += 1

            belt = self.detector.belt_box(frame.shape[1], frame.shape[0])
            ready = self.tracker.update(bounding_boxes, frame, belt, steps)
            if self.side:
                self.side.observe(self.tracker.tracks, self.camera_pose and self.camera_pose.at(frame.shape),
                                  pairing=self.camera_calibration is not None)
            for track in ready:
                track.is_belt = self._is_belt(track, frame.shape[0])
            ready = [track for track in ready if not track.is_belt]

            capture = self.capture
            if capture:
                capture.observe(self.tracker, frame.shape[1])
            elif self.state.mode == InferenceMode.MANUAL.value:
                if self.trigger_event.is_set():
                    logger.info("Executing manual trigger...")
                    self._classify_current(frame, bounding_boxes)
                    self.trigger_event.clear()

            elif self.state.mode == InferenceMode.AUTO.value:
                for track in ready:
                    self._classify_track(track, frame.shape)

                visible = [t for t in self.tracker.tracks if t.hits >= self.tracker.min_hits]
                if any(not t.classified for t in visible):
                    self.state.auto_state = AutoState.STABILIZING.value
                elif visible:
                    self.state.auto_state = AutoState.CLASSIFIED.value
                else:
                    self.state.auto_state = AutoState.WAITING.value

            return True

        except Exception as e:
            logger.error(f"Inference error: {e}")
            self.state.error = str(e)
            return False

    def _inference_loop(self):
        """Main inference loop."""
        logger.info("Starting inference loop")
        
        try:
            while not self.stop_event.is_set():
                start_time = time.time()
                
                # Get frame from camera
                ret, frame = self.camera.get_frame()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue
                
                if self._stop_at_loop is not None and self.camera.loops >= self._stop_at_loop:
                    logger.info("The video has been played once: finished")
                    self._stop_at_loop = None
                    self.stop_capture()
                    self.stop_sorting()

                # Process frame
                steps = self._steps_since_last_frame()
                with self._sorting_lock:
                    self._process_frame(frame, steps)
                
                # Calculate FPS
                elapsed = time.time() - start_time
                self.frame_times.append(elapsed)
                if len(self.frame_times) > 0:
                    avg_time = sum(self.frame_times) / len(self.frame_times)
                    self.state.fps = 1.0 / avg_time if avg_time > 0 else 0
                
                # Limit to ~30 FPS max to save CPU
                if elapsed < 0.033:
                    time.sleep(0.033 - elapsed)
        
        except Exception as e:
            logger.error(f"Inference loop crashed: {e}")
            self.state.error = str(e)
        finally:
            self.state.is_running = False
            logger.info("Inference loop stopped")


# Global inference engine instance
inference_engine = None

def get_inference_engine(model_path=None, reference_db_path=None, num_classes=10, class_names=None):
    """Get or create the global inference engine."""
    global inference_engine
    base_path = Path("/app/output") if Path("/app/output").exists() else Path(__file__).parent.parent / "output"
    model_path = model_path or base_path / "models" / "lego_embedder_final.pth"
    reference_db_path = reference_db_path or base_path / "reference_db.npz"
    if inference_engine is None:
        inference_engine = InferenceEngine(
            model_path=model_path,
            reference_db_path=reference_db_path,
            num_classes=num_classes,
            class_names=class_names
        )
    else:
        inference_engine.reload_if_changed(model_path, reference_db_path)
    return inference_engine
