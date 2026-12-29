from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from train import training_manager, state
from settings_manager import get_settings_manager
import uvicorn
import logging
import cv2
import os
from pathlib import Path
from camera import Camera
import inventory_api
import workflow
from training_data import PART_ID
import torchvision.transforms as transforms
from typing import Dict, Any, List
import shutil
import threading
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("API")

app = FastAPI(title="Lego Sorter Vision API")

app.include_router(inventory_api.router)
app.include_router(workflow.router)

# Video file storage directory
VIDEO_UPLOAD_DIR = Path("/app/output/video_uploads")
VIDEO_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global camera instance
camera = None
camera_lock = threading.Lock()

def get_camera():
    """Get or create camera instance."""
    global camera
    with camera_lock:
        if camera is None:
            camera = open_camera()
        return camera

def open_camera():
    """The camera from the settings, or None if it does not open."""
    # Get camera type from settings
    settings_manager = get_settings_manager()
    camera_type = settings_manager.get("camera_type")
    video_file = settings_manager.get("video_file")
    playback_speed = settings_manager.get("video_playback_speed", 1.0)

    logger.info(f"Initializing camera with type: {camera_type}")

    # Handle video file camera type
    if camera_type == "video_file":
        if video_file:
            video_path = VIDEO_UPLOAD_DIR / video_file
            logger.info(f"Using video file: {video_path}")
            cam = Camera(
                source=0,
                width=640,
                height=480,
                camera_type=camera_type,
                video_file=str(video_path),
                playback_speed=playback_speed
            )
        else:
            logger.error("Video file camera type selected but no video file specified")
            return None
    else:
        cam = Camera(source=0, width=640, height=480, camera_type=camera_type)

    try:
        cam.start()
        logger.info(f"Camera initialized for streaming (type: {camera_type})")
    except Exception as e:
        logger.error(f"Failed to initialize camera: {e}")
        return None
    return cam

inventory_api.get_camera = workflow.get_camera = get_camera

def open_side_camera():
    """Start the second camera as the settings say. Returns the SideCamera, or None if there is none or it fails."""
    from background_diff_detector import BackgroundDiffDetector
    from inference import get_inference_engine
    from side_camera import SideCamera

    global side_camera_error
    side_camera_error = None
    settings = get_settings_manager()
    chosen = settings.get("side_camera")
    engine = get_inference_engine()
    if not chosen:
        engine.use_side_camera(None)
        return None
    engine.use_side_camera(None)  # let go of the device before it is opened again
    try:
        file = chosen.get("video_file")
        cam = Camera(source=int(chosen.get("source") or 0), width=640, height=480, camera_type=chosen["type"],
                     video_file=str(VIDEO_UPLOAD_DIR / file) if file else None, server_url=chosen.get("url"),
                     playback_speed=10.0)  # a video file follows the main camera
        cam.start()
    except Exception as e:
        side_camera_error = f"The second camera could not be started: {e}"
        logger.error(side_camera_error)
        return None
    detector = BackgroundDiffDetector(calibration_file="calibration_bg_side.npy")
    detector.load_calibration()
    engine.use_side_camera(SideCamera(cam, detector, *SideCamera.load(settings.get("side_pose"))))
    return engine.side

side_camera_error = None

def side_camera_status():
    """What the second camera is and whether it helps."""
    from inference import get_inference_engine

    side, chosen = get_inference_engine().side, get_settings_manager().get("side_camera")
    return {
        "camera": chosen,
        "running": side is not None,
        "background": bool(side and side.detector.is_calibrated),
        "ready": bool(side and side.ready),
        "elevation": side.pose.elevation if side and side.pose else None,
        "error": side.error if side and side.error else side_camera_error
    }

@app.get("/side_camera")
def get_side_camera():
    """The second camera, which looks at the same stretch of belt from the side."""
    from inference import get_inference_engine

    if get_settings_manager().get("side_camera") and get_inference_engine().side is None and side_camera_error is None:
        open_side_camera()
    return side_camera_status()

inventory_api.open_side_camera = get_side_camera

@app.post("/side_camera")
def set_side_camera(camera_type: str, source: int = 1, url: str = None, video_file: str = None):
    """
    Use a second camera, at about 45 degrees above the belt, that sees the same stretch as the main one.

    Afterwards calibrate the background, and then the cameras with three known bricks.

    Args:
        camera_type: "usb", "http" (webcam_server.py on another port) or "video_file" (played in step with the main video)
        source: Number of the USB camera; the main one is 0
        url: Address of the second webcam server, such as http://host.docker.internal:5001
        video_file: Name of an uploaded video
    """
    if camera_type not in ("usb", "http", "video_file"):
        raise HTTPException(status_code=400, detail="camera_type must be usb, http or video_file")
    if camera_type == "http" and not (url or "").startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Give the address of the second webcam server, such as "
                                                    "http://host.docker.internal:5001")
    if camera_type == "usb" and source == 0 and get_settings_manager().get("camera_type") == "usb":
        raise HTTPException(status_code=400, detail="Camera 0 is the main camera. The second one is probably 1")
    if camera_type == "video_file":
        if not video_file or video_file != os.path.basename(video_file) or not (VIDEO_UPLOAD_DIR / video_file).exists():
            raise HTTPException(status_code=400, detail="Choose an uploaded video")
    chosen = {"type": camera_type, "source": source, "url": url, "video_file": video_file}
    if chosen != get_settings_manager().get("side_camera"):  # it may stand elsewhere
        get_settings_manager().update({"side_camera": chosen, "side_pose": None})
    if open_side_camera() is None:
        raise HTTPException(status_code=400, detail=side_camera_error)
    return side_camera_status()

@app.delete("/side_camera")
def remove_side_camera():
    """Go on with the main camera alone."""
    get_settings_manager().update({"side_camera": None, "side_pose": None})
    open_side_camera()
    return side_camera_status()

@app.get("/side_camera/frame")
def side_camera_frame():
    """What the second camera sees, as JPEG."""
    from inference import get_inference_engine

    side = get_inference_engine().side
    frame = side.frame() if side else None
    if frame is None:
        raise HTTPException(status_code=404, detail="The second camera shows nothing")
    return Response(cv2.imencode('.jpg', frame)[1].tobytes(), media_type="image/jpeg")

def generate_video_stream():
    """Generate MJPEG video stream."""
    cam = get_camera()
    if cam is None:
        logger.error("Camera not available for streaming")
        return
    
    import inference

    failures = 0
    while failures < 50:
        cam = camera or cam  # another one may have been chosen in the settings
        engine = inference.inference_engine
        if engine is not None and engine.state.is_running and cam.last_frame is not None:
            # Show what the engine reads. Reading too would take every other frame away from it
            time.sleep(0.033)
            ret, frame = True, cam.last_frame
        else:
            ret, frame = cam.get_frame()
        if ret and frame is not None:
            failures = 0
            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        else:
            failures += 1  # for a moment while another camera is opened
            time.sleep(0.1)
    logger.warning("Failed to get frame from camera")

@app.get("/")
def root():
    return {"status": "ok", "service": "Lego Sorter Vision API"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/video/stream")
def video_stream():
    """MJPEG video stream endpoint."""
    return StreamingResponse(
        generate_video_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/video/frame")
def video_frame():
    """Get a single frame as JPEG."""
    cam = get_camera()
    if cam is None:
        raise HTTPException(status_code=500, detail="Camera not available")
    
    ret, frame = cam.get_frame()
    if ret and frame is not None:
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret:
            return StreamingResponse(
                iter([buffer.tobytes()]),
                media_type="image/jpeg"
            )
    
    raise HTTPException(status_code=500, detail="Failed to capture frame")

@app.get("/camera/type")
def get_camera_type():
    """Get current camera type."""
    cam = get_camera()
    if cam is None:
        return {"camera_type": None, "error": "Camera not initialized"}

    return {
        "camera_type": cam.camera_type,
        "available_types": ["usb", "csi", "http", "video_file"]
    }

@app.get("/camera/resolution")
def get_camera_resolution():
    """Get current camera frame resolution."""
    cam = get_camera()
    if cam is None:
        return {"width": 640, "height": 480, "error": "Camera not initialized"}

    ret, frame = cam.get_frame()
    if ret and frame is not None:
        h, w = frame.shape[:2]
        return {"width": w, "height": h}

    # Return defaults if unable to get frame
    return {"width": 640, "height": 480}

@app.post("/camera/type")
def set_camera_type(camera_type: str):
    """
    Set camera type and restart camera.

    Args:
        camera_type: Camera type - "usb", "csi", "http", or "video_file"
    """
    from camera import CAMERA_USB, CAMERA_CSI, CAMERA_HTTP, CAMERA_VIDEO_FILE

    valid_types = [CAMERA_USB, CAMERA_CSI, CAMERA_HTTP, CAMERA_VIDEO_FILE]
    if camera_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid camera type. Must be one of: {valid_types}"
        )

    cam = get_camera()
    if cam is None:
        raise HTTPException(status_code=500, detail="Camera not initialized")

    try:
        cam.set_camera_type(camera_type)
        logger.info(f"Camera type changed to: {camera_type}")
        return {
            "message": f"Camera type set to {camera_type}",
            "camera_type": camera_type
        }
    except Exception as e:
        logger.error(f"Failed to set camera type: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to set camera type: {str(e)}")

@app.get("/settings")
def get_settings():
    """Get all current settings."""
    settings_manager = get_settings_manager()
    return settings_manager.get_all()

@app.post("/settings")
def update_settings(settings: Dict[str, Any]):
    """
    Update settings and persist to disk.

    Args:
        settings: Dictionary of settings to update (dataset, epochs, batch_size, camera_type, video_file, video_playback_speed)
    """
    global camera
    settings_manager = get_settings_manager()

    # Validate settings
    valid_datasets = ["ldraw", "ldview", "rebrickable"]
    valid_cameras = ["usb", "csi", "http", "video_file"]

    if "dataset" in settings and settings["dataset"] not in valid_datasets:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid dataset. Must be one of: {valid_datasets}"
        )

    if "camera_type" in settings and settings["camera_type"] not in valid_cameras:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid camera_type. Must be one of: {valid_cameras}"
        )

    if "epochs" in settings:
        try:
            epochs = int(settings["epochs"])
            if epochs < 1 or epochs > 100:
                raise ValueError()
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="epochs must be an integer between 1 and 100")

    if "parts" in settings:
        parts = settings["parts"]
        if not isinstance(parts, list) or not all(isinstance(p, str) and PART_ID.match(p) for p in parts):
            raise HTTPException(status_code=400, detail="parts must be a list of part numbers, such as [\"3001\", \"3040b\"]")
        if len(set(parts)) < 2:
            raise HTTPException(status_code=400, detail="Training needs at least 2 parts")

    if "batch_size" in settings:
        try:
            batch_size = int(settings["batch_size"])
            if batch_size < 1 or batch_size > 64:
                raise ValueError()
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="batch_size must be an integer between 1 and 64")

    if "video_playback_speed" in settings:
        try:
            speed = float(settings["video_playback_speed"])
            if speed <= 0 or speed > 10:
                raise ValueError()
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="video_playback_speed must be a number between 0.1 and 10")

    # These need more than a new value
    for key, path in (("side_camera", "/side_camera"), ("side_pose", "/side_camera")):
        if key in settings and settings[key] != settings_manager.get(key):
            raise HTTPException(status_code=400, detail=f"Use {path} to change {key}")

    new_camera = any(key in settings and settings[key] != settings_manager.get(key)
                     for key in ("camera_type", "video_file", "video_playback_speed"))
    if camera is not None and settings.get("camera_type", camera.camera_type) != camera.camera_type:
        new_camera = True  # /camera/type had chosen another one meanwhile

    # Update settings
    success = settings_manager.update(settings)

    if not success:
        raise HTTPException(status_code=500, detail="Failed to save settings")

    if new_camera:
        import inference

        engine = inference.inference_engine
        running = engine is not None and engine.state.is_running
        if running:
            engine.stop()  # it would go on reading the old camera
        if camera is not None:
            logger.info("Camera settings changed, resetting camera instance")
            camera.release()
            camera = None
        if running:
            cam = get_camera()
            if cam is not None:
                engine.start(cam)

    logger.info(f"Settings updated: {settings}")
    return {"message": "Settings updated successfully", "settings": settings_manager.get_all()}

@app.get("/settings/part_sets")
def get_part_sets():
    """Lists of parts to choose from for the "parts" setting: {name: [part numbers]}."""
    from training_data import PART_SETS

    return PART_SETS

@app.post("/settings/reset")
def reset_settings():
    """Reset all settings to defaults."""
    settings_manager = get_settings_manager()
    success = settings_manager.reset()

    if not success:
        raise HTTPException(status_code=500, detail="Failed to reset settings")

    open_side_camera()
    logger.info("Settings reset to defaults")
    return {"message": "Settings reset to defaults", "settings": settings_manager.get_all()}

@app.post("/train/start")
def start_training(epochs: int = None, batch_size: int = 48, dataset: str = "ldview", level: str = "standard"):
    """
    Start training with specified dataset.

    Args:
        epochs: Number of training epochs (default: 30, or 150 for hardcore)
        batch_size: Training batch size
        dataset: "ldview" (ray-traced drawings plus real photos, recommended), "ldraw" (Python software renderer)
            or "rebrickable" (Rebrickable pictures)
        level: "standard" or "hardcore": a larger network, 1500 drawings per part and extra practice on parts that are
            mixed up. Takes hours, see /train/estimate. If it is interrupted, the same call goes on where it was

    The parts to learn come from the "parts" setting. The live engine switches to the new model when training ends.
    """
    from train import DATASET_LDRAW, DATASET_REBRICKABLE, DATASET_LDVIEW, LEVELS

    # Map dataset string to constant
    dataset_map = {
        "ldraw": DATASET_LDRAW,
        "ldview": DATASET_LDVIEW,
        "rebrickable": DATASET_REBRICKABLE
    }

    if dataset not in dataset_map:
        raise HTTPException(status_code=400, detail=f"Invalid dataset. Must be one of: {list(dataset_map)}")

    if level not in LEVELS:
        raise HTTPException(status_code=400, detail=f"Invalid level. Must be one of: {list(LEVELS)}")

    success, msg = training_manager.start_training(
        epochs=epochs,
        batch_size=batch_size,
        dataset_type=dataset_map[dataset],
        parts=get_settings_manager().get("parts"),
        level=level
    )
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}

@app.get("/train/estimate")
def estimate_training(level: str = "standard", epochs: int = None, batch_size: int = 48):
    """How long training with the ldview dataset would take on this machine. Measures for some 15 seconds."""
    from train import LEVELS, estimate

    if level not in LEVELS:
        raise HTTPException(status_code=400, detail=f"Invalid level. Must be one of: {list(LEVELS)}")
    if state.is_running:
        raise HTTPException(status_code=400, detail="Training is running. Its status says how long it still takes")
    try:
        return estimate(level, epochs, batch_size, get_settings_manager().get("parts"))
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/train/stop")
def stop_training():
    success, msg = training_manager.stop_training()
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}

@app.get("/train/status")
def get_status():
    # Format parts_stats for frontend
    parts_stats_list = []
    if state.parts_stats:
        for part_id, stats in state.parts_stats.items():
            avg_loss = stats['loss_sum'] / stats['samples'] if stats['samples'] else 0.0
            parts_stats_list.append({
                'part_id': part_id,
                'views': stats['views'],
                'epochs': round(stats['epochs'], 2),
                'samples': stats['samples'],
                'avg_loss': round(avg_loss, 4)
            })

    # Sort by part_id for consistent ordering
    parts_stats_list.sort(key=lambda x: x['part_id'])

    return {
        "is_running": state.is_running,
        "epoch": state.epoch,
        "total_epochs": state.total_epochs,
        "phase": state.phase,
        "seconds_left": state.seconds_left,
        "loss": state.loss,
        "logs": state.logs[-10:], # Return last 10 logs
        "images": state.latest_images,
        "loss_history": state.loss_history,
        "timing_stats": state.timing_stats,
        "batch_number": state.batch_number,
        "total_batches": state.total_batches,
        "parts_stats": parts_stats_list,
        "checkpoint_loaded": state.checkpoint_loaded,
        "checkpoint_path": state.checkpoint_path,
        "result": state.result
    }

# Inference endpoints
@app.post("/inference/start")
def start_inference(
    model_path: str = "/app/output/models/lego_embedder_final.pth",
    mode: str = "auto"
):
    """
    Start real-time inference on webcam stream.
    
    Args:
        model_path: Path to model checkpoint
        mode: Inference mode - "auto" or "manual"
    """
    from inference import get_inference_engine
    
    cam = get_camera()
    if cam is None:
        raise HTTPException(status_code=500, detail="Camera not available")
    get_side_camera()
    
    # Define class names (update these based on your actual classes)
    class_names = [
        "Brick 2x4",
        "Brick 2x2", 
        "Plate 2x4",
        "Plate 2x2",
        "Slope 45°",
        "Tile 1x2",
        "Round Brick",
        "Technic Brick",
        "Window",
        "Door"
    ]
    
    engine = get_inference_engine(
        model_path=model_path if Path(model_path).exists() else None,
        num_classes=len(class_names),
        class_names=class_names
    )
    
    # Set initial mode
    success, msg = engine.set_mode(mode)
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    
    success, msg = engine.start(cam)
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    
    return {"message": f"{msg} (Mode: {mode})"}

@app.post("/inference/stop")
def stop_inference():
    """Stop real-time inference."""
    from inference import get_inference_engine
    
    engine = get_inference_engine()
    success, msg = engine.stop()
    
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    
    return {"message": msg}

@app.post("/inference/mode")
def set_inference_mode(mode: str):
    """Switch inference mode (auto/manual)."""
    from inference import get_inference_engine
    
    engine = get_inference_engine()
    success, msg = engine.set_mode(mode)
    
    if not success:
        raise HTTPException(status_code=400, detail=msg)
    
    return {"message": msg, "mode": engine.state.mode}

@app.get("/inference/status")
def get_inference_status():
    """Get current inference results."""
    from inference import get_inference_engine
    
    engine = get_inference_engine()
    
    return {
        "is_running": engine.state.is_running,
        "mode": engine.state.mode,
        "auto_state": engine.state.auto_state,
        "fps": engine.state.fps,
        "frame_count": engine.state.frame_count,
        "current_prediction": engine.state.current_prediction,
        "recent_predictions": engine.state.predictions[-10:] if engine.state.predictions else [],
        "error": engine.state.error,
        "bounding_boxes": engine.state.bounding_boxes,
        "center_detected": engine.state.center_detected
    }

@app.get("/inference/history")
def get_classification_history():
    """Get classification history with thumbnails."""
    from inference import get_inference_engine

    engine = get_inference_engine()

    return {
        "history": list(engine.state.history)
    }

@app.post("/inference/classify_now")
def classify_now():
    """
    Perform one-shot classification on current frame.
    In Manual mode, this triggers the inference loop.
    """
    from inference import get_inference_engine
    import time

    engine = get_inference_engine()
    
    if not engine.state.is_running:
         raise HTTPException(status_code=400, detail="Inference is not running. Start inference first.")
    
    # Trigger classification
    engine.trigger()
    
    # Wait briefly for result (optional, or just return 'triggered')
    # Since it runs in a separate thread, we can't easily return the exact result *here* 
    # without a sync mechanism, but for UI responsiveness it's often better to just say "Triggered"
    # and let the status poll pick it up.
    # However, to be nice to the legacy API contract, we could try to wait a split second.
    
    return {"message": "Classification triggered", "status": "ok"}

@app.post("/inference/calibrate")
def calibrate_background():
    """
    Calibrate background detection from current frame.

    Call this when the frame shows only the background (no objects).
    """
    from inference import get_inference_engine

    engine = get_inference_engine()
    camera = get_camera()

    if not engine.state.is_running:
        raise HTTPException(status_code=400, detail="Inference is not running. Start inference first.")

    if camera.camera_type == "video_file":
        frame = camera.empty_belt()  # a video may never show the belt empty
        ret = frame is not None
    else:
        ret, frame = camera.get_frame()
    if not ret or frame is None:
        raise HTTPException(status_code=400, detail="Could not capture frame from camera")

    # Calibrate
    success, message = engine.calibrate_background(frame)

    if not success:
        raise HTTPException(status_code=400, detail=message)

    if engine.side and not engine.side.calibrate():
        message += ". The second camera gave no picture, so it is not calibrated"

    return {
        "message": message,
        "is_calibrated": engine.state.is_calibrated,
        "calibration_status": engine.state.calibration_status
    }

@app.post("/inference/size/calibrate")
def calibrate_size(part: str = "3001", elevation: float = None, field_of_view: float = 60):
    """
    Calibrate brick size with one known brick, so look-alike parts can be told apart by size.

    Lay the brick flat in the centre of the picture, long side running left to right, and call this.

    Args:
        part: Part number of that brick (default: 3001, the 2x4 brick)
        elevation: Camera angle above the belt in degrees: 90 is straight down, 55 to 65 works best.
            Leave out if not known; needed for a tilted camera
        field_of_view: Angle the picture covers from left to right (default: 60 degrees, typical of webcams)
    """
    import brick_size
    from inference import get_inference_engine
    from training_data import find_part_files, ldraw_dir

    if elevation is not None and not 20 <= elevation <= 90:
        raise HTTPException(status_code=400, detail="elevation must be between 20 and 90 degrees")
    if not 20 <= field_of_view <= 120:
        raise HTTPException(status_code=400, detail="field_of_view must be between 20 and 120 degrees")
    try:
        points, centre = brick_size.load_shape(find_part_files([part])[part], ldraw_dir())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    cam = get_camera()
    if cam is None:
        raise HTTPException(status_code=400, detail="Camera not available")
    frames = [frame for ok, frame in (cam.get_frame() for _ in range(5)) if ok and frame is not None]
    if not frames:
        raise HTTPException(status_code=400, detail="Could not capture a frame from the camera")

    engine = get_inference_engine()
    success, message = engine.calibrate_size(
        frames, brick_size.flat_length(points, centre), brick_size.outline_sizes(points, centre),
        elevation, field_of_view)
    if not success:
        raise HTTPException(status_code=400, detail=message)
    get_settings_manager().update({"frame_width_mm": engine.belt_camera.frame_width_mm, "camera_elevation": elevation,
                                   "camera_field_of_view": field_of_view})
    return {"message": message, "frame_width_mm": engine.belt_camera.frame_width_mm, "camera_elevation": elevation}

@app.delete("/inference/size/calibrate")
def forget_size():
    """Stop using brick size."""
    from inference import get_inference_engine

    get_inference_engine().belt_camera.frame_width_mm = None
    get_settings_manager().set("frame_width_mm", None)
    return {"message": "Brick size is no longer used", "frame_width_mm": None}

@app.post("/inference/camera/calibrate")
def calibrate_camera(part: str = "3001"):
    """
    Work out where the camera is from the next three bricks that pass, which must all be of this part.

    Afterwards every brick's outline along the belt is compared with the exact shape of each part. The belt must be
    moving. Bricks passing now are not classified. Poll /inference/calibration_status for progress.

    Args:
        part: Part number of these bricks (default: 3001, the 2x4 brick). Longer bricks work better than small ones
    """
    import brick_geometry
    import brick_size
    from inference import get_inference_engine
    from training_data import find_part_files, ldraw_dir

    engine = get_inference_engine()
    if not engine.state.is_running:
        raise HTTPException(status_code=400, detail="Inference is not running. Start inference first.")
    if not engine.state.is_calibrated:
        raise HTTPException(status_code=400, detail="Calibrate the background first")
    if engine.sorter or engine.capture:
        raise HTTPException(status_code=400, detail="Stop sorting or capturing first")
    if not (engine.reference_db or {}).get("shapes"):
        raise HTTPException(status_code=400, detail="The model was trained before shapes were stored. "
                                                    "Train again, or run build_reference_db.py")
    try:
        shapes = brick_geometry.resting_shapes(*brick_size.load_shape(find_part_files([part])[part], ldraw_dir()))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    engine.start_camera_calibration(part, shapes)
    return {"message": engine.camera_calibration.message, "camera": camera_status(engine)}

@app.delete("/inference/camera/calibrate")
def forget_camera():
    """Cancel a running camera calibration. If none is running, stop comparing outlines."""
    from inference import get_inference_engine

    engine = get_inference_engine()
    engine.last_camera_message = None
    if engine.camera_calibration:
        engine.stop_camera_calibration()
        message = "Camera calibration cancelled"
    else:
        engine.camera_pose = None
        get_settings_manager().set("camera_pose", None)
        message = "Outlines are no longer compared"
    return {"message": message, "camera": camera_status(engine)}

def camera_status(engine):
    """Whether outlines are compared, and how a calibration is getting on."""
    pose, running = engine.camera_pose, engine.camera_calibration
    return {
        "frame_width_mm": pose.frame_width_mm if pose else None,
        "elevation": pose.elevation if pose else None,
        "field_of_view": pose.field_of_view if pose else None,
        "calibrating": running is not None,
        "message": running.message if running else engine.last_camera_message
    }

@app.post("/inference/belt/learn")
def learn_belt():
    """
    Remember everything that passes from now on as part of the belt, such as seams and loose flaps.

    Let the empty belt go round at least once, then call /inference/belt/learn/stop.
    """
    from inference import get_inference_engine

    engine = get_inference_engine()
    if not engine.state.is_running:
        raise HTTPException(status_code=400, detail="Inference is not running. Start inference first.")
    if not engine.state.is_calibrated:
        raise HTTPException(status_code=400, detail="Calibrate the background first")
    if engine.sorter or engine.capture:
        raise HTTPException(status_code=400, detail="Stop sorting or capturing first")
    engine.learn_belt(True)
    return {"message": "Let the empty belt go round once, then stop", "belt_marks": belt_marks_status(engine)}

@app.post("/inference/belt/learn/stop")
def stop_learning_belt():
    """Stop learning. What was found is not counted as a brick from now on."""
    from inference import get_inference_engine

    engine = get_inference_engine()
    if engine.belt_marks.learning:
        get_settings_manager().set("belt_seams_checked", True)
    engine.learn_belt(False)
    return {"message": f"{len(engine.belt_marks)} marks on the belt are known and will not be counted",
            "belt_marks": belt_marks_status(engine)}

@app.delete("/inference/belt/learn")
def forget_belt():
    """Forget all marks, for example after changing the belt or moving the camera."""
    from inference import get_inference_engine

    engine = get_inference_engine()
    engine.learn_belt(False)
    engine.belt_marks.clear()
    get_settings_manager().set("belt_seams_checked", False)
    return {"message": "All marks forgotten", "belt_marks": belt_marks_status(engine)}

def belt_marks_status(engine):
    return {"count": len(engine.belt_marks), "learning": engine.belt_marks.learning}

@app.post("/inference/color/calibrate")
def calibrate_color():
    """
    Learn the light from one white brick, so that colours are right on a belt that is not white.

    Put the brick anywhere on the otherwise empty belt and call this. A white belt does not need it.
    """
    from inference import get_inference_engine

    cam = get_camera()
    if cam is None:
        raise HTTPException(status_code=400, detail="Camera not available")
    frames = [frame for ok, frame in (cam.get_frame() for _ in range(5)) if ok and frame is not None]
    if not frames:
        raise HTTPException(status_code=400, detail="Could not capture a frame from the camera")
    engine = get_inference_engine()
    success, message = engine.calibrate_color(frames)
    if not success:
        raise HTTPException(status_code=400, detail=message)
    get_settings_manager().set("white_brick", engine.white_brick)
    return {"message": message, "color": color_status(engine)}

@app.delete("/inference/color/calibrate")
def forget_white_brick():
    """Take the belt itself for white again."""
    from inference import get_inference_engine

    engine = get_inference_engine()
    engine.white_brick = None
    get_settings_manager().set("white_brick", None)
    return {"message": "The belt itself is taken for white", "color": color_status(engine)}

def color_status(engine):
    """How brick colours are judged: 'white_brick', 'white_belt' or 'off'."""
    if engine.white_brick:
        return "white_brick"
    return "white_belt" if engine.belt_light and engine.belt_light.known else "off"

@app.post("/inference/recalibrate")
def recalibrate_background():
    """
    Reset background calibration.
    """
    from inference import get_inference_engine

    engine = get_inference_engine()
    success, message = engine.recalibrate_background()

    return {
        "message": message,
        "is_calibrated": engine.state.is_calibrated,
        "calibration_status": engine.state.calibration_status
    }

@app.get("/inference/calibration_status")
def get_calibration_status():
    """
    Get detailed calibration status.
    """
    from inference import get_inference_engine

    engine = get_inference_engine()
    calibration_info = engine.get_calibration_status()

    return {
        "is_calibrated": engine.state.is_calibrated,
        "calibration_status": engine.state.calibration_status,
        "frame_width_mm": engine.belt_camera.frame_width_mm,
        "camera_elevation": engine.belt_camera.elevation,
        "camera": camera_status(engine),
        "side_camera": side_camera_status(),
        "belt_marks": belt_marks_status(engine),
        "color": color_status(engine),
        "detector_info": calibration_info
    }

@app.post("/inference/detector/params")
def update_detector_params(
    min_area_percent: float = None,
    max_area_percent: float = None,
    diff_threshold: int = None,
    center_tolerance: float = None,
    edge_margin: int = None,
    belt_region: str = None
):
    """
    Update detector parameters for fine-tuning object detection.

    Args:
        min_area_percent: Minimum object area as % of frame (default: 0.001 = 0.1% of frame)
        max_area_percent: Maximum object area as % of frame (default: 0.5 = half the frame)
        diff_threshold: Difference threshold for background subtraction (default: 30, lower = more sensitive)
        center_tolerance: Fraction of frame center for "centered" detection (default: 0.15)
        edge_margin: Pixels from edge where object is considered touching (default: 20)
        belt_region: Part of the frame that shows the belt, as left,top,right,bottom fractions, e.g. 0,0.05,1,0.95
    """
    from inference import get_inference_engine

    engine = get_inference_engine()

    if engine.detector is None:
        raise HTTPException(status_code=400, detail="Detector not initialized")

    updated_params = {}

    if min_area_percent is not None:
        engine.detector.min_area_percent = min_area_percent
        updated_params['min_area_percent'] = min_area_percent

    if max_area_percent is not None:
        engine.detector.max_area_percent = max_area_percent
        updated_params['max_area_percent'] = max_area_percent

    if diff_threshold is not None:
        engine.detector.diff_threshold = diff_threshold
        updated_params['diff_threshold'] = diff_threshold

    if center_tolerance is not None:
        engine.detector.center_tolerance = center_tolerance
        updated_params['center_tolerance'] = center_tolerance

    if edge_margin is not None:
        engine.detector.edge_margin = edge_margin
        updated_params['edge_margin'] = edge_margin

    if belt_region is not None:
        try:
            left, top, right, bottom = region = [float(v) for v in belt_region.split(",")]
        except ValueError:
            raise HTTPException(status_code=400, detail="belt_region must be four numbers: left,top,right,bottom")
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise HTTPException(status_code=400, detail="belt_region must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
        engine.detector.belt_region = tuple(region)
        updated_params['belt_region'] = region

    # Save updated params to settings for persistence
    if updated_params:
        from settings_manager import get_settings_manager
        settings_manager = get_settings_manager()

        # Get current detector settings
        current_detector = settings_manager.get("detector", {})
        current_detector.update(updated_params)

        # Save back to settings
        settings_manager.set("detector", current_detector)
        if belt_region is not None:
            settings_manager.set("belt_edges_set", True)
        logger.info(f"Saved detector params to settings: {updated_params}")

    logger.info(f"Updated detector params: {updated_params}")

    return {
        "message": "Detector parameters updated",
        "updated": updated_params,
        "current_params": {
            "min_area_percent": engine.detector.min_area_percent,
            "max_area_percent": engine.detector.max_area_percent,
            "diff_threshold": engine.detector.diff_threshold,
            "center_tolerance": engine.detector.center_tolerance,
            "edge_margin": engine.detector.edge_margin,
            "belt_region": engine.detector.belt_region,
        }
    }

@app.get("/inference/detector/debug")
def get_detector_debug():
    """
    Get debug visualization showing what the detector sees.
    Returns base64-encoded image showing background difference.
    """
    from inference import get_inference_engine
    import base64

    engine = get_inference_engine()

    if not engine.state.is_calibrated:
        raise HTTPException(status_code=400, detail="Detector not calibrated. Calibrate first.")

    camera = get_camera()
    if camera is None:
        raise HTTPException(status_code=400, detail="Camera not available")

    ret, frame = camera.get_frame()
    if not ret or frame is None:
        raise HTTPException(status_code=400, detail="Could not capture frame")

    # Get debug visualization
    bounding_boxes, center_detected, status, debug_img = engine.detector.debug_detect(frame)

    # Encode debug image as JPEG
    _, buffer = cv2.imencode('.jpg', debug_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return {
        "status": status,
        "bounding_boxes": bounding_boxes,
        "center_detected": center_detected,
        "debug_image": img_base64,
        "detector_params": {
            "min_area_percent": engine.detector.min_area_percent,
            "max_area_percent": engine.detector.max_area_percent,
            "diff_threshold": engine.detector.diff_threshold,
        }
    }

@app.get("/inference/detector/calibration_bg")
def get_calibration_background():
    """
    Get the calibration background image.

    Returns base64-encoded image of calibration background.
    """
    import base64
    import numpy as np
    from pathlib import Path

    # Determine calibration path
    base_path = Path("/app/output") if Path("/app/output").exists() else Path(__file__).parent.parent / "output"
    calib_path = base_path / "calibration_bg.npy"

    if not calib_path.exists():
        raise HTTPException(status_code=404, detail="No calibration background found. Calibrate detector first.")

    try:
        # Load numpy array (float32)
        bg_frame = np.load(str(calib_path))
        # Convert to uint8 BGR for encoding
        bg_frame = bg_frame.astype(np.uint8)

        # Get resolution
        h, w = bg_frame.shape[:2]

        # Encode as JPEG
        _, buffer = cv2.imencode('.jpg', bg_frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "calibration_image": img_base64,
            "resolution": {"width": w, "height": h},
            "exists": True
        }
    except Exception as e:
        logger.error(f"Failed to load calibration background: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load calibration: {str(e)}")

# Photo capture endpoints
@app.post("/capture/start")
def start_capture(part: str, test_only: bool = False):
    """
    Save every brick that passes the camera as a labelled photo, until /capture/stop.

    Args:
        part: Part number of all bricks shown
        test_only: Keep all of them for testing. Use bricks that were never captured for training
    """
    from inference import get_inference_engine
    from photo_capture import PhotoCapture
    from training_data import find_part_files

    try:
        find_part_files([part])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    engine = get_inference_engine()
    if engine.sorter:
        raise HTTPException(status_code=400, detail="Stop sorting first")
    if not engine.state.is_calibrated:
        raise HTTPException(status_code=400, detail="Calibrate the background first, with an empty belt")
    if not engine.state.is_running:
        cam = get_camera()
        if cam is None:
            raise HTTPException(status_code=400, detail="Camera not available")
        engine.start(cam)
    engine.start_capture(PhotoCapture(part, test_only))
    return capture_status()

@app.post("/capture/stop")
def stop_capture():
    """Finish the capture. The engine goes back to classifying."""
    from inference import get_inference_engine

    capture = get_inference_engine().stop_capture()
    if capture is None:
        raise HTTPException(status_code=400, detail="No capture is running")
    return {"message": f"Saved {capture.saved} bricks of {capture.part}", **capture_status(capture.part)}

@app.get("/capture/status")
def capture_status(part: str = None):
    """What is being captured, what has been saved, and the newest bricks of the part shown."""
    import photo_capture
    from inference import get_inference_engine

    capture = get_inference_engine().capture
    shown = capture.part if capture else part
    try:
        recent = photo_capture.recent_bricks(shown) if shown else []
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "active": capture is not None,
        "part": shown,
        "test_only": capture.test_only if capture else False,
        "saved": capture.saved if capture else 0,
        "skipped": capture.skipped if capture else 0,
        "in_training_parts": shown in (get_settings_manager().get("parts") or []) if shown else None,
        "counts": photo_capture.count_photos(),
        "recent": recent
    }

@app.delete("/capture/{split}/{part}/{brick}")
def delete_captured_brick(split: str, part: str, brick: str):
    """Delete the pictures of one brick, for example a hand or a wrong part."""
    import photo_capture

    try:
        deleted = photo_capture.delete_brick(split, part, brick)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not deleted:
        raise HTTPException(status_code=404, detail="No such brick")
    return {"message": f"Deleted {deleted} pictures"}

# Video file management endpoints
@app.post("/video/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file for use as camera input.

    Args:
        file: Video file (MP4, AVI, MOV, etc.)
    """
    # Validate file type
    allowed_extensions = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {allowed_extensions}"
        )

    # Generate unique filename
    filename = f"{Path(file.filename).stem}{file_ext}"
    file_path = VIDEO_UPLOAD_DIR / filename

    # Save file
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"Video file uploaded: {filename}")

        return {
            "message": "Video uploaded successfully",
            "filename": filename,
            "path": str(file_path)
        }
    except Exception as e:
        logger.error(f"Failed to upload video: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to upload video: {str(e)}")

@app.get("/video/list")
def list_videos():
    """List all uploaded video files."""
    try:
        video_files = []
        for file_path in VIDEO_UPLOAD_DIR.iterdir():
            if file_path.is_file():
                video_files.append({
                    "filename": file_path.name,
                    "size": file_path.stat().st_size,
                    "modified": file_path.stat().st_mtime
                })

        return {"videos": video_files}
    except Exception as e:
        logger.error(f"Failed to list videos: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list videos: {str(e)}")

@app.delete("/video/{filename}")
def delete_video(filename: str):
    """
    Delete a video file.

    Args:
        filename: Name of the video file to delete
    """
    file_path = VIDEO_UPLOAD_DIR / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found")

    try:
        # Check if this video is currently in use
        settings_manager = get_settings_manager()
        current_video = settings_manager.get("video_file")

        if current_video == filename:
            raise HTTPException(
                status_code=400,
                detail="Cannot delete video file that is currently in use. Please select a different camera source first."
            )

        file_path.unlink()
        logger.info(f"Video file deleted: {filename}")

        return {"message": f"Video file '{filename}' deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete video: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete video: {str(e)}")

@app.post("/video/playback_speed")
def set_playback_speed(speed: float):
    """
    Set video playback speed.

    Args:
        speed: Playback speed multiplier (0.1 to 10.0)
    """
    if speed <= 0 or speed > 10:
        raise HTTPException(
            status_code=400,
            detail="Playback speed must be between 0.1 and 10.0"
        )

    global camera
    if camera is not None and camera.camera_type == "video_file":
        camera.set_playback_speed(speed)

    # Update settings
    settings_manager = get_settings_manager()
    settings_manager.set("video_playback_speed", speed)

    logger.info(f"Playback speed set to {speed}x")

    return {
        "message": f"Playback speed set to {speed}x",
        "speed": speed
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
