import cv2
import numpy as np
import time
import logging
import os
import threading
from webcam_client import create_webcam_capture

# Camera type constants
CAMERA_USB = "usb"
CAMERA_CSI = "csi"
CAMERA_HTTP = "http"
CAMERA_VIDEO_FILE = "video_file"

class Camera:
    def __init__(self, source=0, width=1280, height=720, camera_type=None, video_file=None, playback_speed=1.0,
                 server_url=None):
        """
        Initialize the Camera.
        :param source: Camera index (int) or video file path (str).
        :param width: Desired frame width
        :param height: Desired frame height
        :param camera_type: Camera type: "usb", "csi", "http", or "video_file". If None, auto-detect from environment.
        :param video_file: Path to video file (required if camera_type is "video_file")
        :param playback_speed: Playback speed multiplier (1.0 = normal speed, 2.0 = 2x, 0.5 = half speed)
        :param server_url: Address of the webcam server (only for "http"). Default: see webcam_client.py
        """
        self.server_url = server_url
        self.source = source
        self.width = width
        self.height = height
        self.cap = None
        self.logger = logging.getLogger(__name__)
        self.video_file = video_file
        self.playback_speed = playback_speed
        self._lock = threading.RLock()  # OpenCV crashes the whole process if a capture is closed while another thread reads it
        self.released = False  # closed for good, unless someone calls start
        self.frame_delay = None  # Will be calculated based on video FPS
        self.last_frame_time = 0
        self.last_frame = None  # the newest frame anyone read
        self.loops = 0  # how often a video file has started again

        # Determine camera type
        if camera_type is not None:
            self.camera_type = camera_type
        elif os.getenv('USE_HTTP_WEBCAM', 'false').lower() == 'true':
            self.camera_type = CAMERA_HTTP
        else:
            self.camera_type = CAMERA_USB

    def set_camera_type(self, camera_type: str, video_file: str = None):
        """
        Switch camera type and restart the camera.
        :param camera_type: "usb", "csi", "http", or "video_file"
        :param video_file: Path to video file (required if camera_type is "video_file")
        """
        self.logger.info(f"Switching camera type from {self.camera_type} to {camera_type}")
        with self._lock:
            self.release()
            self.camera_type = camera_type
            if video_file:
                self.video_file = video_file
            self.start()

    def set_playback_speed(self, speed: float):
        """
        Set video playback speed.
        :param speed: Playback speed multiplier (1.0 = normal, 2.0 = 2x, 0.5 = half speed)
        """
        if speed <= 0:
            self.logger.warning(f"Invalid playback speed {speed}, must be > 0")
            return
        self.logger.info(f"Setting playback speed to {speed}x")
        self.playback_speed = speed
        with self._lock:
            if self.frame_delay is not None:
                # Recalculate delay based on new speed
                fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap else 30
                self.frame_delay = (1.0 / fps) / self.playback_speed

    def start(self):
        """Opens the video source."""
        with self._lock:
            self._open()
            self.released = False

    def _open(self):
        self.logger.info(f"Opening camera (type: {self.camera_type}, source: {self.source})")

        if self.camera_type == CAMERA_VIDEO_FILE:
            if not self.video_file:
                self.logger.error("Video file path not specified for video_file camera type")
                raise RuntimeError("Video file path required for video_file camera type")

            self.logger.info(f"Using video file: {self.video_file} (speed: {self.playback_speed}x)")
            self.cap = cv2.VideoCapture(self.video_file)

            if not self.cap.isOpened():
                self.logger.error(f"Failed to open video file: {self.video_file}")
                raise RuntimeError(f"Could not open video file: {self.video_file}")

            # Calculate frame delay based on video FPS
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30  # Default fallback
            self.frame_delay = (1.0 / fps) / self.playback_speed
            self.last_frame_time = time.time()

            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.logger.info(f"Video opened: {fps} FPS, {total_frames} frames, delay: {self.frame_delay:.4f}s")

        elif self.camera_type == CAMERA_HTTP:
            self.logger.info("Using HTTP webcam client")
            self.cap = create_webcam_capture(use_http=True, server_url=self.server_url)
        elif self.camera_type == CAMERA_CSI:
            self.logger.info("Using CSI camera (Raspberry Pi camera module)")
            # For Raspberry Pi camera module, use libcamera-vid backend or gstreamer
            # This attempts to use libcamera via OpenCV's CAP_V4L2 backend
            gstreamer_pipeline = (
                "libcamerasrc ! "
                "video/x-raw,width={},height={},framerate=30/1 ! "
                "videoconvert ! "
                "appsink"
            ).format(self.width, self.height)

            # Try gstreamer pipeline first
            self.cap = cv2.VideoCapture(gstreamer_pipeline, cv2.CAP_GSTREAMER)

            # Fallback to V4L2 with /dev/video0
            if not self.cap.isOpened():
                self.logger.warning("GStreamer pipeline failed, trying V4L2...")
                self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        else:  # CAMERA_USB or default
            self.logger.info("Using USB camera (direct video capture)")
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            self.logger.error(f"Failed to open camera (type: {self.camera_type})")
            raise RuntimeError(f"Could not open camera (type: {self.camera_type})")

        # Try to set resolution (only works for webcams, ignored for HTTP/files)
        if self.camera_type in [CAMERA_USB, CAMERA_CSI] and isinstance(self.source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            actual_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            self.logger.info(f"Camera resolution set to: {actual_w}x{actual_h}")

    def get_frame(self):
        """
        Captures a single frame (thread-safe).
        :return: (success, frame)
        """
        with self._lock:
            if self.released:
                return False, None  # whoever still holds this one must not take the device from its successor
            if not self.cap or not self.cap.isOpened():
                self.logger.warning("Camera not opened, attempting to restart...")
                self.start()

            try:
                ret, frame = self.cap.read()
            except Exception as e:
                self.logger.error(f"Exception while reading frame: {e}")
                return False, None

            # Handle video file looping
            if not ret and self.camera_type == CAMERA_VIDEO_FILE:
                self.logger.info("Video file reached end, looping back to start")
                try:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.loops += 1
                    ret, frame = self.cap.read()
                    self.last_frame_time = time.time()
                except Exception as e:
                    self.logger.error(f"Exception while looping video: {e}")
                    return False, None

            if not ret:
                self.logger.warning("Failed to read frame")
                return False, None

            # Validate frame data
            if frame is None or frame.size == 0:
                self.logger.warning("Invalid frame data received")
                return False, None

            # Play a video at its own speed
            wait = 0
            if self.camera_type == CAMERA_VIDEO_FILE and self.frame_delay:
                now = time.time()
                wait = max(self.last_frame_time + self.frame_delay - now, 0)
                self.last_frame_time = now + wait

            self.last_frame = frame
        time.sleep(wait)  # without the lock, or nobody else would ever get it
        return True, frame

    def restart_video(self):
        """Play a video file from its beginning."""
        with self._lock:
            if self.camera_type == CAMERA_VIDEO_FILE and self.cap:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def empty_belt(self, samples=60):
        """
        The background of a video file: at each point, what is there most of the time.

        Works although the video never shows the belt empty, as long as bricks keep moving.
        """
        video = cv2.VideoCapture(self.video_file)
        try:
            total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            step, frames = max(total // samples, 1), []
            for i in range(total):
                if not video.grab():
                    break
                if i % step == 0:
                    frames.append(video.retrieve()[1])
        finally:
            video.release()
        return np.median(frames, axis=0).astype(np.uint8) if frames else None

    def release(self):
        """Releases the camera resource."""
        with self._lock:
            self.released = True
            if self.cap:
                self.cap.release()
        self.logger.info("Camera released")

if __name__ == "__main__":
    # Test stub
    logging.basicConfig(level=logging.INFO)
    cam = Camera(source=0) # Will fail in Docker w/o proper flags, but good for code structure
    try:
        cam.start()
        ret, frame = cam.get_frame()
        if ret:
            print(f"Captured frame shape: {frame.shape}")
    except Exception as e:
        print(f"Camera test skipped: {e}")
