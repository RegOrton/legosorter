"""
Fast background differencing detector for isolated object detection.

Uses frame differencing from a calibrated background reference to detect
objects in clean, controlled environments (solid background, single object).
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Sequence

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BackgroundDiffDetector:
    """Fast object detection using background frame differencing."""

    def __init__(
        self,
        min_area_percent: float = 0.001,
        max_area_percent: float = 0.5,
        diff_threshold: int = 30,
        center_tolerance: float = 0.15,
        edge_margin: int = 20,
        min_aspect_ratio: float = 0.08,
        max_aspect_ratio: float = 12.0,
        calibration_file: str = "calibration_bg.npy",
        belt_region: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
        min_side_percent: float = 0.035,
    ):
        """
        Initialize the detector.

        Args:
            min_area_percent: Minimum contour area as fraction of frame (0.001 = 0.1% of frame, filters noise)
            max_area_percent: Maximum contour area as fraction of frame (0.5 = half the frame)
            diff_threshold: Brightness difference threshold for detecting changes
            center_tolerance: Fraction of frame center to consider "centered" (0.15 = ±15%)
            edge_margin: Pixels from frame edge where object is considered "touching"
            min_aspect_ratio: Minimum width/height ratio for valid objects
            max_aspect_ratio: Maximum width/height ratio for valid objects (a 1x12 brick is 12)
            belt_region: Part of the frame showing the belt, as (left, top, right, bottom) fractions.
                Movement outside it is ignored
            min_side_percent: Anything thinner than this fraction of the frame height is ignored, such as
                a seam in the belt
        """
        self.min_area_percent = min_area_percent
        self.max_area_percent = max_area_percent
        self.diff_threshold = diff_threshold
        self.center_tolerance = center_tolerance
        self.edge_margin = edge_margin
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.belt_region = tuple(belt_region)
        self.min_side_percent = min_side_percent

        self.calibration_file = calibration_file
        self.bg_frame = None  # Reference background frame
        self._prepared = None  # (bg_frame it was made from, the same smoothed, how sharp the belt's own edges are)
        self.is_calibrated = False

        # Morphological kernel for noise reduction
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def calibrate(self, frame: np.ndarray, save_to_disk: bool = True) -> bool:
        """
        Calibrate background by storing reference frame.

        Call this when the frame is empty and shows only the background.

        Args:
            frame: Input frame (BGR)
            save_to_disk: If True, saves calibration to disk for persistence

        Returns:
            True if calibration succeeded
        """
        if frame is None or frame.size == 0:
            logger.error("Cannot calibrate with empty frame")
            return False

        # Store a copy of the frame as reference
        self.bg_frame = frame.copy().astype(np.float32)
        self.is_calibrated = True
        logger.info(f"Background calibrated: {frame.shape}")

        # Save to disk for persistence
        if save_to_disk:
            self._save_calibration()

        return True

    def reset_calibration(self) -> None:
        """Reset calibration state."""
        self.bg_frame = None
        self.is_calibrated = False
        logger.info("Calibration reset")

    def _foreground_mask(self, frame: np.ndarray) -> np.ndarray:
        """
        Pixels that belong to an object.

        Clear differences from the background start an object. Fainter ones next to them
        complete it, so a white brick on a white belt is not left as separate studs.
        """
        background, belt_edges = self._prepare()
        current = cv2.GaussianBlur(frame, (3, 3), 0)
        h, w = frame.shape[:2]
        left, top, right, bottom = self.belt_box(w, h)
        diff = cv2.absdiff(current, background)
        diff = cv2.max(cv2.max(diff[..., 0], diff[..., 1]), diff[..., 2])

        on_belt = np.zeros_like(diff)
        on_belt[top:bottom, left:right] = diff[top:bottom, left:right]

        # When a large dark brick enters, the camera's auto-exposure brightens the whole belt.
        # Raise the thresholds by however much the bare belt has shifted.
        shift = float(np.percentile(diff[top:bottom:8, left:right:8], 40))
        clear = cv2.threshold(on_belt, self.diff_threshold + shift, 255, cv2.THRESH_BINARY)[1]
        clear = cv2.morphologyEx(clear, cv2.MORPH_OPEN, self.kernel)
        if not cv2.countNonZero(clear):
            return clear
        faint = cv2.threshold(on_belt, self.diff_threshold * 0.4 + shift, 255, cv2.THRESH_BINARY)[1]
        # The soft rim of a shadow is faint, darker than the belt and has no sharp edges.
        # Only faint pixels are dropped: a grey brick's face can look just like a shadow.
        gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        darker = cv2.compare(gray, cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), cv2.CMP_LT)
        smooth = cv2.compare(cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, self.kernel), 12, cv2.CMP_LT)
        faint[(darker & smooth) > 0] = 0

        size = max(int(h * 0.02) | 1, 5)
        join = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        solid = cv2.max(clear, faint)
        # A white brick on a white belt shows little more than its edges: what they enclose belongs to it
        joined = cv2.morphologyEx(cv2.max(solid, self._new_edges(gray, belt_edges, (left, top, right, bottom))), cv2.MORPH_CLOSE, join)
        outlines = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(joined, outlines, -1, 255, cv2.FILLED)
        side = max(int(round(h * self.min_side_percent)) | 1, 5)
        thick = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        joined = cv2.morphologyEx(joined, cv2.MORPH_OPEN, thick)
        joined = cv2.erode(joined, np.ones((5, 5), np.uint8))  # an edge is found two pixels to either side of it
        joined = cv2.max(joined, cv2.morphologyEx(cv2.morphologyEx(solid, cv2.MORPH_CLOSE, join), cv2.MORPH_OPEN, thick))
        count, labels = cv2.connectedComponents(joined)
        keep = np.zeros(count, np.uint8)
        keep[labels[clear > 0]] = 255
        keep[0] = 0
        return keep[labels]

    def _prepare(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        The smoothed background and the sharpness of its edges.

        Calibration may replace the background at any moment from another thread, so both always come from one.
        """
        prepared, frame = self._prepared, self.bg_frame
        if prepared is None or prepared[0] is not frame:
            smooth = cv2.GaussianBlur(np.clip(frame, 0, 255).astype(np.uint8), (3, 3), 0)
            edges = cv2.morphologyEx(cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            edges = cv2.dilate(edges, np.ones((7, 7), np.uint8))  # the camera may shake a little
            prepared = self._prepared = (frame, smooth, edges)
        return prepared[1:]

    def _new_edges(self, gray: np.ndarray, belt_edges: np.ndarray, belt_box: Tuple[int, int, int, int]) -> np.ndarray:
        """Sharp edges that the empty belt does not have there. A shadow has none."""
        small = np.ones((3, 3), np.uint8)
        edges = cv2.subtract(cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, small), belt_edges)
        left, top, right, bottom = belt_box
        belt = edges[top:bottom, left:right]
        noise = float(np.percentile(belt[::4, ::4], 90))
        sharp = np.zeros_like(edges)
        sharp[top:bottom, left:right] = cv2.threshold(belt, max(self.diff_threshold * 0.12, 2.5 * noise), 255,
                                                      cv2.THRESH_BINARY)[1]
        return sharp

    def belt_box(self, width: int, height: int) -> Tuple[int, int, int, int]:
        """The belt region in pixels: left, top, right, bottom."""
        left, top, right, bottom = self.belt_region
        return int(left * width), int(top * height), int(np.ceil(right * width)), int(np.ceil(bottom * height))

    def detect(self, frame: np.ndarray) -> Tuple[List[Dict], bool, str]:
        """
        Detect objects in frame using background differencing.

        Args:
            frame: Input frame (BGR)

        Returns:
            Tuple of (bounding_boxes, center_detected, status_message)
            - bounding_boxes: List of detected bounding box dicts
            - center_detected: True if any bbox is centered and stable
            - status_message: Human-readable status (for debugging)
        """
        if not self.is_calibrated or self.bg_frame is None:
            return [], False, "Not calibrated"

        if frame is None or frame.size == 0:
            return [], False, "Invalid frame"

        h, w = frame.shape[:2]
        frame_center_x, frame_center_y = w // 2, h // 2

        # Calculate min_area and max_area from percentage of frame
        frame_area = h * w
        min_area = int(frame_area * self.min_area_percent)
        max_area = int(frame_area * self.max_area_percent)

        fg_mask = self._foreground_mask(frame)

        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bounding_boxes = []
        center_detected = False

        # Count valid contours for validation
        valid_contour_count = 0

        for contour in contours:
            # The hull, because a brick seen mostly by its outline still covers its whole area
            area = cv2.contourArea(cv2.convexHull(contour))

            # Filter by area
            if area < min_area or area > max_area:
                continue

            valid_contour_count += 1

            # Get bounding box
            x, y, box_w, box_h = cv2.boundingRect(contour)

            # Calculate bbox center
            bbox_center_x = x + box_w // 2
            bbox_center_y = y + box_h // 2

            # Check if bbox is centered
            center_threshold_x = w * self.center_tolerance
            center_threshold_y = h * self.center_tolerance

            is_centered = (
                abs(bbox_center_x - frame_center_x) < center_threshold_x and
                abs(bbox_center_y - frame_center_y) < center_threshold_y
            )

            # Check if bbox touches frame edges
            touches_edge = (
                x < self.edge_margin or
                y < self.edge_margin or
                x + box_w > w - self.edge_margin or
                y + box_h > h - self.edge_margin
            )

            # Calculate aspect ratio
            aspect_ratio = box_w / box_h if box_h > 0 else 0
            aspect_ratio_valid = (
                self.min_aspect_ratio <= aspect_ratio <= self.max_aspect_ratio
            )

            # Determine validation status
            validation_status = "valid"
            if touches_edge:
                validation_status = "touching_edge"
            elif not aspect_ratio_valid:
                validation_status = "bad_aspect_ratio"
            elif not is_centered:
                validation_status = "not_centered"

            if is_centered and not touches_edge and aspect_ratio_valid:
                center_detected = True

            bbox_dict = {
                'x': int(x),
                'y': int(y),
                'width': int(box_w),
                'height': int(box_h),
                'center_x': int(bbox_center_x),
                'center_y': int(bbox_center_y),
                'area': int(area),
                'is_centered': is_centered,
                'touches_edge': touches_edge,
                'aspect_ratio': float(aspect_ratio),
                'aspect_ratio_valid': aspect_ratio_valid,
                'validation_status': validation_status,
            }

            bounding_boxes.append(bbox_dict)

        # Determine status message
        if valid_contour_count == 0:
            status = "No objects detected"
        elif valid_contour_count == 1:
            status = "Single object detected"
            if center_detected:
                status += " (centered and valid)"
        else:
            status = f"Multiple objects detected ({valid_contour_count})"

        return bounding_boxes, center_detected, status

    def debug_detect(self, frame: np.ndarray) -> Tuple[List[Dict], bool, str, np.ndarray]:
        """
        Detect with debug visualization overlay.

        Returns:
            Tuple of (bounding_boxes, center_detected, status, debug_frame)
            - debug_frame: Frame with overlays for debugging
        """
        bounding_boxes, center_detected, status = self.detect(frame)

        debug_frame = frame.copy()
        h, w = frame.shape[:2]
        frame_center_x, frame_center_y = w // 2, h // 2

        # Draw frame center point
        cv2.circle(debug_frame, (frame_center_x, frame_center_y), 5, (0, 255, 255), -1)

        # Draw center tolerance zone
        center_tolerance_x = int(w * self.center_tolerance)
        center_tolerance_y = int(h * self.center_tolerance)
        cv2.rectangle(
            debug_frame,
            (frame_center_x - center_tolerance_x, frame_center_y - center_tolerance_y),
            (frame_center_x + center_tolerance_x, frame_center_y + center_tolerance_y),
            (255, 255, 0),  # Cyan
            2
        )

        # Draw edge margin zones
        cv2.rectangle(debug_frame, (0, 0), (self.edge_margin, h), (0, 0, 255), 1)  # Red
        cv2.rectangle(debug_frame, (w - self.edge_margin, 0), (w, h), (0, 0, 255), 1)
        cv2.rectangle(debug_frame, (0, 0), (w, self.edge_margin), (0, 0, 255), 1)
        cv2.rectangle(debug_frame, (0, h - self.edge_margin), (w, h), (0, 0, 255), 1)

        # Draw bounding boxes with color coding
        frame_area = h * w
        for bbox in bounding_boxes:
            x, y, width, height = bbox['x'], bbox['y'], bbox['width'], bbox['height']

            # Color based on validation status
            if bbox['validation_status'] == 'valid' and bbox['is_centered']:
                color = (0, 255, 0)  # Green - ready
            elif bbox['validation_status'] == 'valid':
                color = (255, 255, 0)  # Cyan - valid but not centered
            else:
                color = (0, 0, 255)  # Red - invalid

            cv2.rectangle(debug_frame, (x, y), (x + width, y + height), color, 2)

            # Draw center point
            cv2.circle(debug_frame, (bbox['center_x'], bbox['center_y']), 3, color, -1)

            # Add text label with area percentage
            area_percent = (bbox['area'] / frame_area) * 100
            label = f"{area_percent:.1f}% AR:{bbox['aspect_ratio']:.2f}"
            cv2.putText(
                debug_frame,
                label,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1
            )

        # Add status text
        cv2.putText(
            debug_frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        return bounding_boxes, center_detected, status, debug_frame

    def get_calibration_status(self) -> Dict:
        """Get calibration status info."""
        return {
            'is_calibrated': self.is_calibrated,
            'bg_frame_shape': tuple(self.bg_frame.shape) if self.bg_frame is not None else None,
            'params': {
                'min_area_percent': self.min_area_percent,
                'max_area_percent': self.max_area_percent,
                'diff_threshold': self.diff_threshold,
                'center_tolerance': self.center_tolerance,
                'edge_margin': self.edge_margin,
                'min_aspect_ratio': self.min_aspect_ratio,
                'max_aspect_ratio': self.max_aspect_ratio,
                'belt_region': self.belt_region,
                'min_side_percent': self.min_side_percent,
            }
        }

    def _save_calibration(self) -> bool:
        """Save calibration background frame to disk."""
        if self.bg_frame is None:
            return False

        try:
            # Determine save path
            base_path = Path("/app/output") if Path("/app/output").exists() else Path(__file__).parent.parent / "output"
            base_path.mkdir(parents=True, exist_ok=True)
            calib_path = base_path / self.calibration_file

            # Save as numpy array to preserve float32 precision
            np.save(str(calib_path), self.bg_frame)
            logger.info(f"Saved calibration to {calib_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save calibration: {e}")
            return False

    def load_calibration(self) -> bool:
        """Load calibration background frame from disk."""
        try:
            # Determine load path
            base_path = Path("/app/output") if Path("/app/output").exists() else Path(__file__).parent.parent / "output"
            calib_path = base_path / self.calibration_file

            if not calib_path.exists():
                logger.info("No saved calibration found")
                return False

            # Load numpy array
            self.bg_frame = np.load(str(calib_path))
            self.is_calibrated = True
            logger.info(f"Loaded calibration from {calib_path}, shape: {self.bg_frame.shape}")
            return True
        except Exception as e:
            logger.error(f"Failed to load calibration: {e}")
            return False
