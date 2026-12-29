"""
Settings Manager for Lego Sorter Vision System

Handles persistent storage and retrieval of user settings including:
- Dataset selection (ldraw, ldview, rebrickable)
- Training parameters (epochs, batch_size, parts)
- Camera configuration (camera_type)
"""

import json
import logging
from pathlib import Path
from copy import deepcopy
from typing import Dict, Any

from training_data import DEFAULT_PARTS

logger = logging.getLogger(__name__)

# Default settings
DEFAULT_SETTINGS = {
    "dataset": "ldview",
    "epochs": 30,
    "batch_size": 48,
    "parts": list(DEFAULT_PARTS),  # part numbers to learn
    "camera_type": "usb",
    "box_capacity": 30,  # bricks per box
    "min_confidence": 0.8,  # how clearly a part must lead; other bricks are recorded, but marked for checking
    "frame_width_mm": None,  # belt width across the middle of the picture; None ignores brick size
    "camera_elevation": None,  # camera angle above the belt in degrees, 90 is straight down; None if not known
    "camera_field_of_view": 60,  # degrees the picture covers from left to right
    "camera_pose": None,  # [belt width in mm, elevation, field of view], worked out from known bricks; None ignores outlines
    "white_brick": None,  # light on a white brick compared with the belt (RGB); None takes the belt for white
    "side_camera": None,  # second camera: {"type", "source", "url", "video_file"}, see side_camera.py
    "side_pose": None,  # [belt width in mm, elevation, field of view, turn in degrees, x, y], worked out from known bricks
    "video_file": None,
    "video_playback_speed": 1.0,
    "belt_edges_set": False,  # the user has said where the belt is in the picture
    "belt_seams_checked": False,  # the empty belt was watched, or the user said that it has no seams
    # Detector parameters
    "detector": {
        "min_area_percent": 0.001,
        "max_area_percent": 0.5,
        "diff_threshold": 30,
        "center_tolerance": 0.15,
        "edge_margin": 20,
        "min_aspect_ratio": 0.08,
        "max_aspect_ratio": 12.0,
        # Part of the frame that shows the belt: left, top, right, bottom as fractions
        "belt_region": [0.0, 0.0, 1.0, 1.0],
        # Thinner things (fraction of frame height) are ignored, such as a seam in the belt
        "min_side_percent": 0.035
    }
}

class SettingsManager:
    def __init__(self, settings_path: str = None):
        """
        Initialize the settings manager.

        Args:
            settings_path: Path to settings JSON file. If None, uses default location.
        """
        if settings_path is None:
            # Default to output/settings.json
            base_path = Path("/app/output") if Path("/app/output").exists() else Path(__file__).parent.parent / "output"
            base_path.mkdir(parents=True, exist_ok=True)
            settings_path = base_path / "settings.json"

        self.settings_path = Path(settings_path)
        self.settings = self._load_settings()

    def _load_settings(self) -> Dict[str, Any]:
        """Load settings from file or return defaults."""
        if self.settings_path.exists():
            try:
                with open(self.settings_path, 'r') as f:
                    settings = json.load(f)
                    logger.info(f"Loaded settings from {self.settings_path}")
                    # Merge with defaults to ensure all keys exist
                    return {**deepcopy(DEFAULT_SETTINGS), **settings}
            except Exception as e:
                logger.error(f"Failed to load settings: {e}")
                return deepcopy(DEFAULT_SETTINGS)
        else:
            logger.info("No settings file found, using defaults")
            return deepcopy(DEFAULT_SETTINGS)

    def _save_settings(self) -> bool:
        """Save current settings to file."""
        try:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.settings_path, 'w') as f:
                json.dump(self.settings, f, indent=2)
            logger.info(f"Saved settings to {self.settings_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save settings: {e}")
            return False

    def get_all(self) -> Dict[str, Any]:
        """Get all settings."""
        return self.settings.copy()

    def get(self, key: str, default=None) -> Any:
        """Get a specific setting."""
        return self.settings.get(key, default)

    def update(self, updates: Dict[str, Any]) -> bool:
        """
        Update settings with new values.

        Args:
            updates: Dictionary of settings to update

        Returns:
            True if saved successfully, False otherwise
        """
        self.settings.update(updates)
        return self._save_settings()

    def set(self, key: str, value: Any) -> bool:
        """
        Set a specific setting.

        Args:
            key: Setting key
            value: Setting value

        Returns:
            True if saved successfully, False otherwise
        """
        self.settings[key] = value
        return self._save_settings()

    def reset(self) -> bool:
        """Reset all settings to defaults."""
        self.settings = deepcopy(DEFAULT_SETTINGS)
        return self._save_settings()


# Global settings manager instance
_settings_manager = None

def get_settings_manager() -> SettingsManager:
    """Get or create the global settings manager instance."""
    global _settings_manager
    if _settings_manager is None:
        _settings_manager = SettingsManager()
    return _settings_manager
