"""Stand-in for the LDView program, for machines that do not have it.

It replaces only the external process. The command-line building, compositing and
augmentation in ``src/ldview_renderer.py`` still run for real, driven by the same
flags LDView would receive.
"""
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

DEFAULT_RGB = (0x99, 0x99, 0x99)  # LDView's default part colour


def ldview_installed():
    return shutil.which("ldview") is not None


class FakeLDView:
    """Quacks like the `subprocess` module inside ldview_renderer."""

    SubprocessError = subprocess.SubprocessError

    def __init__(self, renderer):
        self.renderer = renderer
        self.commands = []

    def run(self, cmd, **kwargs):
        self.commands.append(cmd)
        done = SimpleNamespace(returncode=0, stdout=b"stand-in", stderr=b"")
        if "-v" in cmd:
            return done
        args = dict(a[1:].split("=", 1) for a in cmd[2:] if "=" in a)
        lat, lon = next(map(float, m.groups()) for m in
                        (re.match(r"-cg([-\d.e]+),([-\d.e]+)", a) for a in cmd) if m)
        color = args.get("DefaultColor3")
        rgb = tuple(bytes.fromhex(color[-6:])) if color else DEFAULT_RGB
        w, h = int(args["SaveWidth"]), int(args["SaveHeight"])
        sprite = self.renderer.render(Path(cmd[1]).name, rgb, lat, -lon, fit=min(w, h) - 2)
        canvas = np.zeros((h, w, 4), np.uint8)
        sh, sw = sprite.shape[:2]
        y, x = (h - sh) // 2, (w - sw) // 2
        canvas[y:y + sh, x:x + sw] = sprite
        cv2.imwrite(args["SaveSnapshot"], canvas)
        return done
