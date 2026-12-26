"""Run the production vision code without touching production files.

The code in ``src/`` hardcodes ``/app/...`` paths and falls back to folders next
to itself. Running it directly would overwrite the live model, calibration and
settings. A Sandbox copies ``src/`` into a private directory, points ``/app`` at
that directory, and imports the copy. Line numbers match the originals.
"""
import importlib
import re
import shutil
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
_APP_PATH = re.compile(r"""(?<=["'])/app(?=["'/])""")


class Sandbox:
    """Context manager giving isolated imports of the production modules."""

    def __init__(self, root, src=SRC):
        self.root = Path(root).resolve()
        self.src = self.root / "src"
        self.original_src = Path(src)
        self._module_names = {p.stem for p in self.original_src.glob("*.py")}
        self._saved = {}

    data = property(lambda self: self.root / "data")
    output = property(lambda self: self.root / "output")
    dat_dir = property(lambda self: self.root / "input" / "dat_files")
    checkpoint = property(lambda self: self.output / "models" / "lego_embedder_final.pth")
    reference_db = property(lambda self: self.output / "reference_db.npz")

    def __enter__(self):
        if self.src.exists():
            shutil.rmtree(self.src)
        for d in (self.src, self.data, self.output / "models", self.dat_dir):
            d.mkdir(parents=True, exist_ok=True)
        root = self.root.as_posix()
        for path in self.original_src.glob("*.py"):
            code = path.read_text(encoding="utf-8")
            (self.src / path.name).write_text(_APP_PATH.sub(lambda _: root, code), encoding="utf-8")
        self._saved = {n: sys.modules.pop(n) for n in self._module_names if n in sys.modules}
        sys.path.insert(0, str(self.src))
        importlib.invalidate_caches()
        return self

    def __exit__(self, *exc):
        for name in self._module_names:
            sys.modules.pop(name, None)
        sys.modules.update(self._saved)
        sys.path.remove(str(self.src))

    def load(self, name):
        """Import a production module (fresh per sandbox, shared within it)."""
        if name not in self._module_names:
            raise ValueError(f"{name} is not a module in {self.original_src}")
        module = importlib.import_module(name)
        if Path(module.__file__).parent != self.src:
            raise RuntimeError(f"{name} was imported from {module.__file__}, not the sandbox")
        return module


def use_offline_backbone():
    """Make MobileNet start from random weights. Returns a function that undoes it."""
    import torchvision.models as models

    original = models.mobilenet_v3_small

    def random_init(*args, weights=None, **kwargs):
        return original(*args, weights=None, **kwargs)

    models.mobilenet_v3_small = random_init

    def undo():
        models.mobilenet_v3_small = original

    return undo


def pretrained_available():
    """True if the ImageNet weights are cached or can be downloaded."""
    import torchvision.models as models

    try:
        models.MobileNet_V3_Small_Weights.DEFAULT.get_state_dict(progress=False)
        return True
    except Exception:
        return False
