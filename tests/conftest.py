"""Shared test setup: fake the libraries hans-legacy can't import in tests.

pytest runs this file before any test file, so the fakes are in place before
a test imports bracelet, controller or experiment. Temporary: modularization
(hans-uos/hans-study-project#8) will make most of it unnecessary.
"""

import sys
from unittest.mock import MagicMock

import cv2
import pytest

# Every module the aibox code imports but tests can't install.
FAKE_MODULES = [
    "pybelt.belt_controller",
    "pybelt.belt_scanner",
    "playsound",
    "open3d",
    "ultralytics.nn.autobackend",
    "yolov5.models.common",
    "yolov5.utils.augmentations",
    "yolov5.utils.dataloaders",
    "yolov5.utils.general",
    "yolov5.utils.plots",
    "yolov5.utils.torch_utils",
    "strongsort.strong_sort",
    "unidepth.unidepth.models.unidepthv1",
    "unidepth.unidepth.models.unidepthv2",
    "midas.run",
    "midas.midas.model_loader",
    "midas.ZoeDepth.zoedepth.utils.misc",
]

for name in FAKE_MODULES:
    parts = name.split(".")
    for i in range(1, len(parts) + 1):  # also "yolov5", "yolov5.utils"
        sys.modules.setdefault(".".join(parts[:i]), MagicMock())

# Three things the code needs to be real, not mocks:
# bracelet.py subclasses it
sys.modules["pybelt.belt_controller"].BeltControllerDelegate = type("BeltControllerDelegate", (), {})
# used as @smart_inference_mode(): must return the method unchanged
sys.modules["yolov5.utils.torch_utils"].smart_inference_mode = lambda *a, **k: (lambda func: func)
# QUIRK: controller.py re-imports cv2 from here
sys.modules["yolov5.utils.general"].cv2 = cv2


@pytest.fixture(autouse=True)
def cv2_gui(monkeypatch):
    """Mock OpenCV window functions (headless OpenCV has none)."""
    gui = MagicMock()
    gui.waitKey.return_value = -1  # "no key pressed"
    for name in ("imshow", "waitKey", "namedWindow", "destroyWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, getattr(gui, name))
    return gui
