"""Shared test setup: fake the libraries hans-legacy can't import in tests.

pytest runs this file before any test file, so the fakes are in place before
a test imports bracelet, controller or experiment. Temporary: modularization
(hans-uos/hans-study-project#8) will make most of it unnecessary.
"""

import sys
from unittest.mock import MagicMock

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


def pass_through_decorator(*args, **kwargs):
    """Stands in for yolov5's `@smart_inference_mode()`: returns the function unchanged.

    A plain MagicMock would replace every decorated method (`TaskController.run`,
    `ExperimentController.perceive`) with a MagicMock, so tests could not call them.
    """
    def decorate(function):
        return function
    return decorate


sys.modules["yolov5.utils.torch_utils"].smart_inference_mode = pass_through_decorator

