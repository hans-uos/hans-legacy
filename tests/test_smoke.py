"""Smoke test: the main modules import with the faked test environment.

If this fails, every other test fails too, so check it first.
"""

import sys
from unittest.mock import MagicMock

import cv2
import pytest


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    [
        ("bracelet", "BraceletController"),
        ("controller", "TaskController"),
        ("experiment", "ExperimentController"),
    ],
)
def test_module_imports(module_name, class_name):
    module = __import__(module_name)

    assert isinstance(getattr(module, class_name), type)


def test_hardware_and_model_libraries_are_faked():
    import bracelet  # noqa: F401  (imports pybelt)
    import controller  # noqa: F401  (imports the model libraries)

    for name in ("pybelt", "playsound", "open3d", "ultralytics", "yolov5", "strongsort", "unidepth", "midas"):
        assert isinstance(sys.modules[name], MagicMock), name


def test_torch_is_real():
    import torch

    assert not isinstance(torch, MagicMock)
    assert torch.zeros(2).sum().item() == 0


def test_code_that_must_stay_real_is_not_mocked():
    import bracelet
    import controller

    assert isinstance(bracelet.Delegate, type)
    assert not isinstance(controller.TaskController.__dict__["run"], MagicMock)
    assert controller.cv2 is cv2
