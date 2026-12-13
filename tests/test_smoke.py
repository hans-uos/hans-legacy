"""Smoke test: the main modules import with the stubbed test environment.

If this fails, every other test fails too, so check it first.
"""

import sys

import pytest

from conftest import StubModule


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


def test_hardware_and_model_libraries_are_stubbed():
    import bracelet  # noqa: F401  (imports pybelt)
    import controller  # noqa: F401  (imports the model libraries)

    for name in ("pybelt", "playsound", "open3d", "ultralytics", "yolov5", "strongsort", "unidepth", "midas"):
        assert isinstance(sys.modules[name], StubModule), name


def test_torch_is_real():
    import torch

    assert not isinstance(torch, StubModule)
    assert torch.zeros(2).sum().item() == 0
