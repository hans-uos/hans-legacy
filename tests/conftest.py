"""Shared pytest setup for hans-legacy.

pytest loads this file before it imports any test module, so the stubs below
are in place before a test imports ``bracelet``, ``controller`` or
``experiment``.

Why stubs: those modules import hardware, audio and model libraries at module
level. Some cannot be installed on a laptop or CI runner (the feelSpace
``pybelt`` package, a camera, CUDA), and the vendored model code pulls in
large dependency trees. Libraries the tests can use for real (numpy, pandas,
OpenCV headless, CPU-only torch) are installed from ``requirements-test.txt``
and ``requirements-test-torch-cpu.txt`` instead.

The stubs are temporary. Once the pure logic is moved into import-light
modules, most of this file can go.
"""

import importlib.abc
import importlib.machinery
import sys
import types
from unittest.mock import MagicMock

import cv2
import pytest

# --------------------------------------------------------------------------
# Stubbed libraries
# --------------------------------------------------------------------------

# Every module under these top-level names is replaced by a stub, including
# submodules such as ``yolov5.utils.general``.
STUBBED_PACKAGES = (
    # Hardware and audio
    "pybelt",  # feelSpace bracelet SDK
    "playsound",
    # Heavy libraries
    "open3d",
    "ultralytics",
    # Vendored model code in aibox/ (would pull in their own dependency trees)
    "yolov5",
    "strongsort",
    "unidepth",
    "midas",
)


def _passthrough_decorator_factory(*args, **kwargs):
    """Stands in for ``smart_inference_mode()``: returns the function unchanged."""
    return lambda func: func


class _BeltControllerDelegate:
    """Real class, because ``bracelet.Delegate`` subclasses it."""


# Names that must be real objects rather than mocks. Everything else in a stub
# module is an auto-created MagicMock.
STUB_OVERRIDES = {
    # bracelet.py: `class Delegate(BeltControllerDelegate)`. Subclassing a
    # MagicMock would turn Delegate itself into a mock.
    "pybelt.belt_controller": {"BeltControllerDelegate": _BeltControllerDelegate},
    # controller.py / experiment.py decorate methods with
    # `@smart_inference_mode()`. A mock decorator would replace the methods
    # with mocks, so tests would never reach the real code.
    "yolov5.utils.torch_utils": {"smart_inference_mode": _passthrough_decorator_factory},
    # QUIRK: controller.py does `from yolov5.utils.general import (..., cv2, ...)`,
    # which rebinds its own `import cv2`. Hand back the real cv2.
    "yolov5.utils.general": {"cv2": cv2},
}


class StubModule(types.ModuleType):
    """A module whose missing attributes are created on first access as MagicMocks.

    ``from pybelt.belt_controller import BeltMode`` therefore works for any
    name, and tests can reach the same object through ``sys.modules`` to set
    return values or assert calls.
    """

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name=f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import hook that serves a StubModule for every stubbed package and submodule."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in STUBBED_PACKAGES:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = StubModule(spec.name)
        module.__path__ = []  # marks it as a package, so submodules can be imported
        return module

    def exec_module(self, module):
        for name, value in STUB_OVERRIDES.get(module.__name__, {}).items():
            setattr(module, name, value)


def _install_stubs():
    for name in list(sys.modules):
        if name.split(".")[0] in STUBBED_PACKAGES:
            del sys.modules[name]
    # First in the list, so it wins over the vendored folders on sys.path.
    sys.meta_path.insert(0, _StubFinder())


_install_stubs()


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

# OpenCV window functions the code calls. opencv-python-headless has no GUI,
# so the real ones raise an error.
_CV2_GUI_FUNCTIONS = ("imshow", "waitKey", "namedWindow", "destroyWindow", "destroyAllWindows")


@pytest.fixture(autouse=True)
def cv2_gui(monkeypatch):
    """Replace OpenCV window functions with mocks, for every test.

    ``waitKey`` returns -1 ("no key pressed") by default. A test can simulate
    key presses with ``cv2_gui.waitKey.side_effect = [ord("s"), -1]`` and
    check calls with ``cv2_gui.imshow.assert_called()``.
    """
    gui = types.SimpleNamespace()
    for name in _CV2_GUI_FUNCTIONS:
        mock = MagicMock(name=f"cv2.{name}")
        monkeypatch.setattr(cv2, name, mock)
        setattr(gui, name, mock)
    gui.waitKey.return_value = -1
    return gui
