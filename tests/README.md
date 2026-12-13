# Tests

Tests for the `aibox/` code. They run without a GPU, camera or bracelet.

## Run locally

From the repository root, with Python 3.11 and [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements-test-torch-cpu.txt
uv pip install -r requirements-test.txt
.venv/bin/pytest --cov
```

`pip` works too: activate a Python 3.11 virtualenv and run `pip install -r` on the same two files.

## How it works

- **Import root.** `aibox/` is put on `sys.path` (`pythonpath` in `pyproject.toml`), so tests import `bracelet`, `controller` and `experiment` by name, just as the scripts do.
- **Real libraries:** numpy, pandas, OpenCV (headless build) and torch (CPU-only build, from `requirements-test-torch-cpu.txt`).
- **Faked libraries:** `pybelt`, `playsound`, `open3d`, `ultralytics` and the vendored `yolov5`, `strongsort`, `unidepth` and `midas`. `tests/conftest.py` puts a `MagicMock` into `sys.modules` for every module in `FAKE_MODULES`, then restores three things that have to stay real. If the code gets a new heavy import, add it to that list. In a test, reach a fake with `sys.modules["pybelt.belt_controller"].BeltController`. The fakes are temporary until modularization (hans-uos/hans-study-project#8).
- **No windows.** The autouse fixture `cv2_gui` replaces `cv2.imshow`, `cv2.waitKey` and the window functions with mocks in every test. Use it as a test argument to simulate key presses (`cv2_gui.waitKey.side_effect = [ord("s"), -1]`).
- **Coverage** counts only our own modules, `aibox/*.py`, not the vendored subfolders. It is reported, not enforced.

These are characterization tests: they pin down today's behaviour, quirks included. Mark a quirk with a `# QUIRK:` comment instead of fixing it in the test.
