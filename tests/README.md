# Tests

Tests for the `aibox/` code. They run without a GPU, camera or bracelet.

## Run locally

From the repository root, in a Python 3.11 virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-test-torch-cpu.txt
pip install -r requirements-test.txt
pytest --cov
```

The torch file goes first: it installs the CPU-only build from PyTorch's own package index.

## How it works

- **Import root.** `aibox/` is put on `sys.path` (`pythonpath` in `pyproject.toml`), so tests import `bracelet`, `controller` and `experiment` by name, just as the scripts do.
- **Real libraries:** numpy, pandas, OpenCV (headless build) and torch (CPU-only build, from `requirements-test-torch-cpu.txt`).
- **Faked libraries:** `pybelt`, `playsound`, `open3d`, `ultralytics` and the vendored `yolov5`, `strongsort`, `unidepth` and `midas`. `tests/conftest.py` puts a `MagicMock` into `sys.modules` for every module in `FAKE_MODULES`. If the code gets a new heavy import, add it to that list. In a test, reach a fake with `sys.modules["pybelt.belt_controller"].BeltController`. The fakes are temporary until modularization (hans-uos/hans-study-project#8).
- **Coverage** counts only our own modules, `aibox/*.py`, not the vendored subfolders. It is reported, not enforced.

These are characterization tests: they pin down today's behaviour, quirks included. Mark a quirk with a `# QUIRK:` comment instead of fixing it in the test.
