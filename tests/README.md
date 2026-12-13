# Tests

Tests for the `aibox/` code. They run without a GPU, camera or bracelet.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-test-torch-cpu.txt   # first: CPU-only torch
pip install -r requirements-test.txt
pytest --cov
```

Hardware and model libraries are faked in `conftest.py`. If the code gets a new heavy import, add it to `FAKE_MODULES` there.

These are characterization tests: they pin down today's behaviour, quirks included. Mark a quirk with a `# QUIRK:` comment instead of fixing it.
