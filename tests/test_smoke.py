import importlib

import pytest


@pytest.mark.parametrize("module_name", ["bracelet", "controller", "experiment"])
def test_module_imports(module_name):
    importlib.import_module(module_name)
