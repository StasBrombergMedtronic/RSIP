import builtins
import importlib
import sys

import pytest

import rsip.scripts.dataset_preparation.generate_lesion_overlap_nrrds as overlap_script


MODULE_NAME = "rsip.scripts.dataset_preparation.generate_lesion_overlap_nrrds"


@pytest.mark.parametrize(
    ("missing_module", "expected_message"),
    [
        ("nrrd", "Missing dependency: pynrrd"),
        ("nibabel", "Missing dependency: nibabel"),
        ("scipy", "Missing dependency: scipy"),
    ],
)
def test_generate_lesion_overlap_import_surfaces_missing_dependency_hint(
    monkeypatch,
    missing_module: str,
    expected_message: str,
):
    original_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == missing_module or name.startswith(f"{missing_module}."):
            raise ModuleNotFoundError("forced for test")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    sys.modules.pop(MODULE_NAME, None)

    with pytest.raises(ModuleNotFoundError, match=expected_message):
        importlib.import_module(MODULE_NAME)

    monkeypatch.setattr(builtins, "__import__", original_import)
    sys.modules[MODULE_NAME] = overlap_script
    importlib.reload(overlap_script)