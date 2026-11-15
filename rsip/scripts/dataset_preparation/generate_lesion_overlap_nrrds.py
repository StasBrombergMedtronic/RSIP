"""Compatibility facade and executable entrypoint for lesion-overlap generation."""

from __future__ import annotations

# Keep dependency failures at this historical import path with the same guidance.
try:
    import nrrd  # noqa: F401
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Missing dependency: pynrrd. Install with `pip install pynrrd` to read/write .seg.nrrd files."
    ) from exc

try:
    import nibabel as nib  # noqa: F401
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Missing dependency: nibabel. Install with `pip install nibabel` to align to CT NIfTI grid."
    ) from exc

try:
    from scipy import ndimage as ndi  # noqa: F401
    from scipy.ndimage import find_objects
    from scipy.ndimage import label as cc_label  # noqa: F401
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Missing dependency: scipy. Install with `pip install scipy` to compute and filter connected components."
    ) from exc

_DEPENDENCY_IMPORTS = (nrrd, nib, ndi, find_objects, cc_label)

# `re` was historically available through this module and is used by recovery tooling.
import re

from rsip.scripts.dataset_preparation import lesion_overlap as _implementation

for _name in _implementation.__all__:
    globals()[_name] = getattr(_implementation, _name)

__all__ = [*_implementation.__all__, "re"]
del _DEPENDENCY_IMPORTS, _name

if __name__ == "__main__":
    _implementation.main()
