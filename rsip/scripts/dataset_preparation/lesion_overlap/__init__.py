"""Focused implementation package for lesion-overlap generation.

The package root mirrors the historical monolithic module so the lightweight
facade can preserve existing imports. New code should import from the focused
submodule that owns the behavior.
"""

from . import (
    filtering,
    geometry,
    google_workflow,
    definitions,
    overlap,
    pipeline,
    slicer_nrrd,
)
from .dependencies import cc_label, find_objects, ndi, nib, nrrd

_MODULES = (
    definitions,
    slicer_nrrd,
    geometry,
    filtering,
    overlap,
    google_workflow,
    pipeline,
)

__all__ = ["cc_label", "find_objects", "nib", "ndi", "nrrd"]
for _module in _MODULES:
    for _name in _module.__all__:
        globals()[_name] = getattr(_module, _name)
        __all__.append(_name)

del _module, _name
