"""Third-party imaging dependencies used by lesion-overlap generation."""

from __future__ import annotations

import nrrd  # type: ignore
import nibabel as nib  # type: ignore
from scipy import ndimage as ndi  # type: ignore
from scipy.ndimage import find_objects
from scipy.ndimage import label as cc_label  # type: ignore

__all__ = ["nrrd", "nib", "ndi", "find_objects", "cc_label"]
