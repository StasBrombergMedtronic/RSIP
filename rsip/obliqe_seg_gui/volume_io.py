from __future__ import annotations

from pathlib import Path
from typing import Tuple

import nibabel as nib
import numpy as np


def load_nifti_np(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a NIfTI file into a numpy array.

    Returns
    -------
    volume : np.ndarray
        The image data in RAS voxel space.
    affine : np.ndarray
        The 4x4 affine associated with the NIfTI.
    """
    img = nib.load(str(path))
    return np.asarray(img.get_fdata()), np.asarray(img.affine)


def save_nifti_np(path: Path, volume: np.ndarray, affine: np.ndarray) -> None:
    """
    Save a numpy array to disk as a NIfTI file. Parent directories are created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(volume, affine), str(path))

