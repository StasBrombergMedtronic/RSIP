from __future__ import annotations

import numpy as np
from scipy import ndimage
import warnings


def build_medtronic_labelmap(seg: np.ndarray, filled_lungmask: np.ndarray) -> np.ndarray:
    """Build output as 128*pleura + 1*vessels + 2*AW + lesion CC labels from 3."""
    pleura_mask = filled_lungmask > 0
    vessel_mask = seg == 2
    airway_mask = seg == 3
    lesion_mask = seg > 3

    composite_labelmap = np.zeros(seg.shape, dtype=np.uint8)
    composite_labelmap += pleura_mask.astype(np.uint8) * 128
    composite_labelmap += vessel_mask.astype(np.uint8) * 2
    composite_labelmap += airway_mask.astype(np.uint8) * 3

    lesion_cc_labels, lesion_cc_count = ndimage.label(lesion_mask, structure=np.ones((3, 3, 3), dtype=np.int8))
    if lesion_cc_count > 255 - 3:
        warnings.warn(f"Lesion CC count ({lesion_cc_count}) exceeds available label space. Some lesions will be merged.")

    if lesion_cc_count > 0:
        composite_labelmap += np.where(lesion_cc_labels > 0, lesion_cc_labels + 3, 0).astype(np.uint8)

    return composite_labelmap


def decode_medtronic_labelmap(composite_labelmap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode a Medtronic composite labelmap into semantic labels and lung mask.

    The forward Medtronic encoding stores pleura in bit 128 and collapses lesion
    connected-component ids into values greater than 3. Decoding restores the
    semantic classes expected by build_medtronic_labelmap but intentionally maps
    all lesion payloads back to the single lesion label 4.
    """
    composite_labelmap = np.asarray(composite_labelmap)
    if composite_labelmap.ndim != 3:
        raise ValueError(
            f"Expected a 3D Medtronic labelmap, got shape {composite_labelmap.shape}."
        )

    # Promote before arithmetic/comparison so decoding is robust even if callers
    # pass signed or non-standard integer dtypes instead of the expected uint8.
    composite_uint = composite_labelmap.astype(np.uint16)
    payload = composite_uint % 128
    filled_lungmask = (composite_uint >= 128).astype(np.uint8)

    seg = np.zeros(composite_labelmap.shape, dtype=np.uint8)
    seg[payload == 2] = 2
    seg[payload == 3] = 3
    seg[payload > 3] = 4

    return seg, filled_lungmask
