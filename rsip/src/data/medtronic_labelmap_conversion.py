from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage

from rsip.src.utils.label_utils import get_label_index_from_fnames


def build_medtronic_labelmap(
    seg: np.ndarray,
    filled_lungmask: np.ndarray,
    segmentation_fnames: Sequence[str] | None = None,
) -> np.ndarray:
    """Encode semantic labels into the Medtronic composite labelmap format.

    The composite uses bit 128 for the filled lung mask and reserves the lower
    7 bits as a payload:
    - 0: pleura only / background outside encoded structures
    - 1: vessels
    - 2: airways
    - 3..127: lesion connected-component ids

    When ``segmentation_fnames`` is omitted, ``seg`` is expected to use the
    legacy codebase semantic labels where vessels are 2, airways are 3, and
    lesions are any value greater than 3. When names are provided, they define
    the meaning of the numeric labels in ``seg`` after the background label.
    Missing vessel, airway, or lesion labels are treated as empty masks.
    Lesions are re-labeled into connected components so the composite preserves
    distinct lesions, subject to the available 7-bit payload space.
    """
    pleura_mask = filled_lungmask > 0
    vessel_mask, airway_mask, lesion_mask = _extract_medtronic_masks(seg, segmentation_fnames)

    composite_labelmap = np.zeros(seg.shape, dtype=np.uint8)
    composite_labelmap += pleura_mask.astype(np.uint8) * 128
    composite_labelmap += vessel_mask.astype(np.uint8) * 1
    composite_labelmap += airway_mask.astype(np.uint8) * 2

    lesion_cc_labels, lesion_cc_count = ndimage.label(lesion_mask, structure=np.ones((3, 3, 3), dtype=np.int8))
    if lesion_cc_count > (128 - 3):
        raise ValueError(
            f"Lesion CC count ({lesion_cc_count}) exceeds the available Medtronic payload space of 125 lesions."
        )

    if lesion_cc_count > 0:
        composite_labelmap += np.where(lesion_cc_labels > 0, lesion_cc_labels + 2, 0).astype(np.uint8)

    return composite_labelmap


def _extract_medtronic_masks(
    seg: np.ndarray,
    segmentation_fnames: Sequence[str] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if segmentation_fnames is None:
        return seg == 2, seg == 3, seg > 3

    vessel_label = get_label_index_from_fnames(segmentation_fnames, 'vessel')
    airway_label = get_label_index_from_fnames(segmentation_fnames, 'airway')
    lesion_label = get_label_index_from_fnames(segmentation_fnames, 'lesion')

    return (
        _label_mask(seg, vessel_label),
        _label_mask(seg, airway_label),
        _label_mask(seg, lesion_label),
    )


def _label_mask(seg: np.ndarray, label: int | None) -> np.ndarray:
    if label is None:
        return np.zeros(seg.shape, dtype=bool)
    return seg == label


def decode_medtronic_labelmap(composite_labelmap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode a Medtronic composite labelmap into semantic labels and lung mask.

    The composite format stores the filled lung mask in bit 128 and uses the
    lower 7 bits as payload values ``0..127``. Payload 1 decodes to vessels,
    payload 2 decodes to airways, and any payload greater than 2 decodes to the
    semantic lesion label 4. Individual lesion connected-component ids are not
    preserved on decode; they are intentionally collapsed back to a single
    lesion class.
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
    seg[payload == 1] = 2
    seg[payload == 2] = 3
    seg[payload > 2] = 4

    return seg, filled_lungmask
