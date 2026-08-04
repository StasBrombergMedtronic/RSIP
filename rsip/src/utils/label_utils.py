from __future__ import annotations

import re
from typing import Optional, Sequence, Union

import torch

KeywordArg = Union[str, Sequence[str]]


def _keywords_to_lower(keywords: KeywordArg) -> tuple[str, ...]:
    """Convert keyword(s) to lowercase tuple."""
    if isinstance(keywords, str):
        return (keywords.lower(),)
    return tuple(keyword.lower() for keyword in keywords)


def get_label_index_from_fnames(segmentation_fnames: Sequence[str],
                                 keywords: KeywordArg,
                                 background_offset: int = 1) -> Optional[int]:
    """Return the class index (offset by ``background_offset``) whose name contains any keyword."""
    lowered_keywords = _keywords_to_lower(keywords)

    for idx, name in enumerate(segmentation_fnames):
        name_lower = name.lower()
        if (any(keyword in name_lower for keyword in lowered_keywords)
                or ('lesion' in lowered_keywords and _label_match_key(name) == 'nodule')):
            return idx + background_offset

    return None


def get_label_indices_from_fnames(segmentation_fnames: Sequence[str],
                                  keywords: Sequence[str],
                                  background_offset: int = 1) -> tuple[int, ...]:
    """Return all class indices whose names match the provided keywords."""
    indices: list[int] = []

    for keyword in keywords:
        label_index = get_label_index_from_fnames(
            segmentation_fnames,
            keyword,
            background_offset=background_offset,
        )
        if label_index is None:
            raise ValueError(
                f'Could not find a segmentation label matching "{keyword}" in {list(segmentation_fnames)}.'
            )
        indices.append(label_index)

    return tuple(indices)


def _label_match_key(label_fname: str) -> str:
    """Return the label name used for substring ambiguity checks."""
    name = label_fname.lower()
    for suffix in ('.nii.gz', '.nii', '.nrrd', '.mha', '.mhd'):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break

    return re.sub(r'[_\-\s]*seg(?:mentation)?$', '', name)


def validate_label_names_have_no_ambiguous_substrings(
        segmentation_fnames: Sequence[str]) -> None:
    """Raise if two labels could be confused by substring matching.

    The common trailing segmentation marker is ignored, so labels like
    ``vessels_seg.nii.gz`` and ``airways_seg.nii.gz`` are not considered
    ambiguous just because they share ``seg.nii.gz``.
    """
    match_keys = [(_label_match_key(label_fname), label_fname)
                  for label_fname in segmentation_fnames]

    for left_index, (left_key, left_name) in enumerate(match_keys):
        for right_key, right_name in match_keys[left_index + 1:]:
            if not left_key or not right_key:
                continue
            if left_key in right_key or right_key in left_key:
                raise ValueError(
                    'Segmentation label names must not be substrings of each other '
                    'after ignoring the trailing segmentation marker. '
                    f'Got ambiguous labels "{left_name}" and "{right_name}".'
                )


def remap_segmentation_labels(segmentation: torch.Tensor,
                              target_label_indices: Sequence[int]) -> torch.Tensor:
    """Remap a label map so that only the selected labels remain, in the given order.

    The returned tensor preserves ``segmentation``'s dtype and shape. Background is
    always 0. Each selected label is remapped to ``1..N`` in ``target_label_indices``
    order.
    """
    if not target_label_indices:
        return segmentation

    remapped = torch.zeros_like(segmentation)
    for new_label, target_label in enumerate(target_label_indices, start=1):
        remapped[segmentation == int(target_label)] = new_label

    return remapped
