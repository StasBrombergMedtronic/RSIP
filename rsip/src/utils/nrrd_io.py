from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Sequence, Union

import nibabel as nib
import numpy as np

import nrrd


SEGMENT_KEY_PATTERN = re.compile(r"^Segment(\d+)_Name$")


@dataclass(frozen=True)
class NrrdSegment:
    """Metadata describing one segment entry in a Slicer segmentation NRRD."""

    segment_index: int
    segment_key: str
    name: str
    label_value: int
    layer: int


def read_nrrd(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Read an NRRD file and return its array payload and normalized header."""
    if nrrd is None:
        raise ImportError(
            "Reading NRRD files requires the 'nrrd' package to be installed.")

    data, header = nrrd.read(str(path))
    return np.asarray(data), dict(header)


def parse_segment_definitions(header: dict[str, Any]) -> list[NrrdSegment]:
    """Extract segment metadata from a Slicer segmentation NRRD header."""
    segments: list[NrrdSegment] = []
    for key, value in header.items():
        match = SEGMENT_KEY_PATTERN.match(str(key))
        if not match:
            continue

        segment_index = int(match.group(1))
        segment_key = f"Segment{segment_index}"
        segments.append(
            NrrdSegment(
                segment_index=segment_index,
                segment_key=segment_key,
                name=str(value),
                label_value=int(header.get(
                    f"{segment_key}_LabelValue", segment_index + 1)),
                layer=int(header.get(f"{segment_key}_Layer", 0)),
            )
        )

    segments.sort(key=lambda segment: segment.segment_index)
    return segments


def filter_segments_by_name(
    segments: Sequence[NrrdSegment],
    *,
    included_name_fragments: Sequence[str] = (),
    excluded_name_fragments: Sequence[str] = (),
) -> list[NrrdSegment]:
    """Filter segments by case-insensitive name fragments."""
    filtered = list(segments)

    if included_name_fragments:
        normalized_included = tuple(fragment.lower()
                                    for fragment in included_name_fragments)
        filtered = [
            segment for segment in filtered
            if any(fragment in segment.name.lower() for fragment in normalized_included)
        ]

    if excluded_name_fragments:
        normalized_excluded = tuple(fragment.lower()
                                    for fragment in excluded_name_fragments)
        filtered = [
            segment for segment in filtered
            if not any(fragment in segment.name.lower() for fragment in normalized_excluded)
        ]

    return filtered


def extract_segment_mask(
    segmentation: np.ndarray,
    header: Union[dict[str, Any], list[dict[str, Any]]],
    segment: Union[NrrdSegment, List[NrrdSegment]],
) -> np.ndarray:
    """Return the boolean mask for a single segment definition."""
    return extract_segment_mask_by_value(
        segmentation=segmentation,
        header=header if isinstance(header, list) else [header],
        label_value=[segment.label_value] if isinstance(segment, NrrdSegment) else [
            s.label_value for s in segment],
        layer=[segment.layer] if isinstance(segment, NrrdSegment) else [
            s.layer for s in segment]
    )


def extract_segment_mask_by_value(
    segmentation: np.ndarray,
    header: list[dict[str, Any]],
    label_value: list[int],
    layer: list[int],
) -> np.ndarray:
    """Return the boolean mask for one segment label/layer pair."""
    segmentation = np.asarray(segmentation)
    if segmentation.ndim == 3:
        return np.isin(segmentation, label_value)
    if segmentation.ndim != 4:
        raise ValueError(
            f"Expected lesion segmentation to be 3D or 4D, got shape {segmentation.shape}"
        )

    kinds = [[str(kind).lower() for kind in h.get("kinds", [])]
             for h in header]
    if any(kinds[0][:1] != k[:1] for k in kinds):
        raise ValueError(
            "All headers must have the same 'kinds' for 4D segmentations.")
    list_axis = 0 if kinds[0][:1] == [
        "list"] or segmentation.shape[0] <= segmentation.shape[-1] else segmentation.ndim - 1

    if list_axis == 0:
        return np.isin(segmentation[layer[0]], label_value)
    return np.isin(segmentation[..., layer[0]], label_value)


def merge_segment_masks(
    segmentation: np.ndarray,
    header: dict[str, Any],
    segments: Sequence[NrrdSegment],
) -> np.ndarray:
    """Combine multiple segment masks into a single 3D boolean mask."""
    if not segments:
        segmentation = np.asarray(segmentation)
        if segmentation.ndim == 3:
            return np.zeros(segmentation.shape, dtype=bool)
        elif segmentation.ndim == 4:
            kinds = [str(kind).lower() for kind in header.get("kinds", [])]
            list_axis = 0 if kinds[:1] == [
                "list"] or segmentation.shape[0] <= segmentation.shape[-1] else segmentation.ndim - 1
            mask_shape = segmentation.shape[1:] if list_axis == 0 else segmentation.shape[:-1]
            return np.zeros(mask_shape, dtype=bool)
        else:
            raise ValueError(
                f"Expected segmentation to be 3D or 4D, got shape {segmentation.shape}")

    masks = [extract_segment_mask(segmentation, header, seg)
             for seg in segments]
    return np.logical_or.reduce(masks)


def load_segmentation_nrrd_mask(
    path: Path,
    *,
    included_name_fragments: Sequence[str] = (),
    excluded_name_fragments: Sequence[str] = (),
    target_axcodes: tuple[str, str, str] | None = ("I", "A", "L"),
) -> tuple[np.ndarray, np.ndarray]:
    """Load a segmentation NRRD as a 3D binary mask and affine."""
    segmentation, header = read_nrrd(path)
    segments = parse_segment_definitions(header)

    filtered_segments = filter_segments_by_name(
        segments,
        included_name_fragments=included_name_fragments,
        excluded_name_fragments=excluded_name_fragments,
    )

    if included_name_fragments and not filtered_segments:
        mask = merge_segment_masks(segmentation, header, ())
    elif segments:
        mask = merge_segment_masks(segmentation, header, filtered_segments)
    else:
        mask = collapse_segmentation_to_mask(segmentation, header)

    affine = nrrd_affine_to_ras(header)
    if affine is None:
        raise ValueError(
            f"Could not infer affine for segmentation NRRD: {path}")

    if target_axcodes is not None:
        mask, affine = reorient_array(
            mask.astype(np.uint8), affine, target_axcodes)

    return mask.astype(np.uint8), affine


def collapse_segmentation_to_mask(segmentation: np.ndarray, header: dict[str, Any]) -> np.ndarray:
    """Collapse a labeled 3D or layered 4D segmentation into one binary mask."""
    segmentation = np.asarray(segmentation)
    if segmentation.ndim == 3:
        return segmentation > 0
    if segmentation.ndim != 4:
        raise ValueError(
            f"Expected lesion segmentation to be 3D or 4D, got shape {segmentation.shape}"
        )

    kinds = [str(kind).lower() for kind in header.get("kinds", [])]
    list_axis = 0 if kinds[:1] == [
        "list"] or segmentation.shape[0] <= segmentation.shape[-1] else segmentation.ndim - 1
    if list_axis == 0:
        return np.any(segmentation > 0, axis=0)
    return np.any(segmentation > 0, axis=-1)


def reorient_array(
    array: np.ndarray,
    affine: np.ndarray,
    target_axcodes: tuple[str, str, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Reorient a 3D array and affine to the requested axis codes."""
    array = np.asarray(array)
    current_ornt = nib.orientations.io_orientation(affine)
    target_ornt = nib.orientations.axcodes2ornt(target_axcodes)
    transform = nib.orientations.ornt_transform(current_ornt, target_ornt)
    reoriented_array = nib.orientations.apply_orientation(array, transform)
    reoriented_affine = affine @ nib.orientations.inv_ornt_aff(
        transform, array.shape)
    return reoriented_array, reoriented_affine


def nrrd_affine_to_ras(header: dict[str, Any]) -> np.ndarray | None:
    """Convert an NRRD spatial header into an RAS affine matrix when possible."""
    space_directions = header.get("space directions")
    space_origin = header.get("space origin")
    if space_directions is None or space_origin is None:
        return None

    kinds = [str(kind).lower() for kind in header.get("kinds", [])]
    domain_vectors: list[np.ndarray] = []
    for axis, direction in enumerate(space_directions):
        kind = kinds[axis] if axis < len(kinds) else "domain"
        if kind == "list":
            continue

        try:
            vector = np.asarray(direction, dtype=np.float64)
        except (TypeError, ValueError):
            continue

        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            continue
        domain_vectors.append(vector)

    if len(domain_vectors) != 3:
        try:
            matrix = np.asarray(space_directions, dtype=np.float64)
        except (TypeError, ValueError):
            return None

        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            return None
        domain_vectors = [matrix[index] for index in range(3)]

    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.stack(domain_vectors, axis=1)
    affine[:3, 3] = np.asarray(space_origin, dtype=np.float64)
    return _space_affine_to_ras(header.get("space")) @ affine


def _space_affine_to_ras(space: object) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    if not isinstance(space, str):
        return transform

    axis_terms = space.lower().replace("_", "-").split("-")
    if len(axis_terms) < 3:
        return transform

    if axis_terms[0].startswith("left"):
        transform[0, 0] = -1.0
    if axis_terms[1].startswith("posterior"):
        transform[1, 1] = -1.0
    if axis_terms[2].startswith("inferior"):
        transform[2, 2] = -1.0
    return transform
