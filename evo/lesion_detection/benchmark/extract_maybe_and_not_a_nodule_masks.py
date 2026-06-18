from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import nrrd


_SEGMENT_NAME_PATTERN = re.compile(r"^Segment(\d+)_Name$")
_MAYBE_NAME_FRAGMENTS = ("maybe",)
_NOT_A_nodule_NAME_FRAGMENTS = ("not a nodule", "not nodule","nor a nodule","not  a nodule")


@dataclass(frozen=True)
class _SegmentDefinition:
	"""Metadata needed to extract one segment mask from a Slicer segmentation NRRD."""

	name: str
	label_value: int
	layer: int


def extract_maybe_and_not_a_nodule_masks(
	nrrd_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
	"""Return boolean masks for the ``maybe`` and ``not a nodule`` segments.

	The function expects a Slicer ``.seg.nrrd`` file whose segment metadata is
	stored in header keys such as ``Segment0_Name``, ``Segment0_LabelValue`` and
	``Segment0_Layer``. Matching is case-insensitive and checks whether the
	target fragment appears anywhere in the segment name.

	If multiple segments share the same target name, they are merged into one
	output mask. If a target name is absent, the returned mask is all ``False``.
	"""
	segmentation, header = _read_nrrd(nrrd_path)
	segments = _parse_segment_definitions(header)

	maybe_segments = [
		segment
		for segment in segments
		if _segment_name_contains_any(segment.name, _MAYBE_NAME_FRAGMENTS)
	]
	not_a_nodule_segments = [
		segment
		for segment in segments
		if _segment_name_contains_any(segment.name, _NOT_A_nodule_NAME_FRAGMENTS)
	]

	maybe_mask = _merge_segment_masks(segmentation, header, maybe_segments)
	not_a_nodule_mask = _merge_segment_masks(segmentation, header, not_a_nodule_segments)
	return maybe_mask, not_a_nodule_mask


def _read_nrrd(nrrd_path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
	data, header = nrrd.read(str(Path(nrrd_path)))
	return np.asarray(data), dict(header)


def _parse_segment_definitions(header: dict[str, Any]) -> list[_SegmentDefinition]:
	segments: list[_SegmentDefinition] = []
	for key, value in header.items():
		match = _SEGMENT_NAME_PATTERN.match(str(key))
		if not match:
			continue

		segment_index = int(match.group(1))
		segment_key = f"Segment{segment_index}"
		segments.append(
			_SegmentDefinition(
				name=str(value),
				label_value=int(header.get(f"{segment_key}_LabelValue", segment_index + 1)),
				layer=int(header.get(f"{segment_key}_Layer", 0)),
			)
		)

	return segments


def _merge_segment_masks(
	segmentation: np.ndarray,
	header: dict[str, Any],
	segments: list[_SegmentDefinition],
) -> np.ndarray:
	merged = np.zeros(_mask_shape(segmentation, header), dtype=bool)
	for segment in segments:
		merged |= _extract_segment_mask(segmentation, header, segment.label_value, segment.layer)
	return merged


def _extract_segment_mask(
	segmentation: np.ndarray,
	header: dict[str, Any],
	label_value: int,
	layer: int,
) -> np.ndarray:
	segmentation = np.asarray(segmentation)
	if segmentation.ndim == 3:
		return segmentation == label_value
	if segmentation.ndim != 4:
		raise ValueError(f"Expected a 3D or 4D segmentation, got shape {segmentation.shape}.")

	list_axis = _list_axis(segmentation, header)
	if list_axis == 0:
		return segmentation[layer] == label_value
	return segmentation[..., layer] == label_value


def _mask_shape(segmentation: np.ndarray, header: dict[str, Any]) -> tuple[int, ...]:
	segmentation = np.asarray(segmentation)
	if segmentation.ndim == 3:
		return segmentation.shape
	if segmentation.ndim != 4:
		raise ValueError(f"Expected a 3D or 4D segmentation, got shape {segmentation.shape}.")

	list_axis = _list_axis(segmentation, header)
	return segmentation.shape[1:] if list_axis == 0 else segmentation.shape[:-1]


def _list_axis(segmentation: np.ndarray, header: dict[str, Any]) -> int:
	kinds = [str(kind).lower() for kind in header.get("kinds", [])]
	if kinds[:1] == ["list"] or segmentation.shape[0] <= segmentation.shape[-1]:
		return 0
	return segmentation.ndim - 1


def _segment_name_contains_any(name: str, fragments: tuple[str, ...]) -> bool:
	lower_name =  " ".join(name.lower().split()) # remove double spaces
	return any(fragment in lower_name for fragment in fragments)