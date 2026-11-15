"""Overlap voting, segment selection, capping, and output generation."""

from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Iterable

import numpy as np

from .dependencies import ndi
from .filtering import (
    _extent_string_from_slice,
    _label_binary_connected_components,
    filter_overlap_components_for_output,
)
from .geometry import (
    _align_segmentation_to_ct_grid,
    _build_output_header,
    _load_ct_grid,
    _reference_image_shape_from_header,
)
from .definitions import (
    CAP_THRESHOLD_REMOVED_SEGMENT_NAME,
    DEFAULT_FILTER_CONNECTIVITY,
    DEFAULT_FILTER_MIN_MAJOR_AXIS_MM,
    DEFAULT_FILTER_MIN_MINOR_AXIS_MM,
    DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    DEFAULT_OVERLAP_SEGMENT_CAP_KEEP_COUNT,
    DEFAULT_OVERLAP_SEGMENT_CAP_THRESHOLD,
    OverlapBuildStages,
    OverlapSegment,
)
from .slicer_nrrd import (
    _build_labelmap_header,
    _build_overlap_seg_nrrd_header,
    _extract_annotator_name,
    _load_seg_nrrd,
    _write_prepared_overlap_seg_nrrd,
    _write_overlap_seg_nrrd_with_header,
)


def _resolve_mask_name(
    mask_region: np.ndarray,
    file_labelmaps: list[np.ndarray],
    file_name_maps: list[dict[int, str]],
    slices: tuple[slice, slice, slice],
) -> str:
    names: list[str] = []
    for labelmap, name_map in zip(file_labelmaps, file_name_maps):
        ids = np.unique(labelmap[slices][mask_region])
        for segment_id in ids:
            if segment_id == 0:
                continue
            name = name_map.get(int(segment_id))
            if name is not None:
                names.append(name.lower())
    if not names:
        return "NA"
    if all(name == names[0] for name in names):
        return names[0]
    return "NA"


def _resolve_overlap_annotators(
    mask_region: np.ndarray,
    file_labelmaps: list[np.ndarray],
    file_annotator_names: list[str],
    slices: tuple[slice, slice, slice],
) -> list[str]:
    annotators: list[str] = []
    seen: set[str] = set()
    for labelmap, annotator in zip(file_labelmaps, file_annotator_names):
        if annotator in seen:
            continue
        if np.any(labelmap[slices][mask_region] > 0):
            annotators.append(annotator)
            seen.add(annotator)
    return annotators


def _resolve_component_provenance(
    mask_region: np.ndarray,
    file_labelmaps: list[np.ndarray],
    file_name_maps: list[dict[int, str]],
    file_annotator_names: list[str],
    slices: tuple[slice, slice, slice],
) -> tuple[str, list[str]]:
    """Resolve a component's name and annotators with one region read per file."""

    names: list[str] = []
    annotators: list[str] = []
    seen_annotators: set[str] = set()
    for labelmap, name_map, annotator in zip(
        file_labelmaps, file_name_maps, file_annotator_names
    ):
        segment_ids = np.unique(labelmap[slices][mask_region])
        positive_ids = [int(value) for value in segment_ids if int(value) != 0]
        for segment_id in positive_ids:
            name = name_map.get(segment_id)
            if name is not None:
                names.append(name.lower())
        if positive_ids and annotator not in seen_annotators:
            annotators.append(annotator)
            seen_annotators.add(annotator)

    resolved_name = (
        names[0] if names and all(name == names[0] for name in names) else "NA"
    )
    return resolved_name, annotators


def _extent_from_region_mask(
    mask: np.ndarray, slices: tuple[slice, slice, slice]
) -> str:
    coords = np.where(mask)
    if coords[0].size == 0:
        return "0 -1 0 -1 0 -1"
    min0 = int(coords[0].min()) + (slices[0].start or 0)
    max0 = int(coords[0].max()) + (slices[0].start or 0)
    min1 = int(coords[1].min()) + (slices[1].start or 0)
    max1 = int(coords[1].max()) + (slices[1].start or 0)
    min2 = int(coords[2].min()) + (slices[2].start or 0)
    max2 = int(coords[2].max()) + (slices[2].start or 0)
    return f"{min0} {max0} {min1} {max1} {min2} {max2}"


def _color_for_overlap(
    overlap_count: int, max_overlap: int
) -> tuple[float, float, float]:
    if max_overlap <= 1:
        return (0.2, 0.7, 0.2)
    hue = (overlap_count - 1) / max_overlap
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
    return (red, green, blue)


def _dedupe_segment_names(segments: list[OverlapSegment]) -> list[OverlapSegment]:
    seen: dict[str, int] = {}
    updated: list[OverlapSegment] = []
    for segment in segments:
        base_name = segment.name
        count = seen.get(base_name, 0)
        if count == 0:
            seen[base_name] = 1
            updated.append(segment)
            continue
        count += 1
        seen[base_name] = count
        updated.append(
            OverlapSegment(
                label_value=segment.label_value,
                name=f"{base_name}_{count}",
                overlap_count=segment.overlap_count,
                color=segment.color,
                extent=segment.extent,
            )
        )
    return updated


def _rank_segments_by_volume(
    labelmap: np.ndarray,
    entries: Iterable[tuple[int, OverlapSegment]],
) -> list[tuple[int, OverlapSegment]]:
    """Rank segment entries by descending voxel count with stable input-order ties."""
    return _rank_segment_entries(
        entries,
        _label_voxel_counts(labelmap),
    )


def _label_voxel_counts(labelmap: np.ndarray) -> np.ndarray:
    """Count all non-negative label values with one volume scan."""

    return np.bincount(labelmap.astype(np.int64, copy=False).ravel())


def _rank_segment_entries(
    entries: Iterable[tuple[int, OverlapSegment]],
    label_counts: np.ndarray,
) -> list[tuple[int, OverlapSegment]]:
    """Rank using precomputed counts so multiple priority groups share one scan."""

    def rank_key(entry: tuple[int, OverlapSegment]) -> tuple[int, int]:
        index, segment = entry
        voxel_count = (
            int(label_counts[segment.label_value])
            if segment.label_value < label_counts.size
            else 0
        )
        return -voxel_count, index

    return sorted(entries, key=rank_key)


def _remap_labelmap(
    labelmap: np.ndarray,
    label_counts: np.ndarray,
    label_mapping: dict[int, int],
) -> np.ndarray:
    """Apply a positive-label mapping in one indexed pass over the volume."""

    lookup = np.zeros(label_counts.size, dtype=labelmap.dtype)
    for source_label, output_label in label_mapping.items():
        if 0 <= source_label < lookup.size:
            lookup[source_label] = output_label
    return lookup[labelmap.astype(np.int64, copy=False)]


def _cap_overlap_segments_by_volume(
    labelmap: np.ndarray,
    segments: list[OverlapSegment],
    *,
    segment_threshold: int = DEFAULT_OVERLAP_SEGMENT_CAP_THRESHOLD,
    keep_count: int = DEFAULT_OVERLAP_SEGMENT_CAP_KEEP_COUNT,
) -> tuple[np.ndarray, list[OverlapSegment]]:
    """Keep only the largest overlap segments when the output becomes too fragmented."""
    if len(segments) <= segment_threshold:
        return labelmap, segments

    label_counts = _label_voxel_counts(labelmap)
    ranked_segments = _rank_segment_entries(enumerate(segments), label_counts)
    kept_entries = sorted(ranked_segments[:keep_count], key=lambda entry: entry[0])

    capped_segments: list[OverlapSegment] = []
    label_mapping: dict[int, int] = {}
    for new_label_value, (_, segment) in enumerate(kept_entries, start=1):
        label_mapping[segment.label_value] = new_label_value
        capped_segments.append(
            OverlapSegment(
                label_value=new_label_value,
                name=segment.name,
                overlap_count=segment.overlap_count,
                color=segment.color,
                extent=segment.extent,
            )
        )
    capped_labelmap = _remap_labelmap(labelmap, label_counts, label_mapping)

    print(
        f"Capped overlap segmentation from {len(segments)} segments to {len(capped_segments)} largest segments."
    )
    return capped_labelmap, capped_segments


def _cap_filtered_overlap_segments(
    labelmap: np.ndarray,
    segments: list[OverlapSegment],
    *,
    full_consensus_overlap_count: int,
    segment_threshold: int = DEFAULT_OVERLAP_SEGMENT_CAP_THRESHOLD,
    keep_count: int = DEFAULT_OVERLAP_SEGMENT_CAP_KEEP_COUNT,
) -> tuple[np.ndarray, list[OverlapSegment]]:
    """Cap retained lesions, keeping full consensus before lower-overlap lesions."""
    lesion_entries = [
        (index, segment)
        for index, segment in enumerate(segments)
        if segment.overlap_count > 0
    ]
    if len(lesion_entries) <= segment_threshold:
        return labelmap, segments

    label_counts = _label_voxel_counts(labelmap)
    full_consensus_entries = _rank_segment_entries(
        (
            entry
            for entry in lesion_entries
            if entry[1].overlap_count == full_consensus_overlap_count
        ),
        label_counts,
    )
    other_lesion_entries = _rank_segment_entries(
        (
            entry
            for entry in lesion_entries
            if entry[1].overlap_count != full_consensus_overlap_count
        ),
        label_counts,
    )
    kept_indices = {
        index
        for index, _ in (full_consensus_entries + other_lesion_entries)[:keep_count]
    }

    capped_segments: list[OverlapSegment] = []
    label_mapping: dict[int, int] = {}
    label_objects = ndi.find_objects(
        labelmap.astype(np.int64, copy=False), max_label=label_counts.size - 1
    )
    for index, segment in enumerate(segments):
        label_value = int(segment.label_value)
        voxel_count = (
            int(label_counts[label_value])
            if 0 <= label_value < label_counts.size
            else 0
        )
        if voxel_count == 0:
            continue

        new_label_value = len(capped_segments) + 1
        label_mapping[label_value] = new_label_value
        if segment.overlap_count > 0 and index not in kept_indices:
            component_slice = (
                label_objects[label_value - 1]
                if 0 < label_value <= len(label_objects)
                else None
            )
            capped_segments.append(
                OverlapSegment(
                    label_value=new_label_value,
                    name=CAP_THRESHOLD_REMOVED_SEGMENT_NAME,
                    overlap_count=0,
                    color=(0.95, 0.75, 0.15),
                    extent=(
                        _extent_string_from_slice(component_slice)
                        if component_slice is not None
                        else "0 -1 0 -1 0 -1"
                    ),
                )
            )
            continue

        capped_segments.append(
            OverlapSegment(
                label_value=new_label_value,
                name=segment.name,
                overlap_count=segment.overlap_count,
                color=segment.color,
                extent=segment.extent,
            )
        )

    capped_labelmap = _remap_labelmap(labelmap, label_counts, label_mapping)

    print(
        "Capped overlap segmentation from "
        f"{len(lesion_entries)} lesions to {len(kept_indices)} lesions, "
        "preserving removed regions as review segments."
    )
    return capped_labelmap, capped_segments


def _write_empty_overlap_seg_nrrd_on_ct_grid(
    output_seg_path: Path,
    base_header: dict,
    segments: list[OverlapSegment],
    ct_nifti_path: str | Path,
    *,
    dtype: np.dtype,
) -> None:
    """Compatibility writer for an empty overlap directly on a CT grid."""

    ct_shape, ct_affine = _load_ct_grid(ct_nifti_path)
    labelmap = np.zeros(ct_shape, dtype=dtype)
    seg_header = _build_output_header(
        source_header=base_header,
        ct_affine_ras=ct_affine,
        output_shape=labelmap.shape,
        ct_shape=ct_shape,
    )
    _write_overlap_seg_nrrd_with_header(
        output_seg_path,
        labelmap,
        seg_header,
        _dedupe_segment_names(segments),
    )


def _required_votes_for_component(max_overlap_value: int) -> int:
    if max_overlap_value < 1:
        raise ValueError(f"Invalid component maximum overlap: {max_overlap_value}")
    if max_overlap_value >= 3:
        return 2
    return max_overlap_value


def _build_uncapped_overlap(
    seg_paths: Iterable[str | Path],
    *,
    connectivity: int = 26,
) -> tuple[dict, np.ndarray, list[OverlapSegment]]:
    """Build raw overlap regions without materializing recovery-only cap data."""

    seg_paths = [Path(path) for path in seg_paths]
    if not seg_paths:
        raise ValueError("No segmentation paths provided.")

    base_header: dict | None = None
    expected_shape: tuple[int, int, int] | None = None
    empty_reference_candidates: list[tuple[tuple[int, int, int], dict, Path]] = []
    file_labelmaps: list[np.ndarray] = []
    file_name_maps: list[dict[int, str]] = []
    file_annotator_names: list[str] = []
    score_map: np.ndarray | None = None

    for seg_path in seg_paths:
        labelmap, name_map, seg_header = _load_seg_nrrd(seg_path)
        if base_header is None:
            base_header = seg_header
        mask = labelmap > 0
        has_nonzero = bool(mask.any())
        if not has_nonzero:
            empty_reference_candidates.append(
                (
                    _reference_image_shape_from_header(seg_header)
                    or tuple(int(size) for size in labelmap.shape),
                    seg_header,
                    seg_path,
                )
            )
            continue

        if expected_shape is None:
            expected_shape = labelmap.shape
            score_map = np.zeros(expected_shape, dtype=np.uint16)
        elif labelmap.shape != expected_shape:
            raise ValueError(
                f"Segments in {seg_path} shape {labelmap.shape} does not match expected {expected_shape}."
            )

        if not file_labelmaps:
            base_header = seg_header

        file_labelmaps.append(labelmap)
        file_name_maps.append(name_map)
        file_annotator_names.append(_extract_annotator_name(seg_path))
        if score_map is None:
            score_map = np.zeros(labelmap.shape, dtype=np.uint16)
        score_map += mask

    if expected_shape is None:
        if not empty_reference_candidates:
            raise ValueError("Failed to determine segmentation shape.")
        non_placeholder_candidates = [
            candidate
            for candidate in empty_reference_candidates
            if candidate[0] != (1, 1, 1)
        ]
        selected_candidates = non_placeholder_candidates or empty_reference_candidates
        candidate_shapes = {candidate[0] for candidate in selected_candidates}
        if len(candidate_shapes) > 1:
            details = ", ".join(
                f"{path}: {shape}" for shape, _, path in selected_candidates
            )
            raise ValueError(
                f"Empty segmentations have conflicting reference shapes: {details}."
            )
        empty_reference_shape, empty_reference_header, _ = selected_candidates[0]
        labelmap = np.zeros(empty_reference_shape, dtype=np.uint16)
        segments = [
            OverlapSegment(
                label_value=1,
                name="empty",
                overlap_count=0,
                color=(0.2, 0.7, 0.2),
                extent="0 -1 0 -1 0 -1",
            )
        ]
        return empty_reference_header, labelmap, segments

    if score_map is None:
        raise ValueError("Failed to build overlap score map.")
    if base_header is None:
        raise ValueError("Failed to determine segmentation header.")

    score_map_max = int(score_map.max())
    if score_map_max == 0:
        labelmap = np.zeros(expected_shape, dtype=np.uint16)
        segments = [
            OverlapSegment(
                label_value=1,
                name="empty",
                overlap_count=0,
                color=(0.2, 0.7, 0.2),
                extent="0 -1 0 -1 0 -1",
            )
        ]
        return base_header, labelmap, segments

    cc_labels, num_cc = _label_binary_connected_components(
        score_map > 0, connectivity=connectivity
    )
    if num_cc == 0:
        raise ValueError("No connected components found in score map.")

    cc_slices = ndi.find_objects(cc_labels)
    cc_index = np.arange(1, num_cc + 1, dtype=np.int32)
    cc_max = ndi.maximum(score_map, labels=cc_labels, index=cc_index)
    cc_max = np.asarray(cc_max, dtype=score_map.dtype)

    required_votes = np.zeros(num_cc + 1, dtype=score_map.dtype)
    if cc_max.size:
        # Connected components come from score_map > 0, so every maximum is
        # valid. Vectorize the historical 1 -> 1, 2 -> 2, >=3 -> 2 rule.
        required_votes[1:] = np.where(
            cc_max >= 3,
            np.asarray(2, dtype=score_map.dtype),
            cc_max,
        )

    keep_mask = (cc_labels > 0) & (score_map >= required_votes[cc_labels])
    max_overlap_value = int(cc_max.max()) if cc_max.size else score_map_max
    label_dtype = np.uint32 if num_cc > np.iinfo(np.uint16).max else np.uint16
    labelmap = np.zeros(expected_shape, dtype=label_dtype)
    labelmap[keep_mask] = cc_labels[keep_mask]
    segments: list[OverlapSegment] = []

    for cc_id, slc in enumerate(cc_slices, start=1):
        if slc is None:
            continue
        segment_mask = keep_mask[slc] & (cc_labels[slc] == cc_id)
        if not np.any(segment_mask):
            continue

        cc_max_value = int(cc_max[cc_id - 1])
        name, annotators = _resolve_component_provenance(
            segment_mask,
            file_labelmaps,
            file_name_maps,
            file_annotator_names,
            slc,
        )
        annotator_suffix = ",".join(annotators) if annotators else "NA"
        if cc_max_value == 1:
            segment_name = f"overlap1({annotator_suffix})_{name}"
        else:
            segment_name = f"overlap{cc_max_value}({annotator_suffix})_{name}"

        segments.append(
            OverlapSegment(
                label_value=cc_id,
                name=segment_name,
                overlap_count=cc_max_value,
                color=_color_for_overlap(cc_max_value, max_overlap_value),
                extent=_extent_from_region_mask(segment_mask, slc),
            )
        )

    if not segments:
        raise ValueError("No segments produced from overlap logic.")
    return base_header, labelmap, segments


def build_overlap_segmentation_stages(
    seg_paths: Iterable[str | Path],
    *,
    connectivity: int = 26,
) -> OverlapBuildStages:
    """Build raw and legacy-capped overlap stages used by recovery tooling.

    Normal generation deliberately uses `_build_uncapped_overlap()` instead;
    only recovery needs the additional legacy volume-only capped labelmap.
    """

    base_header, uncapped_labelmap, uncapped_segments = _build_uncapped_overlap(
        seg_paths, connectivity=connectivity
    )
    capped_labelmap, capped_segments = _cap_overlap_segments_by_volume(
        uncapped_labelmap, uncapped_segments
    )
    return OverlapBuildStages(
        base_header=base_header,
        uncapped_labelmap=uncapped_labelmap,
        uncapped_segments=uncapped_segments,
        capped_labelmap=capped_labelmap,
        capped_segments=capped_segments,
    )


def build_overlap_segmentation(
    seg_paths: Iterable[str | Path],
    output_seg_path: str | Path,
    *,
    connectivity: int = 26,
    filter_min_major_axis_mm: float = DEFAULT_FILTER_MIN_MAJOR_AXIS_MM,
    filter_min_minor_axis_mm: float = DEFAULT_FILTER_MIN_MINOR_AXIS_MM,
    filter_minor_axis_volume_override_mm3: float = DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    filter_connectivity: int = DEFAULT_FILTER_CONNECTIVITY,
    debug_component_measurements: bool = False,
    ct_nifti_path: str | Path | None = None,
) -> None:
    """Generate a filtered, consensus-capped overlap segmentation NRRD.

    Inputs are decoded once, voting is performed uncapped, filtering precedes
    consensus-prioritized capping, and optional CT placement happens in memory.
    The complete labelmap and Slicer header are written only once at the end.
    """

    output_seg_path = Path(output_seg_path)
    seg_paths = list(seg_paths)
    base_header, uncapped_labelmap, uncapped_segments = _build_uncapped_overlap(
        seg_paths, connectivity=connectivity
    )

    if np.any(uncapped_labelmap > 0):
        labelmap, segments = filter_overlap_components_for_output(
            uncapped_labelmap,
            base_header,
            uncapped_segments,
            min_major_axis_mm=filter_min_major_axis_mm,
            min_minor_axis_mm=filter_min_minor_axis_mm,
            minor_axis_volume_override_mm3=filter_minor_axis_volume_override_mm3,
            connectivity=filter_connectivity,
            preserve_removed_components=True,
            suffix_small_lesions=True,
            debug_component_measurements=debug_component_measurements,
        )
    else:
        labelmap, segments = uncapped_labelmap, uncapped_segments
    labelmap, segments = _cap_filtered_overlap_segments(
        labelmap,
        segments,
        full_consensus_overlap_count=len(seg_paths),
    )
    segments = _dedupe_segment_names(segments)

    if ct_nifti_path is None:
        output_header = _build_overlap_seg_nrrd_header(
            _build_labelmap_header(base_header, labelmap.shape), segments
        )
    else:
        ct_shape, ct_affine = _load_ct_grid(ct_nifti_path)
        if np.any(labelmap > 0):
            source_header = _build_overlap_seg_nrrd_header(
                _build_labelmap_header(base_header, labelmap.shape), segments
            )
            labelmap, output_header = _align_segmentation_to_ct_grid(
                labelmap,
                source_header,
                ct_shape,
                ct_affine,
                label=str(output_seg_path),
            )
        else:
            # Empty placeholder geometry is not meaningful. Preserve the old
            # direct behavior by constructing a CT-sized empty labelmap.
            labelmap = np.zeros(ct_shape, dtype=labelmap.dtype)
            output_header = _build_overlap_seg_nrrd_header(
                _build_output_header(
                    source_header=base_header,
                    ct_affine_ras=ct_affine,
                    output_shape=labelmap.shape,
                    ct_shape=ct_shape,
                ),
                segments,
            )

    _write_prepared_overlap_seg_nrrd(
        output_seg_path,
        labelmap,
        output_header,
    )


__all__ = [
    "_resolve_mask_name",
    "_resolve_overlap_annotators",
    "_resolve_component_provenance",
    "_extent_from_region_mask",
    "_color_for_overlap",
    "_dedupe_segment_names",
    "_cap_overlap_segments_by_volume",
    "_cap_filtered_overlap_segments",
    "_write_empty_overlap_seg_nrrd_on_ct_grid",
    "_required_votes_for_component",
    "_build_uncapped_overlap",
    "build_overlap_segmentation_stages",
    "build_overlap_segmentation",
]
