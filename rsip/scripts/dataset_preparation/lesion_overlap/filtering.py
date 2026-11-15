"""Physical component measurement and lesion-size filtering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from rsip.src.utils.volumes.lesion_filtering import (
    keep_lesion_component,
    measure_lesion_component,
)

from .dependencies import cc_label, find_objects, nrrd
from .definitions import (
    _SEGMENT_KEY_PATTERN,
    DEFAULT_FILTER_CONNECTIVITY,
    DEFAULT_FILTER_MIN_MAJOR_AXIS_MM,
    DEFAULT_FILTER_MIN_MINOR_AXIS_MM,
    DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    FILTERED_COMPONENT_SEGMENT_NAME,
    SMALL_LESION_NAME_SUFFIX,
    SMALL_LESION_SUFFIX_MAX_MAJOR_AXIS_MM,
    SMALL_LESION_SUFFIX_MIN_MAJOR_AXIS_MM,
    ComponentMeasurement,
    FileFilterStats,
    OverlapSegment,
    SegmentFilterStats,
    _SegmentRef,
)
from .slicer_nrrd import (
    _coerce_space_directions,
    _coerce_vector3,
    _get_spatial_axes,
    _is_none_space_dir,
    _normalize_list_axis,
    _parse_segment_metadata,
    _write_nrrd_with_permissions,
)


@dataclass(frozen=True)
class _ComponentDecision:
    """One connected component, measured in global image coordinates."""

    component_label: int
    local_slice: tuple[slice, slice, slice]
    global_slice: tuple[slice, slice, slice]
    measurement: ComponentMeasurement
    keep: bool


def _build_connectivity_structure(connectivity: int) -> np.ndarray:
    if connectivity == 6:
        structure = np.zeros((3, 3, 3), dtype=bool)
        structure[1, 1, :] = True
        structure[1, :, 1] = True
        structure[:, 1, 1] = True
        return structure
    if connectivity == 18:
        structure = np.zeros((3, 3, 3), dtype=bool)
        structure[1, 1, :] = True
        structure[1, :, 1] = True
        structure[:, 1, 1] = True
        structure[0, 0, 1] = True
        structure[0, 1, 0] = True
        structure[0, 1, 2] = True
        structure[0, 2, 1] = True
        structure[2, 0, 1] = True
        structure[2, 1, 0] = True
        structure[2, 1, 2] = True
        structure[2, 2, 1] = True
        structure[1, 0, 0] = True
        structure[1, 0, 2] = True
        structure[1, 2, 0] = True
        structure[1, 2, 2] = True
        return structure
    if connectivity == 26:
        return np.ones((3, 3, 3), dtype=bool)
    raise ValueError("Connectivity must be one of 6, 18, or 26.")


def _label_binary_connected_components(
    mask: np.ndarray, *, connectivity: int
) -> tuple[np.ndarray, int]:
    labeled, num_components = cc_label(
        mask.astype(bool), structure=_build_connectivity_structure(connectivity)
    )
    return labeled, num_components


def _slice_from_mask(mask: np.ndarray) -> tuple[slice, slice, slice] | None:
    coords = np.where(mask)
    if coords[0].size == 0:
        return None
    return tuple(
        slice(int(axis_coords.min()), int(axis_coords.max()) + 1)
        for axis_coords in coords
    )


def measure_labelmap_mask(
    mask: np.ndarray, spatial_step_matrix: np.ndarray
) -> ComponentMeasurement:
    """Measure a binary component using voxel-grid physical geometry."""

    component_slice = _slice_from_mask(np.asarray(mask).astype(bool, copy=False))
    if component_slice is None:
        return ComponentMeasurement(0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0))

    axis_spacings_mm = np.linalg.norm(spatial_step_matrix, axis=0)
    voxel_volume_mm3 = abs(float(np.linalg.det(spatial_step_matrix)))
    return _measure_component(
        component_slice,
        voxel_count=int(np.count_nonzero(mask)),
        axis_spacings_mm=axis_spacings_mm,
        voxel_volume_mm3=voxel_volume_mm3,
    )


def append_small_lesion_suffix(name: str, measurement: ComponentMeasurement) -> str:
    """Add the review suffix once when a lesion's major axis is 3-5 mm."""

    if SMALL_LESION_NAME_SUFFIX in name:
        return name
    if (
        float(SMALL_LESION_SUFFIX_MIN_MAJOR_AXIS_MM)
        <= measurement.major_axis_mm
        < float(SMALL_LESION_SUFFIX_MAX_MAJOR_AXIS_MM)
    ):
        return f"{name} {SMALL_LESION_NAME_SUFFIX}"
    return name


def _next_overlap_label_value(segments: Sequence[OverlapSegment]) -> int:
    return max((int(segment.label_value) for segment in segments), default=0) + 1


# TODO - remove api functions after verifying with radiologist and fix in a separate branch
def filter_overlap_components_for_output(
    labelmap: np.ndarray,
    base_header: dict,
    segments: list[OverlapSegment],
    *,
    min_major_axis_mm: float = DEFAULT_FILTER_MIN_MAJOR_AXIS_MM,
    min_minor_axis_mm: float = DEFAULT_FILTER_MIN_MINOR_AXIS_MM,
    minor_axis_volume_override_mm3: float = DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    connectivity: int = DEFAULT_FILTER_CONNECTIVITY,
    preserve_removed_components: bool = True,
    suffix_small_lesions: bool = True,
    debug_component_measurements: bool = False,
) -> tuple[np.ndarray, list[OverlapSegment]]:
    """Filter overlap components for output using physical-size thresholds.

    A component is retained when its major axis is at least
    ``min_major_axis_mm`` and either its minor axis is at least
    ``min_minor_axis_mm`` or its volume exceeds
    ``minor_axis_volume_override_mm3``. Rejected components are omitted when
    ``preserve_removed_components`` is false; otherwise each is emitted as a
    separate ``not a nodule (filtered <3mm)`` review segment. Retained
    components remain grouped under their input overlap segment and can receive
    the small-lesion suffix.
    """
    labelmap = np.asarray(labelmap)
    output_labelmap = np.zeros(labelmap.shape, dtype=labelmap.dtype)
    output_segments: list[OverlapSegment] = []
    structure = _build_connectivity_structure(connectivity)
    spatial_step_matrix = _build_spatial_step_matrix(base_header, labelmap.ndim)
    axis_spacings_mm = np.linalg.norm(spatial_step_matrix, axis=0)
    voxel_volume_mm3 = abs(float(np.linalg.det(spatial_step_matrix)))
    next_label_value = 1

    for segment in segments:
        segment_mask = labelmap == segment.label_value
        segment_slice = _slice_from_mask(segment_mask)
        if segment_slice is None:
            continue

        labeled, decisions = _analyze_connected_components(
            segment_mask[segment_slice],
            offset_slices=segment_slice,
            structure=structure,
            axis_spacings_mm=axis_spacings_mm,
            voxel_volume_mm3=voxel_volume_mm3,
            min_major_axis_mm=min_major_axis_mm,
            min_minor_axis_mm=min_minor_axis_mm,
            minor_axis_volume_override_mm3=minor_axis_volume_override_mm3,
        )
        kept_decisions: list[_ComponentDecision] = []

        for decision in decisions:
            if debug_component_measurements:
                _print_component_measurement_debug(
                    segment_key=segment.name,
                    component_label=decision.component_label,
                    component_slice=decision.global_slice,
                    measurement=decision.measurement,
                    keep_component=decision.keep,
                    min_major_axis_mm=min_major_axis_mm,
                    min_minor_axis_mm=min_minor_axis_mm,
                    minor_axis_volume_override_mm3=minor_axis_volume_override_mm3,
                    spatial_step_matrix=spatial_step_matrix,
                )
            if decision.keep:
                kept_decisions.append(decision)
                continue

            if not preserve_removed_components:
                continue

            _write_component_label(
                output_labelmap,
                labeled,
                decision,
                next_label_value,
            )
            output_segments.append(
                OverlapSegment(
                    label_value=next_label_value,
                    name=FILTERED_COMPONENT_SEGMENT_NAME,
                    overlap_count=0,
                    color=(0.8, 0.45, 0.2),
                    extent=_extent_string_from_slice(decision.global_slice),
                )
            )
            next_label_value += 1

        if not kept_decisions:
            continue

        kept_extent: tuple[slice, slice, slice] | None = None
        kept_voxel_count = 0
        for decision in kept_decisions:
            _write_component_label(
                output_labelmap,
                labeled,
                decision,
                next_label_value,
            )
            kept_extent = _merge_extent_slices(kept_extent, decision.global_slice)
            kept_voxel_count += decision.measurement.voxel_count
        if kept_extent is None:
            continue
        kept_measurement = _measure_component(
            kept_extent,
            voxel_count=kept_voxel_count,
            axis_spacings_mm=axis_spacings_mm,
            voxel_volume_mm3=voxel_volume_mm3,
        )
        segment_name = (
            append_small_lesion_suffix(segment.name, kept_measurement)
            if suffix_small_lesions
            else segment.name
        )
        output_segments.append(
            OverlapSegment(
                label_value=next_label_value,
                name=segment_name,
                overlap_count=segment.overlap_count,
                color=segment.color,
                extent=_extent_string_from_slice(kept_extent),
            )
        )
        next_label_value += 1

    if not output_segments:
        return output_labelmap, []

    return output_labelmap, output_segments


def _build_spatial_step_matrix(header: dict, ndim: int) -> np.ndarray:
    spatial_axes = _get_spatial_axes(header, ndim)
    directions = _coerce_space_directions(header.get("space directions"))
    if not isinstance(directions, list) or len(directions) < max(spatial_axes) + 1:
        raise ValueError(
            "Segmentation header is missing valid 'space directions'; cannot compute mm thresholds."
        )

    columns: list[np.ndarray] = []
    for axis in spatial_axes:
        direction = directions[axis]
        if _is_none_space_dir(direction):
            raise ValueError(
                "Segmentation header has a non-spatial direction where a spatial axis was expected."
            )
        vector = _coerce_vector3(direction)
        if vector is None:
            raise ValueError(
                "Segmentation header contains an invalid spatial direction vector."
            )
        columns.append(np.asarray(vector, dtype=np.float64))

    matrix = np.column_stack(columns)
    if matrix.shape != (3, 3):
        raise ValueError("Segmentation header does not describe three spatial axes.")

    voxel_volume_mm3 = abs(float(np.linalg.det(matrix)))
    if voxel_volume_mm3 <= 0.0:
        raise ValueError(
            "Segmentation voxel geometry is singular; cannot compute component sizes in mm."
        )
    return matrix


def _parse_segment_extent(extent_value: object) -> tuple[slice, slice, slice] | None:
    raw = str(extent_value).strip() if extent_value is not None else ""
    if not raw:
        return None

    parts = raw.split()
    if len(parts) != 6:
        return None

    try:
        xmin, xmax, ymin, ymax, zmin, zmax = (int(part) for part in parts)
    except ValueError:
        return None

    if xmax < xmin or ymax < ymin or zmax < zmin:
        return (slice(0, 0), slice(0, 0), slice(0, 0))
    return (slice(xmin, xmax + 1), slice(ymin, ymax + 1), slice(zmin, zmax + 1))


def _non_zero_labels(data: np.ndarray) -> list[int]:
    return [int(value) for value in np.unique(data) if int(value) != 0]


def _collect_segment_refs(
    header: dict, normalized_data: np.ndarray
) -> list[_SegmentRef]:
    segments_meta = _parse_segment_metadata(header)
    if segments_meta:
        return [
            _SegmentRef(
                segment_key=f"Segment{meta.segment_index}",
                label_value=int(meta.label_value),
                layer=int(meta.layer),
                segment_index=int(meta.segment_index),
                segment_extent=_parse_segment_extent(
                    header.get(f"Segment{meta.segment_index}_Extent")
                ),
            )
            for meta in segments_meta
        ]

    if normalized_data.ndim == 3:
        return [
            _SegmentRef(
                segment_key=f"Label{label_value}",
                label_value=label_value,
                layer=0,
                segment_index=None,
                segment_extent=None,
            )
            for label_value in _non_zero_labels(normalized_data)
        ]

    if normalized_data.ndim == 4:
        refs: list[_SegmentRef] = []
        for layer in range(normalized_data.shape[-1]):
            for label_value in _non_zero_labels(normalized_data[..., layer]):
                refs.append(
                    _SegmentRef(
                        segment_key=f"Layer{layer}_Label{label_value}",
                        label_value=label_value,
                        layer=layer,
                        segment_index=None,
                        segment_extent=None,
                    )
                )
        return refs

    raise ValueError(f"Unsupported seg.nrrd data shape {normalized_data.shape}.")


def _get_layer_view(normalized_data: np.ndarray, layer: int) -> np.ndarray:
    if normalized_data.ndim == 3:
        if layer not in (0, -1):
            raise ValueError(
                f"Segment layer {layer} is invalid for 3D seg.nrrd data shape {normalized_data.shape}."
            )
        return normalized_data

    if normalized_data.ndim != 4:
        raise ValueError(f"Unsupported seg.nrrd data shape {normalized_data.shape}.")

    if layer < 0 or layer >= normalized_data.shape[-1]:
        raise ValueError(
            f"Segment layer {layer} is out of bounds for data shape {normalized_data.shape}."
        )
    return normalized_data[..., layer]


def _crop_slices_for_segment(
    segment_ref: _SegmentRef,
    layer_shape: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    if segment_ref.segment_extent is None:
        return tuple(slice(0, int(size)) for size in layer_shape)
    return tuple(
        slice(
            max(0, min(axis_slice.start or 0, int(size))),
            max(0, min(axis_slice.stop or 0, int(size))),
        )
        for axis_slice, size in zip(segment_ref.segment_extent, layer_shape)
    )


def _offset_component_slice(
    component_slice: tuple[slice, slice, slice],
    offset_slices: tuple[slice, slice, slice],
) -> tuple[slice, slice, slice]:
    return tuple(
        slice(
            int((component_axis.start or 0) + (offset_axis.start or 0)),
            int((component_axis.stop or 0) + (offset_axis.start or 0)),
        )
        for component_axis, offset_axis in zip(component_slice, offset_slices)
    )


def _compute_axis_aligned_lengths_mm(
    component_slice: tuple[slice, slice, slice],
    axis_spacings_mm: np.ndarray,
) -> np.ndarray:
    lengths_vox = np.asarray(
        [
            (axis_slice.stop or 0) - (axis_slice.start or 0)
            for axis_slice in component_slice
        ],
        dtype=np.float64,
    )
    return lengths_vox * axis_spacings_mm


def _measure_component(
    component_slice: tuple[slice, slice, slice],
    *,
    voxel_count: int,
    axis_spacings_mm: np.ndarray,
    voxel_volume_mm3: float,
) -> ComponentMeasurement:
    if voxel_count <= 0:
        return ComponentMeasurement(0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0))

    axis_lengths_mm = _compute_axis_aligned_lengths_mm(
        component_slice, axis_spacings_mm
    )
    measurement = measure_lesion_component(
        label_id=0,
        voxel_count=voxel_count,
        axis_lengths_mm=axis_lengths_mm,
        voxel_volume_mm3=voxel_volume_mm3,
    )
    return ComponentMeasurement(
        voxel_count=measurement.voxel_count,
        volume_mm3=measurement.volume_mm3,
        major_axis_mm=measurement.major_axis_mm,
        minor_axis_mm=measurement.minor_axis_mm,
        axis_lengths_mm=tuple(float(length) for length in axis_lengths_mm),
    )


def _analyze_connected_components(
    mask: np.ndarray,
    *,
    offset_slices: tuple[slice, slice, slice],
    structure: np.ndarray,
    axis_spacings_mm: np.ndarray,
    voxel_volume_mm3: float,
    min_major_axis_mm: float,
    min_minor_axis_mm: float,
    minor_axis_volume_override_mm3: float,
) -> tuple[np.ndarray, list[_ComponentDecision]]:
    """Label and measure a cropped mask while reporting global coordinates."""

    labeled, component_count = cc_label(mask, structure=structure)
    component_slices = find_objects(labeled)
    label_counts = np.bincount(labeled.ravel(), minlength=component_count + 1)
    decisions: list[_ComponentDecision] = []
    for component_label, local_slice in enumerate(component_slices, start=1):
        if local_slice is None:
            continue
        global_slice = _offset_component_slice(local_slice, offset_slices)
        measurement = _measure_component(
            global_slice,
            voxel_count=int(label_counts[component_label]),
            axis_spacings_mm=axis_spacings_mm,
            voxel_volume_mm3=voxel_volume_mm3,
        )
        decisions.append(
            _ComponentDecision(
                component_label=component_label,
                local_slice=local_slice,
                global_slice=global_slice,
                measurement=measurement,
                keep=_should_keep_component(
                    measurement,
                    min_major_axis_mm=min_major_axis_mm,
                    min_minor_axis_mm=min_minor_axis_mm,
                    minor_axis_volume_override_mm3=minor_axis_volume_override_mm3,
                ),
            )
        )
    return labeled, decisions


def _write_component_label(
    output_labelmap: np.ndarray,
    labeled_crop: np.ndarray,
    decision: _ComponentDecision,
    output_label: int,
) -> None:
    """Write one cropped component without allocating a full-volume mask."""

    destination = output_labelmap[decision.global_slice]
    component_mask = labeled_crop[decision.local_slice] == decision.component_label
    destination[component_mask] = output_label


def _should_keep_component(
    component: ComponentMeasurement,
    *,
    min_major_axis_mm: float,
    min_minor_axis_mm: float,
    minor_axis_volume_override_mm3: float,
) -> bool:
    return keep_lesion_component(  # ComponentMeasurement exposes the same fields.
        component,
        min_major_axis_mm=min_major_axis_mm,
        min_minor_axis_mm=min_minor_axis_mm,
        minor_axis_volume_override_mm3=minor_axis_volume_override_mm3,
    )


def _print_component_measurement_debug(
    *,
    segment_key: str,
    component_label: int,
    component_slice: tuple[slice, slice, slice],
    measurement: ComponentMeasurement,
    keep_component: bool,
    min_major_axis_mm: float,
    min_minor_axis_mm: float,
    minor_axis_volume_override_mm3: float,
    spatial_step_matrix: np.ndarray,
) -> None:
    bbox_shape = tuple(
        int((axis_slice.stop or 0) - (axis_slice.start or 0))
        for axis_slice in component_slice
    )
    slice_bounds = tuple(
        (int(axis_slice.start or 0), int(axis_slice.stop or 0))
        for axis_slice in component_slice
    )
    axis_lengths = ", ".join(
        f"{axis_length:.3f}" for axis_length in measurement.axis_lengths_mm
    )
    print(
        "Component debug | segment={segment} component={component} decision={decision} voxels={voxels} "
        "bbox_shape={bbox_shape} slice={slice_bounds} volume_mm3={volume:.3f} "
        "axis_lengths_mm=({axis_lengths}) thresholds=(major>={min_major:.3f}, minor>={min_minor:.3f}, volume>{min_volume:.3f}) "
        "space_step_matrix={matrix}".format(
            segment=segment_key,
            component=component_label,
            decision="keep" if keep_component else "remove",
            voxels=measurement.voxel_count,
            bbox_shape=bbox_shape,
            slice_bounds=slice_bounds,
            volume=measurement.volume_mm3,
            axis_lengths=axis_lengths,
            min_major=float(min_major_axis_mm),
            min_minor=float(min_minor_axis_mm),
            min_volume=float(minor_axis_volume_override_mm3),
            matrix=np.array2string(
                spatial_step_matrix, precision=3, suppress_small=True
            ),
        )
    )


def _merge_extent_slices(
    current: tuple[slice, slice, slice] | None,
    candidate: tuple[slice, slice, slice],
) -> tuple[slice, slice, slice]:
    if current is None:
        return candidate
    return tuple(
        slice(
            min(int(current_axis.start or 0), int(candidate_axis.start or 0)),
            max(int(current_axis.stop or 0), int(candidate_axis.stop or 0)),
        )
        for current_axis, candidate_axis in zip(current, candidate)
    )


def _extent_string_from_slice(component_slice: tuple[slice, slice, slice]) -> str:
    return " ".join(
        str(value)
        for axis_slice in component_slice
        for value in (int(axis_slice.start or 0), int((axis_slice.stop or 0) - 1))
    )


def _filter_segments_in_place(
    normalized_data: np.ndarray,
    segment_refs: list[_SegmentRef],
    spatial_step_matrix: np.ndarray,
    *,
    min_major_axis_mm: float,
    min_minor_axis_mm: float,
    minor_axis_volume_override_mm3: float,
    debug_component_measurements: bool,
    connectivity: int,
) -> tuple[list[SegmentFilterStats], list[_SegmentRef], dict[int, str]]:
    structure = _build_connectivity_structure(connectivity)
    axis_spacings_mm = np.linalg.norm(spatial_step_matrix, axis=0)
    voxel_volume_mm3 = abs(float(np.linalg.det(spatial_step_matrix)))
    stats: list[SegmentFilterStats] = []
    kept_segment_refs: list[_SegmentRef] = []
    kept_segment_extents: dict[int, str] = {}

    for segment_ref in segment_refs:
        layer_view = _get_layer_view(normalized_data, segment_ref.layer)
        crop_slices = _crop_slices_for_segment(segment_ref, layer_view.shape)
        layer_crop = layer_view[crop_slices]
        segment_mask = layer_crop == segment_ref.label_value
        if not np.any(segment_mask):
            stats.append(SegmentFilterStats(segment_ref.segment_key, 0, 0))
            continue

        labeled, decisions = _analyze_connected_components(
            segment_mask,
            offset_slices=crop_slices,
            structure=structure,
            axis_spacings_mm=axis_spacings_mm,
            voxel_volume_mm3=voxel_volume_mm3,
            min_major_axis_mm=min_major_axis_mm,
            min_minor_axis_mm=min_minor_axis_mm,
            minor_axis_volume_override_mm3=minor_axis_volume_override_mm3,
        )
        keep_labels = np.zeros(int(labeled.max()) + 1, dtype=bool)
        kept_components = 0
        removed_components = 0
        kept_extent_slice: tuple[slice, slice, slice] | None = None

        for decision in decisions:
            if debug_component_measurements:
                _print_component_measurement_debug(
                    segment_key=segment_ref.segment_key,
                    component_label=decision.component_label,
                    component_slice=decision.global_slice,
                    measurement=decision.measurement,
                    keep_component=decision.keep,
                    min_major_axis_mm=min_major_axis_mm,
                    min_minor_axis_mm=min_minor_axis_mm,
                    minor_axis_volume_override_mm3=minor_axis_volume_override_mm3,
                    spatial_step_matrix=spatial_step_matrix,
                )

            if decision.keep:
                keep_labels[decision.component_label] = True
                kept_components += 1
                kept_extent_slice = _merge_extent_slices(
                    kept_extent_slice, decision.global_slice
                )
            else:
                removed_components += 1

        if removed_components > 0:
            remove_mask = (labeled != 0) & (~keep_labels[labeled])
            layer_crop[remove_mask] = 0

        stats.append(
            SegmentFilterStats(
                segment_ref.segment_key, kept_components, removed_components
            )
        )

        if kept_components > 0:
            kept_segment_refs.append(segment_ref)
            if segment_ref.segment_index is not None and kept_extent_slice is not None:
                kept_segment_extents[segment_ref.segment_index] = (
                    _extent_string_from_slice(kept_extent_slice)
                )

    return stats, kept_segment_refs, kept_segment_extents


def _compact_empty_layers(
    normalized_data: np.ndarray,
    kept_segment_refs: list[_SegmentRef],
) -> tuple[np.ndarray, list[_SegmentRef]]:
    used_layers = sorted({segment_ref.layer for segment_ref in kept_segment_refs})
    if not used_layers:
        empty_shape = normalized_data.shape[:3] + (1,)
        return np.zeros(empty_shape, dtype=normalized_data.dtype), []

    layer_map = {
        old_layer: new_layer for new_layer, old_layer in enumerate(used_layers)
    }
    compacted_data = normalized_data[..., used_layers]
    remapped_refs = [
        _SegmentRef(
            segment_key=segment_ref.segment_key,
            label_value=segment_ref.label_value,
            layer=layer_map[segment_ref.layer],
            segment_index=segment_ref.segment_index,
            segment_extent=segment_ref.segment_extent,
        )
        for segment_ref in kept_segment_refs
    ]
    return compacted_data, remapped_refs


def _group_segment_metadata(source_header: dict) -> dict[int, dict[str, object]]:
    grouped: dict[int, dict[str, object]] = {}
    for key, value in source_header.items():
        if not isinstance(key, str):
            continue
        match = _SEGMENT_KEY_PATTERN.match(key)
        if match is None:
            continue
        segment_index = int(match.group(1))
        suffix = match.group(2)
        grouped.setdefault(segment_index, {})[suffix] = value
    return grouped


def _rebuild_header_with_kept_segments(
    source_header: dict,
    kept_segment_refs: list[_SegmentRef],
    kept_segment_extents: dict[int, str],
) -> dict:
    segment_metadata = _group_segment_metadata(source_header)
    output_header = {
        key: value
        for key, value in source_header.items()
        if not (isinstance(key, str) and _SEGMENT_KEY_PATTERN.match(key))
    }

    for new_index, segment_ref in enumerate(kept_segment_refs):
        if segment_ref.segment_index is None:
            continue

        fields = segment_metadata.get(segment_ref.segment_index, {})
        for suffix, value in fields.items():
            output_key = f"Segment{new_index}_{suffix}"
            if suffix == "Layer":
                output_header[output_key] = int(segment_ref.layer)
            elif suffix == "LabelValue":
                output_header[output_key] = int(segment_ref.label_value)
            elif suffix == "Extent":
                output_header[output_key] = kept_segment_extents.get(
                    segment_ref.segment_index, value
                )
            else:
                output_header[output_key] = value

    return output_header


def _get_list_axis_from_header(header: dict, ndim: int) -> int | None:
    spatial_axes = _get_spatial_axes(header, ndim)
    list_axes = [axis for axis in range(ndim) if axis not in spatial_axes]
    if not list_axes:
        return None
    return list_axes[0]


def _restore_original_axis_order(
    data: np.ndarray, header: dict, original_ndim: int
) -> np.ndarray:
    list_axis = _get_list_axis_from_header(header, original_ndim)
    if list_axis is None or list_axis == data.ndim - 1:
        return data
    return np.moveaxis(data, -1, list_axis)


def _remove_empty_segments_from_output(
    normalized_data: np.ndarray,
    source_header: dict,
    kept_segment_refs: list[_SegmentRef],
    kept_segment_extents: dict[int, str],
) -> tuple[np.ndarray, dict]:
    if normalized_data.ndim == 4:
        normalized_data, kept_segment_refs = _compact_empty_layers(
            normalized_data, kept_segment_refs
        )

    if any(segment_ref.segment_index is not None for segment_ref in kept_segment_refs):
        output_header = _rebuild_header_with_kept_segments(
            source_header,
            kept_segment_refs,
            kept_segment_extents,
        )
    else:
        output_header = dict(source_header)

    return normalized_data, output_header


def filter_seg_nrrd_components(
    seg_nrrd_path: str | Path,
    output_path: str | Path | None = None,
    *,
    min_major_axis_mm: float = DEFAULT_FILTER_MIN_MAJOR_AXIS_MM,
    min_minor_axis_mm: float = DEFAULT_FILTER_MIN_MINOR_AXIS_MM,
    minor_axis_volume_override_mm3: float = DEFAULT_FILTER_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    debug_component_measurements: bool = False,
    connectivity: int = DEFAULT_FILTER_CONNECTIVITY,
) -> FileFilterStats:
    """Filter undersized components in a Slicer segmentation NRRD.

    A component is retained when its major axis is at least
    ``min_major_axis_mm`` and either its minor axis is at least
    ``min_minor_axis_mm`` or its volume exceeds
    ``minor_axis_volume_override_mm3``. Rejected component voxels are set to
    zero; segments and layers left empty by removal, along with their metadata,
    are removed from the output. The returned statistics report component
    counts kept and removed for the file.
    """

    seg_nrrd_path = Path(seg_nrrd_path)
    output_path = seg_nrrd_path if output_path is None else Path(output_path)

    data, header = nrrd.read(str(seg_nrrd_path))
    data = np.asarray(data)
    normalized_data = _normalize_list_axis(data, header)

    spatial_step_matrix = _build_spatial_step_matrix(header, data.ndim)
    segment_refs = _collect_segment_refs(header, normalized_data)
    segment_stats, kept_segment_refs, kept_segment_extents = _filter_segments_in_place(
        normalized_data,
        segment_refs,
        spatial_step_matrix,
        min_major_axis_mm=min_major_axis_mm,
        min_minor_axis_mm=min_minor_axis_mm,
        minor_axis_volume_override_mm3=minor_axis_volume_override_mm3,
        debug_component_measurements=debug_component_measurements,
        connectivity=connectivity,
    )

    file_stats = FileFilterStats(
        segment_count=len(segment_stats),
        kept_components=sum(item.kept_components for item in segment_stats),
        removed_components=sum(item.removed_components for item in segment_stats),
    )

    if (
        not file_stats.modified
        and len(kept_segment_refs) == len(segment_refs)
        and output_path == seg_nrrd_path
    ):
        return file_stats

    normalized_data, output_header = _remove_empty_segments_from_output(
        normalized_data,
        header,
        kept_segment_refs,
        kept_segment_extents,
    )
    output_data = _restore_original_axis_order(normalized_data, header, data.ndim)
    output_header["sizes"] = list(output_data.shape)
    output_header["dimension"] = int(output_data.ndim)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_nrrd_with_permissions(output_path, output_data, output_header)
    return file_stats


__all__ = [
    "_build_connectivity_structure",
    "_label_binary_connected_components",
    "_slice_from_mask",
    "measure_labelmap_mask",
    "append_small_lesion_suffix",
    "_next_overlap_label_value",
    "filter_overlap_components_for_output",
    "_build_spatial_step_matrix",
    "_parse_segment_extent",
    "_non_zero_labels",
    "_collect_segment_refs",
    "_get_layer_view",
    "_crop_slices_for_segment",
    "_offset_component_slice",
    "_compute_axis_aligned_lengths_mm",
    "_measure_component",
    "_should_keep_component",
    "_print_component_measurement_debug",
    "_merge_extent_slices",
    "_extent_string_from_slice",
    "_filter_segments_in_place",
    "_compact_empty_layers",
    "_group_segment_metadata",
    "_rebuild_header_with_kept_segments",
    "_get_list_axis_from_header",
    "_restore_original_axis_order",
    "_remove_empty_segments_from_output",
    "filter_seg_nrrd_components",
]
