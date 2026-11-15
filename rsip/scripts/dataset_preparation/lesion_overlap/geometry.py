"""NRRD geometry normalization and CT-grid alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dependencies import nib, nrrd
from .definitions import (
    _CONVERSION_PARAMETER_INNER_SEPARATOR,
    _CONVERSION_PARAMETER_SEPARATOR,
    _GEOMETRY_SEPARATOR,
    _REFERENCE_IMAGE_GEOMETRY_DESCRIPTION,
    _REFERENCE_IMAGE_GEOMETRY_NAME,
)
from .slicer_nrrd import (
    _build_affine_from_nrrd_header,
    _coerce_space_directions,
    _coerce_str,
    _get_spatial_axes,
    _is_none_space_dir,
    _parse_segment_metadata,
    _write_nrrd_with_permissions,
)


def _default_output_path(seg_nrrd_path: Path) -> Path:
    name = seg_nrrd_path.name
    if name.lower().endswith(".seg.nrrd"):
        base = name[: -len(".seg.nrrd")]
        return seg_nrrd_path.with_name(f"{base}_ct_aligned.seg.nrrd")
    if name.lower().endswith(".nrrd"):
        base = name[: -len(".nrrd")]
        return seg_nrrd_path.with_name(f"{base}_ct_aligned.nrrd")
    return seg_nrrd_path.with_name(f"{name}_ct_aligned.seg.nrrd")


def _compute_crop_offset(
    seg_affine: np.ndarray, ct_affine: np.ndarray, *, label: str
) -> tuple[int, int, int]:
    if not np.allclose(seg_affine[:3, :3], ct_affine[:3, :3], atol=1e-5):
        raise ValueError(
            f"Segmentation {label} is not a simple CT crop: voxel spacing/orientation does not match the CT grid."
        )

    offset = np.linalg.solve(ct_affine[:3, :3], seg_affine[:3, 3] - ct_affine[:3, 3])
    rounded = np.rint(offset)
    if not np.allclose(offset, rounded, atol=1e-4):
        raise ValueError(
            f"Segmentation {label} is not aligned to integer CT voxel boundaries: offset={offset.tolist()}."
        )
    return tuple(int(value) for value in rounded)


def _pad_segmentation_to_ct_grid(
    data: np.ndarray,
    seg_header: dict,
    ct_shape: tuple[int, int, int],
    ct_affine: np.ndarray,
    *,
    label: str,
) -> np.ndarray:
    """Place a cropped segmentation on a CT grid using its NRRD geometry."""

    spatial_axes = _get_spatial_axes(seg_header, data.ndim)
    seg_affine = _build_affine_from_nrrd_header(seg_header)
    start_indices = _compute_crop_offset(seg_affine, ct_affine, label=label)

    return _pad_segmentation_with_offset(
        data,
        spatial_axes=spatial_axes,
        ct_shape=ct_shape,
        start_indices=start_indices,
        label=label,
    )


def _pad_segmentation_with_offset(
    data: np.ndarray,
    *,
    spatial_axes: tuple[int, int, int],
    ct_shape: tuple[int, int, int],
    start_indices: tuple[int, int, int],
    label: str,
) -> np.ndarray:
    """Pad using validated geometry so callers do not recompute the crop offset."""

    source_shape = tuple(int(data.shape[axis]) for axis in spatial_axes)
    if source_shape == ct_shape and all(index == 0 for index in start_indices):
        return data

    output_shape = list(data.shape)
    for axis, size in zip(spatial_axes, ct_shape):
        output_shape[axis] = size

    destination_slices: list[slice] = [slice(None)] * data.ndim
    for axis, start, ct_size, src_size in zip(
        spatial_axes, start_indices, ct_shape, source_shape
    ):
        stop = start + src_size
        if start < 0 or stop > ct_size:
            raise ValueError(
                f"Segmentation crop for {label} falls outside the CT grid: "
                f"axis={axis}, start={start}, stop={stop}, ct_size={ct_size}."
            )
        destination_slices[axis] = slice(start, stop)

    padded = np.zeros(output_shape, dtype=data.dtype)
    padded[tuple(destination_slices)] = data
    return padded


def _load_ct_grid(
    ct_nifti_path: str | Path,
) -> tuple[tuple[int, int, int], np.ndarray]:
    """Load only the CT shape and affine needed for segmentation alignment."""

    ct_img = nib.load(str(ct_nifti_path))
    if len(ct_img.shape) < 3:
        raise ValueError(f"CT image {ct_nifti_path} has invalid shape {ct_img.shape}.")
    return (
        tuple(int(size) for size in ct_img.shape[:3]),
        np.asarray(ct_img.affine, dtype=np.float64),
    )


def _shift_extent_string(
    extent_value: object, offset_xyz: tuple[int, int, int]
) -> str | None:
    raw = (_coerce_str(extent_value) or "").strip()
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
        return "0 -1 0 -1 0 -1"

    dx, dy, dz = offset_xyz
    return (
        f"{xmin + dx} {xmax + dx} "
        f"{ymin + dy} {ymax + dy} "
        f"{zmin + dz} {zmax + dz}"
    )


def _extent_from_mask(mask: np.ndarray) -> str:
    coords = np.where(mask)
    if coords[0].size == 0:
        return "0 -1 0 -1 0 -1"
    return (
        f"{int(coords[0].min())} {int(coords[0].max())} "
        f"{int(coords[1].min())} {int(coords[1].max())} "
        f"{int(coords[2].min())} {int(coords[2].max())}"
    )


def _update_segment_extents(header: dict, data: np.ndarray) -> None:
    spatial_axes = _get_spatial_axes(header, data.ndim)
    list_axes = [axis for axis in range(data.ndim) if axis not in spatial_axes]
    list_axis = list_axes[0] if list_axes else None

    for meta in _parse_segment_metadata(header):
        if list_axis is None:
            mask = data == meta.label_value
        else:
            if meta.layer < 0 or meta.layer >= data.shape[list_axis]:
                raise ValueError(
                    f"Segment{meta.segment_index}_Layer={meta.layer} is out of bounds for padded data shape {data.shape}."
                )
            mask = np.take(data, indices=meta.layer, axis=list_axis) == meta.label_value
        header[f"Segment{meta.segment_index}_Extent"] = _extent_from_mask(mask)


def _update_segment_extents_fast(
    *,
    source_header: dict,
    output_header: dict,
    data: np.ndarray,
    start_indices: tuple[int, int, int],
) -> None:
    metas = _parse_segment_metadata(source_header)
    if not metas:
        return

    missing_or_invalid = False
    for meta in metas:
        key = f"Segment{meta.segment_index}_Extent"
        shifted = _shift_extent_string(source_header.get(key), start_indices)
        if shifted is None:
            missing_or_invalid = True
            break
        output_header[key] = shifted

    if missing_or_invalid:
        _update_segment_extents(output_header, data)


def _parse_conversion_parameters(
    conversion_parameters: object,
) -> dict[str, tuple[str, str]]:
    raw = (_coerce_str(conversion_parameters) or "").strip()
    if not raw:
        return {}

    parsed: dict[str, tuple[str, str]] = {}
    for parameter in raw.split(_CONVERSION_PARAMETER_SEPARATOR):
        if not parameter:
            continue
        parts = parameter.split(_CONVERSION_PARAMETER_INNER_SEPARATOR)
        if len(parts) < 3:
            continue
        name, value, description = parts[0], parts[1], parts[2]
        if name:
            parsed[name] = (value, description)
    return parsed


def _reference_image_shape_from_header(header: dict) -> tuple[int, int, int] | None:
    parameters = _parse_conversion_parameters(
        header.get("Segmentation_ConversionParameters")
    )
    geometry_entry = parameters.get(_REFERENCE_IMAGE_GEOMETRY_NAME)
    if geometry_entry is None:
        return None

    geometry_value, _ = geometry_entry
    parts = [
        part.strip()
        for part in geometry_value.split(_GEOMETRY_SEPARATOR)
        if part.strip()
    ]
    if len(parts) < 22:
        return None

    try:
        xmin, xmax, ymin, ymax, zmin, zmax = (int(float(part)) for part in parts[-6:])
    except ValueError:
        return None

    if xmax < xmin or ymax < ymin or zmax < zmin:
        return None
    return (xmax - xmin + 1, ymax - ymin + 1, zmax - zmin + 1)


def _serialize_conversion_parameters(parameters: dict[str, tuple[str, str]]) -> str:
    serialized_parts = [
        _CONVERSION_PARAMETER_INNER_SEPARATOR.join((name, value, description))
        for name, (value, description) in parameters.items()
    ]
    if not serialized_parts:
        return ""
    return (
        _CONVERSION_PARAMETER_SEPARATOR.join(serialized_parts)
        + _CONVERSION_PARAMETER_SEPARATOR
    )


def _serialize_reference_image_geometry(
    ct_affine_ras: np.ndarray,
    ct_shape: tuple[int, int, int],
) -> str:
    extent = (0, ct_shape[0] - 1, 0, ct_shape[1] - 1, 0, ct_shape[2] - 1)
    values: list[str] = []
    for row in range(4):
        for column in range(4):
            values.append(
                np.format_float_positional(ct_affine_ras[row, column], trim="-")
            )
    values.extend(str(int(item)) for item in extent)
    return _GEOMETRY_SEPARATOR.join(values) + _GEOMETRY_SEPARATOR


def _build_space_directions(
    source_header: dict,
    affine_for_header: np.ndarray,
    spatial_axes: tuple[int, int, int],
    ndim: int,
) -> list[object]:
    vectors: list[tuple[float, float, float]] = [
        (
            float(affine_for_header[0, 0]),
            float(affine_for_header[1, 0]),
            float(affine_for_header[2, 0]),
        ),
        (
            float(affine_for_header[0, 1]),
            float(affine_for_header[1, 1]),
            float(affine_for_header[2, 1]),
        ),
        (
            float(affine_for_header[0, 2]),
            float(affine_for_header[1, 2]),
            float(affine_for_header[2, 2]),
        ),
    ]

    if ndim == 3:
        return vectors

    output_directions: list[object] = [None] * ndim
    source_directions = _coerce_space_directions(source_header.get("space directions"))
    if isinstance(source_directions, list) and len(source_directions) == ndim:
        for axis, direction in enumerate(source_directions):
            if axis not in spatial_axes:
                output_directions[axis] = (
                    None if _is_none_space_dir(direction) else direction
                )

    for vector_index, axis in enumerate(spatial_axes):
        output_directions[axis] = vectors[vector_index]

    for axis, value in enumerate(output_directions):
        if axis not in spatial_axes and value is None:
            output_directions[axis] = "none"
    return output_directions


def _build_output_kinds(
    source_header: dict, spatial_axes: tuple[int, int, int], ndim: int
) -> list[str]:
    kinds = source_header.get("kinds")
    if isinstance(kinds, np.ndarray):
        kinds = kinds.tolist()

    output_kinds: list[str] = []
    for axis in range(ndim):
        if axis in spatial_axes:
            output_kinds.append("domain")
        elif isinstance(kinds, (list, tuple)) and len(kinds) == ndim:
            output_kinds.append((_coerce_str(kinds[axis]) or "").strip() or "list")
        else:
            output_kinds.append("list")
    return output_kinds


def _upsert_reference_geometry_parameter(
    conversion_parameters: object,
    ct_affine_ras: np.ndarray,
    ct_shape: tuple[int, int, int],
) -> str:
    parameters = _parse_conversion_parameters(conversion_parameters)
    parameters[_REFERENCE_IMAGE_GEOMETRY_NAME] = (
        _serialize_reference_image_geometry(ct_affine_ras, ct_shape),
        _REFERENCE_IMAGE_GEOMETRY_DESCRIPTION,
    )
    return _serialize_conversion_parameters(parameters)


def _build_output_header(
    source_header: dict,
    ct_affine_ras: np.ndarray,
    output_shape: tuple[int, ...],
    ct_shape: tuple[int, int, int],
) -> dict:
    header: dict = dict(source_header)
    spatial_axes = _get_spatial_axes(source_header, len(output_shape))

    source_space = (_coerce_str(source_header.get("space")) or "").strip().lower()
    use_ras = source_space.startswith(
        "right-anterior-superior"
    ) or source_space.startswith("ras")
    if use_ras:
        header["space"] = "right-anterior-superior"
        affine_for_header = np.asarray(ct_affine_ras, dtype=np.float64)
    else:
        header["space"] = "left-posterior-superior"
        affine_for_header = np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.asarray(
            ct_affine_ras, dtype=np.float64
        )

    header["space origin"] = (
        float(affine_for_header[0, 3]),
        float(affine_for_header[1, 3]),
        float(affine_for_header[2, 3]),
    )
    header["space directions"] = _build_space_directions(
        source_header=source_header,
        affine_for_header=affine_for_header,
        spatial_axes=spatial_axes,
        ndim=len(output_shape),
    )
    header["kinds"] = _build_output_kinds(
        source_header, spatial_axes, len(output_shape)
    )
    header["sizes"] = list(output_shape)
    header["dimension"] = len(output_shape)
    header["encoding"] = _coerce_str(source_header.get("encoding")) or "gzip"
    endian = _coerce_str(source_header.get("endian"))
    if endian:
        header["endian"] = endian
    header["Segmentation_MasterRepresentation"] = "Binary labelmap"
    header["Segmentation_ContainedRepresentationNames"] = "Binary labelmap"
    header["Segmentation_ReferenceImageExtentOffset"] = "0 0 0"
    header["Segmentation_ConversionParameters"] = _upsert_reference_geometry_parameter(
        source_header.get("Segmentation_ConversionParameters"),
        ct_affine_ras,
        ct_shape,
    )
    return header


def _align_segmentation_to_ct_grid(
    data: np.ndarray,
    seg_header: dict,
    ct_shape: tuple[int, int, int],
    ct_affine: np.ndarray,
    *,
    label: str,
) -> tuple[np.ndarray, dict]:
    """Align data and metadata to a CT grid without any intermediate file I/O.

    The affine and integer crop offset are computed once. Segment extents are
    shifted when trustworthy and recomputed from the aligned data otherwise.
    """

    data = np.asarray(data)
    spatial_axes = _get_spatial_axes(seg_header, data.ndim)
    seg_affine = _build_affine_from_nrrd_header(seg_header)
    start_indices = _compute_crop_offset(seg_affine, ct_affine, label=label)
    output_data = _pad_segmentation_with_offset(
        data,
        spatial_axes=spatial_axes,
        ct_shape=ct_shape,
        start_indices=start_indices,
        label=label,
    )
    output_header = _build_output_header(
        source_header=seg_header,
        ct_affine_ras=ct_affine,
        output_shape=output_data.shape,
        ct_shape=ct_shape,
    )
    _update_segment_extents_fast(
        source_header=seg_header,
        output_header=output_header,
        data=output_data,
        start_indices=start_indices,
    )
    return output_data, output_header


def fix_seg_nrrd_to_ct_v2(
    seg_nrrd_path: str | Path,
    ct_nifti_path: str | Path,
    output_seg_nrrd_path: str | Path | None = None,
) -> Path:
    """Pad a cropped segmentation onto its CT grid and rebuild spatial metadata."""

    seg_nrrd_path = Path(seg_nrrd_path)
    ct_nifti_path = Path(ct_nifti_path)
    output_seg_nrrd_path = (
        _default_output_path(seg_nrrd_path)
        if output_seg_nrrd_path is None
        else Path(output_seg_nrrd_path)
    )

    data, seg_header = nrrd.read(str(seg_nrrd_path))
    data = np.asarray(data)

    ct_shape, ct_affine = _load_ct_grid(ct_nifti_path)
    output_data, output_header = _align_segmentation_to_ct_grid(
        data,
        seg_header,
        ct_shape,
        ct_affine,
        label=str(seg_nrrd_path),
    )

    output_seg_nrrd_path.parent.mkdir(parents=True, exist_ok=True)
    _write_nrrd_with_permissions(output_seg_nrrd_path, output_data, output_header)
    return output_seg_nrrd_path


__all__ = [
    "_default_output_path",
    "_compute_crop_offset",
    "_pad_segmentation_to_ct_grid",
    "_pad_segmentation_with_offset",
    "_load_ct_grid",
    "_shift_extent_string",
    "_extent_from_mask",
    "_update_segment_extents",
    "_update_segment_extents_fast",
    "_parse_conversion_parameters",
    "_reference_image_shape_from_header",
    "_serialize_conversion_parameters",
    "_serialize_reference_image_geometry",
    "_build_space_directions",
    "_build_output_kinds",
    "_upsert_reference_geometry_parameter",
    "_build_output_header",
    "_align_segmentation_to_ct_grid",
    "fix_seg_nrrd_to_ct_v2",
]
