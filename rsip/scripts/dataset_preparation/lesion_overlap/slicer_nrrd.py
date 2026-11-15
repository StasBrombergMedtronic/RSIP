"""Slicer segmentation NRRD parsing, labelmap conversion, and writing."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .dependencies import nrrd
from .definitions import (
    _LABEL_LUT_MAX,
    _SEGMENT_KEY_PATTERN,
    DEFAULT_NRRD_FILE_MODE,
    OverlapSegment,
    _SegmentMeta,
)


def _coerce_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _coerce_int(value: object, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    try:
        return int(value)
    except (TypeError, ValueError):
        text = str(value).strip()
        if not text:
            return default
        try:
            return int(float(text.split()[0]))
        except (TypeError, ValueError):
            return default


def _coerce_space_directions(value: object) -> list[object] | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.ndim == 2 and value.shape[1] == 3:
            return [tuple(float(component) for component in row) for row in value]
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("|") and text.endswith("|"):
            text = text[1:-1].strip()
        tokens = [
            match.group(0)
            for match in re.finditer(r"none|\([^)]*\)", text, re.IGNORECASE)
        ]
        return tokens or None
    return None


def _coerce_vector3(value: object) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.shape == (3,):
            return (float(value[0]), float(value[1]), float(value[2]))
        return None
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            return (float(value[0]), float(value[1]), float(value[2]))
        except (TypeError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "none":
            return None
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
        parts = [part.strip() for part in text.split(",")]
        if len(parts) == 3:
            try:
                return (float(parts[0]), float(parts[1]), float(parts[2]))
            except (TypeError, ValueError):
                return None
    return None


def _is_none_space_dir(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() == "none"
    if isinstance(value, np.ndarray) and value.shape == (3,):
        return bool(np.all(np.isnan(value)))
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            return all(np.isnan(float(component)) for component in value)
        except (TypeError, ValueError):
            return False
    return False


def _coerce_origin(value: object) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.shape == (3,):
            return tuple(float(component) for component in value)
        return None
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            return tuple(float(component) for component in value)
        except (TypeError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
        parts = [part.strip() for part in text.split(",")]
        if len(parts) == 3:
            try:
                return tuple(float(part) for part in parts)
            except (TypeError, ValueError):
                return None
    return None


def _parse_segment_metadata(header: dict) -> list[_SegmentMeta]:
    segment_indices = sorted(
        {
            int(match.group(1))
            for key in header.keys()
            for match in [re.match(r"^Segment(\d+)_", _coerce_str(key) or "")]
            if match
        }
    )

    segments: list[_SegmentMeta] = []
    for segment_index in segment_indices:
        name = _coerce_str(header.get(f"Segment{segment_index}_Name"))
        if not name:
            name = (
                _coerce_str(header.get(f"Segment{segment_index}_ID"))
                or f"Segment_{segment_index}"
            )

        segments.append(
            _SegmentMeta(
                segment_index=segment_index,
                label_value=_coerce_int(
                    header.get(f"Segment{segment_index}_LabelValue"),
                    default=segment_index + 1,
                ),
                name=name,
                layer=_coerce_int(
                    header.get(f"Segment{segment_index}_Layer"), default=0
                ),
            )
        )

    return segments


def _normalize_list_axis(data: np.ndarray, header: dict) -> np.ndarray:
    if data.ndim != 4:
        return data

    kinds = header.get("kinds")
    if isinstance(kinds, np.ndarray):
        kinds = kinds.tolist()

    list_axis = data.ndim - 1
    if isinstance(kinds, (list, tuple)):
        for axis, kind in enumerate(kinds):
            if (_coerce_str(kind) or "").lower() == "list":
                list_axis = axis
                break

    if list_axis != data.ndim - 1:
        data = np.moveaxis(data, list_axis, -1)
    return data


def _extract_spatial_directions(
    header: dict,
) -> list[tuple[float, float, float]] | None:
    directions = _coerce_space_directions(header.get("space directions"))
    if not directions:
        return None

    kinds = header.get("kinds")
    if isinstance(kinds, np.ndarray):
        kinds = kinds.tolist()

    list_axis: int | None = None
    if isinstance(kinds, (list, tuple)):
        for axis, kind in enumerate(kinds):
            if (_coerce_str(kind) or "").lower() == "list":
                list_axis = axis
                break

    if list_axis is None:
        for axis, direction in enumerate(directions):
            if _is_none_space_dir(direction):
                list_axis = axis
                break

    vectors: list[tuple[float, float, float]] = []
    for axis, direction in enumerate(directions):
        if list_axis is not None and axis == list_axis:
            continue
        vector = _coerce_vector3(direction)
        if vector is not None:
            vectors.append(vector)

    if len(vectors) < 3:
        return None
    return vectors[:3]


def _build_affine_from_nrrd_header(header: dict) -> np.ndarray:
    affine = np.eye(4, dtype=np.float64)
    directions = _extract_spatial_directions(header)
    if directions is not None:
        affine[:3, 0] = directions[0]
        affine[:3, 1] = directions[1]
        affine[:3, 2] = directions[2]

    origin = _coerce_origin(header.get("space origin"))
    if origin is not None:
        affine[:3, 3] = origin

    space = (_coerce_str(header.get("space")) or "").strip().lower()
    if space.startswith("left-posterior-superior") or space.startswith("lps"):
        affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine

    return affine


def _get_spatial_axes(header: dict, ndim: int) -> tuple[int, int, int]:
    kinds = header.get("kinds")
    if isinstance(kinds, np.ndarray):
        kinds = kinds.tolist()
    if isinstance(kinds, (list, tuple)) and len(kinds) == ndim:
        spatial_axes = tuple(
            axis
            for axis, kind in enumerate(kinds)
            if (_coerce_str(kind) or "").strip().lower() != "list"
        )
        if len(spatial_axes) == 3:
            return spatial_axes

    space_directions = _coerce_space_directions(header.get("space directions"))
    if isinstance(space_directions, list) and len(space_directions) == ndim:
        spatial_axes = tuple(
            axis
            for axis, direction in enumerate(space_directions)
            if not _is_none_space_dir(direction)
        )
        if len(spatial_axes) == 3:
            return spatial_axes

    if ndim == 3:
        return (0, 1, 2)
    if ndim == 4:
        return (1, 2, 3)
    raise ValueError(
        f"Could not determine spatial axes for segmentation with shape {tuple(header.get('sizes', []))}."
    )


def _decode_seg_nrrd_labelmap(
    data: np.ndarray,
    header: dict,
    *,
    label: str,
) -> tuple[np.ndarray, dict[int, str]]:
    """Decode already-read Slicer data without performing another file read."""

    data = np.asarray(data)
    segments_meta = _parse_segment_metadata(header)
    data = _normalize_list_axis(data, header)

    if not segments_meta:
        if data.ndim == 4:
            data = data[..., 0]
        if data.ndim != 3:
            raise ValueError(
                f"Unsupported seg.nrrd data shape {data.shape} for {label}."
            )
        labelmap = data.astype(np.int32, copy=False)
        name_map = {
            int(label): f"Label_{int(label)}"
            for label in np.unique(labelmap)
            if int(label) != 0
        }
        return labelmap, name_map

    if data.ndim == 3:
        return _labelmap_from_label_values(data, segments_meta, label=label)
    if data.ndim == 4:
        return _labelmap_from_layers(data, segments_meta, label=label)

    raise ValueError(f"Unsupported seg.nrrd data shape {data.shape} for {label}.")


def _load_seg_nrrd(
    seg_path: str | Path,
) -> tuple[np.ndarray, dict[int, str], dict]:
    """Read and decode one Slicer segmentation, retaining its original header."""

    seg_path = Path(seg_path)
    data, header = nrrd.read(str(seg_path))
    labelmap, name_map = _decode_seg_nrrd_labelmap(
        np.asarray(data), header, label=str(seg_path)
    )
    return labelmap, name_map, header


def load_seg_nrrd_labelmap(seg_path: str | Path) -> tuple[np.ndarray, dict[int, str]]:
    """Load a 3D or layered 4D Slicer segmentation as one unique labelmap."""

    labelmap, name_map, _ = _load_seg_nrrd(seg_path)
    return labelmap, name_map


def _labelmap_from_label_values(
    data: np.ndarray,
    segments_meta: list[_SegmentMeta],
    *,
    label: str,
) -> tuple[np.ndarray, dict[int, str]]:
    name_map: dict[int, str] = {}
    label_values = [meta.label_value for meta in segments_meta]
    if len(set(label_values)) != len(label_values):
        return _labelmap_from_segments_slow(data, segments_meta, label=label)

    data_int = (
        data
        if np.issubdtype(data.dtype, np.integer)
        else data.astype(np.int64, copy=False)
    )
    data_min = int(data_int.min())
    data_max = int(data_int.max())
    if data_min >= 0 and data_max <= _LABEL_LUT_MAX:
        lut = np.zeros(data_max + 1, dtype=np.int32)
        for segment_id, meta in enumerate(segments_meta, start=1):
            name_map[segment_id] = meta.name
            if meta.label_value <= data_max:
                lut[meta.label_value] = segment_id
        return lut[data_int], name_map

    return _labelmap_from_segments_slow(data, segments_meta, label=label)


def _labelmap_from_layers(
    data: np.ndarray,
    segments_meta: list[_SegmentMeta],
    *,
    label: str,
) -> tuple[np.ndarray, dict[int, str]]:
    labelmap = np.zeros(data.shape[:3], dtype=np.int32)
    name_map: dict[int, str] = {}
    segments_by_layer: dict[int, list[tuple[_SegmentMeta, int]]] = {}

    for segment_id, meta in enumerate(segments_meta, start=1):
        if meta.layer < 0 or meta.layer >= data.shape[-1]:
            raise ValueError(
                f"Segment layer {meta.layer} out of range for {label} (shape {data.shape})."
            )
        segments_by_layer.setdefault(meta.layer, []).append((meta, segment_id))
        name_map[segment_id] = meta.name

    for layer, entries in segments_by_layer.items():
        label_values = [meta.label_value for meta, _ in entries]
        if len(set(label_values)) != len(label_values):
            return _labelmap_from_segments_slow(data, segments_meta, label=label)

        layer_data = data[..., layer]
        layer_int = (
            layer_data
            if np.issubdtype(layer_data.dtype, np.integer)
            else layer_data.astype(np.int64, copy=False)
        )
        layer_min = int(layer_int.min())
        layer_max = int(layer_int.max())

        if layer_min >= 0 and layer_max <= _LABEL_LUT_MAX:
            lut = np.zeros(layer_max + 1, dtype=np.int32)
            for meta, segment_id in entries:
                if meta.label_value <= layer_max:
                    lut[meta.label_value] = segment_id
            mapped = lut[layer_int]
        else:
            mapped = np.zeros(layer_data.shape, dtype=np.int32)
            for meta, segment_id in entries:
                mapped[layer_data == meta.label_value] = segment_id

        mapped_mask = mapped > 0
        if np.any(labelmap[mapped_mask] > 0):
            raise ValueError(
                f"Segments overlap within {label}; cannot build unique labelmap."
            )
        labelmap[mapped_mask] = mapped[mapped_mask]

    return labelmap, name_map


def _labelmap_from_segments_slow(
    data: np.ndarray,
    segments_meta: list[_SegmentMeta],
    *,
    label: str,
) -> tuple[np.ndarray, dict[int, str]]:
    labelmap = np.zeros(data.shape[:3], dtype=np.int32)
    name_map: dict[int, str] = {}

    for segment_id, meta in enumerate(segments_meta, start=1):
        if data.ndim == 3:
            layer_data = data
        elif data.ndim == 4:
            if meta.layer < 0 or meta.layer >= data.shape[-1]:
                raise ValueError(
                    f"Segment layer {meta.layer} out of range for {label} (shape {data.shape})."
                )
            layer_data = data[..., meta.layer]
        else:
            raise ValueError(
                f"Unsupported seg.nrrd data shape {data.shape} for {label}."
            )

        mask = layer_data == meta.label_value
        if np.any(labelmap[mask] > 0):
            raise ValueError(
                f"Segments overlap within {label}; cannot build unique labelmap."
            )
        labelmap[mask] = segment_id
        name_map[segment_id] = meta.name

    return labelmap, name_map


def _extract_annotator_name(seg_path: str | Path) -> str:
    path = Path(seg_path)
    filename = path.name
    lower_name = filename.lower()
    if lower_name.endswith(".seg.nrrd"):
        base = filename[: -len(".seg.nrrd")]
    elif lower_name.endswith(".nrrd"):
        base = filename[: -len(".nrrd")]
    else:
        base = path.stem
    base = base.strip()
    if base.lower().startswith("lesions_"):
        suffix = base[len("lesions_") :].strip()
        if suffix:
            return suffix.lower()
    return (base or path.stem).lower()


def _sanitize_segment_id(name: str, index: int) -> str:
    safe = "".join(
        character if character.isalnum() or character in ("_", "-") else "_"
        for character in name
    )
    return safe or f"Segment_{index}"


def _build_labelmap_header(base_header: dict, data_shape: tuple[int, int, int]) -> dict:
    header: dict = {}
    space = _coerce_str(base_header.get("space"))
    if space:
        header["space"] = space
    space_origin = _coerce_origin(base_header.get("space origin"))
    if space_origin is not None:
        header["space origin"] = space_origin

    space_directions = _coerce_space_directions(base_header.get("space directions"))
    if isinstance(space_directions, (list, tuple)) and len(space_directions) == 3:
        normalized_directions: list[object] = []
        for entry in space_directions:
            vector = _coerce_vector3(entry)
            if vector is None:
                normalized_directions = []
                break
            normalized_directions.append(vector)
        if normalized_directions:
            header["space directions"] = normalized_directions

    header["kinds"] = ["domain", "domain", "domain"]
    header["sizes"] = list(data_shape)
    header["dimension"] = 3
    header["encoding"] = _coerce_str(base_header.get("encoding")) or "gzip"
    endian = _coerce_str(base_header.get("endian"))
    if endian:
        header["endian"] = endian
    header["Segmentation_MasterRepresentation"] = "Binary labelmap"
    header["Segmentation_ContainedRepresentationNames"] = "Binary labelmap"
    header["Segmentation_ReferenceImageExtentOffset"] = "0 0 0"
    return header


def _write_nrrd_with_permissions(
    output_path: Path, data: np.ndarray, header: dict
) -> None:
    """Write a NRRD and force the requested mode on the resulting file."""
    nrrd.write(str(output_path), data, header)
    output_path.chmod(DEFAULT_NRRD_FILE_MODE)


def _write_overlap_seg_nrrd_with_header(
    output_seg_path: Path,
    labelmap: np.ndarray,
    seg_header: dict,
    segments: list[OverlapSegment],
) -> None:
    prepared_header = _build_overlap_seg_nrrd_header(seg_header, segments)
    _write_prepared_overlap_seg_nrrd(output_seg_path, labelmap, prepared_header)


def _build_overlap_seg_nrrd_header(
    seg_header: dict,
    segments: list[OverlapSegment],
) -> dict:
    """Return a header containing exactly the supplied Slicer segment metadata."""

    prepared_header = {
        key: value
        for key, value in seg_header.items()
        if not (isinstance(key, str) and _SEGMENT_KEY_PATTERN.match(key))
    }
    for index, segment in enumerate(segments):
        segment_name = f"{index + 1}_{segment.name}"
        prepared_header[f"Segment{index}_Name"] = segment_name
        prepared_header[f"Segment{index}_LabelValue"] = segment.label_value
        prepared_header[f"Segment{index}_Layer"] = 0
        prepared_header[f"Segment{index}_ID"] = _sanitize_segment_id(
            segment_name, segment.label_value
        )
        prepared_header[f"Segment{index}_Color"] = (
            f"{segment.color[0]:.6f} {segment.color[1]:.6f} {segment.color[2]:.6f}"
        )
        prepared_header[f"Segment{index}_ColorAutoGenerated"] = "0"
        prepared_header[f"Segment{index}_Extent"] = segment.extent
    return prepared_header


def _write_prepared_overlap_seg_nrrd(
    output_seg_path: Path,
    labelmap: np.ndarray,
    prepared_header: dict,
) -> None:
    """Persist a fully prepared overlap NRRD and emit the historical message."""

    output_seg_path.parent.mkdir(parents=True, exist_ok=True)
    _write_nrrd_with_permissions(output_seg_path, labelmap, prepared_header)
    print(f"Wrote overlap segmentation to {output_seg_path}")


def _write_overlap_seg_nrrd(
    output_seg_path: Path,
    labelmap: np.ndarray,
    base_header: dict,
    segments: list[OverlapSegment],
) -> None:
    seg_header = _build_labelmap_header(base_header, labelmap.shape)
    prepared_header = _build_overlap_seg_nrrd_header(seg_header, segments)
    _write_prepared_overlap_seg_nrrd(output_seg_path, labelmap, prepared_header)


__all__ = [
    "_coerce_str",
    "_coerce_int",
    "_coerce_space_directions",
    "_coerce_vector3",
    "_is_none_space_dir",
    "_coerce_origin",
    "_parse_segment_metadata",
    "_normalize_list_axis",
    "_extract_spatial_directions",
    "_build_affine_from_nrrd_header",
    "_get_spatial_axes",
    "_decode_seg_nrrd_labelmap",
    "_load_seg_nrrd",
    "load_seg_nrrd_labelmap",
    "_labelmap_from_label_values",
    "_labelmap_from_layers",
    "_labelmap_from_segments_slow",
    "_extract_annotator_name",
    "_sanitize_segment_id",
    "_build_labelmap_header",
    "_write_nrrd_with_permissions",
    "_build_overlap_seg_nrrd_header",
    "_write_prepared_overlap_seg_nrrd",
    "_write_overlap_seg_nrrd_with_header",
    "_write_overlap_seg_nrrd",
]
