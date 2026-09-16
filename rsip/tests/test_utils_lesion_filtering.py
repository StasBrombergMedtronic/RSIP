import numpy as np
import pytest

from rsip.src.utils.volumes.lesion_filtering import (
    DEFAULT_MIN_MAJOR_AXIS_MM,
    DEFAULT_MIN_MINOR_AXIS_MM,
    DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    LesionComponentMeasurement,
    filter_lesion_mask,
    keep_lesion_component,
    label_lesion_components,
    measure_lesion_component,
    _as_3d_mask,
    _coerce_length,
    _normalize_spacing,
)
from rsip.src.utils.volumes import lesion_filtering as lesion_filtering_module


def _make_sparse_component_in_3x2x2_box() -> np.ndarray:
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    for coord in ((2, 2, 2), (3, 2, 2), (4, 2, 2), (4, 3, 2), (4, 3, 3)):
        mask[coord] = 1
    return mask


def test_keep_lesion_component_covers_shared_rule_branches():
    assert not keep_lesion_component(
        LesionComponentMeasurement(
            label_id=1,
            voxel_count=5,
            major_axis_mm=DEFAULT_MIN_MAJOR_AXIS_MM - 0.1,
            minor_axis_mm=DEFAULT_MIN_MINOR_AXIS_MM + 1.0,
            volume_mm3=DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3 + 50.0,
        )
    )

    assert keep_lesion_component(
        LesionComponentMeasurement(
            label_id=2,
            voxel_count=12,
            major_axis_mm=DEFAULT_MIN_MAJOR_AXIS_MM + 1.0,
            minor_axis_mm=DEFAULT_MIN_MINOR_AXIS_MM,
            volume_mm3=1.0,
        )
    )

    assert keep_lesion_component(
        LesionComponentMeasurement(
            label_id=3,
            voxel_count=12,
            major_axis_mm=DEFAULT_MIN_MAJOR_AXIS_MM + 1.0,
            minor_axis_mm=DEFAULT_MIN_MINOR_AXIS_MM - 1.0,
            volume_mm3=DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3 + 0.1,
        )
    )

    assert not keep_lesion_component(
        LesionComponentMeasurement(
            label_id=4,
            voxel_count=12,
            major_axis_mm=DEFAULT_MIN_MAJOR_AXIS_MM + 1.0,
            minor_axis_mm=DEFAULT_MIN_MINOR_AXIS_MM - 1.0,
            volume_mm3=DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
        )
    )


def test_label_lesion_components_reports_bbox_axes_for_sparse_component():
    _, components = label_lesion_components(_make_sparse_component_in_3x2x2_box(), spacing=(1.0, 1.0, 1.0))

    assert len(components) == 1
    assert components[0].major_axis_mm == 3.0
    assert components[0].minor_axis_mm == 2.0
    assert components[0].volume_mm3 == 5.0


def test_measure_lesion_component_is_the_shared_bbox_measurement_source():
    component = measure_lesion_component(
        label_id=7,
        voxel_count=5,
        axis_lengths_mm=(3.0, 2.0, 1.0),
        voxel_volume_mm3=2.0,
    )

    assert component == LesionComponentMeasurement(7, 5, 3.0, 1.0, 10.0)


def test_filter_lesion_mask_keeps_component_when_minor_axis_rule_passes_without_override():
    mask = _make_sparse_component_in_3x2x2_box()

    filtered = filter_lesion_mask(mask, spacing=(1.0, 1.0, 1.0))

    assert filtered.sum() == mask.sum()


def test_filter_lesion_mask_allows_volume_override_when_minor_axis_is_small():
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[2:10, 2:3, 2:3] = 1

    filtered_without_override = filter_lesion_mask(mask, spacing=(1.0, 1.0, 1.0))
    filtered_with_override = filter_lesion_mask(mask, spacing=(2.0, 2.0, 2.0))

    assert not filtered_without_override.any()
    assert filtered_with_override.sum() == mask.sum()


def test_filter_lesion_mask_returns_empty_for_empty_mask():
    filtered = filter_lesion_mask(np.zeros((8, 8, 8), dtype=np.uint8), spacing=(1.0, 1.0, 1.0))

    assert filtered.shape == (8, 8, 8)
    assert not filtered.any()


def test_private_lesion_filtering_helpers_cover_shape_spacing_and_nonfinite_values():
    mask_4d = np.zeros((1, 3, 3, 3), dtype=np.uint8)
    assert _as_3d_mask(mask_4d).shape == (3, 3, 3)

    with pytest.raises(ValueError, match="Expected a 3D lesion mask"):
        _as_3d_mask(np.zeros((2, 3, 3, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="Expected three spacing values"):
        _normalize_spacing((1.0, 2.0))

    assert _coerce_length(float("nan")) == 0.0
    assert _coerce_length(-5.0) == 0.0


def test_label_lesion_components_defensive_find_objects_paths(monkeypatch):
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[1, 1, 1] = 1

    monkeypatch.setattr(
        lesion_filtering_module,
        "find_objects",
        lambda labeled: [None, (slice(1, 2), slice(1, 2), slice(1, 2))],
    )
    labeled, components = label_lesion_components(mask, spacing=(1.0, 1.0, 1.0))

    assert labeled.shape == mask.shape
    assert len(components) == 1

    values = iter([1.0, 5.0])
    monkeypatch.setattr(
        lesion_filtering_module,
        "_coerce_length",
        lambda _value: next(values),
    )
    _, swapped_components = label_lesion_components(_make_sparse_component_in_3x2x2_box(), spacing=(1.0, 1.0, 1.0))

    assert swapped_components[0].major_axis_mm == 5.0
    assert swapped_components[0].minor_axis_mm == 1.0
