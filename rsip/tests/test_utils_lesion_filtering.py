import numpy as np

from rsip.src.utils.volumes.lesion_filtering import (
    DEFAULT_MIN_MAJOR_AXIS_MM,
    DEFAULT_MIN_MINOR_AXIS_MM,
    DEFAULT_MINOR_AXIS_VOLUME_OVERRIDE_MM3,
    LesionComponentMeasurement,
    filter_lesion_mask,
    keep_lesion_component,
    label_lesion_components,
)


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