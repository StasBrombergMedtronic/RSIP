from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from rsip.src.utils.volumes.lesion_filtering import measure_lesion_component
from rsip.src.utils.nrrd_io import (
    NrrdSegment,
    extract_segment_mask,
    nrrd_affine_to_ras,
    parse_segment_definitions,
    read_nrrd,
)


@dataclass(frozen=True)
class InstanceAnnotation:
    name: str
    source_id: str
    mask: np.ndarray
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IndexedNrrdLabelmap:
    """A non-overlapping Slicer labelmap suitable for one-pass CPM preparation."""

    data: np.ndarray
    affine: np.ndarray
    segments: tuple[NrrdSegment, ...]


@dataclass(frozen=True)
class InstanceMeasurements:
    major_axis_mm: float
    minor_axis_mm: float
    volume_mm3: float


@dataclass(frozen=True)
class BoxGeometry:
    center_dhw: tuple[float, float, float]
    size_dhw: tuple[float, float, float]


class NrrdSegmentSource:
    """Load independent Slicer segments from one case-local NRRD file."""

    def __init__(self, filename: str, multi_component_policy: Literal['keep', 'reject'] = 'keep'):
        if multi_component_policy not in {'keep', 'reject'}:
            raise ValueError('multi_component_policy must be "keep" or "reject".')
        self.filename = filename
        self.multi_component_policy = multi_component_policy

    @property
    def required_filenames(self) -> tuple[str, ...]:
        return (self.filename,)

    def load(self, path: str) -> tuple[list[InstanceAnnotation], np.ndarray]:
        data, header = read_nrrd(path)
        affine = nrrd_affine_to_ras(header)
        if affine is None:
            raise ValueError(f'Could not infer spatial geometry from {path}.')
        instances = [
            InstanceAnnotation(
                name=segment.name,
                source_id=segment.segment_key,
                mask=extract_segment_mask(data, header, segment).astype(bool),
                metadata={
                    'segment_index': segment.segment_index,
                    'label_value': segment.label_value,
                    'layer': segment.layer,
                },
            )
            for segment in parse_segment_definitions(header)
        ]
        return instances, affine

    def load_indexed_labelmap(self, path: str) -> IndexedNrrdLabelmap | None:
        """Return a compact representation when Slicer stores one label layer.

        Multi-layer NRRDs can represent overlapping segments and continue through
        :meth:`load`, which preserves their independent masks. A 3D single-layer
        labelmap has mutually exclusive label values, so CPM preparation can map
        every value to an instance in one vectorized pass instead of materializing
        one full-volume boolean mask per segment.
        """
        data, header = read_nrrd(path)
        affine = nrrd_affine_to_ras(header)
        if affine is None:
            raise ValueError(f'Could not infer spatial geometry from {path}.')
        segments = tuple(parse_segment_definitions(header))
        if data.ndim != 3 or any(segment.layer != 0 for segment in segments):
            return None
        # Duplicate values are ambiguous: the regular independent-mask route
        # retains its established configured-priority behaviour for those files.
        label_values = [segment.label_value for segment in segments]
        if len(label_values) != len(set(label_values)):
            return None
        return IndexedNrrdLabelmap(np.asarray(data), affine, segments)


def measure_instance(mask: np.ndarray, affine: np.ndarray) -> InstanceMeasurements:
    coords = np.argwhere(mask)
    if not len(coords):
        return InstanceMeasurements(0.0, 0.0, 0.0)
    spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    extents = (coords.max(axis=0) - coords.min(axis=0) + 1) * spacing
    measurement = measure_lesion_component(
        label_id=0,
        voxel_count=int(mask.sum()),
        axis_lengths_mm=extents,
        voxel_volume_mm3=float(np.prod(spacing)),
    )
    return InstanceMeasurements(
        major_axis_mm=measurement.major_axis_mm,
        minor_axis_mm=measurement.minor_axis_mm,
        volume_mm3=measurement.volume_mm3,
    )


class OrderedRuleClassifier:
    """Return the first output-class index whose ordered rule matches an instance."""

    def __init__(self, classes: Sequence[Mapping[str, Any]]):
        if not classes:
            raise ValueError('OrderedRuleClassifier requires at least one output class.')
        self.classes = tuple(tuple(dict(rule) for rule in item.get('rules', ())) for item in classes)
        if any(not rules for rules in self.classes):
            raise ValueError('Every classifier class requires at least one rule.')
        for rules in self.classes:
            for rule in rules:
                self._validate_rule(rule)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def requires_measurements(self) -> bool:
        """Whether any configured rule inspects physical instance measurements."""
        return any(
            any(key.endswith(('_major_axis_mm', '_minor_axis_mm', '_volume_mm3'))
                for key in rule)
            for rules in self.classes for rule in rules
        )

    def __call__(self, instance: InstanceAnnotation, measurements: InstanceMeasurements) -> int | None:
        for class_index, rules in enumerate(self.classes):
            if any(self._matches(rule, instance.name, measurements) for rule in rules):
                return class_index
        return None

    @staticmethod
    def _validate_rule(rule: Mapping[str, Any]) -> None:
        allowed = {
            'include_name_substrings', 'exclude_name_substrings',
            *(f'{bound}_{measurement}' for bound in ('min', 'max')
              for measurement in ('major_axis_mm', 'minor_axis_mm', 'volume_mm3')),
        }
        unknown = set(rule) - allowed
        if unknown:
            raise ValueError(f'Unknown ordered-classifier rule fields: {sorted(unknown)}.')
        for name in ('include_name_substrings', 'exclude_name_substrings'):
            values = rule.get(name, ())
            if isinstance(values, str) or any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f'{name} must be a list of non-empty strings.')
        for measurement in ('major_axis_mm', 'minor_axis_mm', 'volume_mm3'):
            lower = rule.get(f'min_{measurement}')
            upper = rule.get(f'max_{measurement}')
            if lower is not None and lower < 0:
                raise ValueError(f'min_{measurement} must be non-negative.')
            if upper is not None and upper <= 0:
                raise ValueError(f'max_{measurement} must be positive.')
            if lower is not None and upper is not None and lower >= upper:
                raise ValueError(f'min_{measurement} must be smaller than max_{measurement}.')

    @staticmethod
    def _matches(rule: Mapping[str, Any], name: str, measurements: InstanceMeasurements) -> bool:
        normalized_name = ' '.join(name.casefold().split())
        included = tuple(' '.join(value.casefold().split()) for value in rule.get('include_name_substrings', ()))
        excluded = tuple(' '.join(value.casefold().split()) for value in rule.get('exclude_name_substrings', ()))
        if included and not all(fragment in normalized_name for fragment in included):
            return False
        if any(fragment in normalized_name for fragment in excluded):
            return False
        for measurement in ('major_axis_mm', 'minor_axis_mm', 'volume_mm3'):
            value = getattr(measurements, measurement)
            lower = rule.get(f'min_{measurement}')
            upper = rule.get(f'max_{measurement}')
            if lower is not None and value < lower:
                return False
            if upper is not None and value >= upper:
                return False
        return True


class NoduleOnlyClassifier(OrderedRuleClassifier):
    """Classify nodules while ignoring fixed Slicer review-segment names."""

    def __init__(self):
        super().__init__(classes=[{'rules': [{
            'exclude_name_substrings': [
                'maybe', 'not a nodule', 'not nodule', 'nor a nodule',
            ],
        }]}])


class TightBoxTarget:
    def __call__(self, lower: Sequence[float], upper: Sequence[float]) -> BoxGeometry:
        """Build a box from inclusive lower/upper voxel-center coordinates."""
        lower_array = np.asarray(lower, dtype=np.float64)
        upper_array = np.asarray(upper, dtype=np.float64)
        return BoxGeometry(
            center_dhw=tuple(float(value) for value in (lower_array + upper_array) / 2.0),
            size_dhw=tuple(float(value) for value in upper_array - lower_array + 1.0),
        )


class CubeBoxTarget(TightBoxTarget):
    def __call__(self, lower: Sequence[float], upper: Sequence[float]) -> BoxGeometry:
        geometry = super().__call__(lower, upper)
        diameter = max(geometry.size_dhw)
        return BoxGeometry(geometry.center_dhw, (diameter, diameter, diameter))
