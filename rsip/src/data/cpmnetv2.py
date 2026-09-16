from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

from rsip.src.config import InstanceAnnotationsConfig
from rsip.src.data.instance_annotations import (
    IndexedNrrdLabelmap,
    InstanceAnnotation,
    InstanceMeasurements,
    OrderedRuleClassifier,
    measure_instance,
)
from rsip.src.utils.io import read_nifti, save_nifti_np, write_json
from rsip.src.utils.volumes.lesion_filtering import measure_lesion_component


@dataclass(frozen=True)
class PreparedDetectionBox:
    """One training target in cached tensor-axis voxel coordinates (D, H, W)."""

    center_dhw: tuple[float, float, float]
    size_dhw: tuple[float, float, float]
    class_index: int
    class_name: str
    source_segment_name: str


@dataclass
class PreparationReport:
    unmatched_segments: list[str]
    overlap_voxels: int = 0


@dataclass(frozen=True)
class ClassifiedInstances:
    """Classified source instances, optionally already encoded as one labelmap."""

    instances: tuple[tuple[InstanceAnnotation, int], ...]
    affine: np.ndarray
    report: PreparationReport
    source_instance_map: np.ndarray | None = None


def _reject_multi_component_instance(mask: np.ndarray, instance: InstanceAnnotation, path: Path,
                                     annotations: InstanceAnnotationsConfig) -> None:
    """Reject only when the configured source explicitly disallows disconnected instances."""
    if getattr(annotations.source_object, 'multi_component_policy', 'keep') != 'reject':
        return
    _, component_count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 3))
    if component_count > 1:
        raise ValueError(
            f'Matched NRRD segment {instance.name!r} in {path} has {component_count} 26-connected components; '
            'set multi_component_policy="keep" to retain it as one instance.')


def box_from_mask(
    mask: np.ndarray,
    *,
    box_target: Any,
    class_index: int,
    class_name: str,
    source_segment_name: str,
) -> PreparedDetectionBox:
    coords = np.argwhere(mask)
    if not len(coords):
        raise ValueError('Cannot create a detection box from an empty mask.')
    lower = coords.min(axis=0).astype(np.float64)
    upper = coords.max(axis=0).astype(np.float64)
    geometry = box_target(lower, upper)
    return PreparedDetectionBox(
        center_dhw=geometry.center_dhw,
        size_dhw=geometry.size_dhw,
        class_index=class_index,
        class_name=class_name,
        source_segment_name=source_segment_name,
    )


def load_and_classify_instances(
    path: Path,
    annotations: InstanceAnnotationsConfig,
    num_classes: int,
) -> tuple[list[tuple[InstanceAnnotation, int, np.ndarray]], np.ndarray, PreparationReport]:
    """Load independent instances and assign output classes."""
    instances, affine = annotations.source_object.load(str(path))
    matched: list[tuple[InstanceAnnotation, int, np.ndarray]] = []
    report = PreparationReport(unmatched_segments=[])
    for instance in instances:
        mask = instance.mask.astype(bool)
        measurements = measure_instance(mask, affine)
        class_index = annotations.classifier_object(instance, measurements)
        if class_index is None:
            report.unmatched_segments.append(instance.name)
            continue
        if not 0 <= class_index < num_classes:
            raise ValueError(
                f'Classifier returned class index {class_index} for {instance.name!r}; expected [0, {num_classes - 1}].')
        if not mask.any():
            logging.warning('Ignoring empty matched instance %s in %s.', instance.name, path)
            continue
        _reject_multi_component_instance(mask, instance, path, annotations)
        matched.append((instance, class_index, mask))
    return matched, affine, report


def _measure_indexed_segment(
    segment_slice: tuple[slice, slice, slice] | None,
    voxel_count: int | None,
    affine: np.ndarray,
) -> InstanceMeasurements:
    if segment_slice is None:
        return InstanceMeasurements(0.0, 0.0, 0.0)
    spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    extents = np.asarray([
        (axis_slice.stop or 0) - (axis_slice.start or 0)
        for axis_slice in segment_slice
    ], dtype=np.float64) * spacing
    measurement = measure_lesion_component(
        label_id=0,
        voxel_count=voxel_count or 0,
        axis_lengths_mm=extents,
        voxel_volume_mm3=float(np.prod(spacing)),
    )
    return InstanceMeasurements(
        major_axis_mm=measurement.major_axis_mm,
        minor_axis_mm=measurement.minor_axis_mm,
        volume_mm3=measurement.volume_mm3,
    )


def _load_indexed_nrrd_instances(
    path: Path,
    annotations: InstanceAnnotationsConfig,
    num_classes: int,
) -> ClassifiedInstances | None:
    """Classify a single-layer NRRD without creating one mask per segment."""
    source = annotations.source_object
    indexed_load = getattr(source, 'load_indexed_labelmap', None)
    classifier = annotations.classifier_object
    if not callable(indexed_load) or not isinstance(classifier, OrderedRuleClassifier):
        return None
    indexed: IndexedNrrdLabelmap | None = indexed_load(str(path))
    if indexed is None:
        return None

    data = indexed.data
    max_label = max((segment.label_value for segment in indexed.segments), default=0)
    # A pathological sparse label value would make the lookup table wasteful;
    # retain the general independent-mask implementation in that unusual case.
    data_min = int(data.min()) if data.size else 0
    data_max = int(data.max()) if data.size else 0
    if (max_label <= 0 or max_label > 1_000_000
            or data_min < 0 or data_max > 1_000_000):
        return None
    segment_slices = ndimage.find_objects(data, max_label=max_label)
    counts = (np.bincount(data.reshape(-1), minlength=max_label + 1)
              if classifier.requires_measurements else None)
    report = PreparationReport(unmatched_segments=[])
    matched: list[tuple[InstanceAnnotation, int]] = []
    for segment in indexed.segments:
        label_value = segment.label_value
        segment_slice = segment_slices[label_value - 1] if label_value else None
        measurements = _measure_indexed_segment(
            segment_slice,
            None if counts is None else int(counts[label_value]),
            indexed.affine,
        )
        # OrderedRuleClassifier only depends on the name and measurements. Do
        # not materialize a full-volume mask merely to call it.
        instance = InstanceAnnotation(
            name=segment.name,
            source_id=segment.segment_key,
            mask=np.empty((0, 0, 0), dtype=bool),
            metadata={
                'segment_index': segment.segment_index,
                'label_value': segment.label_value,
                'layer': segment.layer,
            },
        )
        class_index = classifier(instance, measurements)
        if class_index is None:
            report.unmatched_segments.append(instance.name)
            continue
        if not 0 <= class_index < num_classes:
            raise ValueError(
                f'Classifier returned class index {class_index} for {instance.name!r}; expected [0, {num_classes - 1}].')
        if segment_slice is None:
            logging.warning('Ignoring empty matched instance %s in %s.', instance.name, path)
            continue
        if getattr(source, 'multi_component_policy', 'keep') == 'reject':
            _, component_count = ndimage.label(
                data == label_value, structure=ndimage.generate_binary_structure(3, 3))
            if component_count > 1:
                raise ValueError(
                    f'Matched NRRD segment {instance.name!r} in {path} has {component_count} 26-connected components; '
                    'set multi_component_policy="keep" to retain it as one instance.')
        matched.append((instance, class_index))

    # Preserve the regular path's treatment of payload values not described by
    # a Segment header: they are background, rather than an indexing failure.
    instance_lookup = np.zeros(max(max_label, data_max) + 1, dtype=np.int32)
    for instance_index, (instance, _) in enumerate(matched, start=1):
        instance_lookup[int(instance.metadata['label_value'])] = instance_index
    return ClassifiedInstances(
        instances=tuple(matched),
        affine=indexed.affine,
        report=report,
        source_instance_map=instance_lookup[data],
    )


def _load_classified_instances(
    path: Path,
    annotations: InstanceAnnotationsConfig,
    num_classes: int,
) -> ClassifiedInstances:
    indexed = _load_indexed_nrrd_instances(path, annotations, num_classes)
    if indexed is not None:
        return indexed
    matched, affine, report = load_and_classify_instances(path, annotations, num_classes)
    return ClassifiedInstances(
        instances=tuple((instance, class_index) for instance, class_index, _ in matched),
        affine=affine,
        report=report,
        source_instance_map=_exclusive_source_instance_map(matched, report) if matched else None,
    )


def _target_ct_grid(ct_path: Path, spacing: Sequence[float], orientation: str) -> nib.Nifti1Image:
    """Use the repo transforms so preparation and inference have the same grid."""
    from rsip.src.data.prepare import normalize_orientation, normalize_spacing
    from rsip.src.data.keys import AFFINE, IMG

    image, affine = read_nifti(ct_path)
    sample, _ = normalize_orientation({IMG: image, AFFINE: affine}, orientation)
    sample, _ = normalize_spacing(sample, tuple(spacing))
    source_header = nib.load(str(ct_path)).header.copy()
    return nib.Nifti1Image(
        sample[IMG].squeeze(0).cpu().numpy(),
        sample[AFFINE].cpu().numpy(),
        source_header,
    )


def _exclusive_source_class_map(
    matched: Sequence[tuple[InstanceAnnotation, int, np.ndarray]], report: PreparationReport,
) -> np.ndarray:
    source_map = np.zeros(matched[0][2].shape, dtype=np.int16)
    for _, class_index, mask in matched:
        overlap = mask & (source_map != 0)
        report.overlap_voxels += int(overlap.sum())
        source_map[mask & (source_map == 0)] = class_index + 1
    return source_map


def _exclusive_source_instance_map(
    matched: Sequence[tuple[InstanceAnnotation, int, np.ndarray]], report: PreparationReport,
) -> np.ndarray:
    source_map = np.zeros(matched[0][2].shape, dtype=np.int32)
    # Earlier configured classes own overlaps; source segment order breaks ties.
    for instance_index in sorted(range(len(matched)), key=lambda index: (matched[index][1], index)):
        mask = matched[instance_index][2]
        overlap = mask & (source_map != 0)
        report.overlap_voxels += int(overlap.sum())
        source_map[mask & (source_map == 0)] = instance_index + 1
    return source_map


def _boxes_and_class_map_from_instances(
    target_instances: np.ndarray,
    instances: Sequence[tuple[InstanceAnnotation, int]],
    *,
    box_target: Any,
    segmentation_fnames: Sequence[str],
    instance_path: Path,
) -> tuple[np.ndarray, list[PreparedDetectionBox]]:
    """Materialize class labels and boxes from one resampled instance map."""
    class_lookup = np.zeros(len(instances) + 1, dtype=np.int16)
    for instance_index, (_, class_index) in enumerate(instances, start=1):
        class_lookup[instance_index] = class_index + 1
    class_map = class_lookup[target_instances]
    instance_slices = ndimage.find_objects(target_instances, max_label=len(instances))
    boxes: list[PreparedDetectionBox] = []
    for instance_index, (segment, class_index) in enumerate(instances, start=1):
        segment_slice = instance_slices[instance_index - 1]
        if segment_slice is None:
            logging.warning('Ignoring instance %s removed by target-grid resampling in %s.', segment.name, instance_path)
            continue
        lower = np.asarray([axis_slice.start for axis_slice in segment_slice], dtype=np.float64)
        upper = np.asarray([axis_slice.stop - 1 for axis_slice in segment_slice], dtype=np.float64)
        geometry = box_target(lower, upper)
        boxes.append(PreparedDetectionBox(
            center_dhw=geometry.center_dhw,
            size_dhw=geometry.size_dhw,
            class_index=class_index,
            class_name=segmentation_fnames[class_index],
            source_segment_name=segment.name,
        ))
    return class_map, boxes


def _box_from_source_mask(
    mask: np.ndarray,
    source_affine: np.ndarray,
    target_affine: np.ndarray,
    *,
    box_target: Any,
    class_index: int,
    class_name: str,
    source_segment_name: str,
) -> PreparedDetectionBox:
    lower = np.argwhere(mask).min(axis=0).astype(np.float64)
    upper = np.argwhere(mask).max(axis=0).astype(np.float64)
    corners = np.asarray(list(product(*zip(lower, upper))), dtype=np.float64)
    homogeneous = np.c_[corners, np.ones(8)]
    target = homogeneous @ np.asarray(source_affine).T @ np.linalg.inv(np.asarray(target_affine)).T
    target_lower, target_upper = target[:, :3].min(axis=0), target[:, :3].max(axis=0)
    geometry = box_target(target_lower, target_upper)
    return PreparedDetectionBox(
        center_dhw=geometry.center_dhw,
        size_dhw=geometry.size_dhw,
        class_index=class_index,
        class_name=class_name,
        source_segment_name=source_segment_name,
    )


def prepare_cpmnetv2_case(
    ct_path: str | Path,
    instance_path: str | Path,
    lung_mask_path: str | Path | None,
    destination_paths: Mapping[str, str | Path],
    *,
    instance_annotations: InstanceAnnotationsConfig,
    preprocessor: Any,
    segmentation_fnames: Sequence[str],
    spacing: Sequence[float],
    orientation: str,
    context_patch_scale: Sequence[float] | None = None,
) -> bool:
    """Create one whole-case cache; returns False when the affected case is rejected."""
    ct_path = Path(ct_path)
    try:
        classified = _load_classified_instances(
            Path(instance_path), instance_annotations, len(segmentation_fnames))
    except ValueError as exc:
        logging.warning('Rejecting CPMNetV2 case %s: %s', ct_path.parent.name, exc)
        return False

    target_ct = _target_ct_grid(ct_path, spacing, orientation)
    full_target = (target_ct.shape, target_ct.affine)

    lung_mask = None
    if lung_mask_path is not None and Path(lung_mask_path).is_file():
        lung = nib.load(str(lung_mask_path))
        lung_mask = np.asarray(resample_from_to(lung, full_target, order=0).dataobj) > 0
    model_lung_mask = preprocessor.dilate_roi(lung_mask)
    image, cropped_affine, crop_slices = preprocessor.crop(
        np.asarray(target_ct.dataobj), model_lung_mask, target_ct.affine)
    target_ct = nib.Nifti1Image(image, cropped_affine, target_ct.header)
    target = (target_ct.shape, target_ct.affine)
    cropped_lung_mask = model_lung_mask[crop_slices] if model_lung_mask is not None else None
    image = preprocessor.preprocess(image, cropped_lung_mask)

    target_instances = (np.asarray(resample_from_to(
        nib.Nifti1Image(classified.source_instance_map, classified.affine), target, order=0).dataobj).astype(np.int32)
        if classified.instances else np.zeros(target_ct.shape, dtype=np.int32))
    class_map, boxes = _boxes_and_class_map_from_instances(
        target_instances,
        classified.instances,
        box_target=instance_annotations.box_target_object,
        segmentation_fnames=segmentation_fnames,
        instance_path=Path(instance_path),
    )

    if classified.report.unmatched_segments:
        logging.warning('Ignored unmatched segments in %s: %s', instance_path, classified.report.unmatched_segments)
    if classified.report.overlap_voxels:
        logging.info('Resolved %d overlapping GT voxels by configured class priority.', classified.report.overlap_voxels)

    img_path = Path(destination_paths['image'])
    seg_path = Path(destination_paths['true-seg-indices'])
    boxes_path = Path(destination_paths['detection-boxes'])
    img_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(img_path, image.astype(np.float32, copy=False))
    if context_patch_scale is not None:
        context_path = Path(destination_paths['context-image'])
        context_shape = tuple(int(np.ceil(size / scale)) for size, scale in zip(image.shape, context_patch_scale))
        context_image = F.interpolate(
            torch.from_numpy(image).unsqueeze(0).unsqueeze(0), size=context_shape,
            mode='trilinear', align_corners=False,
        ).squeeze(0).squeeze(0).numpy()
        np.save(context_path, context_image.astype(np.float32, copy=False))
    np.save(seg_path, class_map)
    write_json(boxes_path, {
        'coordinate_order': 'cached tensor axes D,H,W; centers and full sizes are in voxels',
        'boxes': [asdict(box) for box in boxes],
        'unmatched_segments': classified.report.unmatched_segments,
        'overlap_voxels': classified.report.overlap_voxels,
    })
    return True


def materialize_original_class_masks(
    ct_path: str | Path,
    instance_path: str | Path,
    destination_directory: str | Path,
    instance_annotations: InstanceAnnotationsConfig,
    segmentation_fnames: Sequence[str],
) -> list[str]:
    """Create exclusive, input-geometry class masks for held-out reporting only."""
    classified = _load_classified_instances(
        Path(instance_path), instance_annotations, len(segmentation_fnames))
    ct = nib.load(str(ct_path))
    target = (ct.shape, ct.affine)
    class_lookup = np.zeros(len(classified.instances) + 1, dtype=np.int16)
    for instance_index, (_, class_index) in enumerate(classified.instances, start=1):
        class_lookup[instance_index] = class_index + 1
    labelmap = (np.asarray(resample_from_to(
        nib.Nifti1Image(class_lookup[classified.source_instance_map], classified.affine), target, order=0).dataobj).astype(np.int16)
        if classified.instances else np.zeros(ct.shape, dtype=np.int16))

    destination_directory = Path(destination_directory)
    destination_directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for class_index, segmentation_fname in enumerate(segmentation_fnames, start=1):
        path = destination_directory / segmentation_fname
        save_nifti_np((labelmap == class_index).astype(np.uint8), ct.affine, ct.header, path)
        paths.append(str(path))
    return paths
