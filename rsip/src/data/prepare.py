from __future__ import annotations
from typing import TYPE_CHECKING, Dict, Mapping, Tuple, Optional, Callable, Hashable, List, Any, Sequence, Literal
import logging
from itertools import repeat
from copy import deepcopy

from useful_types import StrPath
from pathlib import Path
import numpy as np
import torch

from monai.config.type_definitions import NdarrayOrTensor
from monai.utils.enums import MetaKeys, SpaceKeys
from monai.data import MetaTensor
from monai.transforms.utils import allow_missing_keys_mode
from monai.transforms import Compose, Orientationd, Spacingd, SpatialCropd, InvertibleTransform, SpatialPadd, Identityd
from skimage.morphology import skeletonize

from rsip.src.typings import TensorDict
from rsip.src.utils.io import read_scans, write_nifties, read_nifti, write_nifti
from rsip.src.utils.nrrd_io import merge_segment_masks, nrrd_affine_to_ras, parse_segment_definitions, read_nrrd
from rsip.src.utils.geometry import sample_points_in_lower_anatomical_region, sample_points_on_segmentation
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.volumes.label_filtering import filter_vessels_outside_pleura
from rsip.src.utils.volumes.lesion_filtering import filter_lesion_mask
from rsip.src.utils.volumes.mask_ops import spacing_from_affine, distance_transform_edt_gpu
from rsip.src.utils.config_base import DynamicFunction
from rsip.src.data.keys import IMG, CONTEXT_IMG, TRUE_SEG_INDICES, AFFINE, FINE_STRUCTURE_MASK, PLEURA_EDGE_DISTANCE_MAP, PLEURA_SIGNED_EDT_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP
from rsip.src.utils.volumes.context import crop_and_downsample_context_patch
from rsip.src.data.patterns import AUG, CENTER

if TYPE_CHECKING:
    from rsip.src.config import FineStructureMasksConfig


# MONAI's Identityd is not invertible, even though it is trivial to invert
class Identityd(Identityd, InvertibleTransform):
    def inverse(self, data: Mapping[Hashable, NdarrayOrTensor]) -> dict[Hashable, NdarrayOrTensor]:
        return dict(data)


DISCRETE_SEGS = [TRUE_SEG_INDICES, FINE_STRUCTURE_MASK]
CONTINUOUS_SEGS = [PLEURA_EDGE_DISTANCE_MAP,
                   PLEURA_SIGNED_EDT_DISTANCE_MAP, AIRWAY_SIGNED_EDT_DISTANCE_MAP, VESSEL_SIGNED_EDT_DISTANCE_MAP]
SEGS = [*DISCRETE_SEGS, *CONTINUOUS_SEGS]
IMG_AND_SEGS = [IMG, *SEGS]
IMG_AND_SEGS_SPACING_MODES = ['bilinear', 'nearest',
                              'nearest', 'bilinear', 'bilinear', 'bilinear', 'bilinear']
_OVERLAP_SEG_NRRD_NAME = 'lesions_overlap.seg.nrrd'
_OVERLAP_EXCLUDED_NAME_FRAGMENTS = (
    'maybe', "not a nodule", "not nodule", "nor a nodule", "not  a nodule")
SamplingCenterSource = Literal['segmentation', 'skeleton']


def create_sample_w_all_true_segs(sample: Mapping[str, StrPath], true_seg_filenames: List[StrPath]) -> Mapping[str, StrPath]:
    """Return a copy of ``sample`` that includes each ground-truth segmentation keyed by filename.

    MONAI's transforms expect every tensor that should undergo the same spatial operations to reside in the
    same dictionary. During preparation we therefore duplicate every segmentation path so it can be read
    alongside the CT volume and later remapped to a single label volume.
    """
    sample_w_all_true_segs = deepcopy(sample)
    for true_seg_fname in true_seg_filenames:
        sample_w_all_true_segs[Path(true_seg_fname).name] = true_seg_fname
    del sample_w_all_true_segs[TRUE_SEG_INDICES]
    return sample_w_all_true_segs


def seg_fnames_to_seg_tensor(true_seg_filenames: List[StrPath], sample_w_all_true_segs: Mapping[str, Any]) -> torch.Tensor:
    """Convert the per-structure segmentation volumes into a single multi-class tensor."""
    seg_tensor = torch.zeros_like(
        sample_w_all_true_segs[IMG], dtype=torch.int16)
    for i, true_seg_fname in enumerate(true_seg_filenames):
        seg_vol = sample_w_all_true_segs[Path(true_seg_fname).name]
        # Convert to int16 if uint16 to support comparison operations
        if seg_vol.dtype == torch.uint16:
            seg_vol = seg_vol.to(torch.int16)
        seg_tensor[seg_vol > 0] = (i+1)
    return seg_tensor


def apply_lesions_rule(true_seg_filenames: List[StrPath],
                       segmentation_fnames: Sequence[str],
                       lesions_rule: Optional[DynamicFunction[[Path, List[Path]], None]]) -> None:
    """Apply the configured lesions rule on top of raw lesion annotations.

    Args:
        true_seg_filenames: Absolute paths to the case segmentations, ordered exactly
            like ``segmentation_fnames`` from the configuration file.
        segmentation_fnames: File-name templates declared in the configuration. The
            first entry containing the substring "lesion" determines which target
            segmentation will receive the consensus mask.
        lesions_rule: Tuple describing the callable performing lesion aggregation.
            This follows the dynamic function convention `[module, name, kwargs]`.
            If falsy, the function simply returns. The rule receives any sibling
            lesion NIfTI files that were discovered, but it may also ignore that
            list and inspect other case-local files such as segmentation NRRDs.
    """

    if not lesions_rule:
        return

    try:
        lesion_target_index = next(i for i, name in enumerate(
            segmentation_fnames) if 'lesion' in name.lower())
    except StopIteration:
        logging.warning(
            'Lesions rule requested but no lesion entry found in segmentation_fnames, skipping lesions consensus.')
        return

    if lesion_target_index >= len(true_seg_filenames):
        logging.warning(
            'Lesions rule requested but true_seg_filenames lacks the configured lesion target, skipping lesions consensus.')
        return

    target_path = Path(true_seg_filenames[lesion_target_index])
    target_dir = target_path.parent
    lesion_sources = sorted(
        path for path in target_dir.iterdir()
        if path.is_file()
        and 'lesions' in path.name.lower()
        and path.name.lower() != target_path.name.lower()
        and 'split' not in path.name.lower()
        and _is_nifti_file(path)
    )

    _, lesions_rule_fn, _ = lesions_rule

    try:
        lesions_rule_fn(target_path, lesion_sources)
    except Exception as exc:
        func_name = getattr(getattr(lesions_rule_fn, 'func',
                            lesions_rule_fn), '__name__', str(lesions_rule_fn))
        logging.warning(
            f'Failed applying lesions rule "{func_name}" for {target_path}: {exc}')


def _is_nifti_file(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith('.nii') or name.endswith('.nii.gz')


def _process_lesion_sources(target_path: Path, lesion_sources: List[Path]) -> None:
    """Read lesion source files, validate them and compute vote counts."""
    volumes: List[torch.Tensor] = []
    affines: List[torch.Tensor] = []

    for source in lesion_sources:
        volume, affine = read_nifti(source)
        # Convert uint16 to int16 to support comparison operations
        if volume.dtype == torch.uint16:
            volume = volume.to(torch.int16)
        volumes.append(volume)
        affines.append(affine)

    if not volumes:
        return

    base_shape = volumes[0].shape
    if any(volume.shape != base_shape for volume in volumes[1:]):
        logging.warning(
            f'Lesion files {lesion_sources} have mismatched shapes, skipping consensus for {target_path}.')
        return

    base_affine = affines[0]
    if any(not torch.allclose(base_affine, affine) for affine in affines[1:]):
        logging.warning(
            f'Lesion files {lesion_sources} have mismatched affines, skipping consensus for {target_path}.')
        return

    votes = torch.stack([(volume > 0).to(torch.int16)
                        for volume in volumes], dim=0).sum(dim=0)
    return volumes, base_affine, votes


def write_majority_consensus(target_path: Path, lesion_sources: List[Path]) -> None:
    """Compute and write the majority-vote consensus segmentation from lesion source files."""
    result = _process_lesion_sources(target_path, lesion_sources)
    if result is None:
        return
    volumes, base_affine, votes = result

    threshold = len(volumes) // 2 + 1
    consensus = (votes >= threshold).to(torch.int16)

    write_nifti(target_path, consensus, base_affine)


def write_full_consensus(target_path: Path, lesion_sources: List[Path]) -> None:
    """ Compute and write the full consensus segmentation from lesion source files."""
    result = _process_lesion_sources(target_path, lesion_sources)
    if result is None:
        return
    volumes, base_affine, votes = result

    threshold = len(volumes)
    consensus = (votes >= threshold).to(torch.int16)

    write_nifti(target_path, consensus, base_affine)


def write_overlap_nrrd(target_path: Path, lesion_sources: List[Path]) -> None:
    """Create the lesion target NIfTI from the sibling overlap-segmentation NRRD.

    The rule reads ``lesions_overlap.seg.nrrd`` from the target directory,
    excludes any segments whose names contain ``maybe`` or ``not a nodule``
    case-insensitively, merges the remaining segment masks, and writes the
    result to ``target_path``. If the NRRD file is absent, the rule skips the
    case without modifying ``target_path``.
    """
    nrrd_path = target_path.parent / _OVERLAP_SEG_NRRD_NAME
    if not nrrd_path.exists():
        logging.warning(
            f'Overlap lesion rule requested but NRRD file was not found: {nrrd_path}. '
            'Skipping case.'
        )
        return

    segmentation, header = read_nrrd(nrrd_path)
    segments = parse_segment_definitions(header)
    included_segments = [
        segment for segment in segments
        if not _segment_name_contains_any(segment.name, _OVERLAP_EXCLUDED_NAME_FRAGMENTS)
    ]
    mask = merge_segment_masks(segmentation, header, included_segments)

    if _is_empty_overlap_placeholder(mask, header, included_segments):
        logging.warning(
            f'Overlap lesion NRRD {nrrd_path} contains only an empty placeholder segment. '
            'Writing a reference-sized empty lesion mask instead.'
        )
        if _write_reference_sized_empty_mask(target_path, lesion_sources):
            return
        raise ValueError(
            f'Overlap lesion mask in {nrrd_path} has no voxels and no reference NIfTI was found '
            'to recover the case geometry.'
        )

    affine = nrrd_affine_to_ras(header)
    if affine is None:
        raise ValueError(
            f'Could not infer affine for overlap lesion mask from {nrrd_path}. '
            'The NRRD has no spatial metadata.'
        )

    write_nifti(
        target_path,
        torch.from_numpy(mask.astype('int16')).unsqueeze(0),
        torch.as_tensor(affine),
        dtype=torch.int16,
    )


def _segment_name_contains_any(name: str, fragments: Sequence[str]) -> bool:
    lower_name = " ".join(name.lower().split())
    return any(fragment in lower_name for fragment in fragments)


def _is_empty_overlap_placeholder(mask: Any, header: Mapping[str, Any], segments: Sequence[Any]) -> bool:
    if tuple(getattr(mask, 'shape', ())) != (1, 1, 1) or bool(mask.any()):
        return False

    if not segments:
        return True

    return all(
        str(getattr(segment, 'name', '')).strip().lower() == 'empty'
        or _segment_extent_is_empty(header, str(getattr(segment, 'segment_key', '')))
        for segment in segments
    )


def _segment_extent_is_empty(header: Mapping[str, Any], segment_key: str) -> bool:
    raw_extent = header.get(f'{segment_key}_Extent')
    if raw_extent is None:
        return False

    try:
        extent_values = [int(value) for value in str(raw_extent).split()]
    except ValueError:
        return False

    if len(extent_values) != 6:
        return False

    return any(end < start for start, end in zip(extent_values[::2], extent_values[1::2]))


def _write_reference_sized_empty_mask(target_path: Path, lesion_sources: Sequence[Path]) -> bool:
    seen_paths: set[Path] = set()
    candidate_paths = [Path(path) for path in lesion_sources]
    candidate_paths.extend(
        path for path in sorted(target_path.parent.iterdir())
        if path != target_path and path.is_file() and _is_nifti_file(path)
    )
    candidate_paths.append(target_path)

    for candidate_path in candidate_paths:
        if candidate_path in seen_paths or not candidate_path.exists() or not candidate_path.is_file() or not _is_nifti_file(candidate_path):
            continue
        seen_paths.add(candidate_path)

        try:
            reference_volume, reference_affine = read_nifti(candidate_path)
        except Exception:
            continue

        empty_mask = torch.zeros_like(reference_volume, dtype=torch.int16)
        write_nifti(target_path, empty_mask,
                    reference_affine, dtype=torch.int16)
        return True

    return False


def normalize_orientation(sample: TensorDict, orientation: str) -> Tuple[TensorDict, Callable[[torch.Tensor], torch.Tensor]]:
    """Reorient the sample to the requested axis order and return an inverter for later use."""
    sample = _volumes_and_affine_to_metatensors(sample, affine_key=AFFINE)
    transform = Orientationd(IMG_AND_SEGS, orientation, labels=None,
                             allow_missing_keys=True)
    # Orientationd requires float input
    sample['image'] = sample['image'].to(torch.float32)
    sample = transform(sample)
    inverter = _make_keyed_inverter(transform, sample)
    sample = _metatensors_to_volumes_and_affine(sample, affine_key=AFFINE)

    return sample, inverter


def normalize_spacing(sample: TensorDict, spacing: Optional[Tuple[float, float, float]], *,
                      dtype: torch.dtype = torch.float64) -> Tuple[TensorDict, Callable[[torch.Tensor], torch.Tensor]]:
    """Resample the sample to ``spacing`` (if provided) and return an inverter for later use."""
    sample = _volumes_and_affine_to_metatensors(sample, affine_key=AFFINE)

    if spacing:
        transform = Spacingd(
            IMG_AND_SEGS, spacing, mode=IMG_AND_SEGS_SPACING_MODES,
            allow_missing_keys=True, dtype=dtype)
    else:
        transform = Identityd(IMG_AND_SEGS, allow_missing_keys=True)

    sample = transform(sample)
    inverter = _make_keyed_inverter(transform, sample)
    sample = _metatensors_to_volumes_and_affine(sample, affine_key=AFFINE)

    return sample, inverter


def normalize_spacing_for_inference(sample: TensorDict, spacing: Optional[Tuple[float, float, float]]) -> Tuple[TensorDict, Callable[[torch.Tensor], torch.Tensor]]:
    """Use FP32 resampling buffers and preserve that dtype during inversion."""
    return normalize_spacing(sample, spacing, dtype=torch.float32)


def _filter_lesion_labels(true_seg: torch.Tensor,
                          segmentation_fnames: Sequence[str],
                          affine: torch.Tensor) -> torch.Tensor:
    """Apply the shared lesion eligibility rule before lesion-guided patch sampling."""
    lesion_label = get_label_index_from_fnames(
        segmentation_fnames, 'lesion', background_offset=1)
    if lesion_label is None:
        return true_seg

    lesion_mask = (true_seg == lesion_label)
    filtered_lesion_mask = filter_lesion_mask(
        lesion_mask.detach().cpu().numpy(),
        spacing=spacing_from_affine(affine),
    )

    filtered_lesion_tensor = torch.as_tensor(
        filtered_lesion_mask, device=true_seg.device)
    if lesion_mask.ndim == 4 and lesion_mask.shape[0] == 1:
        filtered_lesion_tensor = filtered_lesion_tensor.unsqueeze(0)

    filtered_seg = true_seg.clone()
    filtered_seg[filtered_seg == lesion_label] = 0
    filtered_seg[filtered_lesion_tensor] = lesion_label
    return filtered_seg


def _skeletonize_sampling_segmentation(true_seg: torch.Tensor) -> torch.Tensor:
    """Return a label-preserving skeletonized copy of ``true_seg`` for patch sampling.

    This affects only patch-center selection; cropped supervision labels remain dense.
    """
    squeeze_channel = true_seg.dim() == 4 and true_seg.shape[0] == 1
    seg = true_seg.squeeze(0) if squeeze_channel else true_seg
    skeleton_seg = torch.zeros_like(seg)

    for label in torch.unique(seg).tolist():
        label = int(label)
        if label <= 0:
            continue

        label_mask = (seg == label).detach().cpu().numpy().astype(np.bool_)
        if not label_mask.any():
            continue

        label_skeleton = skeletonize(label_mask.astype(
            np.bool_), method='lee').astype(np.bool_)
        label_skeleton = torch.from_numpy(label_skeleton).to(
            device=seg.device, dtype=torch.bool)
        skeleton_seg[label_skeleton] = label

    return skeleton_seg.unsqueeze(0) if squeeze_channel else skeleton_seg


def _select_sampling_segmentation(true_seg: torch.Tensor,
                                  sampling_center_source: SamplingCenterSource) -> torch.Tensor:
    """Return the label map used for foreground patch-center sampling."""
    if sampling_center_source == 'segmentation':
        return true_seg
    if sampling_center_source == 'skeleton':
        return _skeletonize_sampling_segmentation(true_seg)
    raise ValueError(
        f'Unsupported sampling_center_source "{sampling_center_source}". '
        'Expected "segmentation" or "skeleton".'
    )


def prepare_case(sample: Mapping[str, StrPath],
                 dst_templates: Mapping[str, str],
                 orientation: str,
                 spacing: Optional[Tuple[float, float, float]],
                 patch_size: Tuple[int, int, int],
                 segmentation_fnames: List[str],
                 lesions_rule: Optional[DynamicFunction[[Path, List[Path]], None]],
                 min_voxel_count: int,
                 num_patches_per_label: Optional[Mapping[int, int]],
                 num_bg_patches: Optional[int],
                 num_offline_augs: int,
                 lower_sampling: Optional[int] = None,
                 context_patch_scale: Optional[Tuple[float, float, float]] = None,
                 fine_structure_masks: Optional[FineStructureMasksConfig] = None,
                 pleura_edge_distance_map: bool = False,
                 pleura_signed_edt_distance_map: bool = False,
                 pleura_signed_edt_lower_cap: float = -20.0,
                 airway_signed_edt_distance_map: bool = False,
                 airway_signed_edt_lower_cap: float = -20.0,
                 vessel_signed_edt_distance_map: bool = False,
                 vessel_signed_edt_lower_cap: float = -20.0,
                 sampling_center_source: SamplingCenterSource = 'segmentation') -> None:
    """Prepare a single CT + segmentation sample into normalized, patchable tensors.

    The function reads every raw volume, applies spacing/orientation normalization, samples patch centers,
    and writes the resulting patches to disk.
    """
    ON_SEGMENTATION = 'on-segmentation'
    ON_BG = 'on-bg'

    if len(dst_templates) not in {2, 3, 4, 5, 6, 7, 8}:
        raise ValueError(
            f'dst_templates should be of length 2 through 8. Got {dst_templates} instead.')

    # Load and preprocess raw image and segmentation volumes
    ct_filename = sample[IMG]
    true_seg_filenames = sample[TRUE_SEG_INDICES]
    apply_lesions_rule(true_seg_filenames, segmentation_fnames, lesions_rule)
    sample_w_all_true_segs = create_sample_w_all_true_segs(
        sample, true_seg_filenames)

    try:
        sample_w_all_true_segs: TensorDict = read_scans(
            sample_w_all_true_segs, affine_key=AFFINE)
    except RuntimeError as e:
        logging.warning(f'Failed loading case due to: {e}')
        return

    # build TRUE_SEG_INDICES
    # sample[TRUE_SEG_INDICES] = torch.zeros_like(sample_w_all_true_segs[IMG], dtype=torch.int16)
    # for i,true_seg_fname in enumerate(true_seg_filenames):
    #    sample[TRUE_SEG_INDICES][sample_w_all_true_segs[Path(true_seg_fname).name]>0] = (i+1)
    sample[TRUE_SEG_INDICES] = seg_fnames_to_seg_tensor(
        true_seg_filenames, sample_w_all_true_segs)

    sample[IMG] = sample_w_all_true_segs[IMG]
    sample[AFFINE] = sample_w_all_true_segs[AFFINE]

    sample, _ = normalize_spacing(sample, spacing)
    sample, _ = normalize_orientation(sample, orientation)
    sample[TRUE_SEG_INDICES] = filter_vessels_outside_pleura(
        sample[TRUE_SEG_INDICES], segmentation_fnames)
    sample[TRUE_SEG_INDICES] = _filter_lesion_labels(
        sample[TRUE_SEG_INDICES], segmentation_fnames, sample[AFFINE])

    # Compute fine structure masks if configured
    # Store as a single binary label map where value=1 indicates the combined fine mask
    if fine_structure_masks is not None and fine_structure_masks.has_any_masks():
        fine_mask_labels = compute_fine_structure_mask(
            true_seg=sample[TRUE_SEG_INDICES],
            segmentation_fnames=segmentation_fnames,
            fine_structure_masks=fine_structure_masks,
        )

        # Always save the mask file (even if empty) so DataManager can discover the sample
        sample[FINE_STRUCTURE_MASK] = fine_mask_labels

    if pleura_edge_distance_map:
        sample[PLEURA_EDGE_DISTANCE_MAP] = compute_pleura_edge_distance_map(
            sample[TRUE_SEG_INDICES])

    if pleura_signed_edt_distance_map:
        sample[PLEURA_SIGNED_EDT_DISTANCE_MAP] = compute_pleura_signed_edt_distance_map(
            sample[TRUE_SEG_INDICES],
            segmentation_fnames,
            lower_cap=pleura_signed_edt_lower_cap,
            affine=sample[AFFINE],
        )

    if airway_signed_edt_distance_map:
        sample[AIRWAY_SIGNED_EDT_DISTANCE_MAP] = compute_airway_signed_edt_distance_map(
            sample[TRUE_SEG_INDICES],
            segmentation_fnames,
            lower_cap=airway_signed_edt_lower_cap,
            affine=sample[AFFINE],
        )

    if vessel_signed_edt_distance_map:
        sample[VESSEL_SIGNED_EDT_DISTANCE_MAP] = compute_vessel_signed_edt_distance_map(
            sample[TRUE_SEG_INDICES],
            segmentation_fnames,
            lower_cap=vessel_signed_edt_lower_cap,
            affine=sample[AFFINE],
        )

    # TODO remove this after label mapper has been created
    if sample[TRUE_SEG_INDICES].float().max().item() > 10.0:
        found_labels = sample[TRUE_SEG_INDICES].unique().numpy().tolist()
        logging.warning(
            f'Found labels {found_labels} which are not supported yet in file {ct_filename}'
        )
        return

    # Create patch centers
    centers = []
    sampling_seg = _select_sampling_segmentation(
        sample[TRUE_SEG_INDICES], sampling_center_source)

    if num_patches_per_label is not None:
        lbl_to_num_patches_mapping = {
            lbl_ind: num_patches_per_label[lbl_name] for lbl_ind, lbl_name in enumerate(segmentation_fnames)}
        random_displacement = tuple(int(sz*0.5*0.9) for sz in patch_size)
        on_segmentation_centers = sample_points_on_segmentation(
            sampling_seg, lbl_to_num_patches_mapping, random_displacement, min_voxel_count)
        centers.extend(zip(repeat(ON_SEGMENTATION), on_segmentation_centers))

    on_bg_centers = sample_points_on_segmentation(
        sample[TRUE_SEG_INDICES], {0: num_bg_patches})  # add bg samples
    centers.extend(zip(repeat(ON_BG), on_bg_centers))

    if lower_sampling is not None:
        lower_centers = sample_points_in_lower_anatomical_region(
            sample[IMG].shape[-3:], lower_sampling,
            lower_anatomical_fraction=1 / 3,
            affine=sample[AFFINE])
        centers.extend(zip(repeat(ON_SEGMENTATION), lower_centers))

    # Iterate over same sample multiple times for offline augmentation
    for i in range(num_offline_augs + 1):
        if augment := (i > 0):
            augmented_sample = {name: tensor.clone()
                                for name, tensor in sample.items()}
        else:
            augmented_sample = sample

        if augment:
            augmented_sample = augmented_sample  # TODO apply offline aug here

        for kind, center in centers:
            patch_sample = _crop_full_scan(
                augmented_sample,
                center,
                patch_size,
                pleura_signed_edt_pad_value=pleura_signed_edt_lower_cap,
                airway_signed_edt_pad_value=airway_signed_edt_lower_cap,
                vessel_signed_edt_pad_value=vessel_signed_edt_lower_cap,
                context_patch_scale=context_patch_scale,
            )

            # Form destination filenames and save patches as NIFTI
            attributes = {AUG: f'aug_{i}' if augment else 'no-aug',
                          CENTER: '_'.join(map(str, center))}
            dst_filenames = {key: template.format(
                **attributes) for key, template in dst_templates.items()}
            write_nifties(dst_filenames, patch_sample, AFFINE)


def _crop_full_scan(sample: TensorDict,
                    center: Tuple[int, int, int],
                    patch_size: Tuple[int, int, int],
                    pleura_signed_edt_pad_value: float = 0.0,
                    airway_signed_edt_pad_value: float = 0.0,
                    vessel_signed_edt_pad_value: float = 0.0,
                    context_patch_scale: Optional[Tuple[float, float, float]] = None) -> TensorDict:
    """Extract a patch centered at ``center`` with spatial size ``patch_size`` from ``sample``."""
    context_img = None
    if context_patch_scale is not None:
        context_img = crop_and_downsample_context_patch(
            sample[IMG],
            center,
            patch_size,
            context_patch_scale,
            pad_value=-1000.0,
        )

    transform = Compose([SpatialCropd(IMG_AND_SEGS, roi_center=center, roi_size=patch_size, allow_missing_keys=True),
                         SpatialPadd(IMG, patch_size, value=-1000),
                         SpatialPadd(DISCRETE_SEGS, patch_size,
                                     value=0, allow_missing_keys=True),
                         SpatialPadd([PLEURA_EDGE_DISTANCE_MAP],
                                     patch_size, value=0, allow_missing_keys=True),
                         SpatialPadd([PLEURA_SIGNED_EDT_DISTANCE_MAP], patch_size,
                                     value=pleura_signed_edt_pad_value, allow_missing_keys=True),
                         SpatialPadd([AIRWAY_SIGNED_EDT_DISTANCE_MAP], patch_size,
                                     value=airway_signed_edt_pad_value, allow_missing_keys=True),
                         SpatialPadd([VESSEL_SIGNED_EDT_DISTANCE_MAP], patch_size, value=vessel_signed_edt_pad_value, allow_missing_keys=True)])
    sample = _volumes_and_affine_to_metatensors(sample, affine_key=AFFINE)
    sample = transform(sample)
    sample = _metatensors_to_volumes_and_affine(sample, affine_key=AFFINE)
    if context_img is not None:
        sample[CONTEXT_IMG] = context_img

    return sample


def compute_pleura_edge_distance_map(true_seg: torch.Tensor, pleura_label: int = 1) -> torch.Tensor:
    """Compute full-scan pleura interior distance from the curved GT edge.

    The map stores zero outside the pleura and on pleura boundary voxels. Interior
    pleura voxels increase by voxel distance from the nearest non-pleura voxel.
    """
    from scipy.ndimage import distance_transform_edt
    import numpy as np

    squeeze_channel = true_seg.dim() == 4 and true_seg.shape[0] == 1
    seg = true_seg.squeeze(0) if squeeze_channel else true_seg
    pleura_mask = (seg == pleura_label).detach().cpu().numpy().astype(np.bool_)

    if pleura_mask.any():
        dist_inside = distance_transform_edt(pleura_mask).astype(np.float32)
        edge_dist = np.clip(dist_inside - 1.0, a_min=0.0, a_max=None)
        edge_dist[~pleura_mask] = 0.0
    else:
        edge_dist = np.zeros_like(pleura_mask, dtype=np.float32)

    result = torch.from_numpy(edge_dist).to(
        device=true_seg.device, dtype=torch.float32)
    return result.unsqueeze(0) if squeeze_channel else result


def compute_signed_edt_distance_map(true_seg: torch.Tensor,
                                    segmentation_fnames: Sequence[str],
                                    target_keywords: Sequence[str] | str,
                                    lower_cap: float = -20.0,
                                    affine: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute signed EDT with positive target voxels and capped negative background."""
    if lower_cap > 0:
        raise ValueError(f'lower_cap must be non-positive, got {lower_cap}')

    target_label = get_label_index_from_fnames(
        segmentation_fnames, target_keywords, background_offset=1)
    squeeze_channel = true_seg.dim() == 4 and true_seg.shape[0] == 1
    seg = true_seg.squeeze(0) if squeeze_channel else true_seg

    signed_shape = tuple(seg.shape)
    if target_label is None:
        signed = np.full(signed_shape, float(lower_cap), dtype=np.float32)
    else:
        target_mask = (seg == target_label).detach(
        ).cpu().numpy().astype(np.bool_)
        if not target_mask.any():
            signed = np.full(signed_shape, float(lower_cap), dtype=np.float32)
        else:
            sampling = spacing_from_affine(affine)
            inside = np.asarray(distance_transform_edt_gpu(
                target_mask, sampling=sampling), dtype=np.float32)
            outside = np.asarray(distance_transform_edt_gpu(
                ~target_mask, sampling=sampling), dtype=np.float32)
            signed = inside - outside
            signed = np.clip(signed, a_min=np.float32(lower_cap), a_max=None)

    result = torch.from_numpy(signed).to(
        device=true_seg.device, dtype=torch.float32)
    return result.unsqueeze(0) if squeeze_channel else result


def compute_pleura_signed_edt_distance_map(true_seg: torch.Tensor,
                                           segmentation_fnames: Sequence[str],
                                           lower_cap: float = -20.0,
                                           affine: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute signed pleura/lung EDT with positive pleura and capped negative background."""
    return compute_signed_edt_distance_map(
        true_seg,
        segmentation_fnames,
        ('pleura', 'lung'),
        lower_cap=lower_cap,
        affine=affine,
    )


def compute_airway_signed_edt_distance_map(true_seg: torch.Tensor,
                                           segmentation_fnames: Sequence[str],
                                           lower_cap: float = -20.0,
                                           affine: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute signed airway EDT with positive airway and capped negative background."""
    return compute_signed_edt_distance_map(true_seg, segmentation_fnames, 'airway', lower_cap=lower_cap, affine=affine)


def compute_vessel_signed_edt_distance_map(true_seg: torch.Tensor,
                                           segmentation_fnames: Sequence[str],
                                           lower_cap: float = -20.0,
                                           affine: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute signed vessel EDT with positive vessel and capped negative background."""
    return compute_signed_edt_distance_map(true_seg, segmentation_fnames, 'vessel', lower_cap=lower_cap, affine=affine)


def compute_fine_structure_mask(true_seg: torch.Tensor,
                                segmentation_fnames: Sequence[str],
                                fine_structure_masks: FineStructureMasksConfig) -> torch.Tensor:
    """Compute a single binary fine-structure mask from the configured target segmentations.

    The resulting mask is the logical AND of applying each configured mask function to
    its target segmentation(s). The output is a label map with values 0/1 and shape
    [1, D, H, W].
    """
    spatial_shape = true_seg.shape[-3:]
    combined_mask: Optional[torch.Tensor] = None

    for group in fine_structure_masks.iter_groups():
        per_target_masks: List[torch.Tensor] = []
        for seg_fname in group.targets:
            try:
                seg_index = segmentation_fnames.index(
                    seg_fname) + 1  # +1 because 0 is background
            except ValueError:
                logging.warning(
                    'Segmentation fname "%s" not found in %s, skipping fine structure mask target.',
                    seg_fname,
                    segmentation_fnames,
                )
                continue

            target_seg = (true_seg == seg_index).to(torch.float32)
            channel_mask = group.compute_mask(target_seg)
            if channel_mask.dim() == 4:
                channel_mask = channel_mask.squeeze(0)
            per_target_masks.append(channel_mask > 0)

        if not per_target_masks:
            continue

        group_mask = torch.stack(per_target_masks, dim=0).all(dim=0)
        combined_mask = group_mask if combined_mask is None else (
            combined_mask & group_mask)

    if combined_mask is None:
        combined_mask = torch.zeros(
            spatial_shape, dtype=torch.bool, device=true_seg.device)

    return combined_mask.to(torch.int16).unsqueeze(0)


def _make_keyed_inverter(transform: InvertibleTransform, transformed: TensorDict) -> Callable[..., torch.Tensor]:
    """Invert tensors using metadata and interpolation mode for their source key."""
    inverters = {
        key: _make_inverter(transform, value)
        for key, value in transformed.items()
        if key != AFFINE and isinstance(value, MetaTensor)
    }
    default = inverters[IMG]

    def inverter(tensor: torch.Tensor, *, key: str = IMG) -> torch.Tensor:
        return inverters.get(key, default)(tensor, key=key)

    return inverter


def _make_inverter(transform: InvertibleTransform, transformed: MetaTensor) -> Callable[..., torch.Tensor]:
    """Return an inverter using the interpolation mode configured for ``key``."""
    # Could not get monai.transforms.Invertd to work, not sure if it was adapted to monai 1.x
    # Instead, it is based on this: https://github.com/Project-MONAI/tutorials/blob/main/modules/inverse_transforms_and_test_time_augmentations.ipynb
    applied_operations = transformed.applied_operations
    affine = transformed.affine.clone()

    def inverter(tensor: torch.Tensor, *, key: str = IMG) -> torch.Tensor:
        with allow_missing_keys_mode(transform):
            metadata = {MetaKeys.ORIGINAL_CHANNEL_DIM: 0,
                        MetaKeys.SPACE: SpaceKeys.RAS}
            tensor_device = tensor.device if isinstance(
                tensor, torch.Tensor) else None
            affine_for_tensor = _move_tensors_to_device(affine, tensor_device)
            # Without the deepcopy, the inverter can only be called once because transform.inverse() removes items from applied_operations
            applied_operations_for_tensor = _move_tensors_to_device(
                deepcopy(applied_operations), tensor_device)
            metatensor = MetaTensor(
                tensor, affine_for_tensor, metadata, applied_operations_for_tensor)
            inverted = transform.inverse({key: metatensor})
            image = torch.as_tensor(inverted[key])

            return image

    return inverter


def _move_tensors_to_device(value: Any, device: Optional[torch.device]) -> Any:
    if device is None:
        return value
    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _move_tensors_to_device(item, device)
        return value
    if isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _move_tensors_to_device(item, device)
        return value
    if isinstance(value, tuple):
        return tuple(_move_tensors_to_device(item, device) for item in value)
    return value


def _validate_metatensors_affine(metatensors: Mapping[str, MetaTensor]) -> torch.Tensor:
    """Ensure all metatensors share the same affine and return it."""
    affines = []

    for metatensor in metatensors.values():
        affine = torch.as_tensor(metatensor.affine).to(torch.float32)
        affines.append(affine)

    affines = torch.stack(affines, dim=0)

    if torch.any(torch.abs(affines.min(0).values - affines.max(0).values) > 1e-6):
        raise AssertionError(
            'Got different affines in the same sample after applying MONAI transforms.')

    return affines[0]


def _metatensors_to_volumes_and_affine(metatensors: Mapping[str, MetaTensor], affine_key: str) -> TensorDict:
    """Convert MONAI MetaTensors back to plain torch tensors and copy the shared affine."""
    result = {}

    for key, metatensor in metatensors.items():
        result[key] = torch.as_tensor(metatensor)

    result[affine_key] = _validate_metatensors_affine(metatensors)

    return result


def _volumes_and_affine_to_metatensors(sample: TensorDict, affine_key: str) -> Dict[str, MetaTensor]:
    """Wrap plain tensors into MetaTensors so MONAI transforms can operate on them uniformly."""
    affine = sample[affine_key]
    result = {}

    for key in set(sample.keys()) - {affine_key, 'filename'}:
        volume = sample[key]
        metadata = {MetaKeys.ORIGINAL_CHANNEL_DIM: 0,
                    MetaKeys.SPACE: SpaceKeys.RAS}
        metatensor = MetaTensor(volume, affine, metadata)
        result[key] = metatensor

    return result
