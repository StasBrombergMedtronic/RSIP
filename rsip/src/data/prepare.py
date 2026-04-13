from typing import Dict, Mapping, Tuple, Optional, Callable, Hashable, List, Any, Sequence
import logging
from itertools import repeat
from copy import deepcopy

from useful_types import StrPath
from pathlib import Path
import torch

from monai.config.type_definitions import NdarrayOrTensor
from monai.utils.enums import MetaKeys, SpaceKeys
from monai.data import MetaTensor
from monai.transforms.utils import allow_missing_keys_mode
from monai.transforms import Compose, Orientationd, Spacingd, SpatialCropd, InvertibleTransform, SpatialPadd, Identityd

from rsip.src.typings import TensorDict
from rsip.src.utils.io import read_scans, write_nifties, read_nifti, write_nifti
from rsip.src.utils.nrrd_io import merge_segment_masks, nrrd_affine_to_ras, parse_segment_definitions, read_nrrd
from rsip.src.utils.geometry import sample_points_on_segmentation, roi_centers
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.volumes.label_filtering import filter_vessels_outside_pleura
from rsip.src.utils.volumes.lesion_filtering import filter_lesion_mask
from rsip.src.utils.volumes.mask_ops import spacing_from_affine
from rsip.src.utils.config_base import DynamicFunction
from rsip.src.config import FineStructureMasksConfig

from .keys import IMG, TRUE_SEG_INDICES, AFFINE, INPUT_SEG_INDICES, FINE_STRUCTURE_MASK
from .patterns import AUG, CENTER


# MONAI's Identityd is not invertible, even though it is trivial to invert
class Identityd(Identityd, InvertibleTransform):
    def inverse(self, data: Mapping[Hashable, NdarrayOrTensor]) -> dict[Hashable, NdarrayOrTensor]:
        return dict(data)


SEGS = [TRUE_SEG_INDICES, INPUT_SEG_INDICES, FINE_STRUCTURE_MASK]
IMG_AND_SEGS = [IMG, *SEGS]
_OVERLAP_SEG_NRRD_NAME = 'lesions_overlap.seg.nrrd'
_OVERLAP_EXCLUDED_NAME_FRAGMENTS = ('maybe', 'not a nodule')


def create_sample_w_all_input_segs(sample: Mapping[str, StrPath], true_seg_filenames: List[StrPath]) -> Mapping[str, StrPath]:
    """Return a copy of ``sample`` that includes each ground-truth segmentation keyed by filename.

    MONAI's transforms expect every tensor that should undergo the same spatial operations to reside in the
    same dictionary. During preparation we therefore duplicate every segmentation path so it can be read
    alongside the CT volume and later remapped to a single label volume.
    """
    sample_w_all_input_segs = deepcopy(sample)
    for true_seg_fname in true_seg_filenames:
        sample_w_all_input_segs[Path(true_seg_fname).name] = true_seg_fname
    del sample_w_all_input_segs[TRUE_SEG_INDICES]
    return sample_w_all_input_segs

def seg_fnames_to_seg_tensor(true_seg_filenames: List[StrPath], sample_w_all_input_segs: Mapping[str,Any]) -> torch.Tensor:
    """Convert the per-structure segmentation volumes into a single multi-class tensor."""
    seg_tensor = torch.zeros_like(sample_w_all_input_segs[IMG], dtype=torch.int16)
    for i,true_seg_fname in enumerate(true_seg_filenames):
        seg_vol = sample_w_all_input_segs[Path(true_seg_fname).name]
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
        lesion_target_index = next(i for i, name in enumerate(segmentation_fnames) if 'lesion' in name.lower())
    except StopIteration:
        logging.warning('Lesions rule requested but no lesion entry found in segmentation_fnames, skipping lesions consensus.')
        return

    if lesion_target_index >= len(true_seg_filenames):
        logging.warning('Lesions rule requested but true_seg_filenames lacks the configured lesion target, skipping lesions consensus.')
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
        func_name = getattr(getattr(lesions_rule_fn, 'func', lesions_rule_fn), '__name__', str(lesions_rule_fn))
        logging.warning(f'Failed applying lesions rule "{func_name}" for {target_path}: {exc}')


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
        logging.warning(f'Lesion files {lesion_sources} have mismatched shapes, skipping consensus for {target_path}.')
        return

    base_affine = affines[0]
    if any(not torch.allclose(base_affine, affine) for affine in affines[1:]):
        logging.warning(f'Lesion files {lesion_sources} have mismatched affines, skipping consensus for {target_path}.')
        return

    votes = torch.stack([(volume > 0).to(torch.int16) for volume in volumes], dim=0).sum(dim=0)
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
    result to ``target_path``. If the NRRD file is absent, the rule falls back
    to full consensus across the provided lesion NIfTI source files.
    """
    nrrd_path = target_path.parent / _OVERLAP_SEG_NRRD_NAME
    if not nrrd_path.exists():
        logging.warning(
            f'Overlap lesion rule requested but NRRD file was not found: {nrrd_path}. '
            'Falling back to full consensus.'
        )
        write_full_consensus(target_path, lesion_sources)
        return

    segmentation, header = read_nrrd(nrrd_path)
    segments = parse_segment_definitions(header)
    included_segments = [
        segment for segment in segments
        if not _segment_name_contains_any(segment.name, _OVERLAP_EXCLUDED_NAME_FRAGMENTS)
    ]
    mask = merge_segment_masks(segmentation, header, included_segments)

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
    lower_name = name.lower()
    return any(fragment in lower_name for fragment in fragments)


def normalize_orientation(sample: TensorDict, orientation: str) -> Tuple[TensorDict, Callable[[torch.Tensor], torch.Tensor]]:
    """Reorient the sample to the requested axis order and return an inverter for later use."""
    sample = _volumes_and_affine_to_metatensors(sample, affine_key=AFFINE)
    transform = Orientationd(IMG_AND_SEGS, orientation, allow_missing_keys=True)
    sample['image'] = sample['image'].to(torch.float32)  # Orientationd requires float input
    sample = transform(sample)
    inverter = _make_inverter(transform, sample[IMG])
    sample = _metatensors_to_volumes_and_affine(sample, affine_key=AFFINE)

    return sample, inverter


def normalize_spacing(sample: TensorDict, spacing: Optional[Tuple[float, float, float]]) -> Tuple[TensorDict, Callable[[torch.Tensor], torch.Tensor]]:
    """Resample the sample to ``spacing`` (if provided) and return an inverter for later use."""
    sample = _volumes_and_affine_to_metatensors(sample, affine_key=AFFINE)

    if spacing:
        transform = Spacingd(IMG_AND_SEGS, spacing, mode=['bilinear', 'nearest', 'nearest'], allow_missing_keys=True)
    else:
        transform = Identityd(IMG_AND_SEGS, allow_missing_keys=True)

    sample = transform(sample)
    inverter = _make_inverter(transform, sample[IMG])
    sample = _metatensors_to_volumes_and_affine(sample, affine_key=AFFINE)

    return sample, inverter


def _filter_lesion_labels(true_seg: torch.Tensor,
                          segmentation_fnames: Sequence[str],
                          affine: torch.Tensor) -> torch.Tensor:
    """Apply the shared lesion eligibility rule before lesion-guided patch sampling."""
    lesion_label = get_label_index_from_fnames(segmentation_fnames, 'lesion', background_offset=1)
    if lesion_label is None:
        return true_seg

    lesion_mask = (true_seg == lesion_label)
    filtered_lesion_mask = filter_lesion_mask(
        lesion_mask.detach().cpu().numpy(),
        spacing=spacing_from_affine(affine),
    )

    filtered_lesion_tensor = torch.as_tensor(filtered_lesion_mask, device=true_seg.device)
    if lesion_mask.ndim == 4 and lesion_mask.shape[0] == 1:
        filtered_lesion_tensor = filtered_lesion_tensor.unsqueeze(0)

    filtered_seg = true_seg.clone()
    filtered_seg[filtered_seg == lesion_label] = 0
    filtered_seg[filtered_lesion_tensor] = lesion_label
    return filtered_seg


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
                 patch_overlap: Optional[int],
                 num_offline_augs: int,
                 minimal_segmentation_percentage_in_patch: float,
                 fine_structure_masks: Optional[FineStructureMasksConfig] = None) -> None:
    """Prepare a single CT + segmentation sample into normalized, patchable tensors.

    The function reads every raw volume, applies spacing/orientation normalization, samples patch centers,
    and writes the resulting patches to disk.
    """
    SLIDING_WINDOW = 'sliding-window'
    ON_SEGMENTATION = 'on-segmentation'
    ON_BG = 'on-bg'

    if len(dst_templates) not in {2, 3, 4}:
        raise ValueError(f'dst_templates should be of length 2, 3, or 4. Got {dst_templates} instead.')

    # Load and preprocess raw image and segmentation volumes
    ct_filename = sample[IMG]
    true_seg_filenames = sample[TRUE_SEG_INDICES]
    apply_lesions_rule(true_seg_filenames, segmentation_fnames, lesions_rule)
    # sample_w_all_input_segs = deepcopy(sample)
    # for true_seg_fname in true_seg_filenames:
    #     sample_w_all_input_segs[Path(true_seg_fname).name] = true_seg_fname
    # del sample_w_all_input_segs[TRUE_SEG_INDICES]
    sample_w_all_input_segs = create_sample_w_all_input_segs(sample, true_seg_filenames)

    try:
        sample_w_all_input_segs: TensorDict = read_scans(sample_w_all_input_segs, affine_key=AFFINE)
    except RuntimeError as e:
        logging.warning(f'Failed loading case due to: {e}')
        return

    #build TRUE_SEG_INDICES
    #sample[TRUE_SEG_INDICES] = torch.zeros_like(sample_w_all_input_segs[IMG], dtype=torch.int16)
    #for i,true_seg_fname in enumerate(true_seg_filenames):
    #    sample[TRUE_SEG_INDICES][sample_w_all_input_segs[Path(true_seg_fname).name]>0] = (i+1)
    sample[TRUE_SEG_INDICES] = seg_fnames_to_seg_tensor(true_seg_filenames, sample_w_all_input_segs)
    
    sample[IMG] = sample_w_all_input_segs[IMG]
    sample[AFFINE] = sample_w_all_input_segs[AFFINE]

    sample, _ = normalize_spacing(sample, spacing)
    sample, _ = normalize_orientation(sample, orientation)
    sample[TRUE_SEG_INDICES] = filter_vessels_outside_pleura(sample[TRUE_SEG_INDICES], segmentation_fnames)
    sample[TRUE_SEG_INDICES] = _filter_lesion_labels(sample[TRUE_SEG_INDICES], segmentation_fnames, sample[AFFINE])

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

    # TODO remove this after label mapper has been created
    if sample[TRUE_SEG_INDICES].float().max().item() > 10.0:
        found_labels = sample[TRUE_SEG_INDICES].unique().numpy().tolist()
        logging.warning(
            f'Found labels {found_labels} which are not supported yet in file {ct_filename}'
        )
        return

    # Create patch centers
    centers = []

    if patch_overlap is not None:
        shape = tuple(sample[IMG].shape[1:])
        all_centers = roi_centers(patch_size, patch_overlap, shape)
        centers.extend(zip(repeat(SLIDING_WINDOW), all_centers))
        no_aaorta_centers = roi_centers(patch_size, patch_overlap*4, (torch.tensor(shape)*torch.tensor([1, 1, 0.9])).int(), offset=(0, 0, int(shape[2]*0.1)))
        centers.extend(zip(repeat(SLIDING_WINDOW), no_aaorta_centers))

    if num_patches_per_label is not None:
        lbl_to_num_patches_mapping = {lbl_ind: num_patches_per_label[lbl_name] for lbl_ind, lbl_name in enumerate(segmentation_fnames)}
        random_displacement = tuple(  int(sz*0.5*0.9) for sz in patch_size  )
        on_segmentation_centers = sample_points_on_segmentation(sample[TRUE_SEG_INDICES], lbl_to_num_patches_mapping, random_displacement, min_voxel_count)
        centers.extend(zip(repeat(ON_SEGMENTATION), on_segmentation_centers))

    on_bg_centers = sample_points_on_segmentation(sample[TRUE_SEG_INDICES], {0:num_bg_patches}) #add bg samples
    centers.extend(zip(repeat(ON_BG), on_bg_centers))

    # Iterate over same sample multiple times for offline augmentation
    for i in range(num_offline_augs + 1):
        if augment := (i > 0):
            augmented_sample = {name: tensor.clone() for name, tensor in sample.items()}
        else:
            augmented_sample = sample

        if augment:
            augmented_sample = augmented_sample  # TODO apply offline aug here

        for kind, center in centers:
            patch_sample = _crop_full_scan(augmented_sample, center, patch_size)

            if (kind == SLIDING_WINDOW) and (patch_sample[TRUE_SEG_INDICES].to(torch.float32).gt(0).to(torch.float32).mean() <= minimal_segmentation_percentage_in_patch):
                continue

            # Form destination filenames and save patches as NIFTI
            attributes = {AUG: f'aug_{i}' if augment else 'no-aug', CENTER: '_'.join(map(str, center))}
            dst_filenames = {key: template.format(**attributes) for key, template in dst_templates.items()}
            write_nifties(dst_filenames, patch_sample, AFFINE)


def _crop_full_scan(sample: TensorDict, center: Tuple[int, int, int], patch_size: Tuple[int, int, int]) -> TensorDict:
    """Extract a patch centered at ``center`` with spatial size ``patch_size`` from ``sample``."""
    transform = Compose([SpatialCropd(IMG_AND_SEGS, roi_center=center, roi_size=patch_size, allow_missing_keys=True),
                         SpatialPadd(IMG, patch_size, value=-1000),
                         SpatialPadd(SEGS, patch_size, value=0, allow_missing_keys=True)])
    sample = _volumes_and_affine_to_metatensors(sample, affine_key=AFFINE)
    sample = transform(sample)
    sample = _metatensors_to_volumes_and_affine(sample, affine_key=AFFINE)

    return sample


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
                seg_index = segmentation_fnames.index(seg_fname) + 1  # +1 because 0 is background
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
        combined_mask = group_mask if combined_mask is None else (combined_mask & group_mask)

    if combined_mask is None:
        combined_mask = torch.zeros(spatial_shape, dtype=torch.bool, device=true_seg.device)

    return combined_mask.to(torch.int16).unsqueeze(0)


def _make_inverter(transform: InvertibleTransform, transformed: MetaTensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a callable that inverts ``transform`` using the metadata stored in ``transformed``."""
    # Could not get monai.transforms.Invertd to work, not sure if it was adapted to monai 1.x
    # Instead, it is based on this: https://github.com/Project-MONAI/tutorials/blob/main/modules/inverse_transforms_and_test_time_augmentations.ipynb
    applied_operations = transformed.applied_operations
    affine = transformed.affine.clone()

    def inverter(tensor: torch.Tensor) -> torch.Tensor:
        with allow_missing_keys_mode(transform):
            metadata = {MetaKeys.ORIGINAL_CHANNEL_DIM: 0, MetaKeys.SPACE: SpaceKeys.RAS}
            metatensor = MetaTensor(tensor, affine, metadata, deepcopy(applied_operations))  # Without the deepcopy, the inverter can only be called once because transform.inverse() removes items from applied_operations
            inverted = transform.inverse({IMG: metatensor})
            image = torch.as_tensor(inverted[IMG])

            return image

    return inverter


def _validate_metatensors_affine(metatensors: Mapping[str, MetaTensor]) -> torch.Tensor:
    """Ensure all metatensors share the same affine and return it."""
    affines = []

    for metatensor in metatensors.values():
        affine = torch.as_tensor(metatensor.affine).to(torch.float32)
        affines.append(affine)

    affines = torch.stack(affines, dim=0)

    if torch.any(torch.abs(affines.min(0).values - affines.max(0).values) > 1e-6):
        raise AssertionError('Got different affines in the same sample after applying MONAI transforms.')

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
        metadata = {MetaKeys.ORIGINAL_CHANNEL_DIM: 0, MetaKeys.SPACE: SpaceKeys.RAS}
        metatensor = MetaTensor(volume, affine, metadata)
        result[key] = metatensor

    return result


