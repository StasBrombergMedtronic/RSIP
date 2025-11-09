from typing import Dict, Mapping, Tuple, Optional, Callable, Hashable, List, Any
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
from rsip.src.utils.io import read_scans, write_nifties
from rsip.src.utils.geometry import sample_points_on_segmentation, roi_centers

from .keys import IMG, TRUE_SEG_INDICES, AFFINE, INPUT_SEG_INDICES
from .patterns import AUG, CENTER


# MONAI's Identityd is not invertible, even though it is trivial to invert
class Identityd(Identityd, InvertibleTransform):
    def inverse(self, data: Mapping[Hashable, NdarrayOrTensor]) -> dict[Hashable, NdarrayOrTensor]:
        return dict(data)


SEGS = [TRUE_SEG_INDICES, INPUT_SEG_INDICES]
IMG_AND_SEGS = [IMG, *SEGS]


def create_sample_w_all_input_segs(sample: Mapping[str, StrPath], true_seg_filenames: List[StrPath]) -> Mapping[str, StrPath]:
    sample_w_all_input_segs = deepcopy(sample)
    for true_seg_fname in true_seg_filenames:
        sample_w_all_input_segs[Path(true_seg_fname).name] = true_seg_fname
    del sample_w_all_input_segs[TRUE_SEG_INDICES]
    return sample_w_all_input_segs

def seg_fnames_to_seg_tensor(true_seg_filenames: List[StrPath], sample_w_all_input_segs: Mapping[str,Any]) -> torch.Tensor:
    seg_tensor = torch.zeros_like(sample_w_all_input_segs[IMG], dtype=torch.int16)
    for i,true_seg_fname in enumerate(true_seg_filenames):
        seg_tensor[sample_w_all_input_segs[Path(true_seg_fname).name]>0] = (i+1)
    return seg_tensor


def normalize_orientation(sample: TensorDict, orientation: str) -> Tuple[TensorDict, Callable[[torch.Tensor], torch.Tensor]]:
    sample = _volumes_and_affine_to_metatensors(sample, affine_key=AFFINE)
    transform = Orientationd(IMG_AND_SEGS, orientation, allow_missing_keys=True)
    sample = transform(sample)
    inverter = _make_inverter(transform, sample[IMG])
    sample = _metatensors_to_volumes_and_affine(sample, affine_key=AFFINE)

    return sample, inverter


def normalize_spacing(sample: TensorDict, spacing: Optional[Tuple[float, float, float]]) -> Tuple[TensorDict, Callable[[torch.Tensor], torch.Tensor]]:
    sample = _volumes_and_affine_to_metatensors(sample, affine_key=AFFINE)

    if spacing:
        transform = Spacingd(IMG_AND_SEGS, spacing, mode=['bilinear', 'nearest', 'nearest'], allow_missing_keys=True)
    else:
        transform = Identityd(IMG_AND_SEGS, allow_missing_keys=True)

    sample = transform(sample)
    inverter = _make_inverter(transform, sample[IMG])
    sample = _metatensors_to_volumes_and_affine(sample, affine_key=AFFINE)

    return sample, inverter


def prepare_case(sample: Mapping[str, StrPath],
                 dst_templates: Mapping[str, str],
                 orientation: str,
                 spacing: Optional[Tuple[float, float, float]],
                 patch_size: Tuple[int, int, int],
                 segmentation_fnames: List[str],
                 num_patches_per_label: Optional[Mapping[int, int]],
                 num_bg_patches: Optional[int],
                 patch_overlap: Optional[int],
                 num_offline_augs: int,
                 minimal_segmentation_percentage_in_patch: float) -> None:
    SLIDING_WINDOW = 'sliding-window'
    ON_SEGMENTATION = 'on-segmentation'
    ON_BG = 'on-bg'

    if len(dst_templates) not in {2, 3}:
        raise ValueError(f'dst_templates should be of length 2 or 3. Got {dst_templates} instead.')

    # Load and preprocess raw image and segmentation volumes
    ct_filename = sample[IMG]
    true_seg_filenames = sample[TRUE_SEG_INDICES]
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
        on_segmentation_centers = sample_points_on_segmentation(sample[TRUE_SEG_INDICES], lbl_to_num_patches_mapping)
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
    transform = Compose([SpatialCropd(IMG_AND_SEGS, roi_center=center, roi_size=patch_size, allow_missing_keys=True),
                         SpatialPadd(IMG, patch_size, value=-1000),
                         SpatialPadd(SEGS, patch_size, value=0, allow_missing_keys=True)])
    sample = _volumes_and_affine_to_metatensors(sample, affine_key=AFFINE)
    sample = transform(sample)
    sample = _metatensors_to_volumes_and_affine(sample, affine_key=AFFINE)

    return sample


def _make_inverter(transform: InvertibleTransform, transformed: MetaTensor) -> Callable[[torch.Tensor], torch.Tensor]:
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
    affines = []

    for metatensor in metatensors.values():
        affine = torch.as_tensor(metatensor.affine).to(torch.float32)
        affines.append(affine)

    affines = torch.stack(affines, dim=0)

    if torch.any(torch.abs(affines.min(0).values - affines.max(0).values) > 1e-6):
        raise AssertionError('Got different affines in the same sample after applying MONAI transforms.')

    return affines[0]


def _metatensors_to_volumes_and_affine(metatensors: Mapping[str, MetaTensor], affine_key: str) -> TensorDict:
    result = {}

    for key, metatensor in metatensors.items():
        result[key] = torch.as_tensor(metatensor)

    result[affine_key] = _validate_metatensors_affine(metatensors)

    return result


def _volumes_and_affine_to_metatensors(sample: TensorDict, affine_key: str) -> Dict[str, MetaTensor]:
    affine = sample[affine_key]
    result = {}

    for key in set(sample.keys()) - {affine_key, 'filename'}:
        volume = sample[key]
        metadata = {MetaKeys.ORIGINAL_CHANNEL_DIM: 0, MetaKeys.SPACE: SpaceKeys.RAS}
        metatensor = MetaTensor(volume, affine, metadata)
        result[key] = metatensor

    return result
