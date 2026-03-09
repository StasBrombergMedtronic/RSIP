"""Example script for Medtronic vessel segmentation prediction.

This module demonstrates how to:
1) Build a segmentation pipeline with one main model and optional auxiliary models.
2) Run inference from a loaded `CTVolumeDataLoader` object.
3) Derive a filled lung mask from the predicted segmentation.
4) Save debug artifacts (`.npy` + NIfTI outputs).

The implementation intentionally preserves existing inference and postprocessing
logic while improving readability and maintainability.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy import ndimage

from evo.common.ct_volume_data import CTVolumeDataLoader
from evo.skeleton_graph.volume_tree import VolumeTree
from rsip.src.config import Config
from rsip.src.data import PRED_SEG_INDICES
from rsip.src.modules import ConvertCtVolumeToSample, SegmentationPipeline
from rsip.src.modules.io import convert_ctvolume_to_volume_and_affine, save_nifti_np
from rsip.src.utils.loggers import log_duration
from rsip.src.utils.volumes.mask_ops import (
    binary_closing_sphere_cupy,
    binary_fill_holes_cupy,
)
from useful_types import StrPath

AdditionalModelSpec = Tuple[StrPath, Union[StrPath, Config], str]


def predict_from_ctvolume_and_model_path(
    gpu: int,
    ctvolume: CTVolumeDataLoader,
    main_model_path: StrPath,
    main_config_path: Union[StrPath, Config],
    compute_centerlines: bool = True,
    split_lesions_to_ccs: bool = False,
    additional_models: Optional[List[AdditionalModelSpec]] = None,
    perform_postprocessing: bool = True,
    background_down_weight_factor: Optional[float] = 5.0,
) -> Union[Tuple[VolumeTree, np.ndarray], np.ndarray]:
    """Run vessel segmentation on a single CT volume.

    Args:
        gpu: GPU index used by the segmentation pipeline.
        ctvolume: Loaded CT volume object.
        main_model_path: Path to the main vessel segmentation model checkpoint.
        main_config_path: Path to main model config or a pre-loaded `Config`.
        compute_centerlines: Whether centerline tree output should be generated.
        split_lesions_to_ccs: Whether lesion connected-components splitting is enabled.
        additional_models: Optional list of model specs in the form
            (model_path, config_path_or_cfg, model_name).
        perform_postprocessing: Whether to run model postprocessing.
        background_down_weight_factor: Optional override for inference background
            class down-weighting.

    Returns:
        If `compute_centerlines` is True:
            (vessel centerline tree(s), Medtronic composite label map).
        If `compute_centerlines` is False:
            Medtronic composite label map.
    """
    def build_medtronic_labelmap(seg: np.ndarray, filled_lungmask: np.ndarray) -> np.ndarray:
        """Build output as 128*pleura + 1*vessels + 2*AW + lesion CC labels from 3.

        Expected class indices in `seg`:
            1 = lung/pleura, 2 = vessels, 3 = airway, >3 = lesions.
        """
        pleura_mask = filled_lungmask > 0
        vessel_mask = seg == 2
        airway_mask = seg == 3
        lesion_mask = seg > 3

        composite_labelmap = np.zeros(seg.shape, dtype=np.uint16)
        composite_labelmap += (pleura_mask.astype(np.uint16) * 128)
        composite_labelmap += vessel_mask.astype(np.uint16)
        composite_labelmap += (airway_mask.astype(np.uint16) * 2)

        lesion_cc_labels, lesion_cc_count = ndimage.label(lesion_mask, structure=np.ones((3, 3, 3), dtype=np.int8))
        if lesion_cc_count > 0:
            composite_labelmap += np.where(lesion_cc_labels > 0, lesion_cc_labels + 2, 0).astype(np.uint16)

        return composite_labelmap

    # Resolve configuration from either an already-loaded Config object or a path.
    main_cfg = main_config_path if isinstance(main_config_path, Config) else Config.from_path(main_config_path)

    # Build optional runtime overrides passed to each model in the pipeline.
    config_overrides = {}
    if background_down_weight_factor is not None:
        config_overrides['infer.background_down_weight_factor'] = background_down_weight_factor

    # Initialize the main segmentation pipeline and register the main model.
    prediction_pipeline = SegmentationPipeline(
        gpu,
        compute_centerlines=compute_centerlines,
        split_lesions_to_ccs=split_lesions_to_ccs,
        perform_postprocessing=perform_postprocessing
    ).set_main_model(
        main_cfg,
        main_model_path,
        **config_overrides
    )

    # Optionally attach additional models (e.g., lesion-focused model heads).
    for model_path, config_path, model_name in additional_models or []:
        cfg = config_path if isinstance(config_path, Config) else Config.from_path(config_path)
        prediction_pipeline.add_model(
            cfg,
            model_path,
            name=model_name,
            **config_overrides
        )

    # Convert CTVolume into the sample format expected by the segmentation pipeline.
    ctvolume_converter = ConvertCtVolumeToSample(save_input_as_nifti_path=None)
    sample = ctvolume_converter(ctvolume)

    # Run model inference and read the predicted segmentation tensor from the sample.
    prediction_pipeline(sample)
    volume_tree = getattr(sample, 'vessel_volume_trees', None)
    pred_array = sample.volumes[PRED_SEG_INDICES].squeeze(0).cpu().numpy()

    # Build a cleaned lung mask used by downstream processing / debugging outputs.
    with log_duration('Filling lungs'):
        lung_vessels_airways_mask = np.isin(pred_array, [1, 2, 3]).astype(np.float32)
        lung_mask = (pred_array == 1).astype(np.float32)
        closed_lungmask = binary_closing_sphere_cupy(lung_mask, 8)
        filled_lungmask = binary_fill_holes_cupy(closed_lungmask * lung_vessels_airways_mask)

    composite_labelmap = build_medtronic_labelmap(pred_array, filled_lungmask)

    # Return centerline trees only when explicitly requested.
    if compute_centerlines:
        return volume_tree, composite_labelmap
    else:
        return composite_labelmap




if __name__ == '__main__':
    # Example CT volume and model setup.
    ctvolume_root = Path('/NAS/Medical/Lungs/Medtronic/lung_seg/medtronic_compare_6vids/1.2.826.0.1.3680043.8.498.62256600686264424207794721375785699241')

    # Load the serialized CT volume bundle from disk.
    ctvolume = CTVolumeDataLoader().load(ctvolume_root / 'ctvolume')
    gpu_id = 1

    # Define model checkpoints/configs used for the main and optional auxiliary models.
    model_root = Path('/workspace/debug/models')
    model_name = 'unet_sw0.0_clean_vessels_v3'
    lesion_model_name = 'unet_luna_pt_dice_only'
    additional_models: List[AdditionalModelSpec] = [
        (
            model_root / f'{lesion_model_name}.ckpt',
            model_root / f'{lesion_model_name}.json',
            lesion_model_name,
        )
    ]
    perform_postprocessing = True
    background_down_weight_factor = 2.0
    compute_centerlines = False

    # Run one prediction call and branch only when unpacking outputs.
    prediction_result = predict_from_ctvolume_and_model_path(
        gpu=gpu_id,
        ctvolume=ctvolume,
        main_model_path=model_root / f'{model_name}.ckpt',
        main_config_path=model_root / f'{model_name}.json',
        additional_models=additional_models,
        compute_centerlines=compute_centerlines,
        perform_postprocessing=perform_postprocessing,
        background_down_weight_factor=background_down_weight_factor,
    )

    # Persist skeleton graphs only when centerline computation is enabled.
    if compute_centerlines:
        volume_tree_list, composite_labelmap = prediction_result

        for i, volume_tree in enumerate(volume_tree_list):
            volume_tree.write(ctvolume_root / f'skeleton_graph_128_{i}.graph')
    else:
        composite_labelmap = prediction_result

    # Save raw segmentation array as a compact debug artifact.
    np.save(ctvolume_root / 'seg.npy', {'seg': composite_labelmap})

    # Save NIfTI volumes for debug and visual inspection.

    # Recover source volume + affine from CTVolume representation for aligned NIfTI export.
    vol, affine = convert_ctvolume_to_volume_and_affine(ctvolume)
    vol = vol.detach().cpu().numpy()[0]
    affine = affine.detach().cpu().numpy()

    # Write original CT, predicted segmentation, and derived lung mask to disk.
    save_nifti_np(vol, affine, None, ctvolume_root / 'ctvolume.nii.gz')
    save_nifti_np(composite_labelmap, affine, None, ctvolume_root / 'pred_seg.nii.gz')