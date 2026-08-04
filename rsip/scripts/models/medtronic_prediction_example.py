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
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from evo.common.ct_volume_data import CTVolumeDataLoader
from evo.skeleton_graph.volume_tree import VolumeTree
from rsip.src.config import Config
from rsip.src.data import PRED_SEG_INDICES
from rsip.src.data.medtronic_labelmap_conversion import build_medtronic_labelmap
from rsip.src.modules import ConvertCtVolumeToSample, SegmentationPipeline
from rsip.src.modules.io import convert_ctvolume_to_volume_and_affine, save_nifti_np
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.loggers import log_duration
from rsip.src.utils.volumes.mask_ops import create_filled_lung_mask
from useful_types import StrPath

AdditionalModelSpec = Tuple[StrPath, Union[StrPath, Config], str]
INFERENCE_VALIDATION_CONTEXT = {'validate_prepared_training_data': False}


def predict_from_ctvolume_and_model_path(
    gpu: int,
    ctvolume: CTVolumeDataLoader,
    main_model_path: StrPath,
    main_config_path: Union[StrPath, Config],
    compute_centerlines: bool = True,
    split_lesions_to_ccs: bool = False,
    additional_models: Optional[List[AdditionalModelSpec]] = None,
    perform_postprocessing: bool = True,
    segmentation_weights: Optional[Sequence[float]] = None,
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
        segmentation_weights: Optional per-channel segmentation probability
            multipliers, including background. For a 5-channel model
            `(background, lung, vessels, airways, lesions)`, `[0.2, 1, 1, 1, 1]`
            matches the old background factor `5.0`.

    Returns:
        If `compute_centerlines` is True:
            (vessel centerline tree(s), Medtronic composite label map).
        If `compute_centerlines` is False:
            Medtronic composite label map.
    """
    # Resolve configuration from either an already-loaded Config object or a path.
    main_cfg = main_config_path if isinstance(
        main_config_path, Config) else Config.from_path(
            main_config_path,
            validation_context=INFERENCE_VALIDATION_CONTEXT,
    )

    # Build optional runtime overrides passed to each model in the pipeline.
    config_overrides = {}
    if segmentation_weights is not None:
        config_overrides['infer.segmentation_weights'] = segmentation_weights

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
        cfg = config_path if isinstance(
            config_path, Config) else Config.from_path(
                config_path,
                validation_context=INFERENCE_VALIDATION_CONTEXT,
        )
        prediction_pipeline.add_model(
            cfg,
            model_path,
            name=model_name,
            **config_overrides
        )

    # Convert CTVolume into the sample format expected by the segmentation pipeline.
    ctvolume_converter = ConvertCtVolumeToSample()
    sample = ctvolume_converter(ctvolume)

    # Run model inference and read the predicted segmentation tensor from the sample.
    prediction_pipeline(sample)
    volume_tree = getattr(sample, 'vessel_volume_trees', None)
    pred_array = sample.volumes[PRED_SEG_INDICES].squeeze(0).cpu().numpy()
    segmentation_fnames = tuple(
        sample.segmentation_fnames or main_cfg.data.segmentation_fnames)

    # Build a cleaned lung mask used by downstream processing / debugging outputs.
    with log_duration('Filling lungs'):
        lung_label = get_label_index_from_fnames(
            segmentation_fnames, ('lung', 'pleura'))
        if lung_label is None:
            filled_lungmask = np.zeros_like(pred_array, dtype=np.uint8)
        else:
            filled_lungmask = create_filled_lung_mask(
                pred_array,
                lung_label=lung_label,
                preserved_labels=tuple(range(1, len(segmentation_fnames) + 1)),
            )

    composite_labelmap = build_medtronic_labelmap(
        pred_array, filled_lungmask, segmentation_fnames)

    # Return centerline trees only when explicitly requested.
    if compute_centerlines:
        return volume_tree, composite_labelmap
    else:
        return composite_labelmap


if __name__ == '__main__':
    from rsip.scripts.models.metrics.evaluate import (
        CONFIG_PATH,
        BenchmarkConfig,
        read_json_file,
        resolve_model_artifacts,
    )

    # Example CT volume and model setup.
    ctvolume_root = Path(
        'C:/Users/Arie/Downloads/ver_AUG_2 lung segmentation delivery-20260803T093522Z-1-001/ver_AUG_2 lung segmentation delivery/data/arik_case/')

    # Load the serialized CT volume bundle from disk.
    ctvolume = CTVolumeDataLoader().load(ctvolume_root / 'ctvolume')
    gpu_id = 0

    # Resolve the default and cpm_seg_lesion_only models from metrics_config.json.
    main_model_path = Path(r'C:/Users/Arie/Desktop/mdt_lungs/mdt_lungs_src/rsip/models/annotation_fixed_vessels_pleura_no_edt_weighting_v2.ckpt')
    main_config_path = Path(r'C:/Users/Arie/Desktop/mdt_lungs/mdt_lungs_src/rsip/models/annotation_fixed_vessels_pleura_no_edt_weighting_v2.json')

    additional_model_name = 'cpm_seg_lesion_only'
    additional_model_path = Path(r'C:/Users/Arie/Desktop/mdt_lungs/mdt_lungs_src/rsip/models/cpm_seg_lesion_only_config.ckpt')
    additional_model_config_path = Path(r'C:/Users/Arie/Desktop/mdt_lungs/mdt_lungs_src/rsip/models/cpm_seg_lesion_only_config.json')

    additional_models = [
            (additional_model_path, 
            additional_model_config_path, 
            additional_model_name,)
        ]

    perform_postprocessing = True
    compute_centerlines = False

    # Run one prediction call and branch only when unpacking outputs.
    prediction_result = predict_from_ctvolume_and_model_path(
        gpu=gpu_id,
        ctvolume=ctvolume,
        main_model_path=main_model_path,
        main_config_path=main_config_path,
        additional_models=additional_models,
        compute_centerlines=compute_centerlines,
        perform_postprocessing=perform_postprocessing,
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
    save_nifti_np(composite_labelmap, affine, None,
                  ctvolume_root / 'pred_seg.nii.gz')
