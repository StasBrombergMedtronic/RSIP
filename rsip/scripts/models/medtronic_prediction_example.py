import numpy as np
from rsip.src.modules import SegmentationPipeline, SampleToVolumeTreeAndArray, ConvertCtVolumeToSample
from rsip.src.modules.postprocessing import post_process_segmentation
from rsip.src.modules.typings import PipelineSample
from rsip.src.data import PRED_SEG_INDICES, PRED_SEG_PROBS, IMG

from typing import Union, Tuple
from pathlib import Path
import torch

from useful_types import StrPath
from rsip.src.config import Config
from evo.skeleton_graph.volume_tree import VolumeTree
from evo.common.ct_volume_data import CTVolumeDataLoader

from rsip.src.utils.loggers import log_duration
from rsip.src.utils.volumes.mask_ops import binary_closing_sphere_cupy,binary_fill_holes_cupy

from rsip.src.modules.io import convert_ctvolume_to_volume_and_affine, save_nifti_np

def predict_from_ctvolume_and_model_path(gpu: int,
                                         ctvolume: CTVolumeDataLoader,
                                         model_path: StrPath,
                                         config_path: Union[StrPath, Config],
                                         compute_centerlines:bool = True,
                                         split_lesions_to_ccs:bool = False,
                                         lesion_model_path: Union[StrPath, None] = None,
                                         lesion_config_path: Union[StrPath, Config, None] = None) -> Union[Tuple[VolumeTree, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:

    """This function performs vessel segmentation on a single CT volume using the given model path.

    Args:
        gpu: Index of GPU to be used for vessel segmentation.
        ctvolume: Path to input CT volume file.
        model_path: Path to vessel segmentation main model file.
        config_path: Path to vessel segmentation main model's configuration file or a pre-loaded Config instance.
        lesion_model_path: Optional path to lesion segmentation model file.
        lesion_config_path: Optional path to lesion model's configuration file or a pre-loaded Config instance.


    Returns:
        vessel centerline tree
        predicted segmentation volume as a numpy array.
    """
    ctvolume_converter = ConvertCtVolumeToSample(save_input_as_nifti_path=None)
    cfg = config_path if isinstance(config_path, Config) else Config.from_path(config_path)
    prediction_pipeline = SegmentationPipeline(
        gpu,
        compute_centerlines=compute_centerlines,
        split_lesions_to_ccs=split_lesions_to_ccs,
        perform_postprocessing=False
    ).set_main_model(cfg, model_path,**{'infer.background_down_weight_factor':5.0})
    sample_back_converter = SampleToVolumeTreeAndArray(save_input_as_nifti_dir=None)

    sample = ctvolume_converter(ctvolume)
    prediction_pipeline(sample)
    volume_tree, pred_array = sample_back_converter(sample)

    # If lesion model is provided, run it and overwrite label 4 with lesion model's label 1
    if lesion_model_path is not None and lesion_config_path is not None:
        lesion_cfg = lesion_config_path if isinstance(lesion_config_path, Config) else Config.from_path(lesion_config_path)
        lesion_pipeline = SegmentationPipeline(
            gpu,
            compute_centerlines=False,
            split_lesions_to_ccs=False,
            perform_postprocessing=False
        ).set_main_model(lesion_cfg, lesion_model_path,**{'infer.background_down_weight_factor':5.0})
        
        # Create a fresh sample for lesion prediction
        lesion_sample = ctvolume_converter(ctvolume)
        lesion_pipeline(lesion_sample)
        _, lesion_pred_array = sample_back_converter(lesion_sample)
        
        # Add lesion predictions to the main prediction
        pred_array[lesion_pred_array == 1] = 4

    # Apply post-processing on combined predictions
    # Create a PipelineSample for post-processing (reuse IMG and affine from original sample)
    post_sample = PipelineSample(
        volumes={
            PRED_SEG_INDICES: torch.from_numpy(pred_array).unsqueeze(0),
            IMG: sample.volumes[IMG],
            PRED_SEG_PROBS: sample.volumes[PRED_SEG_PROBS]
        },
        affine=sample.affine
    )
    
    # Get segmentation class names from config
    segmentation_fnames = cfg.data.segmentation_fnames
    
    # Post-process the combined segmentation
    binary_mode = getattr(cfg.train, 'binary_mode', False)
    with log_duration('Post-processing'):
        # Post-process the combined segmentation
        post_sample = post_process_segmentation(
            post_sample, 
            segmentation_fnames, 
            split_lesions_to_ccs,
            binary_mode
        )
    
    # Extract post-processed prediction
    pred_array = post_sample.volumes[PRED_SEG_INDICES].squeeze(0).cpu().numpy()
    
    with log_duration('Filling lungs'):
        lung_vessels_airways_mask = np.isin(pred_array, [1, 2, 3]).astype(np.float32)
        lung_mask = (pred_array == 1).astype(np.float32)
        closed_lungmask = binary_closing_sphere_cupy(lung_mask, 8)
        filled_lungmask = binary_fill_holes_cupy(closed_lungmask * lung_vessels_airways_mask)

    if compute_centerlines:
        return volume_tree, pred_array, filled_lungmask

    else:
        return pred_array, filled_lungmask




if __name__ == '__main__':
    ctvolume_root = Path('/workspace/debug/ctvolumes/medtronic_mail')
    ctvolume = CTVolumeDataLoader().load(ctvolume_root/'ctvolume')

    model_root = Path('/workspace/debug/models')
    model_name= 'unet_sw0.0_clean_vessels'
    lesion_model_name= 'unet_pt_luna_ftl'

    compute_centerlines = False
    if compute_centerlines:
        volume_tree_list, seg, filled_lungmask = predict_from_ctvolume_and_model_path(gpu=0,
                                                                ctvolume=ctvolume,
                                                                model_path=model_root/f'{model_name}.ckpt',
                                                                config_path=model_root/f'{model_name}.json',
                                                                lesion_model_path=model_root/f'{lesion_model_name}.ckpt',
                                                                lesion_config_path=model_root/f'{lesion_model_name}.json',
                                                                compute_centerlines=compute_centerlines)

        for i, volume_tree in enumerate(volume_tree_list):
            volume_tree.write(ctvolume_root / f'skeleton_graph_128_{i}.graph')
    else:
        seg, filled_lungmask = predict_from_ctvolume_and_model_path(gpu=0,
                                                    ctvolume=ctvolume,
                                                    model_path=model_root/f'{model_name}.ckpt',
                                                    config_path=model_root/f'{model_name}.json',
                                                    lesion_model_path=model_root/f'{lesion_model_name}.ckpt',
                                                    lesion_config_path=model_root/f'{lesion_model_name}.json',
                                                    compute_centerlines=compute_centerlines)

    np.save(ctvolume_root/'seg.npy', {'seg': seg})
    # #save nifti for debug

    vol, affine = convert_ctvolume_to_volume_and_affine(ctvolume)
    vol = vol.detach().cpu().numpy()[0]
    affine = affine.detach().cpu().numpy()
    save_nifti_np(vol, affine, None, ctvolume_root/'ctvolume.nii.gz')
    save_nifti_np(seg.astype(np.int8), affine, None, ctvolume_root/'pred_seg.nii.gz')
    save_nifti_np(filled_lungmask.astype(np.int8), affine, None, ctvolume_root/'filled_lungs.nii.gz')