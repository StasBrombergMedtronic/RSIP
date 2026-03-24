import torch

from rsip.src.modules import ReadVolumes, SegmentationPipeline, PipelineSample, Module
from typing import List
import os
from warnings import warn
from loop import loop_over
from rsip.src.utils.data_manager import DataManager
from rsip.src.data import IMG, RAW_IMG_PATTERN, RAW_SEG_PATTERN_BASE
from rsip.src.data import PRED_SEG_INDICES
from rsip.src.utils.pytorch.metrics import binarize, compute_dice_monai, compute_dice

#large_files_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'large_test_files')
large_files_root = '/projects/mdt_lungs_seg/hdd/large_test_files'

test_data_folder = os.path.join(large_files_root, 'data')

main_model_path = os.path.join(large_files_root, 'models','unet_sw0.0_clean_vessels_v3.ckpt')
main_config_path = os.path.join(large_files_root, 'models','unet_sw0.0_clean_vessels_v3.json')

additional_models = [(
    os.path.join(large_files_root, 'models','unet_luna_pt_dice_only.ckpt'),
    os.path.join(large_files_root, 'models','unet_luna_pt_dice_only.json'),
    'unet_luna_pt_dice_only'
)]

def test_prediction():
    src_directory = test_data_folder
    data_manager = DataManager().add_src(src_directory, [RAW_IMG_PATTERN, RAW_SEG_PATTERN_BASE+'/lung_tissue_seg.nii.gz'])
    records = data_manager.discover_src_paths()

    if not records:
        warn(
            f'Unable to locate image files at {os.path.join(src_directory, RAW_IMG_PATTERN)}')

    if len(records) == 0:
        return 0

    if len(records) > 0:
        records = loop_over(records).show_progress(total=len(records), desc='Predicting')

    gpu=0
    segmentation_pipeline = SegmentationPipeline(gpu, None, None,
                                                 compute_centerlines=False,
                                                 split_lesions_to_ccs=True,
                                                 perform_postprocessing=True)

    segmentation_pipeline.set_main_model(main_config_path, main_model_path)

    for model_path, config_path, model_name in additional_models or []:
        segmentation_pipeline.add_model(config_path,
                                        model_path,
                                        name=model_name)

    pipeline: List[Module] = [ReadVolumes(),segmentation_pipeline]

    for attributes, [img_filename, lung_tissue_filename] in records:
        sample = PipelineSample(
            volumes={IMG: img_filename}, attributes=attributes)

        gt_sample = PipelineSample(
            volumes={'lung_tissue': lung_tissue_filename}, attributes=attributes)

        for module in pipeline:
            module(sample)

        #from rsip.src.utils.io import write_nifti
        #debug_dir = 'C:/Users/Arie/Desktop/mdt_lungs/test_data_nii_debug'
        #os.makedirs(debug_dir, exist_ok=True)
        ## Save the predicted segmentation for debugging purposes as nifti
        #pred_seg_path = os.path.join(debug_dir, f'{attributes["case_id"]}_pred_seg.nii.gz')
        #sample.volumes[PRED_SEG_INDICES] = binarize(sample.volumes[PRED_SEG_INDICES], threshold=0.5)
        #write_nifti(pred_seg_path, sample.volumes[PRED_SEG_INDICES], sample.affine)
        #print(f'Saved predicted segmentation to {pred_seg_path}')

        ReadVolumes()(gt_sample)
        lung_tissue_dice = compute_dice(gt_sample.volumes['lung_tissue'][:,torch.newaxis], sample.volumes[PRED_SEG_INDICES][:,torch.newaxis], num_classes=2)
        # print(f'Case {attributes["case_id"]} - Lung Tissue Dice: {lung_tissue_dice:.4f}')
        assert lung_tissue_dice>0.8

if __name__ == '__main__':
    test_prediction()