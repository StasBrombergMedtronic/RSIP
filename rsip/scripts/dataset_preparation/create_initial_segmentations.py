from rsip.scripts.models.predict import many_using_experiment_name
import nibabel as nib
import numpy as np
import os
from pathlib import Path

from rsip.src.utils.volumes.mask_ops import create_filled_lung_mask

def split_labels(nifti_path, output_dir,labels_to_overwrite=[]):
    """
    Load a NIfTI segmentation and save each label as a separate NIfTI file.

    Args:
        nifti_path (str): Path to the input NIfTI segmentation file.
        output_dir (str): Directory to save individual label NIfTIs.
    """
    # Load the NIfTI file
    seg_nii = nib.load(nifti_path)
    seg_data = seg_nii.get_fdata()
    
    # Make sure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Get unique labels (excluding background 0 if needed)
    labels = np.unique(seg_data)
    print(f"Found labels: {labels}")
    
    for label in labels:
        # if label not in [1,2,3]:  #
        if label not in labels_to_overwrite:  #
            continue  # skip background if desired
        
        # Create a binary mask for this label
        label_mask = (seg_data == label).astype(np.uint8)
        
        # Create a new NIfTI image
        label_nii = nib.Nifti1Image(label_mask, seg_nii.affine, seg_nii.header)
        
        # Save to file
        if label ==1:
            out_path = os.path.join(output_dir, "lung_tissue_seg.nii.gz")
        elif label==2:
            out_path = os.path.join(output_dir, "vessels_seg.nii.gz")
        elif label==3:
            out_path = os.path.join(output_dir, "AirwaysSegmentation.nii.gz")
        elif label==4:
            out_path = os.path.join(output_dir, "lesions_seg.nii.gz")
        nib.save(label_nii, out_path)
        print(f"Saved label {int(label)} to {out_path}")


def save_filled_lungs(nifti_path, output_dir):
    """
    Load a NIfTI segmentation, create a filled lung mask from lung/vessels/airways labels,
    and save it as lung_tissue_seg.nii.gz.

    Args:
        nifti_path (str): Path to the input NIfTI segmentation file.
        output_dir (str): Directory to save the filled lung mask.
    """
    # Load the NIfTI file
    seg_nii = nib.load(nifti_path)
    seg_data = seg_nii.get_fdata()
    
    # Make sure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    filled_lungmask = create_filled_lung_mask(seg_data)
    
    # Create a new NIfTI image
    filled_nii = nib.Nifti1Image(filled_lungmask.astype(np.uint8), seg_nii.affine, seg_nii.header)
    
    # Save to file
    out_path = os.path.join(output_dir, "lung_tissue_seg.nii.gz")
    nib.save(filled_nii, out_path)
    print(f"Saved filled lung mask to {out_path}")


if __name__=="__main__":
    dataset_root = '/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic7'
    model_name = 'unet_sw0.0_clean_vessels'
    all_labels_filename = 'all_labels.nii.gz'
    # airways_overwrite_model_name = 'unet_airway_only_fine_dice0.5_r=3'
    airways_overwrite_model_name = None
    # lesions_overwrite_model_name = 'unet_lesions_fine_dice0.5_r=3'
    lesions_overwrite_model_name = None

    # create all_labels using the specified model
    many_using_experiment_name(gpu=1,
                            main_experiment_name = model_name,
                            src_directory = dataset_root,
                            src_file_pattern = '{case_id}/CT.nii.gz',
                            dst_directory = dataset_root,
                            dst_file_pattern = '{case_id}/'+all_labels_filename,
                            compute_centerlines = False,
                            split_lesions_to_ccs = False,
                            perform_postprocessing=True,
                            segmentation_weights=[0.5, 1.0, 1.0, 1.0, 1.0]
                            )

    # split all_labels into separate files
    case_dirs = sorted(p for p in Path(dataset_root).iterdir() if p.is_dir())
    for case_dir in case_dirs:
        all_labels_path=case_dir/ all_labels_filename
        split_labels(all_labels_path,case_dir,labels_to_overwrite=[2,3,4])

    # save filled lungs
    case_dirs = sorted(p for p in Path(dataset_root).iterdir() if p.is_dir())
    for case_dir in case_dirs:
        all_labels_path = case_dir / all_labels_filename
        save_filled_lungs(all_labels_path, case_dir)

    
    # overwrite airways if specified
    if airways_overwrite_model_name is not None:
        many_using_experiment_name(gpu=0,
                                main_experiment_name = airways_overwrite_model_name,
                                src_directory = dataset_root,
                                src_file_pattern = '{case_id}/CT.nii.gz',
                                dst_directory = dataset_root,
                                dst_file_pattern = '{case_id}/AirwaysSegmentation.nii.gz',
                                compute_centerlines = False,
                                split_lesions_to_ccs = False,
                                perform_postprocessing=True,
                                segmentation_weights=[0.5, 1.0]
                                )
    # overwrite lesions if specified
    if lesions_overwrite_model_name is not None:
        many_using_experiment_name(gpu=0,
                                main_experiment_name = lesions_overwrite_model_name,
                                src_directory = dataset_root,
                                src_file_pattern = '{case_id}/CT.nii.gz',
                                dst_directory = dataset_root,
                                dst_file_pattern = '{case_id}/lesions_seg.nii.gz',
                                compute_centerlines = False,
                                split_lesions_to_ccs = False,
                                perform_postprocessing=True,
                                segmentation_weights=[0.5, 1.0]
                                )
    
