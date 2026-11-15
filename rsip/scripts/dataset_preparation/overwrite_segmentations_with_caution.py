from rsip.scripts.models.predict import many_using_experiment_name
from dev_scripts.repo_scripts.my_predict_ignore_config import many_using_experiment_name as many_using_experiment_name_ignore_legacy_config
from pathlib import Path

from rsip.scripts.dataset_preparation.create_initial_segmentations import split_labels, save_filled_lungs

from rsip.scripts.models.prepare import download_sheet_csv
from rsip.src.utils.sample_weights_utils import parse_case_weight_csv, normalize_case_id

# Global variable to store case weights
case_weights = {}

WITH_CAUTION_SHEET_SOURCE = "https://docs.google.com/spreadsheets/d/1uMETQHz_OgwqW7COGJ6F9YTEtpojmAuXiYm4y99FMWk/export?format=csv&gid=0"
SEGMENTATION_FILENAMES = [
    "lung_tissue_seg.nii.gz",
    "vessels_seg.nii.gz",
    "AirwaysSegmentation.nii.gz",
    "lesions_seg.nii.gz",
]
SEGMENTATION_FILENAMES_BY_LABEL = {
    index: filename
    for index, filename in enumerate(SEGMENTATION_FILENAMES, start=1)
}


def chmod_775_if_exists(path: Path) -> None:
    """Set permissions for files created by this script."""
    if path.exists():
        path.chmod(0o775)


def remove_existing_file(path: Path) -> None:
    """Remove an existing output before writing a replacement."""
    if path.is_file() or path.is_symlink():
        path.unlink()


def load_case_weights_from_sheet(
    source: str = WITH_CAUTION_SHEET_SOURCE,
    min_weight: float = 0.0,
):
    csv_text = download_sheet_csv(source)
    return parse_case_weight_csv(csv_text, SEGMENTATION_FILENAMES, min_weight=min_weight)


# Helper function to check if a class is NOT annotated (weight < 1.0)
def is_not_annotated(case_id: str, class_idx: int) -> bool:
    """Check if a specific class is not annotated for a case.
    class_idx: 1=lungs, 2=vessels, 3=airways, 4=lesions
    """
    normalized_id = normalize_case_id(case_id)
    if normalized_id not in case_weights:
        return True  # If not in sheet, treat as not annotated
    weights = case_weights[normalized_id]
    # weights = [background, lungs, vessels, airways, lesions]
    if class_idx >= len(weights):
        return True
    return weights[class_idx] < 1.0

if __name__=="__main__":
    case_weights = load_case_weights_from_sheet()

    gpu_id = 0
    dataset_roots = [
        "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic12",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic2-08AUG2025",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic3-18AUG2025",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic4-21AUG2025",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic5-26AUG2025",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic6-12SEP2025",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic7",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/medtronic8-Replacement-20jan2026",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic8 With Peregrine-03JAN2026",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/Medtronic9-30DEC2025",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/segmed1_514250-CO2-2996_Lung_CTs",
        # "/NAS/Medical/Lungs/Medtronic/lung_seg/data_nii/segmed2_514868-CO2-2996_Lung_CT_Replacements"
        ]
    multi_class_model_name = 'annotation_fixed_vessels_pleura_no_edt_weighting_v2'
    all_labels_filename = 'all_labels.nii.gz'
    airways_overwrite_model_name = 'annotation_fixed_DynUNET_aw_edt_skel_weight_v1_cont2'
    # airways_overwrite_model_name = None
    # lesions_overwrite_model_name = 'unet_lesions_fine_dice0.5_r=3'
    lesions_overwrite_model_name = None
    
    # Manual override: Set to list of classes to update
    # Options: None (update all), or list like ['airways', 'lesions'] or ['vessels']
    # Available classes: 'lungs', 'vessels', 'airways', 'lesions'
    classes_to_update = ['lungs', 'vessels', 'airways']  # e.g., ['airways', 'lesions'] or ['vessels', 'airways']
    
    # Determine what needs to be done based on manual override
    if classes_to_update is None:
        # Update all classes
        classes_to_update = ['lungs', 'vessels', 'airways', 'lesions']
    
    # Validate classes
    valid_classes = {'lungs', 'vessels', 'airways', 'lesions'}
    for cls in classes_to_update:
        if cls not in valid_classes:
            raise ValueError(f"Invalid class '{cls}'. Must be one of: {valid_classes}")
    
    # Determine what needs to be done
    need_lungs = 'lungs' in classes_to_update
    need_vessels = 'vessels' in classes_to_update
    need_airways = 'airways' in classes_to_update
    need_lesions = 'lesions' in classes_to_update
    
    # Determine if multi-class model is needed
    # Need it if we're updating lungs, vessels, or airways/lesions without dedicated models
    need_multi_class = (
        need_lungs or 
        need_vessels or 
        (need_airways and airways_overwrite_model_name is None) or
        (need_lesions and lesions_overwrite_model_name is None)
    )
    
    print(f"Classes to update: {classes_to_update}")
    print(f"Need multi-class model: {need_multi_class}")
    if need_airways and airways_overwrite_model_name:
        print(f"Using dedicated airways model: {airways_overwrite_model_name}")
    if need_lesions and lesions_overwrite_model_name:
        print(f"Using dedicated lesions model: {lesions_overwrite_model_name}")

    # Process each case completely before moving to the next
    case_dirs = sorted(
        case_dir
        for dataset_root in dataset_roots
        for case_dir in Path(dataset_root).iterdir()
        if case_dir.is_dir()
    )
    total_cases = len(case_dirs)
    
    skipped_cases = 0
    processed_cases = 0
    
    for idx, case_dir in enumerate(case_dirs, 1):
        case_id = case_dir.name
        
        print(f"\n[{idx}/{total_cases}] Evaluating case: {case_id}")
        
        # Update need_* variables based on annotation status for this specific case
        need_lungs = 'lungs' in classes_to_update and is_not_annotated(case_id, 1)
        need_vessels = 'vessels' in classes_to_update and is_not_annotated(case_id, 2)
        need_airways = 'airways' in classes_to_update and is_not_annotated(case_id, 3)
        need_lesions = 'lesions' in classes_to_update and is_not_annotated(case_id, 4)
        
        # Determine if multi-class model is needed for this case
        need_multi_class = (
            need_lungs or 
            need_vessels or 
            (need_airways and airways_overwrite_model_name is None) or
            (need_lesions and lesions_overwrite_model_name is None)
        )
        
        # Sanity check: Skip case if no classes need updating
        if not (need_lungs or need_vessels or need_airways or need_lesions):
            skipped_cases += 1
            print("  ⊘ Skipping - all requested classes already annotated")
            continue
        
        processed_cases += 1
        print("  ✓ Processing...")
        
        # Step 1: Create all_labels using the multi-class model (only if needed)
        if need_multi_class:
            all_labels_path = case_dir / all_labels_filename
            print(f"    Running multi-class model: {multi_class_model_name}")
            remove_existing_file(all_labels_path)
            many_using_experiment_name_ignore_legacy_config(gpu=gpu_id,
                                    main_experiment_name = multi_class_model_name,
                                    src_directory = case_dir,
                                    src_file_pattern = 'CT.nii.gz',
                                    dst_directory = case_dir,
                                    dst_file_pattern = all_labels_filename,
                                    compute_centerlines = False,
                                    split_lesions_to_ccs = False,
                                    perform_postprocessing=True,
                                    segmentation_weights=[0.2, 1.0, 1.0]
                                    )
            chmod_775_if_exists(all_labels_path)
        
        # Step 2: Split all_labels into separate files (only for needed classes)
        if need_multi_class:
            all_labels_path = case_dir / all_labels_filename
            labels_to_overwrite = []
            # 2=vessels, 3=airways, 4=lesions
            if need_vessels:  # vessels
                labels_to_overwrite.append(2)
            # Only split airways if not using dedicated overwrite model
            if need_airways and airways_overwrite_model_name is None:  # airways
                labels_to_overwrite.append(3)
            # Only split lesions if not using dedicated overwrite model
            if need_lesions and lesions_overwrite_model_name is None:  # lesions
                labels_to_overwrite.append(4)
            
            if labels_to_overwrite:
                print(f"    Splitting labels: {labels_to_overwrite}")
                for label in labels_to_overwrite:
                    remove_existing_file(case_dir / SEGMENTATION_FILENAMES_BY_LABEL[label])
                split_labels(all_labels_path, case_dir, labels_to_overwrite=labels_to_overwrite)
                for label in labels_to_overwrite:
                    chmod_775_if_exists(case_dir / SEGMENTATION_FILENAMES_BY_LABEL[label])
        
        # Step 3: Save filled lungs if needed
        if need_lungs and need_multi_class:  # lungs
            all_labels_path = case_dir / all_labels_filename
            print("    Saving filled lungs")
            remove_existing_file(case_dir / SEGMENTATION_FILENAMES_BY_LABEL[1])
            save_filled_lungs(all_labels_path, case_dir)
            chmod_775_if_exists(case_dir / SEGMENTATION_FILENAMES_BY_LABEL[1])
        
        # Step 4: Overwrite airways if specified and needed
        if need_airways and airways_overwrite_model_name is not None:
            airways_path = case_dir / SEGMENTATION_FILENAMES_BY_LABEL[3]
            print(f"    Overwriting airways with {airways_overwrite_model_name}")
            remove_existing_file(airways_path)
            many_using_experiment_name_ignore_legacy_config(gpu=gpu_id,
                                    main_experiment_name = airways_overwrite_model_name,
                                    src_directory = case_dir,
                                    src_file_pattern = 'CT.nii.gz',
                                    dst_directory = case_dir,
                                    dst_file_pattern = 'AirwaysSegmentation.nii.gz',
                                    compute_centerlines = False,
                                    split_lesions_to_ccs = False,
                                    perform_postprocessing=True,
                                    segmentation_weights=[0.2, 1.0]
                                    )
            chmod_775_if_exists(airways_path)
        
        # Step 5: Overwrite lesions if specified and needed
        if need_lesions and lesions_overwrite_model_name is not None:
            lesions_path = case_dir / SEGMENTATION_FILENAMES_BY_LABEL[4]
            print(f"    Overwriting lesions with {lesions_overwrite_model_name}")
            remove_existing_file(lesions_path)
            many_using_experiment_name(gpu=gpu_id,
                                    main_experiment_name = lesions_overwrite_model_name,
                                    src_directory = case_dir,
                                    src_file_pattern = 'CT.nii.gz',
                                    dst_directory = case_dir,
                                    dst_file_pattern = 'lesions_seg.nii.gz',
                                    compute_centerlines = False,
                                    split_lesions_to_ccs = False,
                                    perform_postprocessing=True,
                                    segmentation_weights=[0.5, 1.0]
                                    )
            chmod_775_if_exists(lesions_path)
    
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"  Total cases found: {total_cases}")
    print(f"  Cases processed: {processed_cases}")
    print(f"  Cases skipped (already annotated): {skipped_cases}")
    print(f"{'='*60}")
    print("\n All cases processed successfully!")
    
