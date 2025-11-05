import shutil
from pathlib import Path

def copy_selected_files(root_folder: str, target_folder: str):
    """
    Copies specific files from each direct subdirectory of root_folder
    to the corresponding subdirectory in target_folder, preserving
    folder structure and renaming files.

    Mappings:
    - CT_norm_hu.nii.gz              -> CT.nii.gz
    - lesions_seg.nii.gz             -> lesions_seg.nii.gz
    - lung_tissue_seg.nii.gz         -> lung_tissue_seg.nii.gz
    - vessels_seg.nii.gz             -> vessels_seg.nii.gz
    - airways/AirwaysSegmentation.nii.gz -> AirwaysSegmentation.nii.gz
    """
    root = Path(root_folder)
    target = Path(target_folder)

    # Map source relative paths -> destination filenames
    file_mapping = {
        "CT_norm_hu.nii.gz": "CT.nii.gz",
        "lesions_seg.nii.gz": "lesions_seg.nii.gz",
        "lung_tissue_seg.nii.gz": "lung_tissue_seg.nii.gz",
        "vessels_seg.nii.gz": "vessels_seg.nii.gz",
        "airways/AirwaysSegmentation.nii.gz": "AirwaysSegmentation.nii.gz",
    }

    for subdir in root.iterdir():
        if not subdir.is_dir():
            continue  # skip non-directories

        target_dir = target / subdir.name
        files_copied = False

        for rel_src, dst_name in file_mapping.items():
            src_file = subdir / rel_src
            if src_file.exists():
                target_dir.mkdir(parents=True, exist_ok=True)
                dst_file = target_dir / dst_name
                shutil.copy2(src_file, dst_file)
                print(f"Copied {src_file} -> {dst_file}")
                files_copied = True

        # Remove empty target dir if nothing was copied
        if not files_copied and target_dir.exists():
            try:
                target_dir.rmdir()
            except OSError:
                pass  # folder not empty, keep it

if __name__ == "__main__":
    root_folder = "D:/gradient/mdt_lungs_seg/Medtronic6-12SEP2025/dicomweb/studies"
    target_folder = "C:/Users/Arie/Desktop/mdt_lungs/data_nii/Medtronic6-12SEP2025"
    copy_selected_files(root_folder, target_folder)