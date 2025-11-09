import os
import medio
from pathlib import Path

def is_dicom_file(file_name):
    """
    Check if the file is a DICOM file.
    Files with '.dcm' extension or without extension are considered DICOM files.
    """
    return (file_name.endswith('.dcm')) or ('.' not in file_name[-4:])

def get_dicom_folders(root_dir, min_slices):
    """
    Recursively search for folders containing only DICOM files.
    :param root_dir: Root directory to search from.
    :param min_slices: Minimum number of slices required to process the folder.
    :return: List of folders containing only DICOM files.
    """
    dicom_folders = []
    for dirpath, _, filenames in os.walk(root_dir):
        if filenames:  # If the folder contains files
            dicom_files = [f for f in filenames if is_dicom_file(f)]
            if len(dicom_files) == len(filenames):  # All files in the folder are DICOM
                if len(dicom_files) >= min_slices:  # Folder has enough slices
                    dicom_folders.append(dirpath)
    return dicom_folders

def process_dicom_folders(root_dir, out_dir, min_slices):
    """
    Process DICOM folders and convert to NIfTI format.
    :param root_dir: Root directory containing DICOM folders.
    :param out_dir: Target output directory for NIfTI files.
    :param min_slices: Minimum number of slices required to process the folder.
    """
    dicom_folders = get_dicom_folders(root_dir, min_slices)

    for folder in dicom_folders:
        print(f"Processing folder: {folder}")
        # Read DICOM files from the folder
        try:
            scan, metadata = medio.read_img(folder)
            
            # Create the output file path, maintaining the structure of the original folder
            relative_path = os.path.relpath(folder, root_dir)
            nifti_output_path = Path(out_dir) / relative_path
            nifti_output_path = nifti_output_path.with_suffix('.nii.gz')  # Save as NIfTI
    
            # Make sure the output directory exists
            nifti_output_path.parent.mkdir(parents=True, exist_ok=True)
    
            # Save the scan as a NIfTI file
            medio.save_img(nifti_output_path, scan, metadata)
            print(f"Saved NIfTI file to: {nifti_output_path}")
        except:
            print(f'failed converting {folder}')

if __name__ == "__main__":
    # Example usage
    root_dir = 'C:/Users/Arie/Desktop/cases'
    out_dir = 'C:/Users/Arie/Desktop/cases_nifti'
    min_slices = 350  # Define the minimum number of slices required

    process_dicom_folders(root_dir, out_dir, min_slices)