import os
import medio

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from pathlib import Path
import nibabel as nib
import pydicom
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform, apply_orientation




def reorient_nifti_to_axcodes(nii: nib.Nifti1Image, target_axcodes=("R", "A", "I")):
    """
    Reorient nibabel NIfTI to desired axis codes (e.g. RAI).
    """
    data = nii.get_fdata()
    aff = nii.affine

    # current orientation from affine
    current_ornt = io_orientation(aff)
    target_ornt = axcodes2ornt(target_axcodes)

    transform = ornt_transform(current_ornt, target_ornt)

    # reorient data
    new_data = apply_orientation(data, transform)

    # update affine to match new orientation
    new_aff = aff.copy()
    new_aff = nib.orientations.inv_ornt_aff(transform, data.shape) @ new_aff

    return nib.Nifti1Image(new_data, new_aff)


def dicom_folder_to_nifti_pydicom_correct(dicom_dir: str, out_path: str):
    slices = []
    for f in os.listdir(dicom_dir):
        fp = os.path.join(dicom_dir, f)
        if not os.path.isfile(fp):
            continue
        try:
            ds = pydicom.dcmread(fp, force=True)
            if hasattr(ds, "PixelData") and hasattr(ds, "ImagePositionPatient"):
                slices.append(ds)
        except Exception:
            pass

    if not slices:
        raise ValueError(f"No valid DICOM slices found in {dicom_dir}")

    ds0 = slices[0]

    iop = np.array(ds0.ImageOrientationPatient, dtype=float)
    row_cos = iop[:3]
    col_cos = iop[3:]
    slc_cos = np.cross(row_cos, col_cos)

    row_spacing, col_spacing = map(float, ds0.PixelSpacing)

    # sort slices correctly along slice normal
    slices.sort(key=lambda ds: np.dot(np.array(ds.ImagePositionPatient, dtype=float), slc_cos))

    vol_src = np.stack([ds.pixel_array for ds in slices], axis=0)  # (slice, row, col)

    # slice spacing
    if len(slices) > 1:
        ipp0 = np.array(slices[0].ImagePositionPatient, dtype=float)
        ipp1 = np.array(slices[1].ImagePositionPatient, dtype=float)
        slc_spacing = abs(np.dot(ipp1 - ipp0, slc_cos))
    else:
        slc_spacing = float(getattr(ds0, "SliceThickness", 1.0))

    origin_lps = np.array(slices[0].ImagePositionPatient, dtype=float)

    # ✅ If your coronal/sagittal were swapped, use (2,1,0)
    # data axes: (col, row, slice)
    data = np.transpose(vol_src, (1, 2, 0))

    # affine must match voxel axis meaning:
    aff_lps = np.eye(4)
    aff_lps[:3, 0] = col_cos * col_spacing
    aff_lps[:3, 1] = row_cos * row_spacing
    aff_lps[:3, 2] = slc_cos * slc_spacing
    aff_lps[:3, 3] = origin_lps

    # Convert LPS → RAS
    lps_to_ras = np.diag([-1, -1, 1, 1])
    aff_ras = lps_to_ras @ aff_lps

    nii = nib.Nifti1Image(data.astype(np.int16), aff_ras)

    # ✅ Now force exact RAI orientation
    nii_rai = reorient_nifti_to_axcodes(nii, ("L", "P", "S"))

    nib.save(nii_rai, out_path)
    print("Saved:", out_path)
    print("axcodes:", nib.aff2axcodes(nii_rai.affine))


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

        #scan, metadata = medio.read_img(folder)
        #series_name = metadata.get('SeriesDescription', 'UnknownSeries')

        # Create the output file path, maintaining the structure of the original folder
        relative_path = os.path.relpath(folder, root_dir)
        nifti_output_path = Path(out_dir) / relative_path
        nifti_output_path = nifti_output_path.with_suffix('.nii.gz')  # Save as NIfTI

        # Make sure the output directory exists
        nifti_output_path.parent.mkdir(parents=True, exist_ok=True)
        dicom_folder_to_nifti_pydicom_correct(folder, str(nifti_output_path))

        # Save the scan as a NIfTI file
        #medio.save_img(nifti_output_path, scan, metadata)
        print(f"Saved NIfTI file to: {nifti_output_path}")

if __name__ == "__main__":
    # Example usage
    root_dir = 'D:/lungx/manifest-cgqtDj7Y2699835271585651107/SPIE-AAPM Lung CT Challenge'
    out_dir = 'D:/lungx/manifest-cgqtDj7Y2699835271585651107/SPIE-AAPM Lung CT Challenge_nii'
    min_slices = 150  # Define the minimum number of slices required

    process_dicom_folders(root_dir, out_dir, min_slices)