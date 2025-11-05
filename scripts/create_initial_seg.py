import numpy as np
import nrrd
import nibabel as nib
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_closing, binary_erosion
from pathlib import Path
from third_party import auto3dseg_segresnet_inference
from totalsegmentator.python_api import totalsegmentator
import shutil
import subprocess


from scipy import ndimage


import numpy as np
from skimage.segmentation import find_boundaries
from skimage.filters import threshold_otsu

import multiprocessing
import time


def my_function(x, y):
    """Example function that may hang"""
    time.sleep(10)  # simulate being stuck
    return x + y


def run_with_timeout(func, args=(), kwargs=None, timeout=5):
    if kwargs is None:
        kwargs = {}

    # Result container
    result_queue = multiprocessing.Queue()

    def wrapper_func(result_queue, func, args, kwargs):
        try:
            result = func(*args, **kwargs)
            result_queue.put(("ok", result))
        except Exception as e:
            result_queue.put(("error", e))


    # Start process
    process = multiprocessing.Process(
        target=wrapper_func,
        args=(result_queue, func, args, kwargs)
    )
    process.start()
    process.join(timeout)

    if process.is_alive():
        print(f"Function stuck! Killing after {timeout} seconds...")
        process.terminate()
        process.join()
        raise TimeoutError

    if not result_queue.empty():
        status, value = result_queue.get()
        if status == "ok":
            return value
        else:
            raise value
    return None



def apply_otsu_on_3d_boundary_windows(volume, segmentation, window_size=5):
    """
    Applies Otsu thresholding in small 3D windows around boundary voxels of the segmentation.

    Parameters:
        volume (3D np.ndarray): Grayscale 3D image.
        segmentation (3D np.ndarray): Binary 3D segmentation mask.
        window_size (int): Size of the cubic window (must be odd).

    Returns:
        result_mask (3D np.ndarray): Binary 3D mask after Otsu thresholding on boundary voxels.
    """
    assert volume.shape == segmentation.shape, "Volume and segmentation must be the same shape"
    assert volume.ndim == 3, "Only 3D volumes are supported"
    assert window_size % 2 == 1, "Window size must be odd"

    # Find boundary voxels
    boundaries = find_boundaries(segmentation, mode='inner')
    seg_wo_boundary = segmentation.copy()
    seg_wo_boundary[boundaries]=0

    # Padding for border voxels
    pad_width = window_size // 2
    padded_volume = np.pad(volume, pad_width, mode='reflect')

    # Output mask
    result_mask = np.zeros_like(volume, dtype=bool)

    # Iterate over boundary voxels
    zs, ys, xs = np.nonzero(boundaries)
    for z, y, x in zip(zs, ys, xs):
        z_p, y_p, x_p = z + pad_width, y + pad_width, x + pad_width
        window = padded_volume[
            z_p - pad_width:z_p + pad_width + 1,
            y_p - pad_width:y_p + pad_width + 1,
            x_p - pad_width:x_p + pad_width + 1
        ]

        if window.size == 0 or np.all(window == window.flat[0]):
            continue  # Skip empty or uniform windows

        try:
            thresh = threshold_otsu(window)
        except ValueError:
            continue  # Otsu failed (e.g., flat region)

        result_mask[z, y, x] = volume[z, y, x] > thresh
    result_mask[seg_wo_boundary>0]=True

    return result_mask.astype(np.uint8)


def remove_small_components(image, min_size=100):
    """
    Removes connected components smaller than min_size.

    Parameters:
        image (np.ndarray): Binary input image (dtype=bool or 0/1).
        min_size (int): Minimum number of pixels for a component to be kept.

    Returns:
        np.ndarray: Binary image with small components removed.
    """
    # Label connected components
    labeled_array, num_features = ndimage.label(image)

    # Count component sizes
    component_sizes = np.bincount(labeled_array.ravel())

    # Mask: keep only components >= min_size
    mask = component_sizes >= min_size
    mask[0] = 0  # Background is always 0

    # Apply mask
    cleaned_image = mask[labeled_array]

    return cleaned_image.astype(np.uint8)


def create_initial_seg(scan_path):
    nifti_img = nib.load(scan_path)
    nifti_data = np.squeeze(nifti_img.get_fdata())
    nifti_affine = nifti_img.affine

    # totalsegmentator(
    #     input=scan_path,
    #     output=scan_path.parent/'nodule_output/',
    #     task="lung_nodules"
    # )

    output_dir = scan_path.parent/'nodule_output/'
    subprocess.run([
        "python", "-c",
        (
            "from totalsegmentator.python_api import totalsegmentator;"
            f"totalsegmentator(input=r'{scan_path}', output=r'{output_dir}', task='lung_nodules')"
        )
    ], check=True)

    # run_with_timeout(totalsegmentator,
    #                  args=({'input': scan_path, 'output': scan_path.parent/'nodule_output/', 'task':"lung_nodules"}),
    #                  timeout=6000)

    print('finished totalsegmentator lung_nodules')

    time.sleep(1)

    #move scan_path.parent/'nodule_output'/'lung_nodules' to scan_path.parent
    nodule_output_path = scan_path.parent / 'nodule_output' / 'lung_nodules.nii.gz'
    shutil.move(nodule_output_path, scan_path.parent / 'lesions_seg.nii.gz')




    # Safe space directions (replace near-zero vectors with zero-vector)
    space_directions = []
    for i in range(3):
        vec = nifti_affine[:3, i]
        if np.linalg.norm(vec) < 1e-6:
            vec = [0.0, 0.0, 0.0]
        space_directions.append(list(vec))

    # Construct header
    header = {
        'space': 'right-anterior-superior',
        'space directions': space_directions,
        'kinds': ['domain', 'domain', 'domain'],
        'endian': 'little',
        'space origin': list(nifti_affine[:3, 3])
    }

    # Save to NRRD
    nrrd_file = scan_path.parent / 'output.nrrd'
    nrrd.write(str(nrrd_file), nifti_data.astype('float32'), header, compression_level=0)

    print(f"Saved: {nrrd_file}")

    nrrd_seg = scan_path.parent / 'seg.nrrd'

    auto3dseg_segresnet_inference.run(
        model_file='C:/Users/Arie/.MONAIAuto3DSeg/models/lungs-v2.0.1/model.pt', # 'C:/Users/Arie/.MONAIAuto3DSeg/models/whole-body-v2.0.1/model.pt'
        image_file=str(nrrd_file),
        result_file=str(nrrd_seg),
                     )
    seg,md = nrrd.read(nrrd_seg)
    lung_tissue_seg =  np.logical_and(seg>0, seg<9)

    lung_tissue_seg_ts = nib.load(scan_path.parent/'nodule_output/lung.nii.gz')
    lung_tissue_seg_ts = np.squeeze(lung_tissue_seg_ts.get_fdata())
    #erode lung_tissue_seg_ts
    lung_tissue_seg_ts = binary_erosion(lung_tissue_seg_ts, structure=np.ones([3,3,3]), iterations=1)
    lung_tissue_seg[lung_tissue_seg_ts>0]=True

    lung_tissue_seg = binary_fill_holes(lung_tissue_seg)
    lung_tissue_seg = binary_closing(lung_tissue_seg, np.ones([3,3,3]))
    lung_tissue_seg = apply_otsu_on_3d_boundary_windows(nifti_data, lung_tissue_seg)
    lung_tissue_seg = gaussian_filter(lung_tissue_seg.astype(np.float32), sigma=1) > 0.5


    vessels_seg = np.logical_or(seg==6, seg>=8)
    #remove small connected components
    vessels_seg = remove_small_components(vessels_seg)
    vessels_seg = apply_otsu_on_3d_boundary_windows(nifti_data, vessels_seg)

    #save nii with the same metadata as the original nifti
    seg_nifti = nib.Nifti1Image(lung_tissue_seg.astype(np.uint8), nifti_img.affine, nifti_img.header)
    seg_nifti_file = scan_path.parent / 'lung_tissue_seg.nii.gz'
    nib.save(seg_nifti, seg_nifti_file)
    print(f"Saved lung tissue segmentation: {seg_nifti_file}")
    vessels_nifti = nib.Nifti1Image(vessels_seg.astype(np.uint8), nifti_img.affine, nifti_img.header)
    vessels_nifti_file = scan_path.parent / 'vessels_seg.nii.gz'
    nib.save(vessels_nifti, vessels_nifti_file)
    print(f"Saved vessels segmentation: {vessels_nifti_file}")


import nibabel as nib
import numpy as np

def crop_center(img_data, crop_fraction=0.9):
    """
    Crop the image around its center.
    crop_fraction=0.9 keeps 90% of the size in each dimension.
    """
    shape = np.array(img_data.shape)
    crop_size = (shape * crop_fraction).astype(int)

    start = ((shape - crop_size) // 2).astype(int)
    end = start + crop_size

    slices = tuple(slice(s, e) for s, e in zip(start, end))
    return img_data[slices]

def extract_cylinder_values(arr: np.ndarray, radius_factor=0.95):
    """
    Extract values from a circular region around the center of a 2D array.

    Parameters:
        arr (np.ndarray): 2D input array.
        radius_factor (float): Fraction of min(height, width) to use as radius.

    Returns:
        np.ndarray: 1D array of values inside the circle.
    """
    h, w, d = arr.shape
    cy, cx = h // 2, w // 2
    radius = radius_factor * min(h, w) / 2

    y, x, _ = np.mgrid[:h, :w,:d]
    mask = (x - cx)**2 + (y - cy)**2 <= radius**2
    return arr[mask]

def compute_percentiles(nifti_path, crop_fraction=0.9):
    # Load nifti
    img = nib.load(nifti_path)
    data = img.get_fdata()

    # Crop around center
    cropped = crop_center(data, crop_fraction)
    #cropped = extract_cylinder_values(cropped)


    # Compute percentiles
    p5 = np.percentile(cropped, 5)
    p95 = np.percentile(cropped, 95)

    return p5, p95

def linear_map_to_reference(nifti_path, ref_p5, ref_p95, p5, p95, output_path):
    """
    Linearly map the intensities of nifti_path so that:
    - its 5th percentile maps to ref_p5
    - its 95th percentile maps to ref_p95
    Saves the new NIfTI file at output_path.
    """
    img = nib.load(nifti_path)
    data = img.get_fdata()

    # avoid division by zero
    if p95 == p5:
        raise ValueError("Input image percentiles are identical, cannot scale.")

    scale = (ref_p95 - ref_p5) / (p95 - p5)
    mapped = (data - p5) * scale + ref_p5

    mapped[mapped<-1023]= -1023  # Clip to minimum HU value


    # Save new nifti
    new_img = nib.Nifti1Image(mapped, img.affine, img.header)
    nib.save(new_img, output_path)
    return output_path


def match_percentiles(nifti_path, ref_nifti_path, output_path=None, ref_p5=-1023, ref_p95=135):
    if ref_nifti_path is not None:
        ref_p5, ref_p95 = compute_percentiles(ref_nifti_path)
    p5, p95 = compute_percentiles(nifti_path)

    print("5th percentile:", p5, "95th percentile:", p95)
    print("ref 5th percentile:", ref_p5, "ref 95th percentile:", ref_p95)

    # Apply linear mapping
    linear_map_to_reference(nifti_path, ref_p5, ref_p95, p5, p95, output_path)
    print(f"Saved mapped NIfTI to {output_path}")


if __name__ == '__main__':
    #scan_path = Path('C:/Users/Arie/Downloads/Airways/00282/CT.nii.gz')
    #scan_path = Path('C:/Users/Arie/Downloads/Airways/29/10.02.2016-1/CT.nii.gz')
    #scan_path = Path('C:/Users/Arie/Desktop/mdt_lungs/raw_data/Medtronic-04AUG2025/dicomweb/studies/1.2.826.0.1.3680043.8.498.84301089763383262303207959866955316388/ct.nii.gz')
    #scan_path = Path('C:/Users/Arie/Desktop/mdt_lungs/raw_data/Medtronic-04AUG2025/dicomweb/studies/1.2.826.0.1.3680043.8.498.63028138460420165283260123254525841828/ct.nii.gz')
    #scan_path = Path('C:/Users/Arie/Desktop/mdt_lungs/raw_data/Medtronic-04AUG2025/dicomweb/studies/1.2.826.0.1.3680043.8.498.59952575956534134052494177938957040080/ct.nii.gz')
    #scan_path = Path('C:/Users/Arie/Desktop/mdt_lungs/raw_data/Medtronic-04AUG2025/dicomweb/studies/1.2.826.0.1.3680043.8.498.38930221860847827319166641555164712316/ct.nii.gz')

    #scan_path = Path('C:/Users/Arie/Desktop/mdt_lungs/data_nii/Medtronic2-08AUG2025/OK 1.2.826.0.1.3680043.8.498.15453942956558679409166954177352059227/CT.nii.gz')
    #scan_path = Path('C:/Users/Arie/Desktop/mdt_lungs/data_nii/Medtronic2-08AUG2025/OK 1.2.826.0.1.3680043.8.498.89628494746672081153477280192270687482/CT.nii.gz')
    #scan_path = Path('C:/Users/Arie/Desktop/mdt_lungs/data_nii/Medtronic2-08AUG2025/OK 1.2.826.0.1.3680043.8.498.92877552789634067307659816328049850029/CT.nii.gz')
    #scan_path = Path('C:/Users/Arie/Desktop/mdt_lungs/data_nii/Medtronic2-08AUG2025/OK 1.2.826.0.1.3680043.8.498.95190250827420357760332876356296394729/CT.nii.gz')


    #scan_path = Path('C:/Users/Arie/Desktop/mdt_lungs/raw_data/Medtronic3-18AUG2025/prepared/1.2.826.0.1.3680043.8.498.13086127860598140937257984862716567106/CT.nii.gz')

    root_folder = Path('D:/gradient/mdt_lungs_seg/Medtronic6-12SEP2025/dicomweb/studies')
    #go over all folders in root_folder and create initial seg for each CT.nii.gz file
    folders_list = list(root_folder.iterdir())

    #ref_nifti_file = "C:/Users/Arie/Desktop/mdt_lungs/raw_data/Medtronic3-18AUG2025/prepared/1.2.826.0.1.3680043.8.498.13868397107951626684272820404273313914/CT.nii.gz"

    for i, folder in enumerate(folders_list[0:]):
        try:
            print(i, ':', folder)
            if folder.is_dir():
                #list nii.gz files in folder
                nifti_files = list(folder.glob('*.nii.gz'))
                #if more then one file avavilble, use only CT.nii.gz
                if len(nifti_files) > 1:
                    nifti_files = [folder / 'CT.nii.gz']

                #ct_file = folder / 'CT.nii.gz'
                if len(nifti_files)==1:
                    ct_file = nifti_files[0]
                    print(f"Processing {ct_file}")

                    match_percentiles(ct_file, ref_nifti_path=None, output_path=folder / 'CT_norm_hu.nii.gz')


                    create_initial_seg(folder / 'CT_norm_hu.nii.gz')
                else:
                    print(f"No CT.nii.gz found in {folder}")
        except Exception as e:
            print(f"Error processing folder {folder}: {e}")

    #create_initial_seg(scan_path)