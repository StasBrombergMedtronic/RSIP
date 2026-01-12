import numpy as np
from rsip.src.centerlines.centerlines import LungPathsFinder
from rsip.src.utils.io import load_nifti_np, save_nifti_np
import scipy.ndimage as ndi
from rsip.src.utils.pytorch.vesselness_torch import frangi_multiscale_np_wrapper
from scipy.ndimage import grey_dilation, grey_erosion
from skimage.filters import threshold_otsu
from pathlib import Path
from scipy.ndimage import label, generate_binary_structure
import os



def split_to_components(mask: np.ndarray, min_size: int):
    """
    Split a 3D binary mask into connected components (26-connectivity),
    remove components smaller than min_size, and return the filtered mask
    and number of remaining components.
    """
    # 26-connectivity
    structure = generate_binary_structure(3, 3)

    # Label connected components
    labeled, num_components = label(mask, structure=structure)

    # Count size of each component
    counts = np.bincount(labeled.ravel())

    # Create mask of components to keep
    remove_mask = np.isin(labeled, np.where(counts < min_size)[0])
    labeled[remove_mask] = 0

    # Relabel after filtering
    filtered, num_filtered = label(labeled > 0, structure=structure)

    return filtered, num_filtered

def remove_large_ccs(seg, max_size):
    labeled, num_features = ndi.label(seg)
    sizes = ndi.sum(seg, labeled, range(1, num_features + 1))
    mask_sizes = sizes < max_size
    cleaned_seg = mask_sizes[labeled - 1] * seg
    return cleaned_seg




def refine_mask_with_otsu_3d(img: np.ndarray, mask: np.ndarray, k1: int = 9, k2: int = 5, weight_thr: float = 0.1):
    """
    Refine a 3D mask by weighted comparison to local min/max and applying Otsu locally.

    Args:
        img (np.ndarray): 3D grayscale image (z, y, x).
        mask (np.ndarray): 3D binary mask (same shape as img).
        k1 (int): Neighborhood size for min/max estimation.
        k2 (int): Neighborhood size for local Otsu.
        weight_thr (float): Threshold for being considered "closer to max" [0..1].

    Returns:
        np.ndarray: Refined 3D mask (binary).
    """
    if img.ndim != 3:
        raise ValueError("Input image must be 3D")

    # Step 1: Get local min and max
    local_max = grey_dilation(img, size=(k1, k1, k1))
    local_min = grey_erosion(img, size=(k1, k1, k1))

    # Step 2: Process masked voxels
    new_mask = mask.copy().astype(bool)
    coords = np.argwhere(mask > 0)

    r = k2 // 2
    for z, y, x in coords:
        val = img[z, y, x]
        vmin = local_min[z, y, x]
        vmax = local_max[z, y, x]

        # avoid division by zero
        if vmax == vmin:
            new_mask[z, y, x] = 0
            continue

        # normalized closeness to max (0 = min, 1 = max)
        closeness = (val - vmin) / (vmax - vmin)

        not_vessel_inidicator = closeness < weight_thr
        #not_vessel_inidicator = vmax-vmin<300
        if not_vessel_inidicator:
            new_mask[z, y, x] = 0  # too close to min → remove
        else:
            # Extract local neighborhood for Otsu
            z1, z2 = max(0, z - r), min(img.shape[0], z + r + 1)
            y1, y2 = max(0, y - r), min(img.shape[1], y + r + 1)
            x1, x2 = max(0, x - r), min(img.shape[2], x + r + 1)
            patch = img[z1:z2, y1:y2, x1:x2]

            if patch.size > 0:
                #thr = threshold_otsu(patch)
                thr = vmin + (vmax-vmin)/2
                new_mask[z1:z2, y1:y2, x1:x2] = patch>thr
                new_mask[z,y,x] = 1  # ensure center voxel remains in mask

    return new_mask.astype(np.uint8)

def get_bright_neigbhborhood(arr, inds, neighborhood_size=7):
    '''
    returns a new array which bright regions segmented around inds
    '''
    out_arr = arr.copy()
    #gray_dilate


    for ind in inds:
        y, x, z = ind
        neighborhood = arr[
            max(0, y - neighborhood_size // 2):min(arr.shape[0], y + neighborhood_size // 2 + 1),
            max(0, x - neighborhood_size // 2):min(arr.shape[1], x + neighborhood_size // 2 + 1),
            max(0, z - neighborhood_size // 2):min(arr.shape[2], z + neighborhood_size // 2 + 1)
        ]

        #get colors of neighborhood
        if np.any(neighborhood > 0):
            return arr
        colors = np.unique(neighborhood[:])
        #if color at ind is too dark this isnt a vessel
        if arr[y,x,z]<colors[len(colors)//2]:
            out_arr[y,x,z]=0
        #otsu on 3x3x3 neighborhood
        neighborhood_small = arr[
            max(0, y - 1):min(arr.shape[0], y + 2),
            max(0, x - 1):min(arr.shape[1], x + 2),
            max(0, z - 1):min(arr.shape[2], z + 2)
        ]

        thresh = threshold_otsu(neighborhood_small[:])
        # Create binary mask for the patch
        binary_patch = neighborhood_small > thresh
        out_arr[
            max(0, y - 1):min(arr.shape[0], y + 2),
            max(0, x - 1):min(arr.shape[1], x + 2),
            max(0, z - 1):min(arr.shape[2], z + 2)
        ] = binary_patch

    return out_arr > 0

def do_vessel_refinement(scan, vessel_seg, lungs_seg, affine):
    lungs_seg = ndi.binary_erosion(lungs_seg, structure=np.ones((5, 5, 5)))

    vesselness_arr = frangi_multiscale_np_wrapper(scan)>0.99
    vesselness_arr[~lungs_seg.astype(bool)] = 0
    vesselness_arr[vessel_seg>0]=1

    path_finder = LungPathsFinder(target_map_boundary_dist=5, is_distance_in_voxels=True, possible_locations_mask=vesselness_arr)
    results = path_finder.run(scan, vessel_seg, affine)

    additions = np.logical_and(results['path_img']>0, vessel_seg==0)
    additions = remove_large_ccs(additions, max_size=35)

    additions = ndi.binary_dilation(additions, structure=np.ones((2, 2, 2)))
    seg_w_additions = refine_mask_with_otsu_3d(scan, additions>0)
    #delta =  seg_w_additions - vessel_seg

    refined_seg = vessel_seg.copy()
    refined_seg[seg_w_additions>0]=4
    refined_seg = refined_seg>0

    ccs, num_components = split_to_components(refined_seg, min_size=10)

    return refined_seg, ccs

def run_refinement_on_many_cases(root_dir):
    case_dirs = [f.path for f in os.scandir(root_dir) if f.is_dir()]

    for case_dir in case_dirs:
        case_path = Path(case_dir)
        scan_path = case_path / 'CT.nii.gz'
        seg_path  = case_path / "vessels_seg.nii.gz"
        lungs_seg_path  = case_path / 'lung_tissue_seg.nii.gz'

        if not scan_path.exists() or not seg_path.exists() or not lungs_seg_path.exists():
            print(f"Skipping {case_dir}: missing required files.")
            continue

        scan, affine, hdr = load_nifti_np(scan_path)
        seg, affine, hdr = load_nifti_np(seg_path)
        lungs_seg = load_nifti_np(lungs_seg_path)[0]
        refined_seg, ccs = do_vessel_refinement(scan, seg, lungs_seg, affine)

        save_nifti_np(refined_seg.astype('uint8'), affine, hdr, case_path / 'vessels_seg_refined.nii.gz')
        save_nifti_np(ccs.astype('uint'), affine, hdr, case_path / 'vessels_seg_islands.nii.gz')

if __name__ == "__main__":
    run_refinement_on_many_cases(Path('C:/Users/Arie/Desktop/mdt_lungs/nii'))


    root_dir = Path('C:/Users/Arie/Desktop/mdt_lungs/nii/1.2.826.0.1.3680043.8.498.21324089312887013224086915051758755090')
    scan_path = root_dir / 'CT.nii.gz'
    seg_path  = root_dir/"vessels_seg.nii.gz"
    lungs_seg_path  = root_dir / 'lung_tissue_seg.nii.gz'

    scan, affine, hdr = load_nifti_np(scan_path)
    seg, affine, hdr = load_nifti_np(seg_path)
    lungs_seg = load_nifti_np(lungs_seg_path)[0]
    refined_seg, ccs = do_vessel_refinement(scan, seg, lungs_seg, scan_path, seg_path)

    save_nifti_np(refined_seg.astype('uint8'), affine, hdr, root_dir / 'vessels_seg_refined3.nii.gz')

#    ccs, num_components = split_to_components(refined_seg, min_size=10)
    save_nifti_np(ccs.astype('uint'), affine, hdr, root_dir / 'vessels_seg_islands.nii.gz')

