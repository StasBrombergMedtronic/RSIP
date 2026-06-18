import cv2
import scipy.ndimage as ndi
from scipy.ndimage import binary_fill_holes
from scipy.spatial.distance import directed_hausdorff
#from cucim.skimage.morphology import distance_transform_edt
from scipy.ndimage import  grey_dilation
from scipy.ndimage import map_coordinates as scipy_map_coordinates
from cupyx.scipy.ndimage import map_coordinates as cupy_map_coordinates
from scipy.ndimage import label
import cupy as cp
from cupyx.scipy import ndimage as cndi
#import torch
#from cupy.cuda import torch_interop
#torch_interop.set_allocator(torch.cuda.memory.alloc)


import numpy as np
import colorsys
from skimage import measure

# Import consolidated morphological operations from mask_ops
from rsip.src.utils.volumes.mask_ops import (
    binary_closing_cupy,
    gray_dilation_cupy,
    distance_transform_edt_gpu,
)



def int_to_rgb(n: int) -> tuple[int, int, int]:
#    Convert an integer to a distinct RGB color.

    # Use golden ratio conjugate to spread colors
    golden_ratio_conjugate = 0.61803398875
    h = (n * golden_ratio_conjugate) % 1.0  # hue between 0 and 1
    s = 0.5 + ((n * 0.13) % 0.5)            # saturation between 0.5–1.0
    v = 0.95                                 # fixed value for bright colors

    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def affine_to_voxel_sizes(affine: np.ndarray) -> tuple[float, float, float]:
    voxel_sizes = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    return voxel_sizes


def get_central_component(mask: np.ndarray | cp.ndarray) -> np.ndarray | cp.ndarray:
    is_cupy = isinstance(mask, cp.ndarray)
    xp = cp if is_cupy else np
    mask_arr = xp.asarray(mask).astype(bool)

    # get component at the center of the image
    center = tuple(int(s // 2) for s in mask_arr.shape)
    center_on = bool(mask_arr[center].item()) if is_cupy else bool(mask_arr[center])
    if center_on:
        if is_cupy:
            labeled, _ = cndi.label(mask_arr)
        else:
            labeled, _ = label(mask_arr)
        center_label = int(labeled[center].item()) if is_cupy else int(labeled[center])
        mask_arr = labeled == center_label
    return mask_arr.astype(cp.uint8 if is_cupy else np.uint8)

def circularity_score_area(mask: np.ndarray) -> float:
    """
    Compute how circular a binary mask is.

    Parameters
    ----------
    mask : np.ndarray
        2D binary mask (0/1 or False/True)

    Returns
    -------
    float
        Circularity score in [0, 1], where 1 = perfect circle.
        Returns 0 if the mask is empty or invalid.
    """

    mask = mask.astype(bool)

    #get component at the center of the image
    center = (np.array(mask.shape) / 2).astype(int)
    if not mask[tuple(center)]:
        labeled, num_features = ndi.label(mask)
        center_label = labeled[tuple(center)]
        if center_label == 0:
            return 0.0
        mask = labeled == center_label

    # Remove small noise if needed (optional)
    #mask = morphology.remove_small_objects(mask, min_size=10)

    if np.sum(mask) == 0:
        return 0.0

    largest = mask>0
    area = np.sum(largest)

    contours = measure.find_contours(largest, 0.5)
    if len(contours) == 0:
        return 0.0

    #fit circle to contour with largest perimeter
    largest_contour = max(contours, key=lambda x: x.shape[0])
    #get contour points
    yx = largest_contour[:, :2]
    #fit circle
    (x_center, y_center), radius = cv2.maxen(yx.astype(np.float32))
    circularity = area / (np.pi * radius * radius)
    circularity = np.abs(1-circularity)

    return max(0.0, circularity)



import numpy as np
from scipy.optimize import least_squares

def fit_circle_geometric(points, mask):
    """
    Fit a circle (cx, cy, r) to 2D points by minimizing geometric
    (orthogonal) distances to the circle.

    points: array of shape (N, 2)
    returns: cx, cy, r, score, rmse
    """
    points = np.asarray(points, dtype=float)
    x = points[:, 0]
    y = points[:, 1]

    # ---- Initial guess: centroid + mean radius ----
    x_m = x.mean()
    y_m = y.mean()
    r0 = np.mean(np.sqrt((x - x_m)**2 + (y - y_m)**2))

    def residuals(params):
        cx, cy, r = params
        # radial distance of each point from (cx, cy)
        d = np.sqrt((x - cx)**2 + (y - cy)**2)
        # residual = distance from circle of radius r
        return d - r

    # Nonlinear least squares on (cx, cy, r)
    res = least_squares(
        residuals,
        x0=np.array([x_m, y_m, r0]),
        method="lm"  # Levenberg–Marquardt (good for small problems)
    )

    cy, cx, r = res.x
    resid = residuals(res.x)

    # #overlay circle and contour on mask
    # maskd = cv2.cvtColor(mask.astype('uint8'), cv2.COLOR_GRAY2BGR)*255
    # maskd = cv2.circle(maskd, (int(round(cx)), int(round(cy))), int(round(r)), (255,0,0), 1)
    # maskd = cv2.polylines(maskd, [points[:,::-1].astype(np.int32)], isClosed=True, color=(0,255,0), thickness=1)
    # cv2.imshow('fit', maskd)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()



    # Root-mean-square geometric error
    rmse = np.sqrt(np.mean(resid**2))

    # Score based on circle formula: d^2 ≈ r^2
    # Normalize RMSE by radius so it's scale-invariant
    norm_rmse = rmse / max(abs(r), 1e-12)

    # Higher score = more circle-like, 1 for perfect, down to ~0 for bad fits
    score = 1.0 - norm_rmse

    return cx, cy, r, score, rmse


def circularity_score(mask: np.ndarray) -> float:
    """
    Compute how circular a binary mask is.

    Parameters
    ----------
    mask : np.ndarray
        2D binary mask (0/1 or False/True)

    Returns
    -------
    float
        Circularity score in [0, 1], where 1 = perfect circle.
        Returns 0 if the mask is empty or invalid.
    """

    mask = mask.astype(bool)

    #get component at the center of the image
    center = (np.array(mask.shape) / 2).astype(int)
    if mask[tuple(center)]:
        labeled, num_features = label(mask)
        center_label = labeled[tuple(center)]
        mask = labeled == center_label

    # Remove small noise if needed (optional)
    #mask = morphology.remove_small_objects(mask, min_size=10)

    if np.sum(mask) == 0:
        return 0.0

    mask[0,:] = 0
    mask[-1,:] = 0
    mask[:,0] = 0
    mask[:,-1] = 0

    contours = measure.find_contours(mask>0, 0.5)
    _,_,_, score,_ = fit_circle_geometric(contours[0], mask)
    return score




def farthest_point_from_boundary(
    mask: np.ndarray | cp.ndarray,
    pixel_spacing: tuple[float, float, float] | tuple[float, float] = (1.0, 1.0),
) -> tuple[tuple[int, ...], float, np.ndarray | cp.ndarray]:
    """
    Find the voxel/pixel in a binary mask that is farthest from the boundary,
    accounting for physical pixel spacing (in mm).

    Parameters
    ----------
    mask : np.ndarray
        Binary array (2D or 3D). Nonzero = inside region.
    pixel_spacing : tuple of floats
        Pixel spacing (dy, dx) or (dz, dy, dx) in mm.

    Returns
    -------
    farthest_coord : tuple of ints
        Coordinates (indices) of the farthest point from the boundary.
    max_distance_mm : float
        Distance (in mm) from that point to the nearest boundary.
    dist_mm : np.ndarray | cp.ndarray
        Distance-transform map in mm.
    """
    # Compute Euclidean distance transform (accounts for voxel anisotropy)
    dist_mm = distance_transform_edt_gpu(mask > 0, sampling=pixel_spacing)

    # Find the farthest voxel inside the region
    if isinstance(dist_mm, cp.ndarray):
        farthest_coord_cp = cp.unravel_index(cp.argmax(dist_mm), dist_mm.shape)
        farthest_coord = tuple(int(v.item()) for v in farthest_coord_cp)
        max_distance_mm = float(dist_mm[farthest_coord].item())
    else:
        farthest_coord = np.unravel_index(np.argmax(dist_mm), dist_mm.shape)
        max_distance_mm = float(dist_mm[farthest_coord])

    return farthest_coord, max_distance_mm, dist_mm


def circle_fit_on_slice(slice: np.ndarray, seg: np.ndarray, dark_circles=False) -> tuple[tuple[int, ...], float]:
    """
    Find the voxel/pixel in a binary mask that is farthest from the boundary,
    accounting for physical pixel spacing (in mm).

    Parameters
    ----------
    slice : np.ndarray
        grayscale 2D array

    Returns
    -------
    farthest_coord : tuple of ints
        Coordinates (indices) of the farthest point from the boundary.
    max_distance_mm : float
        Distance (in mm) from that point to the nearest boundary.
    """
    # Compute Euclidean distance transform (accounts for voxel anisotropy)
    slice = (slice - slice.min())/(slice.max()-slice.min())

    #run otsu on slice
    thr, _ = cv2.threshold((slice*255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = thr/255.0

    if dark_circles:
        thr = (thr+slice.min())/2.0
        thr_img = (get_central_component(slice<thr)*255).astype(np.uint8)
    else:
        thr_img = (get_central_component(slice > thr) * 255).astype(np.uint8)

    #thr_img = thr_img*seg
    #find distance from boundary using edt
    dists = distance_transform_edt_gpu(thr_img)
    farthest_coord = np.unravel_index(np.argmax(dists*seg), dists.shape)
    max_distance_mm = dists[farthest_coord]

    # cv2.imshow('img', (slice*255).astype(np.uint8))
    # cv2.imshow('slice', (get_central_component(thr_img)*255).astype(np.uint8))
    # cv2.imshow('seg', (get_central_component(seg       )*255).astype(np.uint8))

    #cv2.waitKey(1)
    #cv2.destroyAllWindows()

    return farthest_coord, float(max_distance_mm), thr_img



def reslice_plane(volume: np.ndarray | cp.ndarray,
                  center: np.ndarray | cp.ndarray,
                  x_vec: np.ndarray | cp.ndarray,
                  y_vec: np.ndarray | cp.ndarray,
                  slice_size=(256, 256),
                  spacing=1.0):
    """
    Reslice a 3D volume along a plane defined by center, x_vec, and y_vec.

    Args:
        volume (np.ndarray): 3D array (Z, Y, X)
        center (np.ndarray): 3D coordinate [z, y, x] in voxel space
        x_vec (np.ndarray): 3D unit vector along plane X direction
        y_vec (np.ndarray): 3D unit vector along plane Y direction
        slice_size (tuple): (height, width) of output slice
        spacing (float or tuple): voxel spacing along slice axes (scalar or (dy, dx))

    Returns:
        np.ndarray | cp.ndarray: 2D resliced image.
            Uses CuPy internally when CUDA is available; output backend matches input volume.
    """
    try:
        gpu_enabled = cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        gpu_enabled = False

    input_is_cupy = isinstance(volume, cp.ndarray)
    use_cupy = input_is_cupy or gpu_enabled
    xp = cp if use_cupy else np
    map_coordinates_fn = cupy_map_coordinates if use_cupy else scipy_map_coordinates

    volume_arr = xp.asarray(volume)
    center_arr = xp.asarray(center, dtype=xp.float32)
    x_vec_arr = xp.asarray(x_vec, dtype=xp.float32)
    y_vec_arr = xp.asarray(y_vec, dtype=xp.float32)

    # Normalize direction vectors
    x_vec_arr = x_vec_arr / xp.linalg.norm(x_vec_arr)
    y_vec_arr = y_vec_arr / xp.linalg.norm(y_vec_arr)

    # Grid in slice coordinates (centered)
    h = max(1, int(round(float(slice_size[0]))))
    w = max(1, int(round(float(slice_size[1]))))
    if np.isscalar(spacing):
        dy = float(spacing)
        dx = float(spacing)
    else:
        dy = float(spacing[0])
        dx = float(spacing[1])

    yy, xx = xp.mgrid[-h // 2:h // 2, -w // 2:w // 2]
    yy = yy * dy
    xx = xx * dx

    # Compute 3D coordinates for each slice pixel
    coords = (center_arr[:, None, None]
              + x_vec_arr[:, None, None] * xx[None, :, :]
              + y_vec_arr[:, None, None] * yy[None, :, :])

    # Interpolate the volume at these coordinates
    slice_img = map_coordinates_fn(
        volume_arr,
        coords[[0, 1, 2], :, :],
        order=1,
        mode='nearest',
    )

    if input_is_cupy:
        return slice_img
    return cp.asnumpy(slice_img) if use_cupy else slice_img

def find_circle_in_image(image: np.ndarray,
                         dp=1.2,
                         min_dist=30,
                         param1=100,
                         param2=30,
                         min_radius=5,
                         max_radius=80):
    """
    Detect a circle in a 2D image using the Hough transform.

    Args:
        image: 2D numpy array
        dp, min_dist, param1, param2, min_radius, max_radius: OpenCV Hough parameters

    Returns:
        (x, y, r): Circle center (x, y) and radius, or (None, None, None) if not found
    """

    img = image.astype(np.float32)
    img = img - np.min(img)
    if np.max(img) > 0:
        img = (img / np.max(img) * 255).astype(np.uint8)

    img_blur = cv2.medianBlur(img, 3)

    if np.linalg.norm(img_blur)<0.01:
        return None, None, None

    circles = cv2.HoughCircles(img_blur, cv2.HOUGH_GRADIENT, dp=dp,
                               minDist=min_dist,
                               param1=param1, param2=param2,
                               minRadius=min_radius, maxRadius=max_radius)

    if circles is not None:
        circles = np.uint16(np.around(circles[0, :]))
        x, y, r = circles[0]
        return x, y, r
    else:
        return None, None, None


def fill_small_holes_multilabel(segmentation: np.ndarray) -> np.ndarray:
    """
    Fill holes in a multi-label segmentation image without iterating over labels.

    Parameters:
        segmentation (np.ndarray): Input segmentation image with integer labels.

    Returns:
        np.ndarray: Segmentation image with filled holes.
    """
    # Create a binary mask of the segmentation
    binary_mask = segmentation > 0

    # Fill holes in the binary mask
    filled_binary_mask = binary_fill_holes(binary_mask)

    # Dilate the segmentation to ensure label continuity near edges
    dilated_segmentation = grey_dilation(segmentation, size=(9, 9, 9))

    # Multiply the filled binary mask with the dilated segmentation
    filled_segmentation = filled_binary_mask * dilated_segmentation

    # Preserve the original segmentation labels where they exist
    filled_segmentation[segmentation > 0] = segmentation[segmentation > 0]

    return filled_segmentation


def fast_binary_closing_gpu(volume, size=9):
    """
    Fast GPU-accelerated binary closing using CuPy.
    
    Legacy wrapper - use binary_closing_cupy from rsip.src.utils.volumes.mask_ops instead.
    """
    return binary_closing_cupy(volume, size)

def fast_gray_dilation(volume, size):
    """
    Fast GPU-accelerated grayscale dilation using CuPy.
    
    Legacy wrapper - use gray_dilation_cupy from rsip.src.utils.volumes.mask_ops instead.
    """
    return gray_dilation_cupy(volume, size)

def fast_distance_transform_edt(volume, sampling=None):
    """
    GPU-first Euclidean distance transform with CPU fallback.
    """
    return distance_transform_edt_gpu(volume, sampling=sampling)

def keep_large_connected_component_binary(segmentation: np.ndarray, closing_size: int = 9) -> np.ndarray:
    """
    Keep the largest connected component for a binary segmentation image.

    Parameters:
    segmentation (np.ndarray): Input segmentation image with multiple labels.
    closing_size (int): Size of the structuring element for morphological closing. Default is 9.

    Returns:
    np.ndarray: Segmentation image with only the largest connected component
    """

    # close segmentation
    segmentation_closed = fast_binary_closing_gpu(segmentation > 0,closing_size) * 1

    # Label connected components in the binary mask
    sub_labels, num = ndi.label(segmentation_closed)
    sizes = ndi.sum(sub_labels, sub_labels, range(1, num + 1))

    # Find the index of the largest connected component
    largest_component_index = np.argmax(sizes) + 1

    # Keep only the largest connected component for the current label
    cleaned_segmentation = (sub_labels == largest_component_index)*(segmentation>0).astype('int')

    return cleaned_segmentation


def keep_large_connected_component_for_label(segmentation: np.ndarray, closing_size: int = 9) -> np.ndarray:
    """
    Keep the largest connected component for each label in a multi-label segmentation image.

    Parameters:
    segmentation (np.ndarray): Input segmentation image with multiple labels.
    closing_size (int): Size of the structuring element for morphological closing. Default is 9.

    Returns:
    np.ndarray: Segmentation image with only the largest connected component for each label retained.
    """
    # Initialize an empty array to store the cleaned segmentation
    cleaned_segmentation = np.zeros_like(segmentation).astype('int')

    # close segmentation
    segmentation_closed = fast_binary_closing_gpu(segmentation > 0,closing_size) * 1

    # Iterate over each unique label in the segmentation
    for label in np.unique(segmentation_closed):
        # Skip the background label
        if label == 0:
            continue

        # Create a binary mask for the current label
        label_mask = segmentation_closed == label

        # Label connected components in the binary mask
        sub_labels, num = ndi.label(label_mask)
        sizes = ndi.sum(sub_labels, sub_labels, range(1, num + 1))

        # Find the index of the largest connected component
        largest_component_index = np.argmax(sizes) + 1

        # Keep only the largest connected component for the current label
        cleaned_segmentation += (sub_labels == largest_component_index).astype('int') * (segmentation > 0).astype(
            'int') * label

    return cleaned_segmentation


def hausdorff_scipy(points1, points2):
    dist = max(directed_hausdorff(points1, points2)[0], directed_hausdorff(points2, points1)[0])
    return dist


def point_cloud_metrics(A, B):
    """
    Compute the mean distance, RMSE, and max distance between two point clouds A and B.

    Parameters:
        A (np.ndarray): Point cloud A of shape (N, 3).
        B (np.ndarray): Point cloud B of shape (M, 3).

    Returns:
        dict: A dictionary containing 'mean_distance', 'rmse', and 'max_distance'.
    """
    if A.shape[1] != 3 or B.shape[1] != 3:
        raise ValueError("Point clouds must have shape Nx3 and Mx3.")

    # Compute pairwise distances
    distances = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)

    # For each point in A, find the closest point in B
    min_distances = np.min(distances, axis=1)

    # Compute metrics
    mean_distance = np.mean(min_distances)
    rmse = np.sqrt(np.mean(min_distances ** 2))
    max_distance = np.max(min_distances)

    return {
        'mean_distance': mean_distance,
        'rmse': rmse,
        'max_distance': max_distance
    }
