import vtk
from vtk.util import numpy_support as nps


import cv2
import scipy.ndimage as ndi
from scipy.ndimage import binary_fill_holes
from scipy.spatial.distance import directed_hausdorff
from skimage import morphology

from enum import Enum
from pathlib import Path
import logging

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from scipy.ndimage import binary_dilation, grey_dilation
from scipy.ndimage import convolve
from skimage.feature import peak_local_max
import skfmm

import cupy as cp
from cupyx.scipy import ndimage
#import torch
#from cupy.cuda import torch_interop
#torch_interop.set_allocator(torch.cuda.memory.alloc)


from rsip.src.utils.io import load_nifti_np, save_nifti_np

from evo.skeleton_graph.volume_tree_node import VolumeTreeNode
from evo.skeleton_graph.volume_tree import VolumeTree

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from scipy.ndimage import map_coordinates


def affine_to_voxel_sizes(affine: np.ndarray) -> tuple[float, float, float]:
    voxel_sizes = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    return voxel_sizes


def volume_tree_to_vtk_mesh(
    volume_tree,
    radii_in_voxels: bool = False,
    tube_sides: int = 16,
    tube_capping: bool = True,
    scale_radius: float = 1.0,
    affine: np.ndarray | None = None,
) -> "vtk.vtkPolyData":
    """
    Convert a VolumeTree into a single tubular vtkPolyData mesh.

    Parameters
    ----------
    volume_tree : VolumeTree
        The input volume tree instance.
    radii_in_voxels : bool
        If True, node.radius is in voxels and converted to mm using volume_tree.voxel_size.
    tube_sides : int
        Number of sides for the tube.
    tube_capping : bool
        Whether to cap tube ends.
    scale_radius : float
        Global radius scaling factor.
    affine : np.ndarray, optional
        4x4 affine transformation matrix.
        Affects both node coordinates and radius (scaling).

    Returns
    -------
    vtk.vtkPolyData
        Combined tubular mesh of the VolumeTree.
    """

    append = vtk.vtkAppendPolyData()  # modern VTK has no SetMergePoints

    # Identity affine if none provided
    if affine is None:
        affine = np.eye(4)

    # Compute mean spatial scaling from affine
    spatial_scale = float(np.mean(np.linalg.norm(affine[:3, :3], axis=0)))

    def node_radius_mm(node):
        """Compute radius in mm, scaled by affine and optional user factor."""
        r = float(node.radius)
        if radii_in_voxels:
            vs = np.array(volume_tree.voxel_size, dtype=float)
            mm_per_vox = float(np.mean(vs))
            r *= mm_per_vox
        return r * scale_radius * spatial_scale

    for branch in volume_tree.branches:
        nodes = branch.nodes
        if len(nodes) < 2:
            continue

        pts = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        radii_array = vtk.vtkDoubleArray()
        radii_array.SetName("Radius")

        id_list = vtk.vtkIdList()

        for n in nodes:
            zyx = np.array(n.zyx_vox, dtype=float)
            z, y, x = zyx
            # Apply affine to coordinates
            zyx = np.array([z, y, x, 1.0])
            zw, yw, xw = (affine @ zyx)[:3]

            pid = pts.InsertNextPoint(zw, yw, xw)
            id_list.InsertNextId(pid)
            radii_array.InsertNextValue(node_radius_mm(n))

        # Build polyline for this branch
        lines.InsertNextCell(id_list)

        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetLines(lines)
        poly.GetPointData().SetScalars(radii_array)

        tube = vtk.vtkTubeFilter()
        tube.SetInputData(poly)
        tube.SetNumberOfSides(int(tube_sides))
        tube.SetCapping(1 if tube_capping else 0)
        tube.SetRadius(1.0)
        tube.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
        tube.Update()

        append.AddInputData(tube.GetOutput())

    # Combine all tubes
    append.Update()

    # Clean merged data (remove duplicates)
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputConnection(append.GetOutputPort())
    cleaner.Update()

    # Compute normals for smooth shading
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(cleaner.GetOutputPort())
    normals.AutoOrientNormalsOn()
    normals.ConsistencyOn()
    normals.SplittingOff()
    normals.Update()

    mesh = vtk.vtkPolyData()
    mesh.ShallowCopy(normals.GetOutput())
    return mesh



def farthest_point_from_boundary(mask: np.ndarray, pixel_spacing: tuple[float, float, float] | tuple[float, float] = (1.0, 1.0)) -> tuple[tuple[int, ...], float]:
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
    """
    # Compute Euclidean distance transform (accounts for voxel anisotropy)
    dist_mm = distance_transform_edt(mask > 0, sampling=pixel_spacing)

    # Find the farthest voxel inside the region
    farthest_coord = np.unravel_index(np.argmax(dist_mm), dist_mm.shape)
    max_distance_mm = dist_mm[farthest_coord]

    return farthest_coord, float(max_distance_mm), dist_mm


def reslice_plane(volume: np.ndarray,
                  center: np.ndarray,
                  x_vec: np.ndarray,
                  y_vec: np.ndarray,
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
        np.ndarray: 2D resliced image
    """
    # Normalize direction vectors
    x_vec = x_vec / np.linalg.norm(x_vec)
    y_vec = y_vec / np.linalg.norm(y_vec)

    # Grid in slice coordinates (centered)
    h, w = slice_size
    if np.isscalar(spacing):
        dy = dx = spacing
    else:
        dy, dx = spacing

    yy, xx = np.mgrid[-h // 2:h // 2, -w // 2:w // 2]
    yy = yy * dy
    xx = xx * dx

    # Compute 3D coordinates for each slice pixel
    coords = (center[:, None, None]
              + x_vec[:, None, None] * xx[None, :, :]
              + y_vec[:, None, None] * yy[None, :, :])

    # Interpolate the volume at these coordinates
    slice_img = map_coordinates(volume,
                                [coords[0], coords[1], coords[2]],
                                order=1,
                                mode='nearest')

    return slice_img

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


def remove_small_cc(seg: np.ndarray, min_size: int = 100, labeled_volume: np.ndarray | None = None) -> np.ndarray:
    """
    Remove small connected components from a segmentation volume.

    Parameters:
        seg (np.ndarray): Input segmentation array.
        labeled_volume (np.ndarray | None, optional): Precomputed labeled volume. If provided,
                                                      it is used to avoid recomputing labels.

    Returns:
        np.ndarray: Segmentation array with small connected components removed.
    """

    if labeled_volume is None:
        labeled_volume, _ = ndi.label(seg, np.ones((3, 3, 3)))

    # Get bounding boxes of connected components
    slices = ndi.find_objects(labeled_volume)

    # Initialize output array
    output = np.zeros_like(seg)

    # Iterate over connected components
    for i, sl in enumerate(slices, start=1):
        if sl is not None:
            # Extract sub-volume of the component
            component = (labeled_volume[sl] == i)
            # If component touches the mask and is larger than min_size, retain it
            if np.sum(component) >= min_size:
                output[sl][component] = 1

    return output


def remove_small_cc_for_each_component(seg: np.ndarray, min_size: int = 50) -> np.ndarray:
    """
    Remove small connected components from a segmentation volume for each connected component.

    Parameters:
        seg (np.ndarray): Input segmentation array.

    Returns:
        np.ndarray: Segmentation array with small connected components removed.
    """
    # Get bounding boxes of connected components
    slices = ndi.find_objects(seg)

    # Initialize output array
    output = np.zeros_like(seg)

    # Iterate over connected components
    for i, sl in enumerate(slices, start=1):
        if sl is not None:
            # Extract sub-volume of the component
            # if i == 10:
            #    print(i)
            component = (seg[sl] == i)
            # If component is larger than min_size, retain it
            component = remove_small_cc(component, min_size)
            output[sl][component] = i

    return output

def fast_binary_closing_gpu(volume, size=9):
    volume_gpu = cp.asarray(volume, dtype=cp.bool_)
    structure = cp.ones((size, size, size), dtype=cp.bool_)
    closed_gpu = ndimage.binary_closing(volume_gpu, structure=structure, border_value=0)
    closed = cp.asnumpy(closed_gpu)
    return closed.astype(np.uint8)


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


class EndpointMethod(Enum):
    SKEL = "skel"
    LOCAL_MAX_DIST = "local_max_dist"

class TargetMethod(Enum):
    THICK_TUBES = "thich_tubes"
    LUNG_SEG = "lung_seg"
    LUNG_AND_DIST = "lung_and_dist"

class VelocityInSeg(Enum):
    HU = "hu"
    DIST_FROM_BOUNDARY = "dist_from_boundary"

class LungPathsFinder:
    """
    Class to compute paths from vessel-like segmentation using the Fast Marching Method.
    The paths go from the vessels endpoint to the vessels origin, usually near the heart.
    """

    def __init__(self,
                 target_map_boundary_dist:float=5.0,
                 is_distance_in_voxels:bool=True,
                 possible_locations_mask:np.ndarray|None=None,
                 endpoints_method:EndpointMethod=EndpointMethod.LOCAL_MAX_DIST,
                 velocity_in_seg:VelocityInSeg=VelocityInSeg.HU,
                 target_method:TargetMethod=TargetMethod.THICK_TUBES):

        self.target_map_boundary_dist = target_map_boundary_dist
        self.is_distance_in_voxels = is_distance_in_voxels
        self.possible_locations_mask = possible_locations_mask
        self.endpoints_method = endpoints_method
        self.velocity_in_seg = velocity_in_seg
        self.target_method = target_method
        self.vtn_list = []

    def _make_target_map_from_thick_tubes(self, seg: np.ndarray, affine: np.ndarray) -> np.ndarray:
        '''
        creates the origin by finding all voxels in seg that are at least
        target_map_boundary_dist away from the seg boundary. The assumption here is that the vessels are thin while the heart
        is large, so the heart region will be the only region that is far from the segmentation boundary.
        '''

        seg_bool = seg > 0
        if self.is_distance_in_voxels:
            d_vox = self.target_map_boundary_dist
        else:
            voxel_sizes = affine_to_voxel_sizes(affine)
            mean_vox = float(np.mean(voxel_sizes))
            d_vox = self.target_map_boundary_dist / mean_vox
        dist = distance_transform_edt(seg_bool)
        return np.logical_and(seg_bool, dist >= d_vox)

    def _make_target_map_from_lung_segmentation(self, tube_seg:np.ndarray, lung_lung: np.ndarray) -> np.ndarray:
        '''
        creates the origin by finding all voxels that aren't removed by closing the lung seg.
        '''

        #close lung segmentation to avoid holes
        lung_lung_closed = morphology.binary_closing(lung_lung > 0,
                                                    np.ones((9, 9, 9)))>0
        target_map = tube_seg.copy()
        target_map[lung_lung_closed>0] = 0

        #remove small components from target map
        target_map = remove_small_cc(target_map, min_size=50)

        return target_map

    def _make_target_map_from_lung_and_dist(self, tube_seg:np.ndarray, lung_lung: np.ndarray) -> np.ndarray:
        '''
        creates the origin, by combining lung seg and distance from boundary
        '''

        target_map_from_lung_seg = self._make_target_map_from_lung_segmentation(tube_seg, lung_lung)

        #crop to non zero region of target map
        ys,xs,zs = np.where(target_map_from_lung_seg>0)
        if len(ys)==0:
            return target_map_from_lung_seg
        miny,maxy = ys.min(), ys.max()
        minx,maxx = xs.min(), xs.max()
        minz,maxz = zs.min(), zs.max()
        tube_seg_cropped = tube_seg[miny:maxy+1, minx:maxx+1, minz:maxz+1]

        seg_bool = tube_seg_cropped > 0
        dist = distance_transform_edt(seg_bool)
        biggest90th = np.percentile(dist[seg_bool], 90)
        dist_mask = dist >= biggest90th
        ys,_,_ = np.where(dist_mask>0)
        dist_mask[min(ys)+5:,: , : ] = 0  # remove lower parts to avoid keep target in trachea region

        #place dist_mask back to target_map
        target_map = np.zeros_like(target_map_from_lung_seg)
        target_map[miny:maxy+1, minx:maxx+1, minz:maxz+1][dist_mask] = 1

        return target_map

    def _make_velocity_map(self, scan: np.ndarray, seg: np.ndarray) -> np.ndarray:
        '''
        creates a velocity map for the fast marching method. The velocity is high inside the segmentation and low outside.
        The velocity inside the segmentation is based on the HU values or distance from boundary. Inorder to allow paths
        to go outside the segmentation mask, additional candidate locations can be provided via possible_locations_mask,
        however the velocity outside the segmentation is very low to prioritize paths inside the segmentation.
        '''
        if scan.min() == scan.max():
            return np.zeros_like(scan, dtype=np.float32) # no variation in scan means no vessels. Return zero velocity

        seg_bool = seg > 0
        if self.possible_locations_mask is not None:
            #dilate seg to get expended region
            expanded_velocity_map = np.logical_xor(self.possible_locations_mask, seg_bool)
        else:
            expanded_velocity_map = np.zeros_like(seg, dtype=bool)
        velocity = np.full(scan.shape, 0, dtype=np.float32)  # very small outside seg

        if seg_bool.sum() == 0:
            return velocity
        scan_normalized = (scan - scan.min()) / (scan.max() - scan.min()) if scan.max() > scan.min() else np.zeros_like(scan)

        hu_at_seg = scan[seg_bool]
        hu_at_seg = (hu_at_seg-np.min(hu_at_seg))/(np.max(hu_at_seg)-np.min(hu_at_seg))+0.1

        if self.velocity_in_seg == VelocityInSeg.HU:
            velocity[seg_bool] = 10.0*hu_at_seg
        elif self.velocity_in_seg == VelocityInSeg.DIST_FROM_BOUNDARY:
            dist_from_boundary = distance_transform_edt(seg_bool)
            velocity[seg_bool] = 0.1 + 10*(dist_from_boundary[seg_bool]**2)
        else:
            raise ValueError(f"Unknown velocity_in_seg: {self.velocity_in_seg}")

        velocity[expanded_velocity_map>0] = 0.0001 * np.exp(scan_normalized[expanded_velocity_map>0])
        velocity = velocity + skeletonize(seg) * 1000  # prioritize skeleton

        # Clean boundaries
        velocity[[0, -1], :, :] = 0
        velocity[:, [0, -1], :] = 0
        velocity[:, :, [0, -1]] = 0

        return velocity

    def _find_endpoints_from_skel(self, seg: np.ndarray, target_map: np.ndarray) -> np.ndarray:
        '''
        creates endpoints (parts of vessel which are distant from the origin) by skeletonizing the segmentation and finding the endpoints of the skeleton, defined as points
        having only one neighbor.
        '''
        seg_bool = seg > 0
        skeleton = skeletonize(seg_bool).astype(np.uint8)

        kernel = np.ones((3, 3, 3), dtype=np.int8)
        kernel[1, 1, 1] = 0
        neighbor_count = convolve(skeleton, kernel, mode='constant', cval=0)

        endpoints = (skeleton == 1) & (neighbor_count == 1) & (~target_map)

        # Clean boundaries
        endpoints[[0, -1], :, :] = 0
        endpoints[:, [0, -1], :] = 0
        endpoints[:, :, [0, -1]] = 0

        #endpoints_dilated = binary_dilation(endpoints, structure=np.ones((3, 3, 3)))
        #save_nifti(endpoints_dilated, np.eye(4), None, "C:/Users/Arie/Desktop/mdt_lungs/nii/case/endpoints_skel.nii.gz")

        return endpoints

    def _find_endpoints_from_dist_transform(
        self, seg: np.ndarray, travel_time: np.ndarray, dist_from_boundary:np.ndarray) -> np.ndarray:
        '''
        creates endpoints (parts of vessel which are distant from the origin) by finding local maxima in the travel time map
        '''
        travel_time_filled = travel_time.copy()
        travel_time_filled[seg==0] = -np.inf
        travel_time_filled[np.isnan(travel_time_filled)]=-np.inf

        travel_time_filled2 = travel_time_filled.copy()
        travel_time_filled2[travel_time_filled==-np.inf]=-9999
        #save for debug
        #save_nifti_np(travel_time_filled2, self.affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/travel_time_filled.nii.gz")
        #save_nifti_np((travel_time_filled2>0).astype('uint8'), self.affine, None,"C:/git/gfxEngine/medGfxEngine/volumes/shared/1/travel_time_filled_bin.nii.gz")

        coords = peak_local_max(travel_time_filled, min_distance=3)
        endpoints = np.zeros_like(seg, dtype=bool)
        endpoints[tuple(coords.T)] = True
        save_nifti_np(binary_dilation(endpoints).astype('uint8'), self.affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/endpoints_debug.nii.gz")

        dist_from_boundary_local_max = grey_dilation(dist_from_boundary, size=(11,11,11))
        on_thick_tubes = dist_from_boundary_local_max >= 4
        on_thick_tubes[dist_from_boundary_local_max >= 4] = True
        on_thick_tubes[seg==0] = False
        save_nifti_np(on_thick_tubes.astype('uint8'), self.affine, None,
                      "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/on_thick_tubes.nii.gz")
        endpoints[on_thick_tubes] = False
        save_nifti_np(binary_dilation(endpoints).astype('uint8'), self.affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/endpoints_debug2.nii.gz")


        # Clean boundaries
        endpoints[[0, -1], :, :] = 0
        endpoints[:, [0, -1], :] = 0
        endpoints[:, :, [0, -1]] = 0

        return endpoints

    def _trace_paths(
        self, travel_time: np.ndarray, endpoints: np.ndarray, target_map: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Performs gradient descent on the travel-time map from endpoints toward targets.
        """

        endpoints[~np.isfinite(travel_time)] = 0

        path_img = target_map.astype(np.uint8)

        endpoint_indices = np.argwhere(endpoints)
        #we do two passes on the routes because we want to skeletonize the paths to avoid thick paths

        parent_img = np.zeros(travel_time.shape + (3,), dtype=np.int16)
        for yxz in endpoint_indices:
            current = np.array(yxz, dtype=np.int32)
            prev = None
            while True:
                if prev is not None:
                    parent_img[tuple(prev)] = current
                if path_img[tuple(current)] == 1:
                    break
                val = travel_time[tuple(current)]
                if np.isinf(val) or np.isnan(val):
                    break
                path_img[tuple(current)] = 1
                if target_map[tuple(current)] or np.any(current == 0):
                    break

                neighborhood = travel_time[
                    current[0] - 1 : current[0] + 2,
                    current[1] - 1 : current[1] + 2,
                    current[2] - 1 : current[2] + 2,
                ]
                if np.min(neighborhood) == neighborhood[1, 1, 1]:
                    break
                step = np.unravel_index(np.argmin(neighborhood), neighborhood.shape)
                step = np.array(step) - 1
                if np.all(step == 0):
                    break
                prev = current.copy()
                current += step

        return path_img, parent_img

#*********    volume_tree creation functions  *********
    def _refine_pos_and_radius(self, coord:tuple[int, int, int], r:float, parent_coords:tuple[int, int, int], tube_seg:np.ndarray, dist_from_boundary:np.ndarray) -> tuple[tuple[int, int, int], float]|None:
        path_dir = np.array(coord) - np.array(parent_coords)
        path_dir = path_dir / np.linalg.norm(path_dir)

        # get two orthogonal vectors to path_dir
        if abs(path_dir[0]) < abs(path_dir[1]) and abs(path_dir[0]) < abs(path_dir[2]):
            temp_vec = np.array([1, 0, 0])
        elif abs(path_dir[1]) < abs(path_dir[2]):
            temp_vec = np.array([0, 1, 0])
        else:
            temp_vec = np.array([0, 0, 1])
        ortho1 = np.cross(path_dir, temp_vec)
        ortho1 = ortho1 / np.linalg.norm(ortho1)
        ortho2 = np.cross(path_dir, ortho1)
        ortho2 = ortho2 / np.linalg.norm(ortho2)

        if r < 0.5:
            r = 0.5
        #print(r)
        # get resliced image in the plane defined by ortho1 and ortho2
        scale_factor = 30.0/r
        if scale_factor>30.0:
            scale_factor=30.0
        #
        # if r>2.0:
        #     scale_factor = 10.0
        # else:
        #     scale_factor = 30.0
        #resliced_scan = reslice_plane(scan, np.array(coord), ortho1, ortho2, slice_size=(r*5*scale_factor, r*5*scale_factor), spacing=1.0/scale_factor)
        reslices_seg = reslice_plane(tube_seg, np.array(coord), ortho1, ortho2,
                                     slice_size=(r * 5 * scale_factor, r * 5 * scale_factor),
                                     spacing=1.0 / scale_factor)

        reslices_seg = (reslices_seg>0.5).astype('int')
        voxel_size = affine_to_voxel_sizes(self.affine)
        ortho1_len = np.linalg.norm(ortho1 * voxel_size)
        ortho2_len = np.linalg.norm(ortho2 * voxel_size)

        (new_y, new_x), new_r, dist_mm = farthest_point_from_boundary(reslices_seg, pixel_spacing=(ortho2_len/scale_factor, ortho1_len/scale_factor))

        # if new_x is not None and new_r is not None and r<0.8:
        #     reslices_seg_mm = cv2.resize(reslices_seg, None, fx=ortho1_len, fy=ortho2_len, interpolation=cv2.INTER_NEAREST)
        #     new_x = int(new_x * (ortho1_len))
        #     new_y = int(new_y * (ortho2_len))
        #     reslices_seg_mm = cv2.cvtColor(reslices_seg_mm.astype(np.float32), cv2.COLOR_GRAY2BGR)
        #     reslices_seg_mm = cv2.circle(reslices_seg_mm, (new_x, new_y), int(new_r * scale_factor), (1, 0, 0), 1)
        #     reslices_seg_mm = cv2.circle(reslices_seg_mm, (resliced_scan.shape[1] // 2, resliced_scan.shape[0] // 2),int(r * scale_factor), (0, 0, 1), 1)
        #     cv2.imshow('dist_mm', (reslices_seg_mm / reslices_seg_mm.max()).astype(np.float32))
        #     cv2.waitKey(0)
        #     cv2.destroyAllWindows()

        # fix coord and radius due to sampling of resliced image
        if new_x is not None and new_r is not None:
            # convert new_x, new_y to 3D coord
            offset_ortho1 = (new_x - reslices_seg.shape[1] // 2) / scale_factor
            offset_ortho2 = (new_y - reslices_seg.shape[0] // 2) / scale_factor
            new_coord = np.array(coord) + ortho1 * offset_ortho1 + ortho2 * offset_ortho2
            new_y, new_x, new_z = new_coord
            #new_r = dist_from_boundary[int(round(new_y)), int(round(new_x)), int(round(new_z))]
            #new_r = new_r / scale_factor
            #convert radius to mm by
            return (new_y, new_x, new_z), new_r
        return None

    def _dfs(self, parent_vtn, coord, path, added_to_paths_map, children_dict, radii_map, endpoints, dist_from_junction, scan, tube_seg):
        '''
        Depth-First Search to find all paths from origins to endpoints.
        Each stored node contains a coordinate and a radii in this coordinate.
        The paths are ordered from the origin towards the endpoints.
        '''
        y, x, z = coord
        path.append((y, x, z, radii_map[y, x, z]))
        r = radii_map[y, x, z]
        vtn = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(y, x, z), radius=r, parent=parent_vtn)
        self.vtn_list.append(vtn)

        dist_from_junction=dist_from_junction+1

        if len(children_dict.get((y, x, z), []))<2:
            do_skip = dist_from_junction % 8 != 0 #make sure there is enough distance from last junction

            parent_coords = parent_vtn.zyx_vox
            grandparent_coords = parent_vtn.parent.zyx_vox if parent_vtn.parent is not None else None

            if not do_skip and grandparent_coords is not None:
                #find dir between grandparent-to-parent and curr-to-parent
                dir1 = np.array(parent_coords) - np.array(grandparent_coords)
                dir2 = np.array(coord) - np.array(parent_coords)
                dir1 = dir1 / np.linalg.norm(dir1)
                dir2 = dir2 / np.linalg.norm(dir2)
                cos_angle = np.dot(dir1, dir2)
                #skip if angles are similar
                if cos_angle > 0.99:
                    do_skip = True

            if do_skip:
                #continue to child without adding current node to path
                self.vtn_list.pop()
                if len(children_dict.get((y, x, z), []))==1:
                    child = children_dict.get((y, x, z), [])[0]
                    self._dfs(parent_vtn, child, path, added_to_paths_map, children_dict, radii_map, endpoints, dist_from_junction, scan=scan, tube_seg=tube_seg)
                path.pop()
                return

            #refine position of coord and radius based on segmentation in slice perpendicular to path direction
            if parent_vtn.parent is not None:
                refine_res = self._refine_pos_and_radius(coord, r, parent_vtn.zyx_vox, tube_seg, radii_map)
                if refine_res is not None:
                    vtn.zyx_vox, vtn.radius = refine_res
                    vtn.zyx_vox = tuple(c+d/2.0 for c,d in zip(vtn.zyx_vox, affine_to_voxel_sizes(self.affine)))
                zyx = np.array(vtn.zyx_vox).astype('int')
                self.refined_path_img[zyx[0], zyx[1], zyx[2]] = vtn.radius


        else:
            dist_from_junction=0

        # if reached an endpoint - save the path
        if endpoints[y, x, z]:
            path.pop()
            return

        # recurse into children
        for child in children_dict.get((y, x, z), []):
            self._dfs(vtn, child, path, added_to_paths_map, children_dict, radii_map, endpoints, dist_from_junction, scan=scan, tube_seg=tube_seg)

        path.pop()

    def _to_volume_tree(self, path_img, parent_img, origins, endpoints, radii_map, affine, scan, tube_seg) -> VolumeTree:
        """
        Perform DFS traversal from origins to endpoints in a 3D routes map.
        It uses routes_map, parent_map, radii_map, origins, and endpoints attributes of the class to compute paths from
        the roots to the endpoints using DFS. The volume_tree_nodes are created during the traversal.

        Returns:
            list of paths, where each path is a list of tuples (y,x,z,radius)
        """
        H, W, D = path_img.shape

        # ---- Precompute children adjacency ----
        children_dict = {}
        relevant_mask = (path_img > 0) | (origins > 0) | (endpoints > 0)
        relevant_coords = np.argwhere(relevant_mask)

        for y, x, z in relevant_coords:
            py, px, pz = parent_img[y, x, z].astype(int)
            if py == y and px == x and pz == z:
                continue  # no parent
            if endpoints[py, px, pz]:
                continue  # parent is endpoint - stop
            if px==0 and py==0 and pz==0:
                continue #invalid parent
            if path_img[py, px, pz]==0 and origins[py, px, pz]==0 and endpoints[py, px, pz]==0:
                raise ValueError(f'Parent {py, px, pz} of {y, x, z} is not in routes_map, origins or endpoints')

            if 0 <= py and py < H and 0 <= px and px < W and 0 <= pz and pz < D:
                children_dict.setdefault((py, px, pz), []).append((y, x, z))

        #save junctions for debug
        junctions_img = np.zeros_like(path_img, dtype=np.uint8)
        for parent, children in children_dict.items():
            if len(children)>=2:
                junctions_img[parent] = 1
        save_nifti_np(junctions_img, affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/junctions.nii.gz")

        origin_coords = np.argwhere((origins > 0) & (path_img > 0))

        # ---- Launch DFS from each origin ----
        added_to_paths_map = np.zeros_like(path_img, dtype=bool)
        origins_center = np.mean(origin_coords,axis=0)
        vtn_root = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(origins_center[0], origins_center[1], origins_center[2]), radius=1)

        self.vtn_list.append(vtn_root)
        self.refined_path_img = np.zeros_like(path_img, dtype=np.float32)
        tube_seg = tube_seg.astype('float')
        for oy, ox, oz in origin_coords:
            if len(children_dict.get((oy, ox, oz), []))>0:
                self.refined_path_img[oy, ox, oz] = radii_map[oy, ox, oz]
                self._dfs(vtn_root, (oy, ox, oz), [], added_to_paths_map, children_dict, radii_map, endpoints, dist_from_junction=0, scan=scan, tube_seg=tube_seg)

        voxel_size = affine_to_voxel_sizes(affine)
        shape = np.array(path_img.shape)
        volume_tree = VolumeTree(nodes= self.vtn_list, shape=shape, voxel_size=voxel_size)

        #save refined path image for debug
        save_nifti_np(self.refined_path_img, affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/refined_path_img.nii.gz")

        return volume_tree

#*********    main pipeline function  *********
    def run(
        self,
        scan: np.ndarray,
        tube_seg: np.ndarray,
        affine: np.ndarray,
        endpoints: np.ndarray | None = None,
        lung_seg: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Executes the full lung path finding pipeline.
        """
        assert scan.shape == tube_seg.shape, "Scan and segmentation must have the same shape"

        tube_seg = remove_small_cc(tube_seg, min_size=5)
        #close small holes in segmentation
        tube_seg = binary_fill_holes(tube_seg)

        #save for debug
        save_nifti_np(tube_seg.astype(np.uint8), affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/cleaned_tube_seg.nii.gz")

        logger.info("Generating target map...")
        if self.target_method == TargetMethod.THICK_TUBES:
            target_map = self._make_target_map_from_thick_tubes(tube_seg, affine)
        elif self.target_method == TargetMethod.LUNG_SEG:
            if lung_seg is None:
                raise ValueError("full_seg must be provided when target_method is FULL_SEG")
            target_map = self._make_target_map_from_lung_segmentation(tube_seg.copy(), lung_seg.copy())
        elif self.target_method == TargetMethod.LUNG_AND_DIST:
            if lung_seg is None:
                raise ValueError("full_seg must be provided when target_method is FULL_SEG")
            target_map = self._make_target_map_from_lung_and_dist(tube_seg.copy(), lung_seg.copy())
        else:
            raise ValueError(f"Unknown target_method: {self.target_method}")

        logger.info("Computing velocity map...")
        if self.possible_locations_mask is None:
            self.possible_locations_mask = binary_dilation(tube_seg, structure=np.ones((3, 3, 3)))
        velocity = self._make_velocity_map(scan, tube_seg)

        possible_travel_mask = (velocity > 0)
        #save for debug
        #save_nifti_np(possible_travel_mask.astype(np.uint8), affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/possible_travel_mask.nii.gz")

        phi = np.where(target_map, -1.0, 1.0)
        travel_time = skfmm.travel_time(phi, speed=velocity).filled(np.inf)
        travel_time[target_map] = -1

        seg_reachable = tube_seg.copy()
        seg_reachable[~np.isfinite(travel_time)] = 0


        travel_time_filled = travel_time.copy()
        travel_time_filled[tube_seg==0] = 0

        dist_from_boundary = distance_transform_edt(tube_seg > 0)
        voxel_sizes = affine_to_voxel_sizes(affine)
        dist_from_boundary_mm = distance_transform_edt(tube_seg > 0, sampling=voxel_sizes)


        self.affine = affine

        logger.info("Detecting endpoints...")
        if endpoints is None:
            if self.endpoints_method == EndpointMethod.SKEL:
                endpoints = self._find_endpoints_from_skel(tube_seg, target_map)
            elif self.endpoints_method == EndpointMethod.LOCAL_MAX_DIST:
                endpoints = self._find_endpoints_from_dist_transform(tube_seg, travel_time, dist_from_boundary)
            else:
                raise ValueError(f"Unknown endpoints_method: {self.endpoints_method}")

        logger.info("Tracing paths...")
        path_img, parent_img = self._trace_paths(travel_time, endpoints, target_map)

        logger.info("Building volume tree...")
        seg_volume_tree = self._to_volume_tree(path_img, parent_img, target_map, endpoints, dist_from_boundary_mm, affine, scan, tube_seg)
        logger.info("Finished creating volume tree with %d nodes.", len(seg_volume_tree.nodes))

        return {
            "target_map": target_map,
            "velocity": velocity,
            "endpoints": endpoints,
            "travel_time": travel_time_filled,
            "path_img": path_img,
            "parent_img": parent_img,
            "dist_from_boundary": dist_from_boundary,
            "volume_tree": seg_volume_tree,
            "seg_reachable": seg_reachable
        }





def main():
    # Initialize with distance threshold (in voxels here)

    #vessels path finder
    path_finder = LungPathsFinder(target_map_boundary_dist=5, is_distance_in_voxels=True, endpoints_method=EndpointMethod.LOCAL_MAX_DIST, target_method=TargetMethod.LUNG_SEG)

    #airways lung finder
    #path_finder = LungPathsFinder(target_map_boundary_dist=5, is_distance_in_voxels=True, velocity_in_seg=VelocityInSeg.DIST_FROM_BOUNDARY, endpoints_method=EndpointMethod.LOCAL_MAX_DIST, target_method=TargetMethod.LUNG_AND_DIST)


    #root_folder = Path('C:/Users/Arie/Desktop/mdt_lungs/nii/1.2.826.0.1.3680043.8.498.12414097124651227010089948057629528373')
    root_folder = Path('C:/git/gfxEngine/medGfxEngine/volumes/shared/280')

    #scan_path = root_folder/'ct.nii.gz'
    scan_path = root_folder / 'ctvolume.nii.gz'

    #seg_path  = root_folder / 'vessels_seg_fixed.nii.gz'
    seg_path  = root_folder / 'pred_seg.nii.gz'


    scan, affine, header = load_nifti_np(scan_path)
    full_seg, _, _ = load_nifti_np(seg_path)
    tube_seg=full_seg==2 # vessels
    #tube_seg=full_seg==3 # airways
    lung_seg = (full_seg==1)

    save_nifti_np(tube_seg.astype(np.uint8), affine, header, root_folder / "input_seg.nii.gz")


    results = path_finder.run(scan, tube_seg, affine, lung_seg=lung_seg)

    # Inspect results
    print("Target map voxels:", results["target_map"].sum())
    print("Endpoints found:", results["endpoints"].sum())


    save_nifti_np(results['target_map'].astype(np.uint8), affine, header, root_folder / "target_map.nii.gz")
    save_nifti_np(results['velocity'], affine, header, root_folder / "velocity_map.nii.gz")
    save_nifti_np( binary_dilation(results['endpoints'].astype(np.uint8)), affine, header, root_folder / "endpoints.nii.gz")
    save_nifti_np(results['travel_time'], affine, header, root_folder / "travel_time.nii.gz")
    save_nifti_np(results['path_img'], affine, header, root_folder / "paths.nii.gz")
    save_nifti_np(results['parent_img'].astype(np.int16), affine, header, root_folder / "parent_img.nii.gz")
    save_nifti_np(results['dist_from_boundary'], affine, header, root_folder / "dist_from_boundary.nii.gz")
    results['volume_tree'].write(root_folder/'skeleton_graph_128.graph')
    save_nifti_np(results['seg_reachable'].astype(np.uint8), affine, header, root_folder / "seg_reachable.nii.gz")
    save_nifti_np(skeletonize(tube_seg > 0).astype(np.uint8), affine, header, root_folder / "seg_skel.nii.gz")

    mesh = volume_tree_to_vtk_mesh(results['volume_tree'],
                                   radii_in_voxels=False,  # set True if node.radius is in voxels
                                   tube_sides=24,
                                   tube_capping=True,
                                   scale_radius=1.0,
                                   affine=affine)

    writer = vtk.vtkPolyDataWriter()
    writer.SetInputData(mesh)
    writer.SetFileName(root_folder/'skeleton_graph_128.vtk')
    writer.SetFileTypeToBinary()
    writer.Write()

    #sanity check - compare paths to paths_ref
    if (root_folder / "paths_ref.nii.gz").exists():
        paths_ref, _, _ = load_nifti_np(root_folder / "paths_ref.nii.gz")
        diff = np.linalg.norm(results['path_img'] - paths_ref)
        print("Difference from reference paths:", diff)


if __name__ == "__main__":
    main()