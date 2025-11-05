import scipy.ndimage as ndi
from scipy.ndimage import binary_fill_holes, grey_dilation
from scipy.spatial.distance import directed_hausdorff
from skimage import morphology

from enum import Enum
from pathlib import Path
import logging

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from scipy.ndimage import binary_dilation
from scipy.ndimage import convolve
from skimage.feature import peak_local_max
import skfmm

from src.utils.io import load_nifti_np, save_nifti_np

from evo.skeleton_graph.volume_tree_node import VolumeTreeNode
from evo.skeleton_graph.volume_tree import VolumeTree

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)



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
    segmentation_closed = morphology.binary_closing(segmentation > 0,
                                                    np.ones((closing_size, closing_size, closing_size))) * 1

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
        creates the origin, usually near the heart, by finding all voxels in seg that are at least
        target_map_boundary_dist away from the seg boundary. The assumption here is that the vessels are thin while the heart
        is large, so the heart region will be the only region that is far from the segmentation boundary.
        '''

        seg_bool = seg > 0
        if self.is_distance_in_voxels:
            d_vox = self.target_map_boundary_dist
        else:
            voxel_sizes = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
            mean_vox = float(np.mean(voxel_sizes))
            d_vox = self.target_map_boundary_dist / mean_vox
        dist = distance_transform_edt(seg_bool)
        return np.logical_and(seg_bool, dist >= d_vox)

    def _make_target_map_from_lung_segmentation(self, tube_seg:np.ndarray, lung_lung: np.ndarray) -> np.ndarray:
        '''
        creates the origin, usually near the heart, by finding all voxels in seg that are at least
        target_map_boundary_dist away from the seg boundary. The assumption here is that the vessels are thin while the heart
        is large, so the heart region will be the only region that is far from the segmentation boundary.
        '''

        #close lung segmentation to avoid holes
        lung_lung_closed = morphology.binary_closing(lung_lung > 0,
                                                    np.ones((9, 9, 9)))>0
        target_map = tube_seg.copy()
        target_map[lung_lung_closed>0] = 0

        #remove small components from target map
        target_map = remove_small_cc(target_map, min_size=50)

        #save for debug
        #save_nifti_np(target_map.astype(np.uint8), np.eye(4), None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/target_map_lung_seg.nii.gz")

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
        self, seg: np.ndarray, travel_time: np.ndarray, target_map:np.ndarray) -> np.ndarray:
        '''
        creates endpoints (parts of vessel which are distant from the origin) by finding local maxima in the travel time map
        '''
        travel_time_filled = travel_time.copy()
        travel_time_filled[seg==0] = -np.inf
        travel_time_filled[np.isnan(travel_time_filled)]=-np.inf

        coords = peak_local_max(travel_time_filled, min_distance=7)
        endpoints = np.zeros_like(seg, dtype=bool)
        endpoints[tuple(coords.T)] = True

        # Clean boundaries
        endpoints[[0, -1], :, :] = 0
        endpoints[:, [0, -1], :] = 0
        endpoints[:, :, [0, -1]] = 0

        return endpoints

    def _trace_paths(
        self, travel_time: np.ndarray, endpoints: np.ndarray, target_map: np.ndarray, dist_from_boundary: np.ndarray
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
    def _dfs(self, parent_vtn, coord, path, added_to_paths_map, children_dict, radii_map, endpoints, dist_from_junction):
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
            #randomly skip nodes with single child to reduce path count
            #do_skip = np.random.rand() < 0.75
            do_skip = dist_from_junction % 4 != 0
            if do_skip:
                #continue to child without adding current node to path
                self.vtn_list.pop()
                if len(children_dict.get((y, x, z), []))==1:
                    child = children_dict.get((y, x, z), [])[0]
                    self._dfs(parent_vtn, child, path, added_to_paths_map, children_dict, radii_map, endpoints, dist_from_junction)
                path.pop()
                return
        else:
            dist_from_junction=0

        # if reached an endpoint - save the path
        if endpoints[y, x, z]:
            path.pop()
            return

        # recurse into children
        for child in children_dict.get((y, x, z), []):
            self._dfs(vtn, child, path, added_to_paths_map, children_dict, radii_map, endpoints, dist_from_junction)

        path.pop()

    def _to_volume_tree(self, path_img, parent_img, origins, endpoints, radii_map, affine) -> VolumeTree:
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

        origin_coords = np.argwhere((origins > 0) & (path_img > 0))

        # ---- Launch DFS from each origin ----
        added_to_paths_map = np.zeros_like(path_img, dtype=bool)
        origins_center = np.mean(origin_coords,axis=0)
        vtn_root = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(origins_center[0], origins_center[1], origins_center[2]), radius=1)

        self.vtn_list.append(vtn_root)
        for oy, ox, oz in origin_coords:
            self._dfs(vtn_root, (oy, ox, oz), [], added_to_paths_map, children_dict, radii_map, endpoints, dist_from_junction=0)

        voxel_size = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
        shape = np.array(path_img.shape)
        volume_tree = VolumeTree(nodes= self.vtn_list, shape=shape, voxel_size=voxel_size)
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

        logger.info("Generating target map...")
        if self.target_method == TargetMethod.THICK_TUBES:
            target_map = self._make_target_map_from_thick_tubes(tube_seg, affine)
        elif self.target_method == TargetMethod.LUNG_SEG:
            if lung_seg is None:
                raise ValueError("full_seg must be provided when target_method is FULL_SEG")
            target_map = self._make_target_map_from_lung_segmentation(tube_seg.copy(), lung_seg.copy())
        else:
            raise ValueError(f"Unknown target_method: {self.target_method}")

        logger.info("Computing velocity map...")
        if self.possible_locations_mask is None:
            self.possible_locations_mask = binary_dilation(tube_seg, structure=np.ones((3, 3, 3)))
        velocity = self._make_velocity_map(scan, tube_seg)

        possible_travel_mask = (velocity > 0)
        #save for debug
        save_nifti_np(possible_travel_mask.astype(np.uint8), affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/possible_travel_mask.nii.gz")
        save_nifti_np(target_map.astype(np.uint8), affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/target_map2.nii.gz")

        phi = np.where(target_map, -1.0, 1.0)
        travel_time = skfmm.travel_time(phi, speed=velocity).filled(np.inf)
        travel_time[target_map] = -1

        seg_reachable = tube_seg.copy()
        seg_reachable[~np.isfinite(travel_time)] = 0


        travel_time_filled = travel_time.copy()
        travel_time_filled[tube_seg==0] = 0

        logger.info("Detecting endpoints...")
        if endpoints is None:
            if self.endpoints_method == EndpointMethod.SKEL:
                endpoints = self._find_endpoints_from_skel(tube_seg, target_map)
            elif self.endpoints_method == EndpointMethod.LOCAL_MAX_DIST:
                endpoints = self._find_endpoints_from_dist_transform(tube_seg, travel_time, target_map)
            else:
                raise ValueError(f"Unknown endpoints_method: {self.endpoints_method}")

        logger.info("Tracing paths...")
        dist_from_boundary = distance_transform_edt(tube_seg > 0)
        path_img, parent_img = self._trace_paths(travel_time, endpoints, target_map, dist_from_boundary)

        logger.info("Building volume tree...")
        seg_volume_tree = self._to_volume_tree(path_img, parent_img, target_map, endpoints, dist_from_boundary, affine)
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





if __name__ == '__main__':
    # Initialize with distance threshold (in voxels here)
    path_finder = LungPathsFinder(target_map_boundary_dist=5, is_distance_in_voxels=True, endpoints_method=EndpointMethod.LOCAL_MAX_DIST, target_method=TargetMethod.LUNG_SEG)

    #root_folder = Path('C:/Users/Arie/Desktop/mdt_lungs/nii/1.2.826.0.1.3680043.8.498.12414097124651227010089948057629528373')
    root_folder = Path('C:/git/gfxEngine/medGfxEngine/volumes/shared/1')

    #scan_path = root_folder/'ct.nii.gz'
    scan_path = root_folder / 'ctvolume.nii.gz'

    #seg_path  = root_folder / 'vessels_seg_fixed.nii.gz'
    seg_path  = root_folder / 'pred.nii.gz'


    scan, affine, header = load_nifti_np(scan_path)
    full_seg, _, _ = load_nifti_np(seg_path)
    tube_seg=full_seg==2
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
    results['volume_tree'].write(root_folder/'skeleton_graph_128_3.graph')
    save_nifti_np(results['seg_reachable'].astype(np.uint8), affine, header, root_folder / "seg_reachable.nii.gz")



    #sanity check - compare paths to paths_ref
    if (root_folder / "paths_ref.nii.gz").exists():
        paths_ref, _, _ = load_nifti_np(root_folder / "paths_ref.nii.gz")
        diff = np.linalg.norm(results['path_img'] - paths_ref)
        print("Difference from reference paths:", diff)
