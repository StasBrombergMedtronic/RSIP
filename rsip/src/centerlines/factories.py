from .enums_and_configs import EndpointMethod, TargetMethod, VelocityInSeg
from .utils import affine_to_voxel_sizes, fast_binary_closing_gpu, fast_distance_transform_edt
from rsip.src.utils.volumes.mask_ops import remove_small_cc
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    label,
)
from skimage.morphology import skeletonize
from skimage.feature import peak_local_max
from rsip.src.centerlines.utils import fast_gray_dilation
from scipy.ndimage import convolve


class TargetMapFactory:
    def __init__(self,
                 method: TargetMethod = TargetMethod.THICK_TUBES,
                 target_map_boundary_dist: float = 10.0,
                 is_distance_in_voxels: bool = False):
        '''
        Factory to create target maps for centerline extraction.
        '''
        self.method = method
        self.target_map_boundary_dist = target_map_boundary_dist
        self.is_distance_in_voxels = is_distance_in_voxels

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
        dist = fast_distance_transform_edt(seg_bool)
        return np.logical_and(seg_bool, dist >= d_vox)

    def _make_target_map_from_lung_segmentation(
            self,
            tube_seg: np.ndarray,
            lung_lung: np.ndarray) -> np.ndarray:
        '''
        creates the origin by finding all voxels that aren't removed by closing the lung seg.
        '''

        # close lung segmentation to avoid holes
        lung_lung_closed = fast_binary_closing_gpu(lung_lung > 0, 6) > 0
        # lung_lung_closed = fast_binary_closing_gpu(lung_lung > 0, 3) > 0
        lung_lung_erosed = binary_erosion(lung_lung_closed, iterations=1)
        target_map = tube_seg.copy()
        target_map[lung_lung_erosed] = 0

        # lung_lung_dialated = lung_lung_closed
        # lung_lung_dialated = binary_dilation(
        #     lung_lung_dialated, iterations=8)

        # remove small components from target map
        target_map = remove_small_cc(target_map, min_size=50)

        target_map = target_map.astype(bool, copy=False)
        if target_map.any():
            tube_seg_bool = tube_seg > 0
            labeled, num_labels = label(tube_seg_bool, np.ones((3, 3, 3)))
            if num_labels > 0:
                sizes = np.bincount(labeled.ravel())
                sizes[0] = 0
                target_labels = np.unique(labeled[target_map])
                target_labels = target_labels[target_labels != 0]
                if target_labels.size > 0:
                    dist_to_target = fast_distance_transform_edt(~target_map)
                    for label_id in range(1, num_labels + 1):
                        # if label_id in target_labels:
                        #     continue
                        # if sizes[label_id] < size_threshold:
                        #     continue
                        comp_mask = labeled == label_id
                        comp_dist = dist_to_target[comp_mask]
                        if comp_dist.size == 0:
                            continue
                        cutoff = np.percentile(comp_dist, 0.15)
                        add_mask = comp_mask & (dist_to_target <= cutoff)
                        # if not add_mask.any():
                        #     add_mask = comp_mask & (
                        #         dist_to_target == comp_dist.min())
                        if np.sum(add_mask) > 50:
                            target_map[add_mask] = True

        target_map = binary_dilation(
            target_map, iterations=4, mask=tube_seg)

        return target_map

    def _make_target_map_from_lung_and_dist(self, tube_seg: np.ndarray, lung_lung: np.ndarray) -> np.ndarray:
        '''
        creates the origin, by combining lung seg and distance from boundary
        '''

        target_map_from_lung_seg = self._make_target_map_from_lung_segmentation(
            tube_seg, lung_lung)

        # crop to non zero region of target map
        ys, xs, zs = np.where(target_map_from_lung_seg > 0)
        if len(ys) == 0:
            return target_map_from_lung_seg
        miny, maxy = ys.min(), ys.max()
        minx, maxx = xs.min(), xs.max()
        minz, maxz = zs.min(), zs.max()
        tube_seg_cropped = tube_seg[miny:maxy+1, minx:maxx+1, minz:maxz+1]

        seg_bool = tube_seg_cropped > 0
        dist = fast_distance_transform_edt(seg_bool)
        biggest90th = np.percentile(dist[seg_bool], 90)
        dist_mask = dist >= biggest90th
        ys, _, _ = np.where(dist_mask > 0)
        # remove lower parts to avoid keep target in trachea region
        dist_mask[min(ys)+5:, :, :] = 0

        # place dist_mask back to target_map
        target_map = np.zeros_like(target_map_from_lung_seg)
        target_map[miny:maxy+1, minx:maxx+1, minz:maxz+1][dist_mask] = 1

        return target_map

    def make_target_map(self,
                        seg: np.ndarray,
                        lung_lung: np.ndarray,
                        affine: np.ndarray) -> np.ndarray:
        '''
        creates the target map according to the selected method
        '''

        if self.method == TargetMethod.THICK_TUBES:
            return self._make_target_map_from_thick_tubes(seg, affine)
        elif self.method == TargetMethod.LUNG_SEG:
            if lung_lung is None:
                raise ValueError(
                    'lung_lung segmentation must be provided for lung_segmentation method')
            return self._make_target_map_from_lung_segmentation(seg, lung_lung)
        elif self.method == TargetMethod.LUNG_AND_DIST:
            if lung_lung is None:
                raise ValueError(
                    'lung_lung segmentation must be provided for lung_and_distance method')
            return self._make_target_map_from_lung_and_dist(seg, lung_lung)
        else:
            raise ValueError(
                f'Unknown method {self.method} for target map creation')


class EndpointMapFactory:
    def __init__(self, method: EndpointMethod = EndpointMethod.LOCAL_MAX_DIST):
        '''
        Factory to create endpoint maps for centerline extraction.
        '''
        self.method = method

    def _find_endpoints_from_skel(self, seg: np.ndarray, target_map: np.ndarray) -> np.ndarray:
        '''
        creates endpoints (parts of vessel which are distant from the origin) by skeletonizing the segmentation and finding the endpoints of the skeleton, defined as points
        having only one neighbor.
        '''
        seg_bool = seg > 0
        skeleton = skeletonize(seg_bool.astype(
            bool), method='lee').astype(np.uint8)

        kernel = np.ones((3, 3, 3), dtype=np.int8)
        kernel[1, 1, 1] = 0
        neighbor_count = convolve(skeleton, kernel, mode='constant', cval=0)

        endpoints = (skeleton == 1) & (neighbor_count == 1) & (~target_map)

        # Clean boundaries
        endpoints[[0, -1], :, :] = 0
        endpoints[:, [0, -1], :] = 0
        endpoints[:, :, [0, -1]] = 0

        # endpoints_dilated = binary_dilation(endpoints, structure=np.ones((3, 3, 3)))
        # save_nifti(endpoints_dilated, np.eye(4), None, "C:/Users/Arie/Desktop/mdt_lungs/nii/case/endpoints_skel.nii.gz")

        return endpoints

    def _find_endpoints_from_dist_transform(
            self, seg: np.ndarray, travel_time: np.ndarray, dist_from_boundary: np.ndarray) -> np.ndarray:
        '''
        creates endpoints (parts of vessel which are distant from the origin) by finding local maxima in the travel time map
        '''
        travel_time_filled = travel_time.copy()
        travel_time_filled[seg == 0] = -np.inf
        travel_time_filled[np.isnan(travel_time_filled)] = -np.inf

        # travel_time_filled2 = travel_time_filled.copy()
        # travel_time_filled2[travel_time_filled==-np.inf]=-9999
        # save for debug
        # save_nifti_np(travel_time_filled2, self.affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/travel_time_filled.nii.gz")
        # save_nifti_np((travel_time_filled2>0).astype('uint8'), self.affine, None,"C:/git/gfxEngine/medGfxEngine/volumes/shared/1/travel_time_filled_bin.nii.gz")
        coords = peak_local_max(travel_time_filled, min_distance=3)
        endpoints = np.zeros_like(seg, dtype=bool)
        endpoints[tuple(coords.T)] = True

        dist_from_boundary_local_max = fast_gray_dilation(
            dist_from_boundary, size=11)
        on_thick_tubes = dist_from_boundary_local_max >= 6
        on_thick_tubes[seg == 0] = False
        endpoints[on_thick_tubes] = False

        # Clean boundaries
        endpoints[[0, -1], :, :] = 0
        endpoints[:, [0, -1], :] = 0
        endpoints[:, :, [0, -1]] = 0

        return endpoints

    def make_endpoint_map(self, tube_seg, target_map, travel_time, dist_from_boundary) -> np.ndarray:
        if self.method == EndpointMethod.SKEL:
            endpoints = self._find_endpoints_from_skel(tube_seg, target_map)
        elif self.method == EndpointMethod.LOCAL_MAX_DIST:
            endpoints = self._find_endpoints_from_dist_transform(
                tube_seg, travel_time, dist_from_boundary)
        else:
            raise ValueError(f"Unknown endpoints_method: {self.method}")
        return endpoints


class VelocityMapFactory:
    def __init__(self,
                 velocity_in_seg: VelocityInSeg = VelocityInSeg.HU,
                 possible_locations_mask: np.ndarray | None = None,
                 target_map_neighborhood_radius: int = 30,
                 target_map_neighborhood_velocity: float = 10,
                 seg_closing_size: int = 0):
        '''
        Factory to create velocity maps for centerline extraction.
        Parameters:
        - velocity_in_seg (VelocityInSeg): Method to compute the velocity inside the segmentation.
        - possible_locations_mask (np.ndarray|None): Optional mask for candidate off-seg path voxels.
        - target_map_neighborhood_radius (int): Dilation radius around target map for optional velocity boost.
        - target_map_neighborhood_velocity (float): Velocity assigned to target-map-neighborhood voxels.
        - seg_closing_size (int): Cubic closing kernel size for optional seg-closing shell fill.
        '''
        self.velocity_in_seg = velocity_in_seg
        self.possible_locations_mask = possible_locations_mask
        self.target_map_neighborhood_radius = max(
            0, int(target_map_neighborhood_radius))
        self.target_map_neighborhood_velocity = max(
            0.0, float(target_map_neighborhood_velocity))
        self.seg_closing_size = max(0, int(seg_closing_size))

    def make_velocity_map(self,
                          scan: np.ndarray,
                          seg: np.ndarray,
                          target_map: np.ndarray | None = None,
                          proba_mat: np.ndarray | None = None) -> np.ndarray:
        '''
        creates a velocity map for the fast marching method. The velocity is high inside the segmentation and low outside.
        The velocity inside the segmentation is based on the HU values or distance from boundary. Inorder to allow paths
        to go outside the segmentation mask, additional candidate locations can be provided via possible_locations_mask,
        however the velocity outside the segmentation is very low to prioritize paths inside the segmentation.
        '''
        if scan.min() == scan.max():
            # no variation in scan means no vessels. Return zero velocity
            return np.zeros_like(scan, dtype=np.float32)

        seg_bool = seg > 0
        closing_shell = np.zeros_like(seg_bool, dtype=bool)
        if self.seg_closing_size > 0 and self.target_map_neighborhood_velocity > 0:
            seg_closed = fast_binary_closing_gpu(
                seg_bool, self.seg_closing_size) > 0
            closing_shell = np.logical_and(seg_closed, ~seg_bool)
        if self.possible_locations_mask is None:
            self.possible_locations_mask = fast_gray_dilation(seg, size=3)

        # dilate seg to get expended region
        expanded_seg_map = np.logical_xor(
            self.possible_locations_mask, seg_bool)
        # very small outside seg
        velocity = np.full(scan.shape, 0, dtype=np.float32)

        if seg_bool.sum() == 0:
            return velocity

        hu_at_seg = scan[seg_bool]
        if hu_at_seg.min() == hu_at_seg.max():
            return np.full_like(hu_at_seg, 0.1, dtype=np.float32)

        hu_at_seg = (hu_at_seg - np.min(hu_at_seg)) / (
            np.max(hu_at_seg) - np.min(hu_at_seg)) + 1

        if self.velocity_in_seg == VelocityInSeg.HU:
            velocity[seg_bool] = 10.0*hu_at_seg
        elif self.velocity_in_seg == VelocityInSeg.DIST_FROM_BOUNDARY:
            dist_from_boundary = fast_distance_transform_edt(seg_bool)
            seg_skel = skeletonize(seg_bool.astype(bool), method='lee')
            velocity[seg_bool] = 0.1 + np.exp(dist_from_boundary[seg_bool])
            velocity[seg_skel] = np.max(velocity)*5
            # add small random noise to avoid flat regions
            velocity[seg_bool] = velocity[seg_bool] + \
                np.random.randn(len(velocity[seg_bool]))*0.0001

        else:
            raise ValueError(
                f"Unknown velocity_in_seg: {self.velocity_in_seg}")

        # * np.exp(scan_normalized[expanded_seg_map>0])
        velocity[expanded_seg_map > 0] = 0.0001
        if closing_shell.any():
            velocity[closing_shell] = np.maximum(
                velocity[closing_shell],
                self.target_map_neighborhood_velocity
            )
        if (
            target_map is not None
            and self.target_map_neighborhood_radius > 0
            and self.target_map_neighborhood_velocity > 0
        ):
            target_map_bool = target_map > 0
            if target_map_bool.any():
                target_map_neighborhood = binary_dilation(
                    target_map_bool,
                    structure=np.ones((3, 3, 3), dtype=bool),
                    iterations=self.target_map_neighborhood_radius
                ) & (~target_map_bool)
                velocity[target_map_neighborhood] = np.maximum(
                    velocity[target_map_neighborhood],
                    self.target_map_neighborhood_velocity
                )
        # prioritize skeleton
        velocity = velocity + \
            skeletonize(seg.astype(bool), method='lee') * 1000

        # Clean boundaries
        velocity[[0, -1], :, :] = 0
        velocity[:, [0, -1], :] = 0
        velocity[:, :, [0, -1]] = 0

        if proba_mat is not None:
            velocity = 0.1 * velocity + 0.9 * proba_mat.astype(np.float32)

        return velocity
