from rsip.src.centerlines.volume_tree_utils import write_volume_tree_list
from rsip.src.centerlines.utils import (
    affine_to_voxel_sizes,
    fast_distance_transform_edt,
)
from rsip.src.utils.volumes.mask_ops import remove_small_cc
from rsip.src.utils.io import load_nifti_np, save_nifti_np, write_ctvolume
from rsip.src.centerlines.enums_and_configs import EndpointMethod, VelocityInSeg, TargetMethod, SliceCenteringMethod, SliceCenteringIntensity
from rsip.src.centerlines.factories import TargetMapFactory, VelocityMapFactory, EndpointMapFactory
from rsip.src.centerlines.volume_tree_creator import VolumeTreeCreator

from pathlib import Path
import logging

import numpy as np
from scipy.ndimage import binary_fill_holes
# from cucim.skimage.morphology import distance_transform_edt
from skimage.morphology import skeletonize
from scipy.ndimage import binary_dilation
import skfmm

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LungPathsFinder:
    """
    Class to compute paths from vessel-like segmentation using the Fast Marching Method.
    The paths go from the vessels endpoint to the vessels origin, usually near the heart.
    """

    def __init__(self,
                 target_map_boundary_dist: float = 5.0,
                 is_distance_in_voxels: bool = True,
                 possible_locations_mask: np.ndarray | None = None,
                 endpoints_method: EndpointMethod = EndpointMethod.LOCAL_MAX_DIST,
                 velocity_in_seg: VelocityInSeg = VelocityInSeg.HU,
                 target_map_neighborhood_radius: int = 15,
                 target_map_neighborhood_velocity: float = 1,
                 seg_closing_size: int = 9,
                 target_method: TargetMethod = TargetMethod.THICK_TUBES,
                 slice_centering_method: SliceCenteringMethod = SliceCenteringMethod.ONLY_CENTRAL_COMPONENT,
                 slice_centering_intensity: SliceCenteringIntensity = SliceCenteringIntensity.DARK,
                 split_tree_to_ccs: bool = True):
        '''
        Initializes the LungPathsFinder with specified parameters.
        Parameters:
        - target_map_boundary_dist (float): Distance from the segmentation boundary to define the target map.
        - is_distance_in_voxels (bool): Whether the distance is specified in voxels or mm.
        - possible_locations_mask (np.ndarray|None): Optional mask to restrict possible path locations.
        - endpoints_method (EndpointMethod): Method to detect endpoints in the segmentation.
        - velocity_in_seg (VelocityInSeg): Method to compute the velocity map within the segmentation.
        - target_map_neighborhood_radius (int): Dilation radius around target map for optional velocity boost.
        - target_map_neighborhood_velocity (float): Velocity assigned to target map neighborhood voxels.
        - seg_closing_size (int): Cubic closing kernel size for optional seg-closing shell fill in the velocity map.
        - target_method (TargetMethod): Method to create the target map.
        - split_tree_to_ccs (bool): Whether to split the volume tree into connected components.
        '''

        self.endpoints_method = endpoints_method
        self.target_map_factory = TargetMapFactory(
            method=target_method, target_map_boundary_dist=target_map_boundary_dist, is_distance_in_voxels=is_distance_in_voxels)
        self.velocity_map_factory = VelocityMapFactory(
            velocity_in_seg=velocity_in_seg,
            possible_locations_mask=possible_locations_mask,
            target_map_neighborhood_radius=target_map_neighborhood_radius,
            target_map_neighborhood_velocity=target_map_neighborhood_velocity,
            seg_closing_size=seg_closing_size)
        self.endpoint_map_factory = EndpointMapFactory(method=endpoints_method)
        self.volume_tree_creator = VolumeTreeCreator(
            slice_centering_method, split_tree_to_ccs, slice_centering_intensity)

    def _calc_geodesics(self, target_map: np.ndarray, tube_seg: np.ndarray, affine: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not np.any(target_map):
            raise ValueError(
                "Target map is empty; unable to compute geodesics.")

        phi = np.where(target_map, -1.0, 1.0)
        travel_time = skfmm.travel_time(phi, speed=velocity)
        if hasattr(travel_time, "filled"):
            travel_time = travel_time.filled(np.inf)
        else:
            travel_time = np.asarray(travel_time)
        travel_time[target_map.astype(bool)] = -1

        seg_reachable = tube_seg.copy()
        seg_reachable[~np.isfinite(travel_time)] = 0

        dist_from_boundary = fast_distance_transform_edt(tube_seg > 0)
        voxel_sizes = affine_to_voxel_sizes(affine)
        dist_from_boundary_mm = fast_distance_transform_edt(
            tube_seg > 0, sampling=voxel_sizes)

        return travel_time, seg_reachable, dist_from_boundary, dist_from_boundary_mm

    def _preprocess_seg(self, seg: np.ndarray) -> np.ndarray:
        seg = remove_small_cc(seg, min_size=5)
        seg = binary_fill_holes(seg)
        return seg

    def run(
        self,
        scan: np.ndarray,
        tube_seg: np.ndarray,
        affine: np.ndarray,
        lung_seg: np.ndarray | None = None,
        proba_mat: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """
        Executes the full lung path finding pipeline.
        """
        assert scan.shape == tube_seg.shape, "Scan and segmentation must have the same shape"

        logger.info("Preprocessing seg...")
        tube_seg = self._preprocess_seg(tube_seg)

        logger.info("Generating target map...")
        target_map = self.target_map_factory.make_target_map(
            tube_seg, lung_seg, affine)

        logger.info("Computing velocity map...")
        velocity = self.velocity_map_factory.make_velocity_map(
            scan=scan, seg=tube_seg, target_map=target_map, proba_mat=proba_mat)

        logger.info("Computing geodesics...")
        travel_time, seg_reachable, dist_from_boundary, dist_from_boundary_mm = self._calc_geodesics(
            target_map, tube_seg, affine, velocity)

        logger.info("Detecting endpoints...")
        endpoints = self.endpoint_map_factory.make_endpoint_map(
            tube_seg, target_map, travel_time, dist_from_boundary)

        logger.info("Building volume tree...")
        seg_volume_trees, path_img, parent_img = self.volume_tree_creator.create_tree(
            scan, tube_seg, travel_time, endpoints, target_map, dist_from_boundary_mm, affine)

        logger.info("Completed centerline computation")

        return {
            "target_map": target_map,
            "velocity": velocity,
            "endpoints": endpoints,
            "travel_time": travel_time,
            "path_img": path_img,
            "parent_img": parent_img,
            "dist_from_boundary": dist_from_boundary,
            "volume_tree": seg_volume_trees,
            "seg_reachable": seg_reachable
        }


def main():  # pragma: no cover
    # centerline_type = 'airways'
    centerline_type = 'vessels'

    # root_folder = Path('C:/Users/Arie/Desktop/mdt_lungs/nii/1.2.826.0.1.3680043.8.498.12414097124651227010089948057629528373')
    root_folder = Path(
        'C:/git/gfxEngine/medGfxEngine/volumes/shared/testset_3244')

    scan_path = root_folder/'ct.nii.gz'
    # scan_path = root_folder / 'ctvolume.nii.gz'

    if centerline_type == 'vessels':
        path_finder = LungPathsFinder(target_map_boundary_dist=5, is_distance_in_voxels=True, endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
                                      target_method=TargetMethod.LUNG_SEG, slice_centering_method=SliceCenteringMethod.ALL_COMPONENTS, slice_centering_intensity=SliceCenteringIntensity.BRIGHT, split_tree_to_ccs=False)
        # seg_path = root_folder / 'vessels_seg_fixed.nii.gz'
        # relevant_label = 2
        seg_path = root_folder / 'vessels_seg.nii.gz'
        relevant_label = 1
    elif centerline_type == 'airways':
        path_finder = LungPathsFinder(target_map_boundary_dist=5, is_distance_in_voxels=True, velocity_in_seg=VelocityInSeg.DIST_FROM_BOUNDARY, endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
                                      target_method=TargetMethod.LUNG_AND_DIST, slice_centering_method=SliceCenteringMethod.ONLY_CENTRAL_COMPONENT, slice_centering_intensity=SliceCenteringIntensity.DARK, split_tree_to_ccs=False)
        seg_path = root_folder / 'AirwaysSegmentation.nii.gz'
        # when the segmentation is binary use 1. When the segmentation is a prediction use 3
        relevant_label = 1
    else:
        raise ValueError(
            "Supporting centerline computation for 'vessels' or 'airways' only")

    scan, affine, header = load_nifti_np(scan_path, IAL_orientation=True)
    # save as ctvolume for debug
    write_ctvolume(root_folder / "ctvolume", scan,
                   affine, to_big_endian_u2=True)

    full_seg, _, _ = load_nifti_np(seg_path, IAL_orientation=True)
    lung_seg, _, _ = load_nifti_np(
        root_folder/'lung_tissue_seg.nii.gz', IAL_orientation=True)
    tube_seg = (full_seg == relevant_label)

    save_nifti_np(scan, affine, header, root_folder / "ctvolume.nii.gz")
    save_nifti_np(tube_seg.astype(np.uint8), affine,
                  header, root_folder / "input_seg.nii.gz")

    results = path_finder.run(scan, tube_seg, affine, lung_seg=lung_seg)

    # Inspect results
    print("Target map voxels:", results["target_map"].sum())
    print("Endpoints found:", results["endpoints"].sum())

    save_nifti_np(results['target_map'].astype(np.uint8),
                  affine, None, root_folder / "target_map.nii.gz")
    save_nifti_np(results['velocity'], affine, None,
                  root_folder / "velocity_map.nii.gz")
    save_nifti_np(binary_dilation(results['endpoints']).astype(
        np.uint8), affine, None, root_folder / "endpoints.nii.gz")
    save_nifti_np(results['travel_time'], affine, None,
                  root_folder / "travel_time.nii.gz")
    save_nifti_np(results['path_img'], affine, None,
                  root_folder / "paths.nii.gz")
    save_nifti_np(results['parent_img'].astype(np.int16),
                  affine, None, root_folder / "parent_img.nii.gz")
    save_nifti_np(results['dist_from_boundary'], affine,
                  None, root_folder / "dist_from_boundary.nii.gz")

    save_nifti_np(results['seg_reachable'].astype(
        np.uint8), affine, None, root_folder / "seg_reachable.nii.gz")
    save_nifti_np(skeletonize((tube_seg > 0).astype(bool), method='lee').astype(np.uint8),
                  affine, None, root_folder / "seg_skel.nii.gz")

    volume_trees = results['volume_tree']
    write_volume_tree_list(volume_trees[:1], affine, root_folder)

    # sanity check - compare paths to paths_ref
    if (root_folder / "paths_ref.nii.gz").exists():
        paths_ref, _, _ = load_nifti_np(root_folder / "paths_ref.nii.gz")
        diff = np.linalg.norm(results['path_img'] - paths_ref)
        print("Difference from reference paths:", diff)


if __name__ == "__main__":  # pragma: no cover
    main()
