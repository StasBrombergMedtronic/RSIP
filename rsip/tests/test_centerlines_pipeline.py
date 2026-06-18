from pathlib import Path

import numpy as np
import pytest

from rsip.src.centerlines.centerlines import LungPathsFinder
from rsip.src.centerlines.enums_and_configs import (
    EndpointMethod,
    SliceCenteringIntensity,
    SliceCenteringMethod,
    TargetMethod,
)
from rsip.src.utils.io import load_nifti_np, save_nifti_np


DEBUG_DIR = Path(
    "C:/Users/Arie/Desktop/mdt_lungs/mdt_lungs_src/rsip/tests/vessel_tree_test_debug"
)


def _save_debug_volume(filename: str, array: np.ndarray, affine: np.ndarray) -> None:
    DEBUG_DIR.mkdir(exist_ok=True, parents=True)
    save_nifti_np(array, affine, None, DEBUG_DIR / filename)


def _volume_from_trees(volume_trees, shape: tuple[int, ...]) -> np.ndarray:
    volume = np.zeros(shape, dtype=np.uint8)
    for tree in volume_trees:
        for node in tree.nodes:
            coord = tuple(int(round(v)) for v in node.zyx_vox)
            if all(0 <= c < dim for c, dim in zip(coord, shape)):
                volume[coord] = 1
    return volume


def test_vessel_tree():
    scan_path = Path(__file__).with_name("vessel_tree_test_ct.nii.gz")
    seg_path = Path(__file__).with_name("vessel_tree_test_seg.nii.gz")
    #load scan
    scan, affine, _header = load_nifti_np(scan_path)
    seg, affine, _header = load_nifti_np(seg_path)

    #scan = (seg).astype(np.float32) * 1000.0  # Dummy scan with vessel regions at high intensity.

    tube_seg = seg > 0

    path_finder = LungPathsFinder(
        target_map_boundary_dist=3,
        is_distance_in_voxels=True,
        endpoints_method=EndpointMethod.LOCAL_MAX_DIST,
        target_method=TargetMethod.THICK_TUBES,
        slice_centering_method=SliceCenteringMethod.ALL_COMPONENTS,
        slice_centering_intensity=SliceCenteringIntensity.BRIGHT,
        split_tree_to_ccs=False,
    )

    #at least a small part of the vessel should be outside of the lung mask
    lung_seg = np.ones_like(tube_seg)  # Dummy lung mask that includes the whole volume.
    lung_seg[[0, -1], :, :] = False
    lung_seg[:, [0, -1], :] = False
    lung_seg[:, :, [0, -1]] = False
    results = path_finder.run(scan, tube_seg, affine, lung_seg=lung_seg)
    volume_from_trees = _volume_from_trees(results["volume_tree"], tube_seg.shape)
    #check if a dilated volume_from_trees overlaps covers most of tube_seg
    from scipy.ndimage import binary_dilation
    dilated_volume_from_trees = binary_dilation(volume_from_trees, iterations=5)
    
    # # Save debug volumes for visualization.
    # _save_debug_volume("scan.nii.gz", scan, affine)
    # _save_debug_volume("tube_seg.nii.gz", tube_seg.astype(np.uint8), affine)
    # _save_debug_volume("target_map.nii.gz", results["target_map"].astype(np.uint8), affine)
    # _save_debug_volume("endpoints.nii.gz", results["endpoints"].astype(np.uint8), affine)
    # _save_debug_volume("travel_time.nii.gz", results["travel_time"].astype(np.float32), affine)
    # _save_debug_volume("path_img.nii.gz", results["path_img"].astype(np.uint8), affine)
    # _save_debug_volume("seg_reachable.nii.gz", results["seg_reachable"].astype(np.uint8), affine)
    # _save_debug_volume("volume_from_trees.nii.gz", volume_from_trees.astype(np.uint8), affine)
    #_save_debug_volume("dilated_volume_from_trees.nii.gz", (dilated_volume_from_trees & tube_seg).astype(np.uint8), affine)

    assert np.sum(dilated_volume_from_trees & tube_seg) / np.sum(tube_seg) > 0.5, "Vessel tree does not cover enough of the tube segmentation."


def test_lung_paths_finder_geodesics_empty_target_and_ndarray_travel_time(monkeypatch):
    finder = LungPathsFinder()
    seg = np.ones((3, 3, 3), dtype=np.uint8)
    affine = np.eye(4)

    with pytest.raises(ValueError, match="Target map is empty"):
        finder._calc_geodesics(np.zeros_like(seg, dtype=bool), seg, affine, np.ones_like(seg, dtype=np.float32))

    target = np.zeros_like(seg, dtype=bool)
    target[1, 1, 1] = True
    travel_time = np.arange(seg.size, dtype=np.float32).reshape(seg.shape)
    travel_time[0, 0, 0] = np.inf

    monkeypatch.setattr(
        "rsip.src.centerlines.centerlines.skfmm.travel_time",
        lambda phi, speed: travel_time.copy(),
    )
    monkeypatch.setattr(
        "rsip.src.centerlines.centerlines.fast_distance_transform_edt",
        lambda mask, sampling=None: np.ones_like(mask, dtype=np.float32) * (2 if sampling is None else 3),
    )

    result = finder._calc_geodesics(target, seg.copy(), affine, np.ones_like(seg, dtype=np.float32))

    assert result[0][1, 1, 1] == -1
    assert result[1][0, 0, 0] == 0
    assert np.all(result[2] == 2)
    assert np.all(result[3] == 3)


if __name__ == '__main__':
    test_vessel_tree()
