from rsip.src.centerlines.centerlines import LungPathsFinder

from rsip.src.utils.io import load_nifti_np
from rsip.src.centerlines.enums_and_configs import EndpointMethod, TargetMethod
from pathlib import Path


centerline_type = 'vessels'
IAL_orientation = False

# root_folder = Path('/workspace/debug/test_data_nii/Medtronic4-21AUG2025/1.2.826.0.1.3680043.8.498.12414097124651227010089948057629528373')

base_folder = Path('C:/Users/Arie/Desktop/mdt_lungs/test_data_nii_30_12_2025/Medtronic4-21AUG2025')

for root_folder in base_folder.iterdir():
    if not root_folder.is_dir():
        continue
    # if '1.2.826.0.1.3680043.8.498.12414097124651227010089948057629528373' in str(root_folder):
    #     continue

    print("Processing case:", root_folder.name)
    scan_path = root_folder/'CT.nii.gz'

    if centerline_type == 'vessels':
        path_finder = LungPathsFinder(target_map_boundary_dist=5, is_distance_in_voxels=True, endpoints_method=EndpointMethod.LOCAL_MAX_DIST, target_method=TargetMethod.LUNG_SEG, split_tree_to_ccs=True)
        seg_path = root_folder / 'vessels_seg.nii.gz'
        relevant_label = 1
        # seg_path = root_folder / 'all_labels.nii.nii.gz'
        # relevant_label = 2
    else:
        raise ValueError("Supporting centerline computation for 'vessels' or 'airways' only")

    scan, affine, header = load_nifti_np(scan_path, IAL_orientation=IAL_orientation)
    #save as ctvolume for debug
    #write_ctvolume(root_folder / "ctvolume", scan, affine, to_big_endian_u2=True)

    full_seg, _, _ = load_nifti_np(seg_path, IAL_orientation=IAL_orientation)
    lung_seg, _, _ = load_nifti_np(root_folder/'lung_tissue_seg.nii.gz', IAL_orientation=IAL_orientation)
    tube_seg = (full_seg==relevant_label)

    results = path_finder.run(scan, tube_seg, affine, lung_seg=lung_seg)

    # Inspect results
    print("Target map voxels:", results["target_map"].sum())
    print("Endpoints found:", results["endpoints"].sum())

    volume_trees = results['volume_tree']
    for i, volume_tree in enumerate(volume_trees):
        volume_tree.write(root_folder / f'skeleton_graph_128_{i}.graph')
    # write_volume_tree_list(volume_trees, affine, root_folder)