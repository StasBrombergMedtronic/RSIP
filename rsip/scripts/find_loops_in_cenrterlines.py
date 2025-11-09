import numpy as np
from skimage.morphology import skeletonize
from scipy.ndimage import label, distance_transform_edt
import networkx as nx
from pathlib import Path
import nibabel as nib
from scipy.ndimage import binary_dilation
import skimage as sk
from skimage.morphology import remove_small_objects


def compute_centerlines_and_loops(binary_mask, skeleton=None):
    """
    Compute centerlines and detect loops in a 3D binary mask.

    Parameters:
    binary_mask (np.ndarray): 3D binary mask (1 for foreground, 0 for background)

    Returns:
    np.ndarray: 3D array with same shape as input, where:
               1 indicates centerline points
               2 indicates loop points
    """
    # Ensure input is binary
    binary_mask = (binary_mask > 0).astype(np.uint8)

    # Step 1: Skeletonize the 3D binary mask
    if skeleton is None:
        skeleton = skeletonize(binary_mask, method='lee').astype(np.uint8)

    #junctions are pixels with 3 or more skleleton neigbors
    #count num neighbors for each pixel in the skeleton using convolution
    from scipy.ndimage import convolve
    kernel = np.ones([3,3,3])
    neighbor_count = convolve(skeleton, kernel, mode='constant', cval=0)
    #find junctions (4 or more including self and neighbors)
    junctions = (neighbor_count >= 4) & (skeleton == 1)

    # Initialize output array (0: background, 1: centerline, 2: loop)
    skel_and_loops = np.zeros_like(binary_mask, dtype=np.uint8)

    # Step 2: Label connected components in the skeleton
    labeled_skeleton, num_components = label(skeleton)

    # Step 3: Build a graph representation of the skeleton
    G = nx.Graph()
    coords = np.where(skeleton == 1)
    points = list(zip(coords[0], coords[1], coords[2]))

    # Add nodes to the graph
    for idx, point in enumerate(points):
        G.add_node(idx, pos=point)

    # Add edges based on 26-connectivity (3x3x3 neighborhood)
    offsets = [
        (i, j, k) for i in [-1, 0, 1] for j in [-1, 0, 1] for k in [-1, 0, 1]
        if not (i == 0 and j == 0 and k == 0)
    ]

    point_to_idx = {point: idx for idx, point in enumerate(points)}

    for idx, point in enumerate(points):
        x, y, z = point
        for dx, dy, dz in offsets:
            neighbor = (x + dx, y + dy, z + dz)
            if neighbor in point_to_idx:
                G.add_edge(idx, point_to_idx[neighbor])

    # Step 4: Detect loops by finding cycles in the graph
    # A loop is detected if there are cycles in the graph
    cycles = list(nx.cycle_basis(G))
    loop_points = set()

    # Mark points that are part of cycles
    for cycle in cycles:
        print(len(cycle))
        if len(cycle) > 9:
            for node in cycle:
                pos = G.nodes[node]['pos']
                loop_points.add(pos)

    # Step 5: Assign values to output array
    # Mark all skeleton points as centerline (1)
    skel_and_loops[skeleton == 1] = 1

    # Mark loop points as loops (2)
    for x, y, z in loop_points:
        skel_and_loops[x, y, z] = 2

    junctions_in_loops = (skel_and_loops==2) * junctions
    #dilate junctions in loops and multiply by mask
    from scipy.ndimage import binary_dilation
    dilated_junctions = binary_dilation(junctions_in_loops, structure=np.ones((5, 5, 5))) * binary_mask
    output = binary_mask*1 + dilated_junctions*2

    return output, skel_and_loops


# Example usage
if __name__ == "__main__":
    #vessl_seg_path = Path('C:/Users/Arie/Desktop/mdt_lungs/data_nii/Medtronic-04AUG2025/1.2.826.0.1.3680043.8.498.38930221860847827319166641555164712316/vessels_seg.nii.gz')
    vessl_seg_path = Path('C:/Users/Arie/Desktop/mdt_lungs/data_nii/Medtronic4-21AUG2025/1.2.826.0.1.3680043.8.498.17293761161320209494082879689674137546/paths.nii.gz')
    vesslseg_nii = nib.load(vessl_seg_path)
    vessel_seg = np.round(vesslseg_nii.get_fdata()).astype(np.uint8)

    #vessel_seg = remove_small_objects(vessel_seg, min_size=100, connectivity=3)

    #load vessels segmentation, dilate and remove these regions from seg
    airways_seg_path = vessl_seg_path.parent / 'AirwaysSegmentation.nii.gz'
    airways_seg_nii = nib.load(airways_seg_path)
    airways_seg = airways_seg_nii.get_fdata().astype(np.uint8)
    airways_seg = (airways_seg > 0).astype(np.uint8)


    airways_seg = binary_dilation(airways_seg, structure=sk.morphology.ball(1))
    airways_seg = (airways_seg > 0).astype(np.uint8)
    vessel_seg = np.logical_and(vessel_seg > 0, airways_seg == 0).astype(np.uint8)

    result_nii = nib.Nifti1Image(vessel_seg, vesslseg_nii.affine, vesslseg_nii.header)
    result_path = vessl_seg_path.parent / 'vessels_seg_filtered2.nii.gz'
    nib.save(result_nii, result_path)

    # Compute centerlines and loops
    result, skel_and_loops = compute_centerlines_and_loops(vessel_seg, skeleton=vessel_seg)

    #save result as NIfTI with same metadata as the original segmentation
    result_nii = nib.Nifti1Image(skel_and_loops, vesslseg_nii.affine, vesslseg_nii.header)
    result_path = vessl_seg_path.parent / 'centerlines_and_loops3.nii.gz'
    nib.save(result_nii, result_path)

    result_nii = nib.Nifti1Image(result, vesslseg_nii.affine, vesslseg_nii.header)
    result_path = vessl_seg_path.parent / 'vessels_and_loops3.nii.gz'
    nib.save(result_nii, result_path)

    # Print results
    print("Sample mask shape:", vessel_seg.shape)
    print("Number of centerline points (1):", np.sum(result == 1))
    print("Number of loop points (2):", np.sum(result == 2))