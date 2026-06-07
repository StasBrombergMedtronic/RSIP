import numpy as np

from evo.skeleton_graph.volume_tree import VolumeTree, VolumeTreeNode
from typing import List


def interp_graph(tree: VolumeTree) -> VolumeTree:
    """
    Return a copy of `tree` with linearly interpolated voxels inserted so that
    adjacent nodes in every branch are spaced one voxel apart.

    For each parent-child pair, the function samples the integer voxel centers
    that approximate the straight 3D line segment between them using
    Bresenham's algorithm. New `VolumeTreeNode` instances are created for any
    intermediate voxels, and their radii are interpolated linearly from the
    parent to the child radius. The original branching structure is preserved
    and returned in a new `VolumeTree` instance.

    Parameters
    ----------
    tree : VolumeTree
        Input tree whose edges may span multiple voxels.

    Returns
    -------
    VolumeTree
        A new tree where every edge is represented by voxel-adjacent nodes.
    """

    tree = tree.copy()

    nodes_new: List[VolumeTreeNode] = []
    for node in tree.nodes:
        nodes_new.append(node)

        for child in node.child:
            last_node_in_branch = node
            branch_voxels = bresenham_line_3d(node.zyx_vox, child.zyx_vox)
            if len(branch_voxels) > 2:
                radii = np.linspace(
                    node.radius, child.radius, len(branch_voxels))
                for (coord, radius_cur) in zip(branch_voxels[1:-1], radii[1:-1]):
                    cur_node = VolumeTreeNode(-1, coord, radius_cur)
                    cur_node.parent = last_node_in_branch
                    nodes_new.append(cur_node)
                    last_node_in_branch = cur_node
            child.parent = last_node_in_branch

    return VolumeTree(nodes_new, tree.shape, tree.voxel_size, branch_id_shift=tree.branch_id_shift)


def bresenham_line_3d(point1: List, point2: List) -> List[List[int]]:
    """
    Integer 3D Bresenham line between two voxel coordinates.

    The algorithm follows the classic Bresenham discrete line rasterization
    extended to 3D, producing the sequence of voxel indices from `point1` to
    `point2` (inclusive) with 6-connected steps.

    Parameters
    ----------
    point1 : list[int]
        Starting coordinate ``[z, y, x]``.
    point2 : list[int]
        Ending coordinate ``[z, y, x]``.

    Returns
    -------
    list[list[int]]
        Ordered voxel coordinates along the line, including endpoints.
    """

    z1, y1, x1 = point1
    z2, y2, x2 = point2
    line_voxels: List[List[int]] = []
    line_voxels.append(point1)
    dif_vec = [abs(c2-c1) for c2, c1 in zip(point2, point1)]
    zs, ys, xs = [1 if c2 > c1 else -1 for c2, c1 in zip(point2, point1)]
    dz, dy, dx = dif_vec

    # Driving axis is X-axis"
    if (dx >= dy and dx >= dz):
        p1 = 2 * dy - dx
        p2 = 2 * dz - dx
        while (x1 != x2):
            x1 += xs
            if (p1 >= 0):
                y1 += ys
                p1 -= 2 * dx
            if (p2 >= 0):
                z1 += zs
                p2 -= 2 * dx
            p1 += 2 * dy
            p2 += 2 * dz
            line_voxels.append([z1, y1, x1])

    # Driving axis is Y-axis"
    elif (dy >= dx and dy >= dz):
        p1 = 2 * dx - dy
        p2 = 2 * dz - dy
        while (y1 != y2):
            y1 += ys
            if (p1 >= 0):
                x1 += xs
                p1 -= 2 * dy
            if (p2 >= 0):
                z1 += zs
                p2 -= 2 * dy
            p1 += 2 * dx
            p2 += 2 * dz
            line_voxels.append([z1, y1, x1])

    # Driving axis is Z-axis"
    else:
        p1 = 2 * dy - dz
        p2 = 2 * dx - dz
        while (z1 != z2):
            z1 += zs
            if (p1 >= 0):
                y1 += ys
                p1 -= 2 * dz
            if (p2 >= 0):
                x1 += xs
                p2 -= 2 * dz
            p1 += 2 * dy
            p2 += 2 * dx
            line_voxels.append([z1, y1, x1])

    return line_voxels
