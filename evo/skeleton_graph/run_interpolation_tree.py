import argparse
import os
import numpy as np

from evo.skeleton_graph.volume_tree import VolumeTree, VolumeTreeNode
from evo.utils.functions_point_3d import bresenham_line_3d


def interp_graph(tree: VolumeTree) -> VolumeTree:
    tree = tree.copy()

    nodes_new = []
    for node in tree.nodes:
        nodes_new.append(node)

        for child in node.child:
            last_node_in_branch = node
            branch_voxels = bresenham_line_3d(node.zyx_vox, child.zyx_vox)
            if len(branch_voxels) > 2:
                radii = np.linspace(node.radius, child.radius, len(branch_voxels))
                for (coord, radius_cur) in zip(branch_voxels[1:-1], radii[1:-1]):
                    cur_node = VolumeTreeNode(-1, coord, radius_cur)
                    cur_node.parent = last_node_in_branch
                    nodes_new.append(cur_node)
                    last_node_in_branch = cur_node
            child.parent = last_node_in_branch

    return VolumeTree(nodes_new, tree.shape, tree.voxel_size, branch_id_shift=tree.branch_id_shift)


def main(input_skel_graph_path: str, interp_skel_graph_path: str):

    input_skel_graph = VolumeTree.load(input_skel_graph_path)
    skel_graph_gt_interp = interp_graph(input_skel_graph)
    skel_graph_gt_interp.write(os.path.join(interp_skel_graph_path, VolumeTree.skeleton_graph_full_name))

def _get_parameters():

    parser = argparse.ArgumentParser()
    parser.add_argument('--input_skel_graph_path', type=str, required=True)
    parser.add_argument('--interp_skel_graph_path', type=str, required=True)

    cfg = parser.parse_args()

    return cfg


if __name__ == "__main__":

    args = _get_parameters()
    main(args.input_skel_graph_path, args.interp_skel_graph_path)
