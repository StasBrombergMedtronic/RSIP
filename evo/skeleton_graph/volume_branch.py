import numpy as np
from typing import List

from evo.skeleton_graph.volume_tree_node import VolumeTreeNode
from evo.utils.vectors import unit_vector


class VolumeBranch:
    def __init__(self,  id: int, nodes: List[VolumeTreeNode]):
        self.id = id
        self.nodes = nodes
        self.gen = nodes[0].gen

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def node_ids(self) -> list:
        return [self.nodes[i].id for i in range(self.node_count)]

    def direction(self, voxel_size: list, end_pnt_precent: float = 1.0) -> np.ndarray:
        end_node_id = max(1, int((len(self.nodes) - 1) * end_pnt_precent))
        return unit_vector(self.nodes[end_node_id].xyz_mm(voxel_size) - self.nodes[0].xyz_mm(voxel_size))

    def length_mm(self, voxel_size: list) -> float:
        pos_diff = [self.nodes_dist_mm(self.nodes[i], self.nodes[i + 1], voxel_size) for i in range(self.node_count - 1)]
        return np.sum(pos_diff)

    def mean_radius(self) -> float:
        radii = [node.radius for node in self.nodes]
        return np.mean(radii)

    def nodes_dist_mm(self, node1: VolumeTreeNode, node2: VolumeTreeNode, voxel_size: list) -> float:
        return np.linalg.norm((np.array(node2.zyx_vox) - np.array(node1.zyx_vox)) * voxel_size)

    def to_line(self, voxel_size: list, file_ver: str = '1.3') -> str:
        node_ids = self.node_ids
        node_ids_reversed = node_ids[:]
        node_ids_reversed.reverse()
        id_to_write = self.id if file_ver == '1.3' else self.id + 3
        b = 'ID:' + str(id_to_write)
        l = 'L:' + str(self.length_mm(voxel_size))
        c = 'C:' + str(self.node_count)
        p = '\t'.join([str(n) for n in node_ids_reversed])
        return '\t'.join([b,l,c,p])

    def nodes_zyx_mm(self, voxel_size: list) -> np.ndarray:
        pts = np.array([np.array(n.zyx_vox) * voxel_size for n in self.nodes])
        return pts
