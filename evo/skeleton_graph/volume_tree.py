from typing import List
from collections import deque
import numpy as np
import re
from glob import glob
import os

from evo.skeleton_graph.volume_tree_node import VolumeTreeNode
from evo.skeleton_graph.volume_branch import VolumeBranch
from evo.common.volume_data import VolumeData


class VolumeTree:
    skeleton_graph_name = 'skeleton_graph.graph'
    skeleton_graph_full_name = 'skeleton_graph_full.graph'
    
    def __init__(self, nodes: List[VolumeTreeNode], shape: List, voxel_size: List, branch_id_shift: int = 0):
        self.nodes = nodes
        self.root = [n for n in nodes if n.parent == None][0]
        self.shape = shape
        self.voxel_size = voxel_size
        self.set_node_children()
        self.set_node_generation()
        self.set_branches(branch_id_shift)
        self.set_node_indices()
        self.set_relatives()

    @property
    def root_branch(self):
        root_id = self.root.id
        return [b for b in self.branches if b.nodes[0].id == root_id][0]

    @property
    def node_count(self):
        return len(self.nodes)
    
    @property
    def node_ids(self):
        return [self.nodes[i].id for i in range(self.node_count)]

    @property
    def branch_count(self):
        return len(self.branches)

    @property
    def coords_xyz(self):
        return np.array([x.xyz_mm(self.voxel_size) for x in self.nodes], dtype=np.float32)

    @property
    def radii(self):
        return np.array([n.radius for n in self.nodes], dtype=np.float32)

    def set_node_children(self):
        for node in self.nodes:
            node.child = []
        for node in self.nodes:
            if node.parent is not None:
                node.parent.child.append(node)

    def set_node_generation(self):
        self.root.gen = 0
        q = deque()
        for node in self.root.child:
            q.appendleft(node)
        while len(q) > 0:
            p = q.pop()
            if len(p.child) <= 1:
                p.gen = p.parent.gen
            else:
                p.gen = p.parent.gen + 1
            for node in p.child:
                q.appendleft(node)  

    def set_node_generation_by_distance(self, min_distance_between_gen: float = 10.0):
        self.root.gen = 0
        q = deque()
        q.appendleft((self.root, 0))
        while len(q) > 0:
            p, prev_dist_parent = q.pop()
            if len(p.child) > 1 and prev_dist_parent > min_distance_between_gen:
                p.gen = p.gen + 1
                prev_dist_parent = 0
            for child in p.child:
                cur_zyx_mm = np.array(p.zyx_vox) * self.voxel_size
                cur_child_zyx_mm = np.array(child.zyx_vox) * self.voxel_size
                diff = np.linalg.norm(np.array(cur_zyx_mm) - np.array(cur_child_zyx_mm))
                
                child.gen = p.gen
                prev_dist = prev_dist_parent + diff
                q.appendleft((child, prev_dist)) 

    def set_branches(self, branch_id_shift: int = 0):
        self.branches = []
        q = deque()
        for node in self.root.child:
            q.appendleft(node)
        while len(q) > 0:
            p = q.pop()
            nodes = [p.parent, p]
            while len(p.child) == 1:
                p = p.child[0]
                nodes.append(p)
            self.branches.append(VolumeBranch(len(self.branches) + branch_id_shift, nodes))  
            if len(p.child) > 1:
                for node in p.child:
                    q.appendleft(node)  

    def set_node_indices(self):
        if len(self.nodes) == 1:
            self.nodes[0].id = 0
            return

        for node in self.nodes:
            node.id = None
        node_idx = 0
        for branch in self.branches:
            for node in branch.nodes:
                node.branch_id = branch.id
                if node.id is None:
                    node.id = node_idx
                    node_idx += 1

    @staticmethod
    def copy_node(node: VolumeTreeNode) -> VolumeTreeNode:
        new_node = VolumeTreeNode(node.id, node.zyx_vox[:], node.radius)
        new_node.link_id = node.link_id
        new_node.gen = node.gen
        return new_node

    def decimate(self, factor: int) -> "VolumeTree":
        if factor <= 1:
            raise ValueError("decimate value is <= 1")
        root = self.copy_node(self.root)
        id2node = {root.id: root}
        for branch in self.branches:
            inds_to_keep = np.linspace(0, branch.node_count - 1, max(round(branch.node_count / factor), 2)).astype(int)[1:]
            prev_node = id2node[branch.nodes[0].id]
            for i in inds_to_keep:
                new_node = self.copy_node(branch.nodes[i])
                id2node[new_node.id] = new_node
                new_node.parent = prev_node
                prev_node = new_node
        return VolumeTree(list(id2node.values()), self.shape, self.voxel_size)   

    def write(self, file_path: str, file_ver: str = '1.3'):

        def nodes_to_lines():
            nodes = sorted(self.nodes, key=lambda node: node.id)
            return [node.to_line(self.voxel_size, file_ver) for node in nodes]
        
        def branches_to_lines():
            return [branch.to_line(self.voxel_size, file_ver) for branch in self.branches]
        
        def polynomes_lines():
            x, y, z = ['\t'.join([f'{_}:D:5', '1.0', '1.0', '1.0', '1.0', '1.0']) for _ in 'XYZ']
            r = '\t'.join(['R:D:2', '1.0', '1.0'])
            return [s for _ in range(self.branch_count) for s in [x, y, z, r]] 

        lines_n = nodes_to_lines()
        lines_b = branches_to_lines()
        with open(file_path, 'w') as f:
            f.write('Version:' + file_ver + '\n')
            f.write('PointsCount:' + str(self.node_count) + '\n')
            f.write('\n'.join(lines_n))
            f.write('\n' + '\n')
            f.write('BranchesCount:' + str(self.branch_count) + '\n')
            f.write('\n'.join(lines_b))
            f.write('\n' + '\n')
            f.write('VoxelSize:' + str(self.voxel_size))
            f.write('\n')
            f.write('VolumeSize:' + str(self.shape))
            f.write('\n')
            if file_ver == '1.2':
                lines_p = polynomes_lines()
                f.write('PathwaysCount: 0\n')
                f.write('\n')
                f.write('Polynomes: ' + str(self.branch_count) + '\n')
                f.write('\n'.join(lines_p))
    
    @classmethod
    def load(cls, file_path: str, voxel_size: list = None, volume_size: list = None):
        with open(file_path) as f:
            lines = f.readlines()
        if voxel_size is None:
            voxel_size = cls.read_size(lines, 'VoxelSize')
            if len(voxel_size) == 0:
                raise Exception("voxel size not in file")
        nodes, node_ids_per_branch = cls.read_lines(lines, voxel_size)
        for b_ids in node_ids_per_branch.keys():
            node_ids = node_ids_per_branch[b_ids][1:]
            prev_i = node_ids_per_branch[b_ids][0]
            for i in node_ids:
                nodes[i].parent = nodes[prev_i]
                prev_i = i    
        if volume_size is None:
            volume_size = cls.read_size(lines, 'VolumeSize')
            volume_size = [int(volume_size[i]) for i in range(3)]
            if len(volume_size) == 0:
                raise Exception("volume size not in file")
        return cls([nodes[i] for i in nodes.keys()], volume_size, voxel_size)
    
    @classmethod
    def load_tree_from_dir(cls, data_dir: str) -> "VolumeTree":
        files = glob(os.path.join(data_dir, '*.graph'))
        if len(files) > 1:
            raise Exception("more than one skeleton graph file was found")
        return cls.load(files[0])
    
    def read_size(lines: list, size_name: str):
        for line in lines:
            if size_name in line:
                numbers = re.findall(r'\d+\.\d+|\d+', line.split(':')[1])
                return [float(num) for num in numbers]
    
    def read_lines(lines: list, voxel_size: list):
        branch_ids = []
        node_ids_per_branch = {}
        volume_tree_nodes = {}

        def add_nodes_from_line(line):
            split_line = line.split('\t')
            zyx_mm = [float(split_line[i][2:]) for i in [2, 1, 0]]
            zyx_vox = [round(zyx_mm[i] / voxel_size[i]) for i in [0, 1, 2]]
            radius = float(split_line[3][2:])
            n = len(volume_tree_nodes)
            volume_tree_nodes[n] = VolumeTreeNode(n, zyx_vox, radius)

        def collect_node_ids_from_branch_line(line):
            split_line = line.split('\t')
            b_id = int(split_line[0][3:])
            branch_ids.append(b_id)
            node_ids = [int(id) for id in split_line[3:]]
            node_ids_per_branch[b_id] = list(reversed(node_ids))

        node_count, branch_count = 0, -1
        for line in lines:
            if 'PointsCount' in line:
                node_count = int(line.split(':')[1])
            elif line[0] == 'X':
                add_nodes_from_line(line)
            elif 'BranchesCount' in line:
                branch_count = int(line.split(':')[1])
            elif line[0:2] == 'ID':
                if node_count != len(volume_tree_nodes):
                    raise Exception("issue with loading skel graph") 
                collect_node_ids_from_branch_line(line)
            elif branch_count == len(branch_ids):
               break    
        return volume_tree_nodes, node_ids_per_branch

    @property
    def mask_xyz(self) -> VolumeData:
        mask = self.mask
        mask_xyz = np.swapaxes(mask, 0, 2)
        voxel_size_xyz = self.voxel_size[::-1]
        return VolumeData(volume=mask_xyz, voxel_size=voxel_size_xyz)

    def get_leaves(self) -> List[VolumeTreeNode]:
        leaves = np.ones(self.node_count, dtype=np.int32)
        for node in self.nodes:
            if node.parent is not None:
                leaves[node.parent.id] = 0
        return [node for node in self.nodes if leaves[node.id] == 1]

    def set_ancesstors(self):
        self.ancesstors = [set() for _ in self.nodes]
        leaf_nodes = self.get_leaves()
        for node in leaf_nodes:
            traj = [node.id]
            while node.parent is not None:
                node = node.parent
                traj.append(node.id)
            for i, node_id in enumerate(traj):
                self.ancesstors[node_id].update(traj[i+1:])

    def set_relatives(self):
        self.relatives = np.zeros((self.node_count, self.node_count), dtype=np.int32)
        self.set_ancesstors()
        for node_id, ancesstors in enumerate(self.ancesstors):
            self.relatives[node_id, node_id] = 1
            for node_id_ancessor in ancesstors:
                self.relatives[node_id, node_id_ancessor] = 1
                self.relatives[node_id_ancessor, node_id] = 1

    def get_root_branch_and_its_neighbors(self) -> List[int]:
        root_branch = self.root_branch
        root_branch_last_node_id = root_branch.nodes[-1].id

        initial_branches = [root_branch.id]
        initial_branches.extend([b.id for b in self.branches if b.nodes[0].id == root_branch_last_node_id])
        initial_branches = sorted(set(initial_branches))
        return initial_branches

    @property
    def branch_id_shift(self) -> int:
        return min([b.id for b in self.branches]) if len(self.branches) > 0 else 0

    def copy(self) -> "VolumeTree":
        nodes_new = [node.copy() for node in self.nodes]
        id2node_new = {node.id: node for node in nodes_new}

        for node, node_new in zip(self.nodes, nodes_new):
            parent = node.parent
            node_new.parent = None if parent is None else id2node_new[parent.id]

        return VolumeTree(nodes_new, self.shape, self.voxel_size, self.branch_id_shift)
