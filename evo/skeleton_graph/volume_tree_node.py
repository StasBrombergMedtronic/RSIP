import numpy as np


class VolumeTreeNode:

    def __init__(self, ind: int, zyx_vox: list, radius: float, parent: 'VolumeTreeNode' = None):
        self.id = ind
        self.zyx_vox = zyx_vox
        self.radius = radius
        self.link_id = None
        self.parent = parent
        self.child = []
        self.gen = None
        self.branch_id = None

    def zyx_mm(self, voxel_size):
        return np.array(self.zyx_vox) * voxel_size

    def xyz_mm(self, voxel_size):
        return self.zyx_mm(voxel_size)[::-1]

    def to_line(self, voxel_size: list, file_ver: str = '1.3') -> str:
        values = self.xyz_mm(voxel_size).tolist() + [self.radius]
        keys = ['X', 'Y', 'Z', 'R', 'T']
        if file_ver == '1.3':
            values_addition = ['128', self.id, '']
            keys_addition = ['linkID', 'name']
        elif file_ver == '1.2':
            values_addition = ['0']
            keys_addition = []
        values += values_addition
        keys += keys_addition

        line_elements = [f'{e}:{n}' for e, n in zip(keys, values)]
        return '\t'.join(line_elements)

    def copy(self) -> "VolumeTreeNode":
        return VolumeTreeNode(self.id, self.zyx_vox[:], self.radius)

    @property
    def num_children(self) -> int:
        return len(self.child)

    def __hash__(self):
        return hash(tuple(self.zyx_vox))

    def __eq__(self, other):
        if not isinstance(other, VolumeTreeNode):
            return False
        return self.zyx_vox == other.zyx_vox
