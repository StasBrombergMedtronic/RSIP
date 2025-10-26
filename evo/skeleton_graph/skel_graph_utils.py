import numpy as np
from typing import Tuple


def compute_neighbor_weights(voxel_size: list) -> np.ndarray:
        dz, dy, dx = voxel_size
        weights = np.zeros([3, 3, 3])
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    weights[i, j, k] = np.linalg.norm(np.array([dz * (1 - i) , dy * (1 - j), dx * (1 - k)]))
        return weights


def compute_coords_to_ind(shape: Tuple, ind2zyx: np.ndarray) -> np.ndarray:
        zyx2ind = np.zeros(shape, dtype=np.int32)
        for i, (z, y, x) in enumerate(ind2zyx):
            zyx2ind[z, y, x] = i
        return zyx2ind
