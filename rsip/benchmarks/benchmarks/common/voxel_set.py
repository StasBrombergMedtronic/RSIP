import numpy as np

from evo.data_types import ZYXCoordinateInt


class VoxelSet:
    def __init__(self, label: int, coords: set[ZYXCoordinateInt]):
        self.label = label
        self.coords = coords if coords is not None else set()
    
    def __len__(self) -> int:
        return len(self.coords)

    @classmethod
    def get_voxel_sets_from_npy(cls, region_seg: np.ndarray, region_label_offset: int = 0, max_label: int = None) -> list["VoxelSet"]:
        regions_data = []
        upper = max_label if max_label is not None else np.max(region_seg)
        for label in range(region_label_offset, upper + 1):
            coords = np.where(region_seg == label)
            if coords[0].size > 0:
                coords_set = set(zip(coords[0], coords[1], coords[2]))
                regions_data.append(cls(label, coords_set))
        
        return regions_data
