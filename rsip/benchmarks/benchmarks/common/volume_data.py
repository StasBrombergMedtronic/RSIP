import numpy as np
from typing import List

from evo.common.ct_volume_data import CTVolumeDataLoader


class VolumeData():

    def __init__(self, volume: np.array = None, voxel_size: List[float] = None):
        self.volume = volume
        self.voxel_size = voxel_size

    
    @classmethod
    def init_from_ct_file(cls, ct_file_name: str, override_type = '>u2'):

        ct = CTVolumeDataLoader.load(ct_file_name, override_type=override_type)

        return cls(ct.volume, list(ct.voxel_size))

    @classmethod
    def init(cls, file_path: str):
        if file_path.endswith('.npz'):
            return cls.init_from_npz(file_path)
        else:
            return cls.init_from_ct_file(file_path)

    @classmethod
    def init_from_npz(cls, file_path: str):
        volume_data =  np.load(file_path)
        volume = volume_data['volume']
        voxel_size = volume_data['voxel_size']
        return cls(volume, voxel_size)

    def save_as_npz(self, file_path: str):
        np.savez(file_path, volume=self.volume, voxel_size=self.voxel_size)
