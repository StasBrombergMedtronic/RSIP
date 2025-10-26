import os
import numpy as np
from typing import Tuple


class CTVolumeDataLoader():
    def __init__(self, volume: np.array = None, voxel_size: Tuple[float, float, float] = None, origin: Tuple[float, float, float] = None):
        self.volume = volume
        self.voxel_size = voxel_size
        self.origin = origin

    @classmethod
    def load(cls, ct_file_path: str, override_type = '>u2'):

        with open(ct_file_path, mode='rb') as file:
            file_content = file.read(1000)
            
            cur_line = ""
            data_idx = 0
            origin = None # in case the origin will not be initialized
            for i in range(len(file_content)):
                c = chr(file_content[i])
                if c != '\n':
                    cur_line += c
                else:
                    cur_line = cur_line.replace("ORIGIN 0 0 0", "")
                    cur_line = cur_line.replace("  ", " ")
                    if ("DIMENSIONS" in cur_line):
                        dimsa = cur_line.split(' ')
                        volume_shape = tuple([int(dimsa[i]) for i in [3,2,1]])
                    if ("SPACING" in cur_line):
                        dimsa = cur_line.split(' ')
                        voxel_size = tuple([float(dimsa[i]) for i in [3,2,1]])
                    if ("ORIGIN" in cur_line):
                        dimsa = cur_line.split(' ')
                        origin = tuple([float(dimsa[1]), float(dimsa[2]), float(dimsa[3])])
                    if ("LOOKUP_TABLE default" in cur_line):
                        data_idx = i+1
                        break
                    cur_line = ""
                    
            file.seek(data_idx, os.SEEK_SET)
        
            volume = np.fromfile(file, override_type)
            volume.shape = volume_shape

        return cls(volume, voxel_size, origin)

    def save(self, file_name_out: str):
        volume_shape =  self.volume.shape

        self.origin = [0,0,0] if self.origin == None else self.origin

        text_file = open(file_name_out, "w", newline='')
        text_file.write("# vtk DataFile Version 3.0\n")
        text_file.write("BINARY\n")
        text_file.write("DATASET STRUCTURED_POINTS\n")
        text_file.write("DIMENSIONS %d %d %d\n" % tuple([int(volume_shape[i]) for i in [2, 1, 0]]))
        text_file.write("SPACING %f %f %f\n" % tuple([float(self.voxel_size[i]) for i in [2, 1, 0]]))
        text_file.write("ORIGIN %f %f %f\n" % tuple([float(self.origin[i]) for i in [2, 1, 0]]) )
        text_file.write("CELL_DATA %d\n" % (self.volume.size))
        text_file.write("POINT_DATA %d\n" % (self.volume.size))
        text_file.write("SCALARS scalars unsigned_short\n")
        text_file.write("LOOKUP_TABLE default\n")
        text_file.close()

        new_arr = self.volume

        with open(file_name_out, mode='ab') as outfile:
            outfile.write(new_arr.tobytes())

    
    
