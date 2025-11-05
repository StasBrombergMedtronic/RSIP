from typing import Dict, List, Tuple, Any, Optional, Iterable, Mapping
import json
from pathlib import Path
import io  # Import explicitly in case open is redefined

from useful_types import StrPath
import numpy as np
import torch
from monai.data import NibabelWriter, NibabelReader
from monai.utils.enums import MetaKeys, SpaceKeys
import nibabel as nib
from evo.skeleton_graph.volume_tree_node import VolumeTreeNode
from evo.skeleton_graph.volume_tree import VolumeTree
from evo.common.ct_volume_data import CTVolumeDataLoader


def load_nifti_np(path, IAL_orientation=False) -> Tuple[np.ndarray, np.ndarray, nib.Nifti1Header]:
    img = nib.load(path)

    if IAL_orientation:
        data = np.asanyarray(img.dataobj)
        affine = img.affine

        current_ornt = nib.orientations.io_orientation(affine)

        # --- Define target orientation (SAR = Superior–Anterior–Right) ---
        target_ornt = nib.orientations.axcodes2ornt(('I', 'A', 'L'))

        # --- Compute the transform from current to target orientation ---
        transform = nib.orientations.ornt_transform(current_ornt, target_ornt)

        # --- Apply orientation transform to the data ---
        reoriented_data = nib.orientations.apply_orientation(data, transform)

        # --- Compute new affine ---
        new_affine = affine @ nib.orientations.inv_ornt_aff(transform, data.shape)

        # --- Create a new NIfTI image ---
        img = nib.Nifti1Image(reoriented_data, new_affine, img.header)



    return np.asanyarray(img.dataobj), img.affine, img.header

def save_nifti_np(arr, affine, header, path):
    nib.Nifti1Image(arr, affine, header).to_filename(path)

def write_nparray(filename: StrPath, image: torch.Tensor, affine: torch.Tensor):
    if image.dim() != 4:
        raise ValueError(f'`write_nparray()` expects `image` to have 4 dimensions (first dimension is channels), got {image.shape} instead.')

    image = image.squeeze(0).detach().cpu().numpy()
    affine = affine.detach().cpu().numpy()
    np.save(filename, {'image': image, 'affine': affine})

def write_nifti(filename: StrPath, image: torch.Tensor, affine: torch.Tensor, dtype: torch.dtype = torch.int16) -> None:
    if image.dim() != 4:
        raise ValueError(f'`write_nifti()` expects `image` to have 4 dimensions (first dimension is channels), got {image.shape} instead.')

    image = image.to(dtype).squeeze(0).detach().cpu().numpy()
    affine = affine.detach().cpu().numpy()
    writer = NibabelWriter(output_dtype=None)
    writer.set_data_array(image, channel_dim=None)
    writer.set_metadata({MetaKeys.AFFINE: affine, MetaKeys.SPACE: SpaceKeys.RAS}, resample=False)
    Path(filename).parent.mkdir(exist_ok=True, parents=True)
    writer.write(filename)


def read_nifti(filename: StrPath) -> Tuple[torch.Tensor, torch.Tensor]:
    reader = NibabelReader()
    img_obj = reader.read(filename)
    image, meta_data = reader.get_data(img_obj)
    affine = meta_data[MetaKeys.AFFINE]
    image = torch.as_tensor(image).to(torch.int16)
    affine = torch.as_tensor(affine)

    if image.dim() != 3:
        raise ValueError(f'`read_nifti()` expects to read only volumes with 3 dimensions, got {image.shape} instead.')

    image = image.unsqueeze(0)

    return image, affine

def convert_ctvolume_to_volume_and_affine(ctvol: CTVolumeDataLoader) -> Tuple[torch.Tensor, torch.Tensor]:
    volume = ctvol.volume
    spacing = np.asarray(ctvol.voxel_size)
    origin  = np.asarray(ctvol.origin)

    # Define IAL unit directions in RAS coordinates:
    # I = (0, 0, -1)  (inferior = -superior)
    # A = (0, 1,  0)  (anterior = +Y)
    # L = (-1,0,  0)  (left = -right)
    i_dir = np.array([0.0, 0.0, -1.0])
    j_dir = np.array([0.0, 1.0,  0.0])
    k_dir = np.array([-1.0,0.0,  0.0])

    # Build affine: columns are voxel axis vectors scaled by spacing
    affine = np.eye(4, dtype=float)
    affine[:3, 0] = i_dir * spacing[0]   # voxel i -> world
    affine[:3, 1] = j_dir * spacing[1]   # voxel j -> world
    affine[:3, 2] = k_dir * spacing[2]   # voxel k -> world
    affine[:3, 3] = origin

    volume = np.ascontiguousarray(volume)
    if volume.dtype.byteorder not in ('=', '|', '<'):
        volume = volume.byteswap().newbyteorder()
    volume = torch.as_tensor(volume).to(torch.int16)
    affine = torch.as_tensor(affine)

    if volume.dim() != 3:
        raise ValueError(f'`read_nifti()` expects to read only volumes with 3 dimensions, got {volume.shape} instead.')

    volume = volume.unsqueeze(0)

    return volume, affine

def read_ctvolume(filename: StrPath) -> Tuple[torch.Tensor, torch.Tensor]:
    ctvol = CTVolumeDataLoader.load(filename)
    return convert_ctvolume_to_volume_and_affine(ctvol)

def write_ctvolume(filename: StrPath, image: torch.Tensor|np.ndarray, affine: torch.Tensor|np.ndarray=None, voxel_size=None, origin=None):
    """
    Creates a CTVolumeData instance, fills it with the given data, and saves it.

    Args:
        volume (np.ndarray): The 3D image volume.
        voxel_size (array-like): [sx, sy, sz] voxel spacing.
        origin (array-like): [ox, oy, oz] world origin.
        output_path (str): Path to save the ctvolume file.

    Returns:
        str: Path to saved ctvolume.
    """
    if type(image) == torch.Tensor and image.dim() != 4:
        raise ValueError(
            f'`write_nifti()` expects `image` to have 4 dimensions (first dimension is channels), got {image.shape} instead.')

    if type(image) == torch.Tensor:
        image = image.squeeze(0).detach().cpu().numpy()
    if type(affine) == torch.Tensor:
        affine = affine.detach().cpu().numpy()

    if affine is None and (voxel_size is None or origin is None):
        raise ValueError(
            f'`write_nifti()` either affine or voxel_size with origin be provides.')

    if affine is not None:
        voxel_size = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
        origin = affine[:3, 3]

    ctvol = CTVolumeDataLoader(volume=image, voxel_size=tuple(voxel_size), origin=tuple(origin))
    ctvol.save(filename)


def write_json(filename: StrPath, obj: Any, indent: int = 4, sort_keys: bool = False) -> None:
    Path(filename).parent.mkdir(exist_ok=True, parents=True)

    with open(filename, 'wt') as f:
        json.dump(obj, f, indent=indent, sort_keys=sort_keys)


def read_lines(filename: StrPath) -> List[str]:
    with open(filename, 'rt') as f:
        return f.read().splitlines()


def write_lines(filename: StrPath, lines: Iterable[Any], sort: bool = False) -> None:
    Path(filename).parent.mkdir(exist_ok=True, parents=True)
    lines = (f'{line}\n' for line in lines)

    if sort:
        lines = sorted(lines)

    with open(filename, 'wt') as f:
        f.writelines(lines)


def read_scans(sample: Mapping[str, StrPath], affine_key: Optional[str] = None) -> Dict[str, torch.Tensor]:
    result = {}
    affines = []
    shapes = set()

    for key, filename in sample.items():
        if Path(filename).name == 'ctvolume':
            volume, affine = read_ctvolume(filename)
        elif Path(filename).suffix in {'.nii', '.nii.gz', '.gz'}:
            volume, affine = read_nifti(filename)
        else:
            raise ValueError(f'Unsupported file format for file {filename}')
        affines.append(affine)
        result[key] = volume
        shape = tuple(volume.shape[1:])
        shapes.add(shape)
        result['filename'] = filename

    if len(shapes) != 1:
        raise ValueError(f'read_nifties got files {list(sample.values())} with different shapes {shapes}')

    if affine_key is not None:
        affines = torch.stack(affines, dim=0)

        if torch.any(torch.abs(affines.min(0).values - affines.max(0).values) > 1e-6):
            raise RuntimeError(f'Files {", ".join(sample.values())} have different affine matrices.')

        result[affine_key] = affines[0]

    return result


def write_nifties(filenames: Mapping[str, StrPath], sample: Mapping[str, torch.Tensor], affine_key: str, dtypes: Optional[Mapping[str, torch.dtype]] = None) -> None:
    shapes = {tuple(sample[key].shape[1:]) for key in filenames.keys()}

    if len(shapes) not in {0, 1}:
        raise ValueError(f'write_nifties got volumes with different shapes {shapes}')

    affine = sample[affine_key]
    dtypes = dtypes or {}

    for key, filename in filenames.items():
        write_nifti(filename, sample[key], affine,  dtype=dtypes.get(key, torch.int16))

def write_np_arrays(filenames: Mapping[str, StrPath], sample: Mapping[str, torch.Tensor], affine_key: str):
    shapes = {tuple(sample[key].shape[1:]) for key in filenames.keys()}

    if len(shapes) not in {0, 1}:
        raise ValueError(f'write_nifties got volumes with different shapes {shapes}')

    affine = sample[affine_key]

    for key, filename in filenames.items():
        write_nparray(filename, sample[key], affine)


def read_centerlines(file_path):
    """
    Load centerline points from MATLAB-generated centerlines.txt and convert to VTK PolyData.
    """

    with io.open(file_path, 'r') as f:
        data = f.read().strip()[1:-1]  # Remove outermost braces
        segments = data.split("},\n{")  # Split into individual segments

        segment_points = np.zeros((0, 3))
        for segment in segments:
            segment = segment.replace("{{", "{").replace("}}", "}")  # Remove extra braces
            segment = segment.strip("{}")  # Strip braces around the segment
            coords = segment.split("},{")  # Split points within the segment

            coords_np = np.zeros((len(coords), 3))
            for i, coord in enumerate(coords):
                try:
                    x, y, z = map(float, coord.strip("{}").split(","))
                    coords_np[i] = [x,y,z]
                except ValueError:
                    print(f"Skipping malformed coordinate: {coord}")
                    continue
            segment_points = np.append(segment_points, coords_np, axis=0)


    return segment_points
