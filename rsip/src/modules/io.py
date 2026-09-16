import vtk
import numpy as np
from dataclasses import asdict

from typing import Mapping, Optional, Tuple
from multiprocessing import Process

import torch
from pathlib import Path
from useful_types import StrPath

from rsip.src.utils.colors import int_to_color
from rsip.src.utils.io import read_scans, write_nifties, write_np_arrays, save_nifti_np, convert_ctvolume_to_volume_and_affine, write_json
from rsip.src.utils.vtk_visualizer import Visualizer
from rsip.src.data import AFFINE, IMG, FILENAME, PRED_SEG_INDICES, RAW_CENTERLINES, SMOOTH_CENTERLINES, PRED_SEG_PROBS, LUNGS_SEG_INDICES
from evo.skeleton_graph.volume_tree import VolumeTree
from evo.common.ct_volume_data import CTVolumeDataLoader

from .typings import PipelineSample


MESH_COLORS = {LUNGS_SEG_INDICES: (
    229/255, 194/255, 152/255), PRED_SEG_INDICES: (0.0, 1.0, 0.0)}
MESH_OPACITIES = {LUNGS_SEG_INDICES: 0.25, PRED_SEG_INDICES: 0.5}


class ReadVolumes:
    def __init__(self, save_input_as_nifti: bool = False):
        self.save_input_as_nifti = save_input_as_nifti

    def __call__(self, sample: PipelineSample, save_debug=False) -> None:
        volumes = read_scans(sample.volumes, affine_key=AFFINE)
        sample.affine = volumes.pop(AFFINE)
        sample.volumes = volumes

        if self.save_input_as_nifti:
            debug_img_path = Path(
                sample.volumes[FILENAME]).parent/'input_scan.nii.gz'
            save_nifti_np(sample.volumes[IMG].cpu().numpy()[
                          0], sample.affine, None, debug_img_path)
            print(f'Debug: saved normalized input image to {debug_img_path}')


class ConvertCtVolumeToSample:
    def __call__(self, ctvolume: CTVolumeDataLoader) -> PipelineSample:
        volume, affine = convert_ctvolume_to_volume_and_affine(ctvolume)
        volumes = {IMG: volume}
        return PipelineSample(volumes=volumes, affine=affine)


class WriteResults:
    def __init__(self,
                 volume_filename_templates: Optional[Mapping[str, str]] = None,
                 centerlines_filename_templates: Optional[Mapping[str, str]] = None,
                 save_debug_nifti: bool = False,
                 save_npy_array: bool = True):
        self._volume_filename_templates = volume_filename_templates or {}
        self._centerlines_filename_templates = centerlines_filename_templates or {}
        self.save_debug_nifti = save_debug_nifti
        self.save_npy_array = save_npy_array

    def __call__(self, sample: PipelineSample) -> None:
        # Write volumes
        attributes = sample.attributes or {}
        filenames = {key: template.format(
            **attributes) for key, template in self._volume_filename_templates.items()}
        volumes = {**sample.volumes, AFFINE: sample.affine}

        # create folder
        first_value = next(iter(filenames.values()), None)
        if first_value is not None:
            Path(first_value).parent.mkdir(exist_ok=True, parents=True)

        # If writing probabilities, include only one foreground channel.  New
        # detector pipelines already expose a single confidence channel;
        # legacy segmentation pipelines retain their historical lesion channel.
        if PRED_SEG_PROBS in self._volume_filename_templates:
            probabilities = volumes[PRED_SEG_PROBS]
            volumes[PRED_SEG_PROBS] = (
                probabilities if probabilities.shape[0] == 1 else probabilities[[2], ...])

        if self.save_npy_array:
            write_np_arrays(filenames, volumes, affine_key=AFFINE)

        # Write centerlines
        if sample.vessel_volume_trees is not None:
            for i, volume_tree in enumerate(sample.vessel_volume_trees):
                volume_tree.write(
                    Path(filenames[PRED_SEG_INDICES]).parent / f'skeleton_graph_128_{i}.graph')

        if self.save_debug_nifti:
            filenames_nifti = {}
            for key, filename in filenames.items():
                path = Path(filename)
                # Remove .nii.gz extension properly to avoid double .nii
                if path.suffix == '.gz' and path.stem.endswith('.nii'):
                    base_name = path.stem[:-4]  # Remove '.nii' from stem
                else:
                    base_name = path.stem
                filenames_nifti[key] = path.parent / (base_name + '.nii.gz')
            write_nifties(filenames_nifti, volumes, affine_key=AFFINE, dtypes={
                          PRED_SEG_PROBS: torch.float32})

        if sample.detections is not None and PRED_SEG_INDICES in filenames:
            prediction_path = Path(filenames[PRED_SEG_INDICES])
            name = prediction_path.name
            stem = name[:-7] if name.endswith('.nii.gz') else prediction_path.stem
            write_json(
                prediction_path.with_name(f'{stem}_boxes.json'),
                {
                    'coordinate_conventions': {
                        'original_voxel': 'continuous input NIfTI voxel coordinates in affine axis order',
                        'ras_mm': 'axis-aligned bounds in RAS millimetres',
                    },
                    'detections': [asdict(record) for record in sample.detections],
                },
            )


class SampleToVolumeTreeAndArray:
    def __init__(self, save_input_as_nifti_dir: Optional[StrPath] = None):
        self.save_input_as_nifti_dir = save_input_as_nifti_dir

    def __call__(self, sample: PipelineSample) -> Tuple[VolumeTree, np.ndarray]:
        vessel_volume_tree = sample.vessel_volume_trees
        vessel_segmentation = sample.volumes[PRED_SEG_INDICES].squeeze(
            0).cpu().numpy()

        if self.save_input_as_nifti_dir is not None:
            debug_seg_path = Path(
                self.save_input_as_nifti_dir)/'vessel_segmentation.nii.gz'
            save_nifti_np(vessel_segmentation, sample.affine,
                          None, debug_seg_path)
            debug_volume_tree_path = Path(
                self.save_input_as_nifti_dir)/'skeleton_graph_128.graph'
            vessel_volume_tree.write(debug_volume_tree_path)

        return vessel_volume_tree, vessel_segmentation


class ShowResults:
    def __init__(self):
        self._process = None

    def __call__(self, sample: PipelineSample) -> None:
        kwargs = dict(vessels=sample.volumes[PRED_SEG_INDICES].squeeze(0).numpy(),
                      head=sample.volumes[LUNGS_SEG_INDICES].squeeze(
                          0).numpy(),
                      affine=sample.affine.numpy(),
                      raw_centerlines=sample.centerlines[RAW_CENTERLINES],
                      smooth_centerlines=sample.centerlines[SMOOTH_CENTERLINES])
        self._process = Process(target=_worker, kwargs=kwargs)
        self._process.start()

    def close(self) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.kill()
            self._process = None


def _worker(vessels, head, affine, raw_centerlines, smooth_centerlines) -> None:
    visualizer = Visualizer()

    # Show vessels and head segmentations as meshes
    visualizer.add_mesh(
        vessels, affine, color=MESH_COLORS[PRED_SEG_INDICES], opacity=MESH_OPACITIES[PRED_SEG_INDICES])
    visualizer.add_mesh(
        head, affine, color=MESH_COLORS[LUNGS_SEG_INDICES], opacity=MESH_OPACITIES[LUNGS_SEG_INDICES])

    # Show raw centerlines as points, and smooth centerlines as lines
    for lbl in raw_centerlines.keys():
        pts = raw_centerlines[lbl]
        visualizer.add_points(pts, color=int_to_color(1),
                              point_size=5.0, opacity=1.0)
        visualizer.add_lines(smooth_centerlines[lbl], color=int_to_color(
            lbl), line_width=5.0, opacity=1.0)

    visualizer.show()


def _volume_to_mesh(volume: torch.Tensor, affine: torch.Tensor, color: Tuple[float, float, float], opacity: float) -> vtk.vtkPolyData:
    visualizer = Visualizer()
    mesh = visualizer.add_mesh(volume.squeeze(
        0).numpy(), affine.numpy(), color, opacity)

    return mesh
