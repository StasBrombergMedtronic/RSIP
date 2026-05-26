from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
from evo.common.ct_volume_data import CTVolumeDataLoader
from useful_types import StrPath

from rsip.src.data.medtronic_labelmap_conversion import build_medtronic_labelmap, decode_medtronic_labelmap
from rsip.src.utils.io import load_nifti_np, save_nifti_np, write_ctvolume
from rsip.src.utils.io import convert_ctvolume_to_volume_and_affine
from rsip.src.utils.nrrd_io import load_segmentation_nrrd_mask

ANNOTATION_FILENAMES = {
    "lesions": "lesions_overlap.seg.nrrd",
    "lung": "lung_tissue_seg.nii.gz",
    "vessels": "vessels_seg.nii.gz",
    "airways": "AirwaysSegmentation.nii.gz",
}


def _load_annotation_volume(path: Path, annotation_key: str) -> tuple[np.ndarray, np.ndarray]:
    if annotation_key == "lesions" and path.name.endswith(".nrrd"):
        return load_segmentation_nrrd_mask(path)
    volume, affine, _ = load_nifti_np(path, IAL_orientation=True)
    return volume, affine


def _get_output_annotation_path(output_annotation_folder: Path, annotation_key: str) -> Path:
    if annotation_key == "lesions":
        return output_annotation_folder / "lesions_seg.nii.gz"
    return output_annotation_folder / ANNOTATION_FILENAMES[annotation_key]


def _get_reference_annotation(loaded: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    reference_key = next((key for key in ANNOTATION_FILENAMES if key != "lesions" and key in loaded), None)
    if reference_key is None:
        reference_key = next(iter(loaded))
    return loaded[reference_key]


def _normalize_empty_lesion_annotation(
    loaded: dict[str, tuple[np.ndarray, np.ndarray]],
    reference_shape: tuple[int, ...],
    reference_affine: np.ndarray,
) -> None:
    lesions = loaded.get("lesions")
    if lesions is None:
        return

    lesion_volume, lesion_affine = lesions
    if lesion_volume.shape == reference_shape and np.allclose(lesion_affine, reference_affine):
        return
    if np.any(lesion_volume):
        return

    warnings.warn(
        'Annotation "lesions" is empty but does not match the reference annotation grid. '
        f'Treating it as an empty lesion mask with shape {reference_shape}.',
        stacklevel=2,
    )
    loaded["lesions"] = (np.zeros(reference_shape, dtype=lesion_volume.dtype), reference_affine)


def _load_medtronic_ctvolume(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ctvolume = CTVolumeDataLoader().load(path, override_type=np.uint8)
    volume, affine_tensor = convert_ctvolume_to_volume_and_affine(ctvolume)
    return volume.detach().cpu().numpy()[0], affine_tensor.detach().cpu().numpy()


def ctvolume_to_nifti(ctvolume_path: StrPath, output_path: Optional[StrPath] = None) -> Path:
    """Load a serialized CTVolume bundle and export it as a NIfTI file."""
    ctvolume_path = Path(ctvolume_path)
    output_path = Path(output_path) if output_path is not None else ctvolume_path.with_suffix(".nii.gz")

    ctvolume = CTVolumeDataLoader().load(ctvolume_path)
    volume, affine = convert_ctvolume_to_volume_and_affine(ctvolume)
    save_nifti_np(volume.detach().cpu().numpy()[0], affine.detach().cpu().numpy(), None, output_path)

    return output_path


def nifti_to_ctvolume(nifti_path: StrPath, output_path: Optional[StrPath] = None) -> Path:
    """Load a NIfTI volume and export it as a serialized CTVolume bundle."""
    nifti_path = Path(nifti_path)
    output_path = Path(output_path) if output_path is not None else nifti_path.parent / "ctvolume"

    volume, affine, _ = load_nifti_np(nifti_path, IAL_orientation=True)
    write_ctvolume(output_path, volume, affine=affine, to_big_endian_u2=True)

    return output_path


def annotation_folder_to_medtronic_outputs(
    annotation_folder: StrPath,
    nifti_output_path: Optional[StrPath] = None,
    ctvolume_output_path: Optional[StrPath] = None,
) -> tuple[Path, Path]:
    """Convert a case annotation folder into Medtronic labelmap NIfTI and CTVolume outputs.

    Use this when you already have separate annotation masks in a case folder and
    need to export the Medtronic composite representation in one or both storage
    formats. The composite encoding uses lung-mask bit 128, payload 1 for
    vessels, payload 2 for airways, and payloads 3..127 for lesion connected
    components.
    """
    annotation_folder = Path(annotation_folder)
    nifti_output_path = Path(nifti_output_path) if nifti_output_path is not None else annotation_folder / "medtronic_labelmap.nii.gz"
    ctvolume_output_path = Path(ctvolume_output_path) if ctvolume_output_path is not None else annotation_folder / "medtronic_labelmap_ctvolume"

    loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, filename in ANNOTATION_FILENAMES.items():
        path = annotation_folder / filename
        if path.is_file():
            volume, affine = _load_annotation_volume(path, key)
            loaded[key] = (volume, affine)

    if not loaded:
        raise FileNotFoundError(f"No supported annotation files found in {annotation_folder}.")

    reference_volume, reference_affine = _get_reference_annotation(loaded)
    reference_shape = reference_volume.shape
    _normalize_empty_lesion_annotation(loaded, reference_shape, reference_affine)

    for name, (volume, affine) in loaded.items():
        if volume.shape != reference_shape:
            raise ValueError(f'Annotation "{name}" has shape {volume.shape}, expected {reference_shape}.')
        if not np.allclose(affine, reference_affine):
            raise ValueError(f'Annotation "{name}" has a different affine matrix.')

    seg = np.zeros(reference_shape, dtype=np.int16)

    lung_mask = np.zeros(reference_shape, dtype=bool)
    if "lung" in loaded:
        lung_mask = loaded["lung"][0] > 0
        seg[lung_mask] = 1

    if "vessels" in loaded:
        seg[loaded["vessels"][0] > 0] = 2

    if "airways" in loaded:
        seg[loaded["airways"][0] > 0] = 3

    if "lesions" in loaded:
        seg[loaded["lesions"][0] > 0] = 4

    medtronic_labelmap = build_medtronic_labelmap(seg, lung_mask)
    assert medtronic_labelmap.dtype == np.uint8, (
        f"Expected Medtronic labelmap to be uint8 before CTVolume export, got {medtronic_labelmap.dtype}."
    )
    save_nifti_np(medtronic_labelmap, reference_affine, None, nifti_output_path)
    write_ctvolume(ctvolume_output_path, medtronic_labelmap, affine=reference_affine, to_big_endian_u2=False)

    return nifti_output_path, ctvolume_output_path


def medtronic_outputs_to_annotation_folder(
    medtronic_path: StrPath,
    output_annotation_folder: StrPath,
) -> Path:
    """Decode a Medtronic NIfTI or CTVolume labelmap into separate annotation masks.

    Use this when you receive a Medtronic composite labelmap and need the
    individual annotation files expected elsewhere in the codebase. Decoding
    restores vessel, airway, and lung masks exactly, but collapses all encoded
    lesion connected components back into a single binary lesion mask.
    """
    medtronic_path = Path(medtronic_path)
    output_annotation_folder = Path(output_annotation_folder)

    if medtronic_path.suffix == ".nii" or medtronic_path.name.endswith(".nii.gz"):
        medtronic_labelmap, affine, _ = load_nifti_np(medtronic_path)
    else:
        medtronic_labelmap, affine = _load_medtronic_ctvolume(medtronic_path)

    seg, filled_lungmask = decode_medtronic_labelmap(medtronic_labelmap)
    output_annotation_folder.mkdir(parents=True, exist_ok=True)

    masks = {
        "lung": filled_lungmask,
        "vessels": (seg == 2).astype(np.uint8),
        "airways": (seg == 3).astype(np.uint8),
        "lesions": (seg == 4).astype(np.uint8),
    }

    for key, mask in masks.items():
        output_path = _get_output_annotation_path(output_annotation_folder, key)
        if not np.any(mask):
            warnings.warn(
                f'Decoded annotation "{key}" is empty. Saving an empty mask to '
                f'{output_path}.',
                stacklevel=2,
            )
        save_nifti_np(mask, affine, None, output_path)

    return output_annotation_folder


def _assert_same_ctvolume(left_path: StrPath, right_path: StrPath) -> None:
    left = CTVolumeDataLoader().load(left_path)
    right = CTVolumeDataLoader().load(right_path)

    if not np.array_equal(left.volume, right.volume):
        raise AssertionError("CTVolume round-trip changed volume data.")
    if tuple(left.voxel_size) != tuple(right.voxel_size):
        raise AssertionError(f"CTVolume round-trip changed voxel size: {left.voxel_size} vs {right.voxel_size}")
    if tuple(left.origin) != tuple(right.origin):
        raise AssertionError(f"CTVolume round-trip changed origin: {left.origin} vs {right.origin}")


def _assert_same_nifti(left_path: StrPath, right_path: StrPath) -> None:
    left_volume, left_affine, _ = load_nifti_np(left_path)
    right_volume, right_affine, _ = load_nifti_np(right_path)

    if not np.array_equal(left_volume, right_volume):
        raise AssertionError("NIfTI round-trip changed volume data.")
    if not np.allclose(left_affine, right_affine):
        raise AssertionError(f"NIfTI round-trip changed affine:\n{left_affine}\nvs\n{right_affine}")


def _assert_different_nifti(left_path: StrPath, right_path: StrPath) -> None:
    """Assert that two NIfTI files differ in either voxel order or affine."""
    left_volume, left_affine, _ = load_nifti_np(left_path)
    right_volume, right_affine, _ = load_nifti_np(right_path)

    if np.array_equal(left_volume, right_volume) and np.allclose(left_affine, right_affine):
        raise AssertionError("Expected NIfTI round-trip to change a non-IAL input, but files are identical.")


def _is_ial_nifti(path: StrPath) -> bool:
    """Return True when a NIfTI affine already uses IAL axis codes."""
    return nib.aff2axcodes(nib.load(path).affine) == ("I", "A", "L")


if __name__ == "__main__":
    """Example usage for both conversion directions.

    Forward conversion:
        annotation_folder_to_medtronic_outputs(annotation_folder, nifti_out, ctvolume_out)

    Reverse conversion:
        medtronic_outputs_to_annotation_folder(medtronic_nifti_or_ctvolume, output_annotation_folder)
    """
    ctvolume_root = Path("/projects/mdt_lungs_seg/hdd/mdt_tst/1.2.826.0.1.3680043.8.498.10398664218397233350972157983956814591")
    tmp_dir = ctvolume_root / "tmp_file_conversion_checks"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir()

    try:
        original_ctvolume_path = ctvolume_root / "ctvolume"
        original_nifti_path = tmp_dir / "ctvolume.nii.gz"
        roundtrip_ctvolume_path = tmp_dir / "ctvolume_from_nifti"
        roundtrip_nifti_path = tmp_dir / "nifti_from_roundtrip_ctvolume.nii.gz"
        reverse_from_nifti_dir = tmp_dir / "annotations_from_medtronic_nifti"
        reverse_from_ctvolume_dir = tmp_dir / "annotations_from_medtronic_ctvolume"
        annotation_folder = ctvolume_root

        ctvolume_to_nifti(original_ctvolume_path, original_nifti_path)
        nifti_to_ctvolume(original_nifti_path, roundtrip_ctvolume_path)
        _assert_same_ctvolume(original_ctvolume_path, roundtrip_ctvolume_path)

        nifti_to_ctvolume(original_nifti_path, roundtrip_ctvolume_path)
        ctvolume_to_nifti(roundtrip_ctvolume_path, roundtrip_nifti_path)
        if _is_ial_nifti(original_nifti_path):
            _assert_same_nifti(original_nifti_path, roundtrip_nifti_path)
        else:
            _assert_different_nifti(original_nifti_path, roundtrip_nifti_path)

        # Example 1: annotation folder -> Medtronic NIfTI + CTVolume
        annotation_labelmap_path, annotation_ctvolume_path = annotation_folder_to_medtronic_outputs(
            annotation_folder,
            tmp_dir / "annotation_labelmap.nii.gz",
            tmp_dir / "annotation_labelmap_ctvolume",
        )

        # Example 2a: Medtronic NIfTI -> annotation folder
        medtronic_outputs_to_annotation_folder(annotation_labelmap_path, reverse_from_nifti_dir)

        # Example 2b: Medtronic CTVolume -> annotation folder
        medtronic_outputs_to_annotation_folder(annotation_ctvolume_path, reverse_from_ctvolume_dir)
    finally:
        shutil.rmtree(tmp_dir)
