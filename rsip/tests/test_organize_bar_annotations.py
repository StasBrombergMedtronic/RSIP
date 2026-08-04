from pathlib import Path

import nibabel as nib
import numpy as np
import nrrd

from rsip.scripts.var_study.organzie_bar_annotations import organize_dataset


def test_organize_dataset_labels_non_nodule_components_and_preserves_structure(tmp_path: Path):
    case_dir = tmp_path / "group_a" / "case_01"
    case_dir.mkdir(parents=True)
    lesion_mask = np.zeros((5, 5, 5), dtype=np.uint8)
    lesion_mask[0, 0, 0] = 1
    lesion_mask[3, 3, 3] = 1
    affine = np.eye(4)
    nib.save(nib.Nifti1Image(lesion_mask, affine), case_dir / "lesions_overlap.nii.gz")

    nrrd_data = np.zeros((5, 5, 5), dtype=np.uint8)
    nrrd_data[0, 0, 0] = 1
    nrrd_data[3, 3, 3] = 2
    nrrd.write(
        str(case_dir / "lesions_overlap.seg.nrrd"),
        nrrd_data,
        header={
            "space": "right-anterior-superior",
            "space directions": np.eye(3),
            "space origin": (0.0, 0.0, 0.0),
            "Segment0_Name": "nodule",
            "Segment0_LabelValue": 1,
            "Segment1_Name": "Not A Nodule (filtered)",
            "Segment1_LabelValue": 2,
        },
    )

    results = organize_dataset(tmp_path)

    output_path = tmp_path / "bar_organized" / "group_a" / "case_01" / "lesions_overlap.nii.gz"
    assert results[0].output_path == output_path
    assert results[0].component_count == 2
    assert results[0].non_nodule_component_count == 1
    output = np.asanyarray(nib.load(output_path).dataobj)
    assert output[0, 0, 0] == 1
    assert output[3, 3, 3] == 2
