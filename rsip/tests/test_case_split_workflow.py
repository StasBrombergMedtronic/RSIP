from pathlib import Path

import pytest

from rsip.scripts.models import prepare
from rsip.scripts.models.prepare import _split_trainable_records
from rsip.scripts.models.train import _validate_metrics_case_ids
from rsip.src.data import AUG, CASE_ID, CENTER
from rsip.src.data.module import SegmentationDataModule


def test_split_trainable_records_excludes_held_out_cases_by_normalized_case_id():
    records = [
        ({CASE_ID: 'CASE_001'}, ['case_001/CT.nii.gz']),
        ({CASE_ID: 'case_002'}, ['case_002/CT.nii.gz']),
    ]

    filtered_records, excluded_case_ids = _split_trainable_records(records, {'case_001'})

    assert filtered_records == [({CASE_ID: 'case_002'}, ['case_002/CT.nii.gz'])]
    assert excluded_case_ids == {'CASE_001'}


def test_validate_metrics_case_ids_requires_clearml_cases_to_be_held_out():
    with pytest.raises(ValueError, match='test_cases_for_clearml.txt'):
        _validate_metrics_case_ids({'case_001'}, {'case_002'})


def test_segmentation_datamodule_rejects_forbidden_cases_after_normalization(monkeypatch, tmp_path: Path):
    datamodule = SegmentationDataModule(tmp_path,
                                        {},
                                        ('{case_id}/ct_patch.nii.gz',),
                                        train_ratio=0.9,
                                        forbidden_case_ids={'case_001'})
    monkeypatch.setattr(datamodule._manager,
                        'discover_src_paths',
                        lambda: [({CASE_ID: 'CASE_001'}, ['case_001/ct_patch.nii.gz'])])

    with pytest.raises(ValueError, match='CASE_001'):
        datamodule.setup('fit')