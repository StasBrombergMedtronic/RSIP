from pathlib import Path

import pytest

from rsip.scripts.models import prepare
from rsip.scripts.models.prepare import _filter_records_by_included_datasets, _split_trainable_records
from rsip.scripts.models.train import _validate_metrics_case_ids
from rsip.src.data import AUG, CASE_ID, CENTER, CONTEXT_IMG, FINE_STRUCTURE_MASK, IMG, PLEURA_EDGE_DISTANCE_MAP, SAMPLE_LABEL_WEIGHTS, SERIES, TRUE_SEG_INDICES
from rsip.src.data.patterns import TRAIN_CONTEXT_IMG_PATTERN, TRAIN_FINE_MASK_PATTERN, TRAIN_IMG_PATTERN, TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN, TRAIN_TRUE_SEG_PATTERN
from rsip.src.data.module import SegmentationDataModule


def test_split_trainable_records_excludes_held_out_cases_by_normalized_case_id():
    records = [
        ({CASE_ID: 'CASE_001'}, ['case_001/CT.nii.gz']),
        ({CASE_ID: 'case_002'}, ['case_002/CT.nii.gz']),
    ]

    filtered_records, excluded_case_ids = _split_trainable_records(records, {'case_001'})

    assert filtered_records == [({CASE_ID: 'case_002'}, ['case_002/CT.nii.gz'])]
    assert excluded_case_ids == {'CASE_001'}


def test_filter_records_by_included_datasets_keeps_configured_root_folders():
    records = [
        ({SERIES: 'Medtronic4-21AUG2025', CASE_ID: 'case_001'}, ['case_001/CT.nii.gz']),
        ({SERIES: 'Medtronic5-02SEP2025', CASE_ID: 'case_002'}, ['case_002/CT.nii.gz']),
        ({SERIES: 'Medtronic6-12SEP2025/nested', CASE_ID: 'case_003'}, ['case_003/CT.nii.gz']),
    ]

    filtered_records, excluded_dataset_names = _filter_records_by_included_datasets(
        records,
        ('Medtronic4-21AUG2025', 'Medtronic6-12SEP2025'),
    )

    assert filtered_records == [records[0], records[2]]
    assert excluded_dataset_names == {'Medtronic5-02SEP2025'}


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


def test_segmentation_datamodule_maps_optional_patch_artifacts(monkeypatch, tmp_path: Path):
    src_patterns = (
        TRAIN_IMG_PATTERN,
        TRAIN_TRUE_SEG_PATTERN,
        TRAIN_CONTEXT_IMG_PATTERN,
        TRAIN_FINE_MASK_PATTERN,
        TRAIN_PLEURA_EDGE_DISTANCE_MAP_PATTERN,
    )
    datamodule = SegmentationDataModule(tmp_path, {}, src_patterns, train_ratio=1.0)
    monkeypatch.setattr(
        datamodule._manager,
        'discover_src_paths',
        lambda: [
            (
                {SERIES: 'train', CASE_ID: 'case_001', AUG: 'no-aug', CENTER: '0_0_0'},
                ['img.nii.gz', 'true.nii.gz', 'context.nii.gz', 'fine.nii.gz', 'edge.nii.gz'],
            )
        ],
    )

    datamodule.setup('fit')

    assert datamodule._training_samples == [
        {
            IMG: 'img.nii.gz',
            TRUE_SEG_INDICES: 'true.nii.gz',
            CONTEXT_IMG: 'context.nii.gz',
            FINE_STRUCTURE_MASK: 'fine.nii.gz',
            PLEURA_EDGE_DISTANCE_MAP: 'edge.nii.gz',
            SAMPLE_LABEL_WEIGHTS: 'case_001',
        }
    ]
