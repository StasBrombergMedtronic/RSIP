import copy
import csv
import importlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rsip.scripts.dataset_preparation import overwrite_segmentations_with_caution as caution_eval
from rsip.scripts.models.metrics import evaluate as metrics_eval


RUN_LIVE_SHEET_TESTS = os.getenv('RSIP_RUN_LIVE_SHEET_TESTS') == '1'
RUN_LOCAL_EVAL_FLOW_GOLDEN = os.getenv(
    'RSIP_RUN_LOCAL_EVAL_FLOW_GOLDEN') == '1'
REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_EVAL_CASE_ID = (
    '1.2.826.0.1.3680043.8.498.92166484693303009200722930929702048138'
)
GOLDEN_EVAL_NAS_CASE_PATH = (
    'Y:\\NAS\\Medical\\Lungs\\Medtronic\\lung_seg\\data_nii\\'
    f'Medtronic7\\{GOLDEN_EVAL_CASE_ID}'
)
GOLDEN_EVAL_CACHED_INPUT_ROOT = (
    REPO_ROOT / 'benchmark_inputs' / 'benchmark_cases' /
    'debug_min_spacing_on'
)
GOLDEN_EVAL_MODEL_CONFIG_PATH = (
    REPO_ROOT / 'rsip' / 'scripts' / 'models' / 'metrics' /
    'annotation_fixed_vessels_pleura_no_edt_weighting_v2.json'
)


def test_empty_eval_results_and_header_only_csv(tmp_path: Path):
    eval_utils_module = importlib.import_module('evo.utils.eval_utils')
    io_module = importlib.import_module('evo.utils.io')

    assert eval_utils_module.process_eval_results([]) == []

    output_path = tmp_path / 'empty_metrics.csv'
    io_module.write_table_to_txt_tsv_csv(
        [], str(output_path), {'first_metric': 'First metric', 'second_metric': 'Second metric'})

    assert output_path.read_text(encoding='ascii') == 'first_metric,second_metric\n'


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding='ascii')
    return path


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _csv_case_row(path: Path, case_id: str) -> dict[str, str]:
    _, rows = _read_csv_rows(path)
    for row in rows:
        if row.get('case_id') == case_id:
            return row
    raise AssertionError(f'Could not find case row {case_id} in {path}')


def _assert_csv_values(row: dict[str, str], expected: dict[str, str]) -> None:
    assert {key: row[key] for key in expected} == expected


def test_parse_metric_score_csv_uses_max_quality_clinical_score():
    csv_text = (
        'merged sheet header,,,\n'
        'Case,Quality Score,Clinical Score,Other\n'
        'case_a,2,5,x\n'
        'case_b,4.5,3,x\n'
        'case_bad,not-a-number,3,x\n'
    )

    scores = metrics_eval.parse_metric_score_csv(csv_text)

    assert scores[metrics_eval.normalize_case_id('case_a')] == '5'
    assert scores[metrics_eval.normalize_case_id('case_b')] == '4.5'
    assert scores[metrics_eval.normalize_case_id('case_bad')] == ''


def test_parse_metric_score_csv_supports_actual_score_sheet_headers():
    csv_text = (
        'Timestamp,CT number/name,Thecnical quality,Clincal quality,Thecnical quality - fixed,Clincal quality - fixed\n'
        'now,case_a,1,1,2,4\n'
        'now,case_raw_only,1,3,,\n'
    )

    scores = metrics_eval.parse_metric_score_csv(csv_text)

    assert scores[metrics_eval.normalize_case_id('case_a')] == '4'
    assert scores[metrics_eval.normalize_case_id('case_raw_only')] == '3'


@pytest.mark.skipif(
    not RUN_LIVE_SHEET_TESTS,
    reason='Live Google Sheet tests require RSIP_RUN_LIVE_SHEET_TESTS=1.',
)
def test_live_metric_score_sheet_download_returns_scores():
    metrics_eval.load_metric_case_scores.cache_clear()

    scores = metrics_eval.load_metric_case_scores()

    assert scores
    assert scores[
        metrics_eval.normalize_case_id(
            '1.2.826.0.1.3680043.8.498.98221174454474871559596159987752117764'
        )
    ] == '4'
    assert scores[
        metrics_eval.normalize_case_id(
            '1.2.826.0.1.3680043.8.498.88268971575398710657071737911037998061'
        )
    ] != ''


@pytest.mark.skipif(
    not RUN_LIVE_SHEET_TESTS,
    reason='Live Google Sheet tests require RSIP_RUN_LIVE_SHEET_TESTS=1.',
)
def test_live_with_caution_sheet_download_returns_case_weights():
    weights = caution_eval.load_case_weights_from_sheet()

    assert weights
    assert weights[
        caution_eval.normalize_case_id(
            '1.2.826.0.1.3680043.8.498.88268971575398710657071737911037998061'
        )
    ] == [1.0, 1.0, 1.0, 1.0, 1.0]


def test_enrich_metric_summary_csv_is_best_effort_when_score_sheet_fails(monkeypatch, tmp_path: Path):
    csv_path = tmp_path / 'all_cases_summary.csv'
    csv_path.write_text('case_id,dice\ncase_a,0.5\n', encoding='utf-8')

    def fail_load_scores(_source):
        raise RuntimeError('network is down')

    monkeypatch.setattr(metrics_eval, 'load_metric_case_scores', fail_load_scores)

    with pytest.warns(RuntimeWarning, match='Could not load metric case scores'):
        assert metrics_eval.enrich_metric_summary_csv(
            csv_path, [tmp_path / 'DatasetA' / 'case_a']) is True

    fieldnames, rows = _read_csv_rows(csv_path)
    assert fieldnames == ['case_id', 'dice', 'dataset', 'quality_clinical_score']
    assert rows[0]['dataset'] == 'DatasetA'
    assert rows[0]['quality_clinical_score'] == ''


def test_load_metric_case_scores_best_effort_warns_when_no_scores_loaded(monkeypatch):
    monkeypatch.setattr(metrics_eval, 'load_metric_case_scores', lambda _source: {})

    with pytest.warns(RuntimeWarning, match='No metric case scores were loaded'):
        assert metrics_eval.load_metric_case_scores_best_effort('sheet.csv') == {}


def test_enrich_metric_summary_csv_adds_dataset_and_score_columns(tmp_path: Path):
    csv_path = tmp_path / 'all_cases_summary.csv'
    csv_path.write_text(
        'case_id,dice\n'
        'case_a,0.5\n'
        'case_missing_score,0.7\n',
        encoding='utf-8',
    )
    case_paths = [
        tmp_path / 'DatasetA' / 'case_a',
        tmp_path / 'DatasetB' / 'case_missing_score',
    ]
    score_by_case = {metrics_eval.normalize_case_id('case_a'): '4'}

    assert metrics_eval.enrich_metric_summary_csv(
        csv_path, case_paths, score_by_case=score_by_case) is True

    fieldnames, rows = _read_csv_rows(csv_path)
    assert fieldnames == ['case_id', 'dice', 'dataset', 'quality_clinical_score']
    assert rows == [
        {
            'case_id': 'case_a',
            'dice': '0.5',
            'dataset': 'DatasetA',
            'quality_clinical_score': '4',
        },
        {
            'case_id': 'case_missing_score',
            'dice': '0.7',
            'dataset': 'DatasetB',
            'quality_clinical_score': '',
        },
    ]


def _base_config(tmp_path: Path, case_list_path: Path, *, include_additional: bool = True) -> dict:
    metric_cfgs = {}
    for metric_name in ('pleura', 'vessels', 'lesions'):
        metric_cfgs[metric_name] = _write_json(
            tmp_path / 'metric_cfgs' / f'{metric_name}.json', {'metric': metric_name})

    main_config_path = _write_json(
        tmp_path / 'model_cfgs' / 'main.json', {'model': 'main'})
    additional_config_path = _write_json(
        tmp_path / 'model_cfgs' / 'additional.json', {'model': 'additional'})

    additional_models = []
    if include_additional:
        additional_models.append(
            {
                'experiment_name': 'additional lesions model',
                'output_labels': ['lesions'],
                'checkpoint_path': str(tmp_path / 'weights' / 'additional.ckpt'),
                'project_config_path': str(additional_config_path),
            }
        )

    return {
        'data': {
            'benchmark_case_list_path': str(case_list_path),
        },
        'inference': {
            'gpu_id': 0,
            'prediction_output_dir': str(tmp_path / 'predictions'),
            'outputs_saved_in_ial_orientation': True,
            'model': {
                'experiment_name': 'main vessels model',
                'output_labels': ['pleura', 'vessels'],
                'checkpoint_path': str(tmp_path / 'weights' / 'main.ckpt'),
                'project_config_path': str(main_config_path),
                'force_recompute_predictions': False,
            },
            'additional_prediction_models': additional_models,
        },
        'metrics': {
            'pleura': {
                'enabled': True,
                'config_path': str(metric_cfgs['pleura']),
            },
            'vessels': {
                'enabled': True,
                'config_path': str(metric_cfgs['vessels']),
            },
            'lesions': {
                'enabled': True,
                'config_path': str(metric_cfgs['lesions']),
            },
        },
    }


def test_benchmark_config_rejects_duplicate_case_ids(tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text(
        '/cases/DatasetA/case_a\n'
        '/cases/DatasetB/case_a\n',
        encoding='ascii',
    )

    with pytest.raises(ValueError, match='Duplicate benchmark case ids'):
        metrics_eval.BenchmarkConfig(_base_config(tmp_path, case_list_path))


def test_benchmark_config_rejects_unsupported_output_orientation(tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config_payload = _base_config(tmp_path, case_list_path)
    config_payload['inference']['outputs_saved_in_ial_orientation'] = False

    with pytest.raises(ValueError, match='outputs_saved_in_ial_orientation=true'):
        metrics_eval.BenchmarkConfig(config_payload)


def test_benchmark_config_normalizes_windows_nas_case_paths(tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text(
        'Y:\\NAS\\Medical\\Lungs\\Study With Spaces\\case_a\n'
        '/already/posix/case_b\n'
        '# ignored comment\n'
        '\n',
        encoding='ascii',
    )
    config = metrics_eval.BenchmarkConfig(
        _base_config(tmp_path, case_list_path))

    assert config.case_paths == [
        Path('/NAS/Medical/Lungs/Study With Spaces/case_a'),
        Path('/already/posix/case_b'),
    ]
    assert config.case_ids == ['case_a', 'case_b']


def test_flow_config_defaults_and_configured_stage_skips(tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    default_config = metrics_eval.BenchmarkConfig(
        _base_config(tmp_path, case_list_path))

    default_flow = metrics_eval.resolve_flow_config(default_config)

    assert default_flow.evaluation_run_id is None
    assert default_flow.skip_prediction_generation is False
    assert default_flow.skip_annotation_aggregation is False
    assert default_flow.skip_metric_evaluation is False
    assert default_flow.run_prediction_generation is True
    assert default_flow.run_annotation_aggregation is True
    assert default_flow.run_metric_evaluation is True

    configured_payload = _base_config(tmp_path, case_list_path)
    configured_payload['flow'] = {
        'evaluation_run_id': 'manual_run',
        'skip_prediction_generation': True,
        'skip_annotation_aggregation': True,
        'skip_metric_evaluation': False,
    }

    configured_flow = metrics_eval.resolve_flow_config(
        metrics_eval.BenchmarkConfig(configured_payload))

    assert configured_flow.evaluation_run_id == 'manual_run'
    assert configured_flow.skip_prediction_generation is True
    assert configured_flow.skip_annotation_aggregation is True
    assert configured_flow.skip_metric_evaluation is False
    assert configured_flow.run_prediction_generation is False
    assert configured_flow.run_annotation_aggregation is False
    assert configured_flow.run_metric_evaluation is True


def test_parse_args_only_accepts_optional_config_file(tmp_path: Path):
    custom_config = tmp_path / 'custom_metrics_config.json'

    assert metrics_eval.parse_args([]).config == metrics_eval.CONFIG_PATH
    assert metrics_eval.parse_args(
        [str(custom_config)]).config == custom_config

    with pytest.raises(SystemExit):
        metrics_eval.parse_args(['--skip-prediction'])
    with pytest.raises(SystemExit):
        metrics_eval.parse_args(['--config', str(custom_config)])


def test_run_snapshots_persist_eval_metric_and_local_model_configs(tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config_payload = _base_config(tmp_path, case_list_path)
    config_path = _write_json(tmp_path / 'metrics_config.json', config_payload)
    config = metrics_eval.BenchmarkConfig(
        config_payload, config_path=config_path)
    run_root = tmp_path / 'predictions' / 'eval' / 'run_001'
    run_root.mkdir(parents=True)

    artifacts = metrics_eval.resolve_model_artifacts(config, run_root)
    resolved = metrics_eval.save_run_snapshots(config, run_root, artifacts)

    assert (run_root / 'configs' / 'eval_flow' /
            'metrics_config.json').is_file()
    assert (run_root / 'configs' / 'eval_flow' /
            'resolved_eval_flow.json').is_file()
    assert (run_root / 'configs' / 'models' / 'main' /
            'main_vessels_model' / 'config.json').is_file()
    assert (run_root / 'configs' / 'models' / 'additional' /
            'additional_lesions_model' / 'config.json').is_file()

    for metric_name in ('pleura', 'vessels', 'lesions'):
        assert (run_root / 'configs' / 'tests' /
                metric_name / 'metric_config.json').is_file()
        assert (run_root / 'configs' / 'tests' /
                metric_name / 'test_manifest.json').is_file()

    main_config = json.loads((run_root / 'configs' / 'models' /
                             'main' / 'main_vessels_model' / 'config.json').read_text())
    additional_config = json.loads((run_root / 'configs' / 'models' /
                                   'additional' / 'additional_lesions_model' / 'config.json').read_text())
    assert main_config == {'model': 'main'}
    assert additional_config == {'model': 'additional'}
    assert resolved['data']['case_ids'] == ['case_a']
    assert resolved['flow']['skip_prediction_generation'] is False
    assert resolved['flow']['run_prediction_generation'] is True
    assert resolved['metrics']['vessels']['copied_metric_config_path'].endswith(
        'configs/tests/vessels/metric_config.json')
    assert 'default_model_key' not in resolved['inference']['models']['main']


def test_disabled_metric_does_not_copy_or_require_config_path(tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config_payload = _base_config(tmp_path, case_list_path)
    config_payload['metrics']['pleura'] = {
        'enabled': False,
        'config_path': str(tmp_path / 'missing_pleura_metric.json'),
    }
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'disabled_metric'
    run_root.mkdir(parents=True)

    artifacts = metrics_eval.resolve_model_artifacts(config, run_root)
    resolved = metrics_eval.save_run_snapshots(config, run_root, artifacts)

    assert not (run_root / 'configs' / 'tests' / 'pleura' / 'metric_config.json').exists()
    assert resolved['metrics']['pleura']['enabled'] is False
    assert resolved['metrics']['pleura']['copied_metric_config_path'] is None


def test_downloaded_model_config_is_persisted_when_no_project_config_path(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config_payload = _base_config(
        tmp_path, case_list_path, include_additional=False)
    config_payload['inference']['model']['checkpoint_path'] = None
    config_payload['inference']['model']['project_config_path'] = None
    config_payload['inference']['model']['experiment_name'] = 'downloaded model'
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'downloaded'
    run_root.mkdir(parents=True)

    def fake_download_model(experiment_name):
        assert experiment_name == 'downloaded model'
        return tmp_path / 'downloaded.ckpt', {'downloaded': True, 'name': experiment_name}

    monkeypatch.setattr(metrics_eval, 'download_model', fake_download_model)

    artifacts = metrics_eval.resolve_model_artifacts(config, run_root)

    assert artifacts.main.checkpoint_path == tmp_path / 'downloaded.ckpt'
    copied_config = json.loads(
        (run_root / 'configs' / 'models' / 'main' / 'downloaded_model' / 'config.json').read_text())
    assert copied_config == {'downloaded': True, 'name': 'downloaded model'}


def test_default_model_enum_uses_project_config_not_downloaded_config(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    project_model_config = _write_json(
        tmp_path / 'defaults' / 'project_main.json', {'project': True})
    default_models_path = _write_json(
        tmp_path / 'defaults' / 'default_prediction_models.json',
        {
            'vessels_pleura': {
                'experiment_name': 'default vessels model',
                'output_labels': ['pleura', 'vessels'],
                'checkpoint_path': None,
                'project_config_path': project_model_config.name,
            }
        },
    )
    monkeypatch.setattr(
        metrics_eval, 'DEFAULT_PREDICTION_MODELS_PATH', default_models_path)

    config_payload = _base_config(
        tmp_path, case_list_path, include_additional=False)
    config_payload['inference']['model'] = {
        'experiment_name': 'default',
        'output_labels': ['pleura', 'vessels'],
        'force_recompute_predictions': False,
    }
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'default_model'
    run_root.mkdir(parents=True)

    def fake_download_model(experiment_name):
        assert experiment_name == 'default vessels model'
        return tmp_path / 'downloaded.ckpt', {'clearml': True}

    monkeypatch.setattr(metrics_eval, 'download_model', fake_download_model)

    artifacts = metrics_eval.resolve_model_artifacts(config, run_root)

    assert artifacts.main.experiment_name == 'default vessels model'
    assert artifacts.main.default_model_key == 'vessels_pleura'
    assert artifacts.main.checkpoint_path == tmp_path / 'downloaded.ckpt'
    copied_config = json.loads(
        (run_root / 'configs' / 'models' / 'main' / 'default_vessels_model' / 'config.json').read_text())
    assert copied_config == {'project': True}


def test_default_model_requires_project_config_before_download(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    default_models_path = _write_json(
        tmp_path / 'defaults' / 'default_prediction_models.json',
        {
            'airways': {
                'experiment_name': 'default airway model',
                'output_labels': ['airways'],
                'checkpoint_path': None,
                'project_config_path': 'missing_airway_config.json',
            }
        },
    )
    monkeypatch.setattr(
        metrics_eval, 'DEFAULT_PREDICTION_MODELS_PATH', default_models_path)

    config_payload = _base_config(
        tmp_path, case_list_path, include_additional=False)
    config_payload['inference']['model'] = {
        'experiment_name': 'default',
        'default_model_key': 'airways',
        'force_recompute_predictions': False,
    }
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'missing_default_config'
    run_root.mkdir(parents=True)

    def fail_download_model(_experiment_name):
        raise AssertionError(
            'download_model should not run before project config exists')

    monkeypatch.setattr(metrics_eval, 'download_model', fail_download_model)

    with pytest.raises(FileNotFoundError, match='missing_airway_config.json'):
        metrics_eval.resolve_model_artifacts(config, run_root)


def test_default_model_requires_output_labels_for_inference(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    default_models_path = _write_json(
        tmp_path / 'defaults' / 'default_prediction_models.json',
        {
            'vessels_pleura': {
                'experiment_name': 'default vessels model',
                'output_labels': ['pleura', 'vessels'],
                'checkpoint_path': None,
                'project_config_path': 'missing_project_config.json',
            }
        },
    )
    monkeypatch.setattr(
        metrics_eval, 'DEFAULT_PREDICTION_MODELS_PATH', default_models_path)

    config_payload = _base_config(
        tmp_path, case_list_path, include_additional=False)
    config_payload['inference']['model'] = {
        'experiment_name': 'default',
        'force_recompute_predictions': False,
    }
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'missing_output_labels'
    run_root.mkdir(parents=True)

    with pytest.raises(ValueError, match='requires output_labels'):
        metrics_eval.resolve_model_artifacts(config, run_root)


def test_default_model_unknown_output_labels_raise_clear_error(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    default_models_path = _write_json(
        tmp_path / 'defaults' / 'default_prediction_models.json',
        {
            'vessels_pleura': {
                'experiment_name': 'default vessels model',
                'output_labels': ['pleura', 'vessels'],
                'checkpoint_path': None,
                'project_config_path': 'unused.json',
            }
        },
    )
    monkeypatch.setattr(
        metrics_eval, 'DEFAULT_PREDICTION_MODELS_PATH', default_models_path)

    config_payload = _base_config(
        tmp_path, case_list_path, include_additional=False)
    config_payload['inference']['model'] = {
        'experiment_name': 'default',
        'output_labels': ['lesions'],
        'force_recompute_predictions': False,
    }
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'unknown_output_labels'
    run_root.mkdir(parents=True)

    with pytest.raises(ValueError, match='does not know output_labels'):
        metrics_eval.resolve_model_artifacts(config, run_root)


def test_default_model_inferred_key_missing_from_registry_raises_keyerror(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    default_models_path = _write_json(
        tmp_path / 'defaults' / 'default_prediction_models.json',
        {
            'airways': {
                'experiment_name': 'default airway model',
                'output_labels': ['airways'],
                'checkpoint_path': None,
                'project_config_path': 'unused.json',
            }
        },
    )
    monkeypatch.setattr(
        metrics_eval, 'DEFAULT_PREDICTION_MODELS_PATH', default_models_path)

    config_payload = _base_config(
        tmp_path, case_list_path, include_additional=False)
    config_payload['inference']['model'] = {
        'experiment_name': 'default',
        'output_labels': ['pleura', 'vessels'],
        'force_recompute_predictions': False,
    }
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'missing_inferred_key'
    run_root.mkdir(parents=True)

    with pytest.raises(KeyError, match='Default model key "vessels_pleura" was not found'):
        metrics_eval.resolve_model_artifacts(config, run_root)


def test_lesion_nrrd_path_falls_back_to_benchmark_case_dir_when_root_is_null(tmp_path: Path):
    case_dir = tmp_path / 'benchmark_cases' / 'case_a'
    params = SimpleNamespace(
        nrrd_root=None,
        nrrd_relative='lesions_overlap.seg.nrrd',
        case_path_by_id={'case_a': str(case_dir)},
    )

    assert metrics_eval._lesion_nrrd_path_for_case(params, 'case_a') == (
        case_dir / 'lesions_overlap.seg.nrrd')


def test_lesion_nrrd_path_uses_configured_root_when_present(tmp_path: Path):
    params = SimpleNamespace(
        nrrd_root=str(tmp_path / 'nrrds'),
        nrrd_relative='Lesions/lesions_overlap.seg.nrrd',
        case_path_by_id={'case_a': str(tmp_path / 'benchmark_cases' / 'case_a')},
    )

    assert metrics_eval._lesion_nrrd_path_for_case(params, 'case_a') == (
        tmp_path / 'nrrds' / 'case_a' / 'Lesions/lesions_overlap.seg.nrrd')


def test_lesion_evaluation_applies_nrrd_filter_before_processing(monkeypatch, tmp_path: Path):
    voxel_set_module = importlib.import_module('evo.common.voxel_set')
    lesion_eval_module = importlib.import_module(
        'evo.lesion_detection.benchmark.lesion_det_eval')
    lesion_result_module = importlib.import_module(
        'evo.lesion_detection.benchmark.lesion_det_eval_result')
    lesion_filter_module = importlib.import_module(
        'rsip.benchmarks.lesion_detection.benchmark.lesion_nrrd_filter')
    eval_utils_module = importlib.import_module('evo.utils.eval_utils')
    io_module = importlib.import_module('evo.utils.io')

    captured = {}

    class FakeVoxelSet:
        @staticmethod
        def get_voxel_sets_from_npy(_content, *, region_label_offset, max_label=None):
            captured.setdefault('voxel_set_calls', []).append(
                (region_label_offset, max_label))
            if max_label is None:
                return ['gt_original']
            return ['pred_original']

    class FakeLesionDetEval:
        def __init__(self, params):
            captured['params'] = params

        def process(self, case_id, gt_lesions, pred_lesions):
            captured['process'] = (case_id, gt_lesions, pred_lesions)
            return SimpleNamespace(lesion_pair_metrics=[])

    def fake_drop_filtered_lesion_pairs(
            case_id, gt_seg, gt_lesions, pred_lesions, nrrd_path, dice_threshold):
        captured['filter'] = {
            'case_id': case_id,
            'gt_seg': gt_seg,
            'gt_lesions': gt_lesions,
            'pred_lesions': pred_lesions,
            'nrrd_path': nrrd_path,
            'dice_threshold': dice_threshold,
        }
        return ['gt_filtered'], ['pred_filtered']

    monkeypatch.setattr(voxel_set_module, 'VoxelSet', FakeVoxelSet)
    monkeypatch.setattr(lesion_eval_module, 'LesionDetEval', FakeLesionDetEval)
    monkeypatch.setattr(
        lesion_eval_module, 'LesionPairMetrics', SimpleNamespace(pretty_names={}))
    monkeypatch.setattr(
        lesion_result_module, 'LesionDetEvalResult', SimpleNamespace(pretty_names={}))
    monkeypatch.setattr(
        lesion_filter_module, 'drop_filtered_lesion_pairs', fake_drop_filtered_lesion_pairs)
    monkeypatch.setattr(
        eval_utils_module, 'load_gt_pred_seg',
        lambda _paths, _case_id: (
            np.array([[[131]]], dtype='uint8'),
            np.array([[[131]]], dtype='uint8'),
        ),
    )
    monkeypatch.setattr(eval_utils_module, 'process_eval_results', lambda _results: [])
    monkeypatch.setattr(io_module, 'create_dir', lambda *args, **kwargs: None)
    monkeypatch.setattr(io_module, 'copy_file', lambda *args, **kwargs: None)
    monkeypatch.setattr(io_module, 'write_table_to_txt_tsv_csv', lambda *args, **kwargs: None)

    params = SimpleNamespace(
        gt_lesion_label_offset=3,
        pred_lesion_label_offset=3,
        pred_lesion_label_max=127,
        dice_threshold=0.42,
        filter_by_nrrd_masks=True,
        nrrd_root=str(tmp_path / 'nrrds'),
        nrrd_relative='Lesions/lesions_overlap.seg.nrrd',
    )

    results = metrics_eval.run_lesion_evaluation_with_nrrd_filter(
        params, {'case_a': {}}, str(tmp_path / 'out'), str(tmp_path / 'cfg.json'))

    assert len(results) == 1
    assert captured['filter']['case_id'] == 'case_a'
    assert captured['filter']['gt_lesions'] == ['gt_original']
    assert captured['filter']['pred_lesions'] == ['pred_original']
    assert captured['filter']['nrrd_path'] == (
        tmp_path / 'nrrds' / 'case_a' / 'Lesions/lesions_overlap.seg.nrrd')
    assert captured['filter']['dice_threshold'] == 0.42
    assert captured['process'] == ('case_a', ['gt_filtered'], ['pred_filtered'])


def test_lesion_metric_uses_filtering_runner(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config_payload = _base_config(tmp_path, case_list_path)
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'lesion_dispatch'
    run_root.mkdir(parents=True)
    artifacts = metrics_eval.resolve_model_artifacts(config, run_root)
    metrics_eval.save_run_snapshots(config, run_root, artifacts)

    captured = {}
    runner_call = {}

    def fake_setup_benchmark(args, cfg_arg_name, **kwargs):
        captured['args'] = args
        captured['cfg_arg_name'] = cfg_arg_name
        captured['kwargs'] = kwargs
        return 'lesion-result'

    def fake_run_lesion_evaluation(params, case_id_to_gt_pred_file_paths, output_dir, config_file_path):
        runner_call['case_path_by_id'] = params.case_path_by_id
        runner_call['case_id_to_gt_pred_file_paths'] = case_id_to_gt_pred_file_paths
        runner_call['output_dir'] = output_dir
        runner_call['config_file_path'] = config_file_path
        return 'inner-lesion-result'

    monkeypatch.setattr(metrics_eval, 'setup_benchmark', fake_setup_benchmark)
    monkeypatch.setattr(
        metrics_eval,
        'run_lesion_evaluation_with_nrrd_filter',
        fake_run_lesion_evaluation,
    )

    result = metrics_eval.run_metric_benchmark(
        config, metrics_eval.METRIC_REGISTRY['lesions'], run_root)

    assert result == 'lesion-result'
    assert captured['cfg_arg_name'] == 'lesion_det_eval_cfg_file_path'
    runner = captured['kwargs']['run_evaluation_fn']
    params = SimpleNamespace(nrrd_root=None)
    assert runner(params, {'case_a': {}}, 'out', 'cfg.json') == 'inner-lesion-result'
    assert not hasattr(params, 'case_path_by_id')
    assert runner_call == {
        'case_path_by_id': {'case_a': '/cases/case_a'},
        'case_id_to_gt_pred_file_paths': {'case_a': {}},
        'output_dir': 'out',
        'config_file_path': 'cfg.json',
    }


def test_run_metric_benchmark_dispatches_with_copied_config_and_single_run_root(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config_payload = _base_config(tmp_path, case_list_path)
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'run_dispatch'
    run_root.mkdir(parents=True)
    artifacts = metrics_eval.resolve_model_artifacts(config, run_root)
    metrics_eval.save_run_snapshots(config, run_root, artifacts)

    captured = {}

    def fake_load_object(import_path):
        return f'loaded:{import_path}'

    def fake_setup_benchmark(args, cfg_arg_name, **kwargs):
        captured['args'] = args
        captured['cfg_arg_name'] = cfg_arg_name
        captured['kwargs'] = kwargs
        return 'benchmark-result'

    def fake_enrich_metric_summary_csv(csv_path, case_paths, score_by_case=None, score_source=None):
        captured['enrich'] = {
            'csv_path': csv_path,
            'case_paths': case_paths,
            'score_by_case': score_by_case,
            'score_source': score_source,
        }
        return True

    monkeypatch.setattr(metrics_eval, '_load_object', fake_load_object)
    monkeypatch.setattr(metrics_eval, 'setup_benchmark', fake_setup_benchmark)
    monkeypatch.setattr(
        metrics_eval, 'enrich_metric_summary_csv', fake_enrich_metric_summary_csv)

    result = metrics_eval.run_metric_benchmark(
        config, metrics_eval.METRIC_REGISTRY['vessels'], run_root)

    assert result == 'benchmark-result'
    assert captured['cfg_arg_name'] == 'vessel_seg_eval_cfg_file_path'
    assert getattr(captured['args'], 'vessel_seg_eval_cfg_file_path') == str(
        run_root / 'configs' / 'tests' / 'vessels' / 'metric_config.json'
    )
    assert captured['args'].gt_dir == str(config.prediction_output_dir)
    assert captured['args'].pred_dir == str(config.prediction_output_dir)
    assert captured['args'].cases_ids == ['case_a']
    assert captured['args'].output_dir == str(
        run_root / 'metrics' / 'blood_vessel_segmentation')
    assert captured['kwargs']['gt_seg_filename'] == 'all_labels'
    assert captured['kwargs']['pred_seg_filename'] == 'seg'
    assert captured['kwargs']['append_timestamp'] is False
    assert captured['enrich'] == {
        'csv_path': run_root / 'metrics' / 'blood_vessel_segmentation' / 'all_cases_summary.csv',
        'case_paths': config.case_paths,
        'score_by_case': None,
        'score_source': metrics_eval.METRIC_SCORE_SHEET_SOURCE,
    }



@pytest.mark.skipif(
    not RUN_LOCAL_EVAL_FLOW_GOLDEN,
    reason='Local golden evaluate-flow test requires RSIP_RUN_LOCAL_EVAL_FLOW_GOLDEN=1.',
)
def test_golden_evaluate_flow_outputs_current_metrics_for_saved_nas_case(monkeypatch, tmp_path: Path):
    cached_case_dir = GOLDEN_EVAL_CACHED_INPUT_ROOT / GOLDEN_EVAL_CASE_ID
    required_input_paths = [
        cached_case_dir / 'seg.npy',
        cached_case_dir / 'all_labels.nii.gz',
    ]
    missing_inputs = [str(path) for path in required_input_paths if not path.is_file()]
    if missing_inputs:
        pytest.skip(
            'Local golden evaluate-flow cached inputs are missing: '
            + ', '.join(missing_inputs)
        )
    if not GOLDEN_EVAL_MODEL_CONFIG_PATH.is_file():
        pytest.skip(f'Golden model config is missing: {GOLDEN_EVAL_MODEL_CONFIG_PATH}')

    prediction_dir = tmp_path / 'predictions'
    prediction_case_dir = prediction_dir / GOLDEN_EVAL_CASE_ID
    prediction_case_dir.mkdir(parents=True)
    for source_path in required_input_paths:
        shutil.copyfile(source_path, prediction_case_dir / source_path.name)

    case_list_path = tmp_path / 'benchmark_cases.txt'
    case_list_path.write_text(GOLDEN_EVAL_NAS_CASE_PATH + '\n', encoding='ascii')
    checkpoint_path = tmp_path / 'unused_prediction_skipped.ckpt'
    checkpoint_path.write_bytes(b'prediction is skipped in this golden test')

    config_path = _write_json(
        tmp_path / 'metrics_config.json',
        {
            'data': {
                'benchmark_case_list_path': str(case_list_path),
                'force_recompute_annotation_aggregation': False,
            },
            'inference': {
                'model': {
                    'experiment_name': 'annotation_fixed_vessels_pleura_no_edt_weighting_v2',
                    'output_labels': ['pleura', 'vessels'],
                    'checkpoint_path': str(checkpoint_path),
                    'project_config_path': str(GOLDEN_EVAL_MODEL_CONFIG_PATH),
                    'force_recompute_predictions': False,
                },
                'gpu_id': 0,
                'prediction_output_dir': str(prediction_dir),
                'outputs_saved_in_ial_orientation': True,
                'additional_prediction_models': [],
            },
            'metrics': {
                'enrich_summaries': True,
                'score_sheet_source': 'offline-golden-scores.csv',
                'pleura': {
                    'enabled': True,
                    'config_path': str(
                        REPO_ROOT / 'evo' / 'pleura_detection' / 'benchmark' /
                        'pleura_det_eval_cfg.json'
                    ),
                },
                'vessels': {
                    'enabled': True,
                    'config_path': str(
                        REPO_ROOT / 'evo' / 'blood_vessel_segmentation' /
                        'benchmark' / 'blood_vessel_det_eval_cfg.json'
                    ),
                },
                'lesions': {
                    'enabled': True,
                    'config_path': str(
                        REPO_ROOT / 'evo' / 'lesion_detection' / 'benchmark' /
                        'lesion_det_eval_cfg.json'
                    ),
                },
            },
            'flow': {
                'evaluation_run_id': 'golden_evaluate_flow',
                'skip_prediction_generation': True,
                'skip_annotation_aggregation': True,
                'skip_metric_evaluation': False,
            },
        },
    )
    score_by_case = {metrics_eval.normalize_case_id(GOLDEN_EVAL_CASE_ID): '3'}
    monkeypatch.setattr(
        metrics_eval,
        'load_metric_case_scores_best_effort',
        lambda _source: score_by_case,
    )

    run = metrics_eval.run_full_flow(config_path)

    normalized_nas_case_path = metrics_eval.normalize_case_path(
        GOLDEN_EVAL_NAS_CASE_PATH)
    assert run.config.case_paths == [normalized_nas_case_path]
    assert run.resolved_manifest['data']['case_paths'] == [
        str(normalized_nas_case_path)]
    assert run.resolved_manifest['inference']['models']['main']['experiment_name'] == (
        'annotation_fixed_vessels_pleura_no_edt_weighting_v2'
    )
    copied_project_config = json.loads(
        run.model_artifacts.main.project_config_path.read_text(encoding='ascii'))
    assert copied_project_config['infer']['minimum_inference_spacing'] == 0.8

    pleura_row = _csv_case_row(
        run.run_root / 'metrics' / 'pleura_detection' / 'all_cases_summary.csv',
        GOLDEN_EVAL_CASE_ID,
    )
    _assert_csv_values(pleura_row, {
        'overall_coverage[%]': '98.53',
        'recall': '0.985',
        'precision': '0.99',
        'dice': '0.988',
        'dataset': 'Medtronic7',
        'quality_clinical_score': '3',
    })

    vessel_row = _csv_case_row(
        run.run_root / 'metrics' / 'blood_vessel_segmentation' /
        'all_cases_summary.csv',
        GOLDEN_EVAL_CASE_ID,
    )
    _assert_csv_values(vessel_row, {
        'overall_coverage[%]': '70.12',
        'recall': '0.701',
        'precision': '0.853',
        'dice': '0.77',
        'num_gt_ccs': '3.0',
        'num_pred_ccs': '2.0',
        'mean_pair_iou': '0.424',
        'dataset': 'Medtronic7',
        'quality_clinical_score': '3',
    })

    lesion_row = _csv_case_row(
        run.run_root / 'metrics' / 'lesion_detection' / 'summary' /
        'all_cases_summary.csv',
        GOLDEN_EVAL_CASE_ID,
    )
    _assert_csv_values(lesion_row, {
        'overall_coverage': '0.0',
        'num_gt': '3.0',
        'num_pred': '0.0',
        'tp': '0.0',
        'fp': '0.0',
        'fn': '3.0',
        'recall': '0.0',
        'dataset': 'Medtronic7',
        'quality_clinical_score': '3',
    })


def test_run_metric_benchmark_propagates_evo_errors(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config_payload = _base_config(tmp_path, case_list_path)
    config = metrics_eval.BenchmarkConfig(config_payload)
    run_root = tmp_path / 'predictions' / 'eval' / 'evo_error'
    run_root.mkdir(parents=True)
    artifacts = metrics_eval.resolve_model_artifacts(config, run_root)
    metrics_eval.save_run_snapshots(config, run_root, artifacts)

    def fake_load_object(import_path):
        return f'loaded:{import_path}'

    def fake_setup_benchmark(*_args, **_kwargs):
        raise RuntimeError('evo failed')

    monkeypatch.setattr(metrics_eval, '_load_object', fake_load_object)
    monkeypatch.setattr(metrics_eval, 'setup_benchmark', fake_setup_benchmark)

    with pytest.raises(RuntimeError, match='evo failed'):
        metrics_eval.run_metric_benchmark(
            config, metrics_eval.METRIC_REGISTRY['vessels'], run_root, score_by_case={})


def _resolved_model(tmp_path: Path, *, experiment_name: str = 'model-a') -> 'metrics_eval.ResolvedModel':
    return metrics_eval.ResolvedModel(
        role='main',
        experiment_name=experiment_name,
        output_labels=['pleura', 'vessels'],
        checkpoint_path=tmp_path / f'{experiment_name}.ckpt',
        project_config_path=tmp_path / f'{experiment_name}_config.json',
        project_config_source='local',
        project_config_sha256='deadbeef',
    )


def _patch_prediction_dependencies(monkeypatch, predict_calls: list, saved_nifti_paths: list):
    class FakeCTVolumeDataLoader:
        def load(self, path):
            return f'ctvolume:{path}'

    class FakeAffine:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.eye(4)

    def fake_predict(*args):
        predict_calls.append(args)
        return (
            np.zeros((2, 2, 2), dtype=np.uint8),
            np.zeros((2, 2, 2), dtype=np.float32),
        )

    def fake_convert(_ctvolume):
        return None, FakeAffine()

    def fake_save_nifti_np(_prediction_result, _affine_np, _unused, output_path):
        saved_nifti_paths.append(Path(output_path))
        Path(output_path).write_bytes(b'nifti')

    monkeypatch.setattr(
        metrics_eval, 'CTVolumeDataLoader', FakeCTVolumeDataLoader)
    monkeypatch.setattr(
        metrics_eval, '_predict_benchmark_case_with_probability', fake_predict)
    monkeypatch.setattr(
        metrics_eval, 'convert_ctvolume_to_volume_and_affine', fake_convert)
    monkeypatch.setattr(metrics_eval, 'save_nifti_np', fake_save_nifti_np)


def test_prediction_model_metadata_matches_resolved_artifacts_manifest(tmp_path: Path):
    artifacts = metrics_eval.ResolvedModelArtifacts(
        main=_resolved_model(tmp_path, experiment_name='main-model'),
        additional=[_resolved_model(
            tmp_path, experiment_name='additional-model')],
    )

    metadata = metrics_eval._prediction_model_metadata(artifacts)

    assert metadata == {
        'main': {
            'role': 'main',
            'experiment_name': 'main-model',
            'output_labels': ['pleura', 'vessels'],
            'checkpoint_path': str(tmp_path / 'main-model.ckpt'),
            'project_config_path': str(tmp_path / 'main-model_config.json'),
            'project_config_source': 'local',
            'project_config_sha256': 'deadbeef',
        },
        'additional': [{
            'role': 'main',
            'experiment_name': 'additional-model',
            'output_labels': ['pleura', 'vessels'],
            'checkpoint_path': str(tmp_path / 'additional-model.ckpt'),
            'project_config_path': str(tmp_path / 'additional-model_config.json'),
            'project_config_source': 'local',
            'project_config_sha256': 'deadbeef',
        }],
    }


def test_project_config_matches_recorded_hash(tmp_path: Path):
    config_path = tmp_path / 'config.json'
    config_path.write_text('{"a": 1}', encoding='ascii')
    recorded_hash = metrics_eval._sha256_file(config_path)

    # ClearML-sourced configs are not checked against a local file.
    assert metrics_eval.project_config_matches_recorded_hash({
        'project_config_source': 'download_model',
        'project_config_sha256': recorded_hash,
    }) is None

    # Matching local config.
    assert metrics_eval.project_config_matches_recorded_hash({
        'project_config_source': str(config_path),
        'project_config_sha256': recorded_hash,
    }) is True

    # Config content changed since the metadata was recorded.
    config_path.write_text('{"a": 2}', encoding='ascii')
    assert metrics_eval.project_config_matches_recorded_hash({
        'project_config_source': str(config_path),
        'project_config_sha256': recorded_hash,
    }) is False

    # Source file no longer exists.
    assert metrics_eval.project_config_matches_recorded_hash({
        'project_config_source': str(tmp_path / 'missing.json'),
        'project_config_sha256': recorded_hash,
    }) is False


def test_existing_prediction_matches_model_handles_missing_and_invalid_metadata(tmp_path: Path):
    current_metadata = {'main': {'experiment_name': 'model-a'}}

    assert metrics_eval._existing_prediction_matches_model(
        tmp_path / 'missing.json', current_metadata) is False

    corrupt_path = tmp_path / 'corrupt.json'
    corrupt_path.write_text('not json', encoding='ascii')
    assert metrics_eval._existing_prediction_matches_model(
        corrupt_path, current_metadata) is False

    malformed_path = tmp_path / 'malformed.json'
    _write_json(malformed_path, {'unexpected': {'experiment_name': 'model-a'}})
    assert metrics_eval._existing_prediction_matches_model(
        malformed_path, current_metadata) is False

    malformed_additional_path = tmp_path / 'malformed_additional.json'
    _write_json(malformed_additional_path, {
        'main': {'experiment_name': 'model-a'},
        'additional': 'not-a-list',
    })
    assert metrics_eval._existing_prediction_matches_model(
        malformed_additional_path, current_metadata) is False

    mismatched_path = tmp_path / 'mismatched.json'
    _write_json(mismatched_path, {'main': {'experiment_name': 'model-b'}})
    assert metrics_eval._existing_prediction_matches_model(
        mismatched_path, current_metadata) is False

    matching_path = tmp_path / 'matching.json'
    _write_json(matching_path, current_metadata)
    assert metrics_eval._existing_prediction_matches_model(
        matching_path, current_metadata) is True


def test_existing_prediction_matches_model_ignores_volatile_project_config_path(tmp_path: Path):
    # `project_config_path` points at a per-run snapshot dir that changes on every
    # invocation even when the model/config actually used is unchanged, so it must
    # not cause a cache miss on its own.
    current_metadata = {
        'main': {
            'experiment_name': 'model-a',
            'checkpoint_path': 'ckpt.pt',
            'project_config_source': 'source.json',
            'project_config_sha256': 'abc123',
            'project_config_path': '/runs/new_timestamp/configs/models/main/config.json',
        },
        'additional': [],
    }
    existing_metadata = copy.deepcopy(current_metadata)
    existing_metadata['main']['project_config_path'] = '/runs/old_timestamp/configs/models/main/config.json'

    existing_path = tmp_path / 'existing.json'
    _write_json(existing_path, existing_metadata)

    assert metrics_eval._existing_prediction_matches_model(
        existing_path, current_metadata) is True

    # A genuine config content change (different sha256) must still be detected.
    changed_metadata = copy.deepcopy(current_metadata)
    changed_metadata['main']['project_config_sha256'] = 'different'
    assert metrics_eval._existing_prediction_matches_model(
        existing_path, changed_metadata) is False


def test_predict_benchmark_cases_writes_model_metadata_alongside_outputs(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config = metrics_eval.BenchmarkConfig(
        _base_config(tmp_path, case_list_path, include_additional=False))
    artifacts = metrics_eval.ResolvedModelArtifacts(
        main=_resolved_model(tmp_path), additional=[])

    predict_calls: list = []
    saved_nifti_paths: list = []
    _patch_prediction_dependencies(monkeypatch, predict_calls, saved_nifti_paths)

    metrics_eval.predict_benchmark_cases(config, artifacts)

    assert len(predict_calls) == 1
    output_dir = config.prediction_output_dir / 'case_a'
    metadata_path = output_dir / metrics_eval.PRED_MODEL_METADATA_FILENAME
    assert metadata_path.is_file()
    assert json.loads(metadata_path.read_text()) == metrics_eval._prediction_model_metadata(artifacts)


def test_predict_benchmark_cases_skips_when_metadata_matches_current_model(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config = metrics_eval.BenchmarkConfig(
        _base_config(tmp_path, case_list_path, include_additional=False))
    artifacts = metrics_eval.ResolvedModelArtifacts(
        main=_resolved_model(tmp_path), additional=[])

    predict_calls: list = []
    saved_nifti_paths: list = []
    _patch_prediction_dependencies(monkeypatch, predict_calls, saved_nifti_paths)

    metrics_eval.predict_benchmark_cases(config, artifacts)
    metrics_eval.predict_benchmark_cases(config, artifacts)

    assert len(predict_calls) == 1


def test_predict_benchmark_cases_recomputes_when_model_metadata_differs(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config = metrics_eval.BenchmarkConfig(
        _base_config(tmp_path, case_list_path, include_additional=False))
    artifacts_a = metrics_eval.ResolvedModelArtifacts(
        main=_resolved_model(tmp_path, experiment_name='model-a'), additional=[])
    artifacts_b = metrics_eval.ResolvedModelArtifacts(
        main=_resolved_model(tmp_path, experiment_name='model-b'), additional=[])

    predict_calls: list = []
    saved_nifti_paths: list = []
    _patch_prediction_dependencies(monkeypatch, predict_calls, saved_nifti_paths)

    metrics_eval.predict_benchmark_cases(config, artifacts_a)
    metrics_eval.predict_benchmark_cases(config, artifacts_b)

    assert len(predict_calls) == 2
    output_dir = config.prediction_output_dir / 'case_a'
    metadata_path = output_dir / metrics_eval.PRED_MODEL_METADATA_FILENAME
    assert json.loads(metadata_path.read_text()) == metrics_eval._prediction_model_metadata(artifacts_b)


def test_predict_benchmark_cases_force_recompute_ignores_matching_metadata(monkeypatch, tmp_path: Path):
    case_list_path = tmp_path / 'cases.txt'
    case_list_path.write_text('/cases/case_a\n', encoding='ascii')
    config_payload = _base_config(
        tmp_path, case_list_path, include_additional=False)
    config = metrics_eval.BenchmarkConfig(config_payload)
    artifacts = metrics_eval.ResolvedModelArtifacts(
        main=_resolved_model(tmp_path), additional=[])

    predict_calls: list = []
    saved_nifti_paths: list = []
    _patch_prediction_dependencies(monkeypatch, predict_calls, saved_nifti_paths)

    metrics_eval.predict_benchmark_cases(config, artifacts)
    config.config['inference']['model']['force_recompute_predictions'] = True
    metrics_eval.predict_benchmark_cases(config, artifacts)

    assert len(predict_calls) == 2
