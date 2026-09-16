"""Opt-in, on-disk benchmark for the two training input paths.

Run this against two caches prepared from the same scans::

    RSIP_RUN_TRAINING_IO_BENCHMARK=1 \\
    RSIP_IO_BENCH_CPM_ROOT=/path/to/prepared \\
    RSIP_IO_BENCH_NIFTI_ROOT=/path/to/prepared \\
    pytest -q -s rsip/tests/test_training_input_io_benchmark.py

``*_ROOT`` values are the directories passed to ``prepare.py`` (not their
configuration-hash subdirectories).  Set ``RSIP_IO_BENCH_NIFTI_CONFIG`` when
the legacy NIfTI cache was prepared with a config other than ``main.json``.
For historical caches whose exact config no longer exists, use
``RSIP_IO_BENCH_CPM_CACHE`` and/or ``RSIP_IO_BENCH_NIFTI_CACHE`` to point at
the hash subdirectory directly.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import pytest
from torch.utils.data import DataLoader

from rsip.src.config import Config
from rsip.src.data.cpmnetv2_module import CPMCaseCropDataset, _single_case_collate
from rsip.src.data.instance_sampling import RandomInstanceCropSampler
from rsip.src.data.keys import DETECTION_BOXES, IMG, TRUE_SEG_INDICES
from rsip.src.data.patterns import (
    CPM_TRAIN_BOXES_PATTERN,
    CPM_TRAIN_IMG_PATTERN,
    CPM_TRAIN_TRUE_SEG_PATTERN,
    CASE_ID,
    SERIES,
    TRAIN_IMG_PATTERN,
    TRAIN_TRUE_SEG_PATTERN,
)
from rsip.src.utils.data_manager import DataManager
from rsip.src.utils.io import read_scans
from rsip.src.utils.pytorch import MapDataset


_REPOSITORY_ROOT = Path(__file__).parents[2]
_BATCHES = int(os.environ.get('RSIP_IO_BENCH_BATCHES', '50'))
_ROUNDS = int(os.environ.get('RSIP_IO_BENCH_ROUNDS', '3'))


def _records(root: Path, patterns: tuple[str, ...], cfg: Config, cache: str | None):
    """Discover cache records, optionally bypassing the config-hash lookup."""
    if cache:
        return DataManager().add_src(cache, patterns).discover_src_paths()
    return DataManager().add_src(root, patterns, cfg.data.model_dump()).discover_src_paths()


def _next_batches(make_loader, batches: int) -> tuple[float, tuple[int, ...]]:
    """Time real loader retrievals, restarting only after a complete epoch."""
    started = perf_counter()
    loader = make_loader()
    iterator = iter(loader)
    image_shape = None
    for _ in range(batches):
        try:
            batch = next(iterator)
        except StopIteration:
            # Do not use itertools.cycle: it caches already-read batches and
            # would cease measuring file input after the first epoch.
            loader = make_loader()
            iterator = iter(loader)
            batch = next(iterator)
        image_shape = tuple(batch[IMG].shape)
    assert image_shape is not None
    return perf_counter() - started, image_shape


@pytest.mark.skipif(
    os.environ.get('RSIP_RUN_TRAINING_IO_BENCHMARK') != '1',
    reason='Set RSIP_RUN_TRAINING_IO_BENCHMARK=1 and cache roots to run this on-disk benchmark.',
)
def test_training_input_io_cpm_npy_vs_legacy_nifti():
    """Load 50 equal-sized training batches through each implementation.

    The benchmark deliberately uses one crop per CPM case and a legacy batch
    size of one, disables CPM augmentation, and forces the same worker count
    for both methods.  This measures input decoding/loading plus CPM's online
    crop creation, rather than GPU work or model execution.
    """
    cpm_root = os.environ.get('RSIP_IO_BENCH_CPM_ROOT')
    nifti_root = os.environ.get('RSIP_IO_BENCH_NIFTI_ROOT')
    cpm_cache = os.environ.get('RSIP_IO_BENCH_CPM_CACHE')
    nifti_cache = os.environ.get('RSIP_IO_BENCH_NIFTI_CACHE')
    if not (cpm_root or cpm_cache) or not (nifti_root or nifti_cache):
        pytest.skip('Set both cache roots, or both direct cache directories.')

    cpm_config_path = Path(os.environ.get(
        'RSIP_IO_BENCH_CPM_CONFIG', _REPOSITORY_ROOT / 'rsip/config/main.json'))
    nifti_config_path = Path(os.environ.get('RSIP_IO_BENCH_NIFTI_CONFIG', cpm_config_path))
    cpm_cfg, nifti_cfg = Config.from_path(cpm_config_path), Config.from_path(nifti_config_path)
    workers = int(os.environ.get('RSIP_IO_BENCH_WORKERS', '0'))
    if workers < 0:
        raise ValueError('RSIP_IO_BENCH_WORKERS must be non-negative.')

    cpm_records = _records(
        Path(cpm_root or cpm_cache),
        (CPM_TRAIN_IMG_PATTERN, CPM_TRAIN_TRUE_SEG_PATTERN, CPM_TRAIN_BOXES_PATTERN),
        cpm_cfg,
        cpm_cache,
    )
    nifti_records = _records(
        Path(nifti_root or nifti_cache), (TRAIN_IMG_PATTERN, TRAIN_TRUE_SEG_PATTERN), nifti_cfg, nifti_cache)
    cpm_case_keys = {(attrs[SERIES], attrs[CASE_ID]) for attrs, _ in cpm_records}
    nifti_case_keys = {(attrs[SERIES], attrs[CASE_ID]) for attrs, _ in nifti_records}
    shared_case_keys = cpm_case_keys & nifti_case_keys
    if not shared_case_keys:
        pytest.fail(
            'The caches have no cases in common.  Prepare both from the same scans before comparing them; '
            f'CPM cases={len(cpm_case_keys)}, NIfTI cases={len(nifti_case_keys)}.'
        )
    cpm_records = [
        record for record in cpm_records if (record[0][SERIES], record[0][CASE_ID]) in shared_case_keys
    ]
    nifti_records = [
        record for record in nifti_records if (record[0][SERIES], record[0][CASE_ID]) in shared_case_keys
    ]

    sampling = cpm_cfg.train.instance_sampling
    if sampling is None or cpm_cfg.data.preprocessor is None:
        pytest.fail('The CPM config must define instance_sampling and a preprocessor.')
    sampler_kwargs = dict(sampling[2])
    sampler_kwargs['samples_per_case'] = 1
    sampler = RandomInstanceCropSampler(**sampler_kwargs)
    cpm_patch_size = tuple(int(value) for value in os.environ.get(
        'RSIP_IO_BENCH_CPM_PATCH_SIZE', ','.join(map(str, cpm_cfg.data.patch_size))).split(','))
    if len(cpm_patch_size) != 3:
        raise ValueError('RSIP_IO_BENCH_CPM_PATCH_SIZE must be three comma-separated integers.')
    cpm_samples = [
        dict(zip((IMG, TRUE_SEG_INDICES, DETECTION_BOXES), filenames))
        for _, filenames in cpm_records
    ]
    nifti_samples = [dict(zip((IMG, TRUE_SEG_INDICES), filenames)) for _, filenames in nifti_records]

    def cpm_loader():
        dataset = CPMCaseCropDataset(
            cpm_samples, cpm_patch_size, sampler,
            cpm_cfg.data.preprocessor[1].pad_value, training=False,
        )
        return DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=_single_case_collate,
                          num_workers=workers, persistent_workers=False)

    def nifti_loader():
        dataset = MapDataset(nifti_samples, transform=partial(read_scans, affine_key='affine'))
        return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers,
                          persistent_workers=False)

    # Alternating the first method prevents one implementation from always
    # benefiting from the operating system's file cache in every round.
    timings = {'CPM .npy + online crop': [], 'legacy .nii.gz patches': []}
    shapes = {}
    loaders = {'CPM .npy + online crop': cpm_loader, 'legacy .nii.gz patches': nifti_loader}
    names = tuple(loaders)
    for round_index in range(_ROUNDS):
        order = names if round_index % 2 == 0 else names[::-1]
        for name in order:
            elapsed, shapes[name] = _next_batches(loaders[name], _BATCHES)
            timings[name].append(elapsed)

    if shapes[names[0]] != shapes[names[1]]:
        pytest.fail(
            'The methods produced different image batch shapes: '
            f'CPM={shapes[names[0]]}, NIfTI={shapes[names[1]]}. '
            'Use caches with the same patch_size before comparing timings.'
        )

    cpm_median, nifti_median = (median(timings[name]) for name in names)
    faster = names[0] if cpm_median < nifti_median else names[1]
    ratio = max(cpm_median, nifti_median) / min(cpm_median, nifti_median)
    print(
        f'\nTraining input I/O benchmark: {_BATCHES} batches × {_ROUNDS} rounds, '
        f'{len(shared_case_keys)} shared cases, batch shape={shapes[names[0]]}, workers={workers}\n'
        f'  {names[0]}: {cpm_median:.3f}s median ({_BATCHES / cpm_median:.2f} batches/s); '
        f'rounds={[round(value, 3) for value in timings[names[0]]]}\n'
        f'  {names[1]}: {nifti_median:.3f}s median ({_BATCHES / nifti_median:.2f} batches/s); '
        f'rounds={[round(value, 3) for value in timings[names[1]]]}\n'
        f'  Faster median: {faster} ({ratio:.2f}×)'
    )
