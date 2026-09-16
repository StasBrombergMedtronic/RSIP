"""Identity manifest for prepared-data caches.

The cache path is derived from the data configuration, but this manifest also
prevents a manually supplied cache directory from crossing pipeline formats.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal


PipelineKind = Literal['segmentation', 'detection-based']
MANIFEST_FILENAME = 'prepared-cache.json'
_CURRENT_FORMAT_VERSION: dict[PipelineKind, int] = {
    'segmentation': 1,
    # Version 2 fixes detection ROI crop bounds.  Version 1 case caches must
    # not be mixed with newly prepared targets under the same data hash.
    'detection-based': 3,
}


def write_prepared_cache_manifest(directory: str | Path, pipeline_kind: PipelineKind) -> None:
    path = Path(directory) / MANIFEST_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wt') as fp:
        json.dump({
            'pipeline_kind': pipeline_kind,
            'format_version': _CURRENT_FORMAT_VERSION[pipeline_kind],
        }, fp, indent=2)


def require_prepared_cache_kind(
    directory: str | Path,
    expected: PipelineKind,
    *,
    allow_legacy_segmentation: bool = False,
) -> None:
    """Reject caches prepared for another pipeline before datasets are discovered."""
    path = Path(directory) / MANIFEST_FILENAME
    if not path.is_file():
        if allow_legacy_segmentation and expected == 'segmentation':
            logging.warning(
                'Prepared cache %s has no %s; treating it as a legacy segmentation cache. '
                'Run prepare to add an explicit pipeline_kind manifest.', path.parent, MANIFEST_FILENAME)
            return
        raise FileNotFoundError(
            f'Prepared cache {path.parent} has no {MANIFEST_FILENAME}. '
            f'Run prepare with the {expected!r} pipeline before training.')

    with path.open('rt') as fp:
        manifest = json.load(fp)
    kind = manifest.get('pipeline_kind')
    if kind not in {'segmentation', 'detection-based'}:
        raise ValueError(f'Prepared cache manifest {path} has invalid pipeline_kind {kind!r}.')
    if kind != expected:
        raise ValueError(
            f'Prepared cache {path.parent} is {kind!r}, but this data module requires {expected!r}. '
            'Use the matching config/cache or run prepare again.')
    expected_version = _CURRENT_FORMAT_VERSION[expected]
    if manifest.get('format_version') != expected_version:
        raise ValueError(
            f'Prepared cache {path.parent} has format version {manifest.get("format_version")!r}; '
            f'{expected!r} requires version {expected_version}. Run prepare again.')
