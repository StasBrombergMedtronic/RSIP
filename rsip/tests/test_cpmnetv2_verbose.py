import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rsip.src.modules import cpmnetv2_prediction as prediction


@pytest.mark.parametrize('verbose', [None, False, True])
def test_stage_diagnostics_only_query_memory_when_verbose(monkeypatch, caplog, verbose):
    process = SimpleNamespace(memory_info=Mock(return_value=SimpleNamespace(rss=2**20, vms=2**21)))
    psutil = SimpleNamespace(
        Process=Mock(return_value=process),
        virtual_memory=Mock(return_value=SimpleNamespace(available=2**22)),
    )
    monkeypatch.setitem(sys.modules, 'psutil', psutil)
    cuda_queries = {
        'is_available': Mock(return_value=True),
        'memory_allocated': Mock(return_value=2**23),
        'memory_reserved': Mock(return_value=2**24),
    }
    for name, query in cuda_queries.items():
        monkeypatch.setattr(prediction.torch.cuda, name, query)
    kwargs = {} if verbose is None else {'verbose': verbose}
    predictor = prediction.CPMNetV2Predictor('cuda:0', **kwargs)

    with caplog.at_level(logging.INFO):
        predictor._log_stage('test stage', tiles=3)

    queries = [psutil.Process, process.memory_info, psutil.virtual_memory, *cuda_queries.values()]
    if verbose:
        for query in queries:
            query.assert_called_once()
        assert 'CPMNetV2 stage=test stage' in caplog.text
        assert "'tiles': 3" in caplog.text
        assert "'cuda_allocated_mb': 8" in caplog.text
        assert "'process_rss_mb': 1" in caplog.text
    else:
        for query in queries:
            query.assert_not_called()
        assert not caplog.records
