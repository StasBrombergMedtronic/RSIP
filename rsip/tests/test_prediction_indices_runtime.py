"""CUDA runtime regression test for full-volume prediction-index reduction."""

import logging
import time

import pytest
import torch

from rsip.src.models.prediction import _channel_prediction_weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_full_volume_prediction_indices_run_on_gpu(caplog):
    """Measure the actual GPU cost of weighted argmax on a clinical CT size.

    This intentionally has no brittle speed threshold; it verifies the device
    and records CUDA-event timing, which is not distorted by asynchronous CPU
    kernel launches.
    """
    shape = (3, 512, 512, 170)
    probabilities = torch.rand(shape, device='cuda:0', dtype=torch.float32)
    probabilities /= probabilities.sum(dim=0, keepdim=True)
    weights = _channel_prediction_weights(probabilities, (0.5, 1.0, 1.0))
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    indices = torch.argmax(probabilities * weights, dim=0, keepdim=True).to(torch.uint8)
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)

    assert indices.device.type == 'cuda'
    assert indices.shape == (1, 512, 512, 170)
    with caplog.at_level(logging.INFO):
        logging.info('GPU weighted-argmax runtime for %s: %.2fms', shape, elapsed_ms)
    # Keep the allocation alive until after timing, then explicitly release it.
    del indices, probabilities, weights
    torch.cuda.empty_cache()
