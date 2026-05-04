import types

from rsip.src.utils import memory_utils


def test_start_case_clears_cupy_cache_and_tracks_case_scoped_cpu_peak(monkeypatch):
    tracker = memory_utils.PredictionMemoryTracker('cpu')
    tracker._cuda_index = 0
    tracker._gpu_process = types.SimpleNamespace(update_gpu_status=lambda: 2 * memory_utils._BYTES_PER_GIB)

    cleared_indices = []
    reset_indices = []
    cpu_samples = iter([1 * memory_utils._BYTES_PER_GIB, 3 * memory_utils._BYTES_PER_GIB])

    monkeypatch.setattr(memory_utils, '_clear_cupy_memory_pools', lambda index: cleared_indices.append(index))
    monkeypatch.setattr(memory_utils.torch.cuda, 'reset_peak_memory_stats', lambda index: reset_indices.append(index))
    monkeypatch.setattr(memory_utils, '_read_process_current_rss_bytes', lambda: next(cpu_samples))

    tracker.start_case()
    tracker.note_gpu_process_memory()

    assert cleared_indices == [0]
    assert reset_indices == [0]
    assert tracker._cpu_peak_bytes == 3 * memory_utils._BYTES_PER_GIB
    assert tracker._gpu_peak_bytes == 2 * memory_utils._BYTES_PER_GIB


def test_format_summary_prefers_sampled_cpu_peak_over_process_lifetime_peak(monkeypatch):
    tracker = memory_utils.PredictionMemoryTracker('cpu')
    cpu_samples = iter([2 * memory_utils._BYTES_PER_GIB, 1 * memory_utils._BYTES_PER_GIB])

    monkeypatch.setattr(memory_utils, '_read_process_current_rss_bytes', lambda: next(cpu_samples))
    monkeypatch.setattr(
        memory_utils,
        '_read_process_peak_rss_bytes',
        lambda: (_ for _ in ()).throw(AssertionError('process peak fallback should not be used')),
    )

    tracker.start_case()

    assert tracker.format_summary() == (
        'Prediction process sampled peak memory | '
        'CPU RSS=2.00GiB | '
        'GPU=n/a'
    )


def test_gpu_tracker_prefers_nvml_reading_over_local_fallback(monkeypatch):
    tracker = memory_utils.PredictionMemoryTracker('cpu')
    tracker._cuda_index = 0
    tracker._gpu_process = types.SimpleNamespace(update_gpu_status=lambda: 123)

    monkeypatch.setattr(memory_utils, '_read_torch_cuda_memory_bytes', lambda _index: (2, 4))
    monkeypatch.setattr(memory_utils, '_read_cupy_memory_bytes', lambda _index: 8)

    assert tracker._read_gpu_process_memory_bytes() == 123


def test_gpu_tracker_falls_back_to_torch_peak_without_cupy(monkeypatch):
    tracker = memory_utils.PredictionMemoryTracker('cpu')
    tracker._cuda_index = 0
    tracker._gpu_process = types.SimpleNamespace(update_gpu_status=lambda: 'N/A')

    monkeypatch.setattr(
        memory_utils,
        '_read_torch_cuda_memory_bytes',
        lambda _index: (2 * memory_utils._BYTES_PER_GIB, 4 * memory_utils._BYTES_PER_GIB),
    )
    monkeypatch.setattr(memory_utils, '_read_cupy_memory_bytes', lambda _index: 0)

    assert tracker._read_gpu_process_memory_bytes() == 4 * memory_utils._BYTES_PER_GIB


def test_gpu_tracker_adds_cupy_footprint_when_it_exceeds_torch_peak(monkeypatch):
    tracker = memory_utils.PredictionMemoryTracker('cpu')
    tracker._cuda_index = 0
    tracker._gpu_process = types.SimpleNamespace(update_gpu_status=lambda: 'N/A')

    monkeypatch.setattr(
        memory_utils,
        '_read_torch_cuda_memory_bytes',
        lambda _index: (2 * memory_utils._BYTES_PER_GIB, 4 * memory_utils._BYTES_PER_GIB),
    )
    monkeypatch.setattr(memory_utils, '_read_cupy_memory_bytes', lambda _index: 3 * memory_utils._BYTES_PER_GIB)

    assert tracker._read_gpu_process_memory_bytes() == 5 * memory_utils._BYTES_PER_GIB