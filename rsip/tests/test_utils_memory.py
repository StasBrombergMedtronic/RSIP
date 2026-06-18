import types
import sys
import builtins
import importlib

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


def test_cupy_pool_helpers_success_and_debug_fallback(monkeypatch):
    freed = []

    class Pool:
        def __init__(self, total, used):
            self._total = total
            self._used = used

        def free_all_blocks(self):
            freed.append("free")

        def total_bytes(self):
            return self._total

        def used_bytes(self):
            return self._used

    class Device:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    fake_cupy = types.SimpleNamespace(
        cuda=types.SimpleNamespace(Device=Device),
        get_default_memory_pool=lambda: Pool(10, 20),
        get_default_pinned_memory_pool=lambda: Pool(0, 0),
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    memory_utils._clear_cupy_memory_pools(0)
    assert freed == ["free", "free"]
    assert memory_utils._read_cupy_memory_bytes(0) == 20

    class FailingDevice(Device):
        def __enter__(self):
            raise RuntimeError("boom")

    fake_cupy.cuda.Device = FailingDevice
    memory_utils._clear_cupy_memory_pools(0)
    assert memory_utils._read_cupy_memory_bytes(0) == 0


def test_torch_cuda_memory_helper_success_and_exception(monkeypatch):
    monkeypatch.setattr(memory_utils.torch.cuda, "memory_allocated", lambda index: 1)
    monkeypatch.setattr(memory_utils.torch.cuda, "memory_reserved", lambda index: 2)
    monkeypatch.setattr(memory_utils.torch.cuda, "max_memory_allocated", lambda index: 3)
    monkeypatch.setattr(memory_utils.torch.cuda, "max_memory_reserved", lambda index: 4)

    assert memory_utils._read_torch_cuda_memory_bytes(0) == (2, 4)

    monkeypatch.setattr(
        memory_utils.torch.cuda,
        "memory_allocated",
        lambda index: (_ for _ in ()).throw(RuntimeError("cuda failed")),
    )
    assert memory_utils._read_torch_cuda_memory_bytes(0) is None


def test_process_rss_helpers_cover_platform_and_error_paths(monkeypatch):
    monkeypatch.setattr(memory_utils.os, "name", "nt")
    monkeypatch.setattr(memory_utils, "_read_windows_working_set_bytes", lambda peak: 11 if peak else 7)

    assert memory_utils._read_windows_peak_working_set_bytes() == 11
    assert memory_utils._read_process_current_rss_bytes() == 7
    assert memory_utils._read_process_peak_rss_bytes() == 11

    class FakeFile:
        def __init__(self, text):
            self.text = text

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return self.text

    monkeypatch.setattr(memory_utils.os, "name", "posix")
    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: FakeFile("10 5"))
    monkeypatch.setattr(memory_utils.os, "sysconf", lambda name: 4096)
    assert memory_utils._read_process_current_rss_bytes() == 5 * 4096

    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: FakeFile("10"))
    assert memory_utils._read_process_current_rss_bytes() is None

    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: (_ for _ in ()).throw(OSError))
    assert memory_utils._read_process_current_rss_bytes() is None

    monkeypatch.setattr(memory_utils, "resource", None)
    assert memory_utils._read_process_peak_rss_bytes() is None

    monkeypatch.setattr(
        memory_utils,
        "resource",
        types.SimpleNamespace(
            RUSAGE_SELF=0,
            getrusage=lambda usage: (_ for _ in ()).throw(OSError),
        ),
    )
    assert memory_utils._read_process_peak_rss_bytes() is None


def test_memory_utils_import_and_optional_dependency_paths(monkeypatch):
    original_import = builtins.__import__
    original_resource = sys.modules.pop("resource", None)

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "resource":
            raise ImportError("forced for test")
        if name == "cupy":
            raise ImportError("forced for test")
        if name == "ctypes":
            raise ImportError("forced for test")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    sys.modules.pop("rsip.src.utils.memory_utils", None)

    reloaded = importlib.import_module("rsip.src.utils.memory_utils")

    assert reloaded.resource is None
    reloaded._clear_cupy_memory_pools(0)
    assert reloaded._read_cupy_memory_bytes(0) == 0

    monkeypatch.setattr(reloaded.os, "name", "posix")
    assert reloaded._read_windows_working_set_bytes(peak=False) is None

    monkeypatch.setattr(reloaded.os, "name", "nt")
    assert reloaded._read_windows_working_set_bytes(peak=True) is None

    monkeypatch.setattr(builtins, "__import__", original_import)
    if original_resource is not None:
        sys.modules["resource"] = original_resource
    else:
        sys.modules.pop("resource", None)
    sys.modules["rsip.src.utils.memory_utils"] = memory_utils
    importlib.reload(memory_utils)


def test_tracker_cuda_initialization_and_error_paths(monkeypatch):
    monkeypatch.setattr(memory_utils.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(memory_utils.torch.cuda, "current_device", lambda: 1)

    class FakeDevice:
        cuda = types.SimpleNamespace(all=lambda: ["gpu0", "gpu1"])

    class FakeGpuProcess:
        def __init__(self, pid, device):
            self.pid = pid
            self.device = device

    monkeypatch.setitem(
        sys.modules,
        "nvitop",
        types.SimpleNamespace(Device=FakeDevice, GpuProcess=FakeGpuProcess),
    )

    tracker = memory_utils.PredictionMemoryTracker("cuda")
    assert tracker._cuda_index == 1
    assert isinstance(tracker._gpu_process, FakeGpuProcess)

    monkeypatch.setitem(
        sys.modules,
        "nvitop",
        types.SimpleNamespace(
            Device=types.SimpleNamespace(cuda=types.SimpleNamespace(all=lambda: (_ for _ in ()).throw(RuntimeError))),
            GpuProcess=FakeGpuProcess,
        ),
    )
    failed_tracker = memory_utils.PredictionMemoryTracker("cuda:0")
    assert failed_tracker._gpu_process is None

    tracker._gpu_process = types.SimpleNamespace(
        update_gpu_status=lambda: (_ for _ in ()).throw(RuntimeError("nvml failed"))
    )
    tracker._cuda_index = 0
    monkeypatch.setattr(memory_utils, "_read_torch_cuda_memory_bytes", lambda index: None)
    assert tracker._read_gpu_process_memory_bytes() is None


def test_start_case_reset_failure_and_format_summary_peak_fallback(monkeypatch):
    tracker = memory_utils.PredictionMemoryTracker("cpu")
    tracker._cuda_index = 0

    monkeypatch.setattr(memory_utils, "_clear_cupy_memory_pools", lambda index: None)
    monkeypatch.setattr(
        memory_utils.torch.cuda,
        "reset_peak_memory_stats",
        lambda index: (_ for _ in ()).throw(RuntimeError("reset failed")),
    )
    monkeypatch.setattr(memory_utils, "_read_process_current_rss_bytes", lambda: None)
    monkeypatch.setattr(memory_utils, "_read_process_peak_rss_bytes", lambda: 2 * memory_utils._BYTES_PER_GIB)
    monkeypatch.setattr(memory_utils, "_read_torch_cuda_memory_bytes", lambda index: None)

    tracker.start_case()

    assert tracker.format_summary() == (
        "Prediction process sampled peak memory | "
        "CPU RSS=2.00GiB | "
        "GPU=n/a"
    )
