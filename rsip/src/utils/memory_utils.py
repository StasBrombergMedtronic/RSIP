"""Utilities for lightweight prediction memory reporting.

This module centralizes the memory summary helpers used by prediction code so
pipeline modules can keep their control flow focused on prediction logic.
"""

from typing import Optional
import logging
import os

try:
    import resource
except ImportError:
    resource = None

import torch


_BYTES_PER_GIB = 1024 ** 3


def _clear_cupy_memory_pools(cuda_index: int) -> None:
    """Release cached CuPy pool blocks for one CUDA device."""
    try:
        import cupy as cp
    except ImportError:
        return

    try:
        with cp.cuda.Device(cuda_index):
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception as exc:
        logging.debug('Unable to clear CuPy memory pools: %s', exc)


def clear_cupy_memory_pools(cuda_index: int) -> None:
    """Release cached CuPy allocations for ``cuda_index`` when available."""
    _clear_cupy_memory_pools(cuda_index)


def _read_cupy_memory_bytes(cuda_index: int) -> int:
    """Return the CuPy device-pool footprint in bytes for one CUDA device."""
    try:
        import cupy as cp
    except ImportError:
        return 0

    try:
        with cp.cuda.Device(cuda_index):
            memory_pool = cp.get_default_memory_pool()
            return max(int(memory_pool.total_bytes()), int(memory_pool.used_bytes()))
    except Exception as exc:
        logging.debug('Unable to read CuPy GPU memory stats: %s', exc)
        return 0


def _read_torch_cuda_memory_bytes(cuda_index: int) -> Optional[tuple[int, int]]:
    """Return current and peak PyTorch CUDA memory in bytes for one device."""
    try:
        current_bytes = max(
            int(torch.cuda.memory_allocated(cuda_index)),
            int(torch.cuda.memory_reserved(cuda_index)),
        )
        peak_bytes = max(
            int(torch.cuda.max_memory_allocated(cuda_index)),
            int(torch.cuda.max_memory_reserved(cuda_index)),
        )
        return current_bytes, peak_bytes
    except Exception as exc:
        logging.debug('Unable to read PyTorch CUDA memory stats: %s', exc)
        return None


def _read_windows_working_set_bytes(*, peak: bool) -> Optional[int]:
    """Return the Windows current or peak working set size in bytes."""
    if os.name != 'nt':
        return None

    try:
        import ctypes
        from ctypes import wintypes

        size_t = ctypes.c_size_t

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ('cb', wintypes.DWORD),
                ('PageFaultCount', wintypes.DWORD),
                ('PeakWorkingSetSize', size_t),
                ('WorkingSetSize', size_t),
                ('QuotaPeakPagedPoolUsage', size_t),
                ('QuotaPagedPoolUsage', size_t),
                ('QuotaPeakNonPagedPoolUsage', size_t),
                ('QuotaNonPagedPoolUsage', size_t),
                ('PagefileUsage', size_t),
                ('PeakPagefileUsage', size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)

        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        process_handle = get_current_process()

        get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        get_process_memory_info.restype = wintypes.BOOL

        if not get_process_memory_info(process_handle, ctypes.byref(counters), counters.cb):
            return None

        working_set_size = counters.PeakWorkingSetSize if peak else counters.WorkingSetSize
        return int(working_set_size)
    except Exception as exc:
        logging.debug('Unable to read Windows process memory: %s', exc)
        return None


def _read_windows_peak_working_set_bytes() -> Optional[int]:
    """Return the Windows process peak working set size in bytes."""
    return _read_windows_working_set_bytes(peak=True)


def _read_process_current_rss_bytes() -> Optional[int]:
    """Return the current resident set size in bytes for this process."""
    if os.name == 'nt':
        return _read_windows_working_set_bytes(peak=False)

    try:
        with open('/proc/self/statm', 'r', encoding='ascii') as statm_file:
            statm_fields = statm_file.read().split()

        if len(statm_fields) < 2:
            return None

        page_size = int(os.sysconf('SC_PAGE_SIZE'))
        return int(statm_fields[1]) * page_size
    except (AttributeError, OSError, ValueError):
        return None


def _bytes_to_gib_str(value: Optional[int]) -> str:
    """Format a byte count as a human-readable GiB string."""
    if value is None:
        return 'n/a'

    return f'{value / _BYTES_PER_GIB:.2f}GiB'


def _read_process_peak_rss_bytes() -> Optional[int]:
    """Return the process peak resident set size in bytes.

    On Windows this is reported from the peak working set. On Linux,
    ``resource.getrusage(...).ru_maxrss`` is reported in KiB, so the returned
    value is scaled to bytes for consistent formatting.
    """
    if os.name == 'nt':
        return _read_windows_peak_working_set_bytes()

    if resource is None:
        return None

    try:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except (AttributeError, OSError, ValueError):
        return None


class PredictionMemoryTracker:
    """Track lightweight CPU and GPU peak memory for one prediction case.

    CPU usage is sampled from current process RSS when the platform exposes it.
    GPU usage is sampled from NVML as the current memory used by this process
    on the target CUDA device when the driver exposes per-process accounting.
    On platforms such as Windows WDDM where NVML returns ``N/A`` for process
    memory, the tracker falls back to PyTorch allocator statistics for the
    selected CUDA device and adds CuPy device-pool usage when relevant. The
    tracker keeps the largest sampled value during the prediction pipeline.

    Notes:
        NVML process accounting requires the Python process PID to match the
        driver-visible PID. In containerized setups this typically means using
        the host PID namespace, for example ``--pid host``.
    """

    def __init__(self, device: str) -> None:
        """Initialize a tracker for the requested execution device.

        Args:
            device: CUDA device string such as ``cuda:0``.
        """
        self._cpu_peak_bytes: Optional[int] = None
        self._cuda_index: Optional[int] = None
        self._gpu_process = None
        self._gpu_peak_bytes: Optional[int] = None

        if torch.cuda.is_available() and device.startswith('cuda'):
            try:
                from nvitop import Device, GpuProcess

                torch_device = torch.device(device)
                cuda_index = torch_device.index
                if cuda_index is None:
                    cuda_index = torch.cuda.current_device()

                self._cuda_index = int(cuda_index)

                cuda_devices = Device.cuda.all()
                if 0 <= cuda_index < len(cuda_devices):
                    self._gpu_process = GpuProcess(os.getpid(), cuda_devices[cuda_index])
            except Exception as exc:
                logging.debug('Unable to initialize NVML GPU memory tracker: %s', exc)

    def start_case(self) -> None:
        """Reset per-case sampled CPU and GPU peaks before prediction work begins.

        When CUDA is active, this also resets PyTorch peak-memory statistics so
        the fallback path reflects the current prediction case rather than prior
        work in the same process.
        """
        self._cpu_peak_bytes = None
        self._gpu_peak_bytes = None
        if self._cuda_index is not None:
            _clear_cupy_memory_pools(self._cuda_index)
            try:
                torch.cuda.reset_peak_memory_stats(self._cuda_index)
            except Exception as exc:
                logging.debug('Unable to reset CUDA peak memory stats: %s', exc)
        self.note_gpu_process_memory()

    def note_gpu_process_memory(self) -> None:
        """Sample current CPU and GPU memory for this process.

        NVML is preferred when it returns a concrete per-process value. When
        NVML process accounting is unavailable, the tracker estimates current
        usage from PyTorch allocator statistics plus CuPy pool usage for the
        selected device. The tracker stores the largest sampled value, which
        keeps the runtime overhead low while still capturing memory at major
        pipeline phases.
        """
        current_cpu_bytes = _read_process_current_rss_bytes()
        if current_cpu_bytes is not None:
            self._cpu_peak_bytes = max(self._cpu_peak_bytes or 0, current_cpu_bytes)

        current_bytes = self._read_gpu_process_memory_bytes()
        if current_bytes is not None:
            self._gpu_peak_bytes = max(self._gpu_peak_bytes or 0, current_bytes)

    def _read_gpu_process_memory_bytes(self) -> Optional[int]:
        """Return the current GPU memory used by this process in bytes.

        Returns:
            The NVML-reported current GPU memory for this process when
            available. Otherwise, an estimate derived from local PyTorch and
            CuPy allocators for the selected CUDA device. Returns ``None`` only
            when neither path can provide a value.
        """
        if self._gpu_process is not None:
            try:
                current_bytes = self._gpu_process.update_gpu_status()
                if isinstance(current_bytes, int):
                    return int(current_bytes)
            except Exception as exc:
                logging.debug('Unable to read NVML GPU process memory: %s', exc)

        if self._cuda_index is None:
            return None

        torch_memory = _read_torch_cuda_memory_bytes(self._cuda_index)
        if torch_memory is None:
            return None

        torch_current_bytes, torch_peak_bytes = torch_memory
        cupy_bytes = _read_cupy_memory_bytes(self._cuda_index)
        return max(torch_peak_bytes, torch_current_bytes + cupy_bytes)

    def format_summary(self) -> str:
        """Return a concise sampled peak-memory summary for prediction logs.

        The GPU field reflects either NVML per-process accounting or the local
        allocator fallback, depending on what the current platform exposes.
        """
        self.note_gpu_process_memory()
        cpu_peak_bytes = self._cpu_peak_bytes
        if cpu_peak_bytes is None:
            cpu_peak_bytes = _read_process_peak_rss_bytes()

        return (
            'Prediction process sampled peak memory | '
            f'CPU RSS={_bytes_to_gib_str(cpu_peak_bytes)} | '
            f'GPU={_bytes_to_gib_str(self._gpu_peak_bytes)}'
        )
