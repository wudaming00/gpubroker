"""Background GPU telemetry reader built on `pynvml`.

Runs a thread that periodically samples all local NVIDIA GPUs and exposes a
snapshot (`.snapshot()`) to the scheduler. This keeps reservation decisions
fast and decoupled from NVML I/O.

If NVML initialization fails (no GPUs, driver mismatch, non-NVIDIA host), the
monitor falls back to a single synthetic GPU described by `synthetic_total_gb`
so the daemon remains usable in dev environments.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False

log = logging.getLogger(__name__)


@dataclass
class GpuSample:
    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float
    used_vram_gb: float
    temperature_c: int | None
    utilization_pct: int | None


class GpuMonitor:
    def __init__(
        self,
        poll_interval_s: float = 2.0,
        synthetic_total_gb: float = 8.0,
    ):
        self._poll_interval_s = poll_interval_s
        self._synthetic_total_gb = synthetic_total_gb
        self._lock = threading.Lock()
        self._samples: list[GpuSample] = []
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._nvml_inited = False
        self._synthetic = False

    def start(self) -> None:
        self._init_nvml()
        self._thread = threading.Thread(target=self._run, name="gpumonitor", daemon=True)
        self._thread.start()
        # Take an immediate sample so `.snapshot()` isn't empty on first call.
        self._sample_once()
        log.info("GpuMonitor started (synthetic=%s, gpus=%d)", self._synthetic, len(self._samples))

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._nvml_inited and HAS_NVML:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def snapshot(self) -> list[GpuSample]:
        with self._lock:
            return list(self._samples)

    # ---- internal
    def _init_nvml(self) -> None:
        if not HAS_NVML:
            log.warning("pynvml not available; running in synthetic GPU mode.")
            self._synthetic = True
            return
        try:
            pynvml.nvmlInit()
            self._nvml_inited = True
        except Exception as e:
            log.warning("NVML init failed (%s); running in synthetic GPU mode.", e)
            self._synthetic = True

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self._poll_interval_s)

    def _sample_once(self) -> None:
        try:
            samples = self._read_real() if not self._synthetic else self._read_synthetic()
        except Exception as e:
            log.exception("gpu sampling failed: %s", e)
            return
        with self._lock:
            self._samples = samples

    def _read_real(self) -> list[GpuSample]:
        out: list[GpuSample] = []
        count = pynvml.nvmlDeviceGetCount()
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            try:
                temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:
                temp = None
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
            except Exception:
                util = None
            out.append(
                GpuSample(
                    index=i,
                    name=name,
                    total_vram_gb=mem.total / 1e9,
                    free_vram_gb=mem.free / 1e9,
                    used_vram_gb=mem.used / 1e9,
                    temperature_c=temp,
                    utilization_pct=util,
                )
            )
        return out

    def _read_synthetic(self) -> list[GpuSample]:
        # One fake GPU for dev without NVIDIA hardware.
        return [
            GpuSample(
                index=0,
                name="synthetic-gpu",
                total_vram_gb=self._synthetic_total_gb,
                free_vram_gb=self._synthetic_total_gb,
                used_vram_gb=0.0,
                temperature_c=None,
                utilization_pct=None,
            )
        ]
