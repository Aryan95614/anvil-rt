"""Lightweight Jetson & host telemetry logger for AnvilBench (< 0.1 ms control overhead).

Collects peak RAM, swap, power (W), peak temperature (C), thermal throttling, and GPU NvMap
`error 12` counts out-of-band so inference timing is never perturbed.
"""

from __future__ import annotations

import re
try:
    import resource
except ImportError:  # Windows has no POSIX `resource` module
    resource = None  # type: ignore[assignment]
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

THERMAL_THROTTLE_C = 85.0

_RE_RAM = re.compile(r"RAM\s+(\d+)/(\d+)MB")
_RE_SWAP = re.compile(r"SWAP\s+(\d+)/(\d+)MB")
_RE_VDD_IN = re.compile(r"VDD_IN\s+(\d+)mW")
_RE_TEMPS = re.compile(r"[A-Za-z0-9_]+@([0-9]+(?:\.[0-9]+)?)C")
_RE_GPU_ERR12 = re.compile(r"NvMapMemAllocInternalTagged.*error\s+12|error\s+12.*NvMap", re.IGNORECASE)


@dataclass(frozen=True)
class TegraSample:
    ram_used_mib: float | None = None
    ram_total_mib: float | None = None
    swap_used_mib: float | None = None
    power_w: float | None = None
    peak_temp_c: float | None = None


@dataclass(frozen=True)
class TelemetrySummary:
    peak_ram_mib: float
    swap_used_mib: float
    mean_power_w: float
    peak_temp_c: float
    thermal_throttled: bool
    gpu_alloc_errors: int


def parse_tegrastats_line(line: str) -> TegraSample:
    """Parse one line of Jetson Orin `tegrastats` output into structured telemetry."""
    ram_m = _RE_RAM.search(line)
    swap_m = _RE_SWAP.search(line)
    pwr_m = _RE_VDD_IN.search(line)
    temps = [float(t) for t in _RE_TEMPS.findall(line) if float(t) > 0.0]

    return TegraSample(
        ram_used_mib=float(ram_m.group(1)) if ram_m else None,
        ram_total_mib=float(ram_m.group(2)) if ram_m else None,
        swap_used_mib=float(swap_m.group(1)) if swap_m else None,
        power_w=(float(pwr_m.group(1)) / 1000.0) if pwr_m else None,
        peak_temp_c=max(temps) if temps else None,
    )


def count_gpu_alloc_errors(log_text: str) -> int:
    """Count Jetson NvMap GPU allocation `error 12` warnings in captured stderr/log text."""
    return len(_RE_GPU_ERR12.findall(log_text))


def current_process_peak_ram_mib() -> float:
    """Portable peak RSS of the current process in MiB (Linux kB vs macOS bytes; fallback on Windows)."""
    if resource is None:
        return 1.0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return max(1.0, rss / (1024.0 * 1024.0))
    return max(1.0, rss / 1024.0)


def read_linux_swap_used_mib(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    """Read current system swap usage in MiB from /proc/meminfo (0.0 on non-Linux hosts)."""
    if not meminfo_path.exists():
        return 0.0
    total_kb = 0.0
    free_kb = 0.0
    for line in meminfo_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("SwapTotal:"):
            total_kb = float(line.split()[1])
        elif line.startswith("SwapFree:"):
            free_kb = float(line.split()[1])
    return max(0.0, (total_kb - free_kb) / 1024.0)


class TelemetrySampler:
    """Background `tegrastats` + RAM sampler for one episode (safe no-op fallback off Jetson)."""

    def __init__(self, interval_ms: int = 500, throttle_c: float = THERMAL_THROTTLE_C):
        self.interval_ms = interval_ms
        self.throttle_c = throttle_c
        self._samples: list[TegraSample] = []
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._samples.clear()
        self._stop.clear()
        if shutil.which("tegrastats") is None:
            return
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            self._samples.append(parse_tegrastats_line(line))

    def stop(self, *, gpu_log_text: str = "") -> TelemetrySummary:
        self._stop.set()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

        rams = [s.ram_used_mib for s in self._samples if s.ram_used_mib is not None]
        swaps = [s.swap_used_mib for s in self._samples if s.swap_used_mib is not None]
        pwrs = [s.power_w for s in self._samples if s.power_w is not None]
        temps = [s.peak_temp_c for s in self._samples if s.peak_temp_c is not None]

        peak_ram = max(rams) if rams else current_process_peak_ram_mib()
        swap_mib = max(swaps) if swaps else read_linux_swap_used_mib()
        mean_pwr = (sum(pwrs) / len(pwrs)) if pwrs else 0.0
        peak_temp = max(temps) if temps else 0.0
        throttled = peak_temp >= self.throttle_c

        return TelemetrySummary(
            peak_ram_mib=round(peak_ram, 2),
            swap_used_mib=round(swap_mib, 2),
            mean_power_w=round(mean_pwr, 3),
            peak_temp_c=round(peak_temp, 2),
            thermal_throttled=throttled,
            gpu_alloc_errors=count_gpu_alloc_errors(gpu_log_text),
        )

    def __enter__(self) -> TelemetrySampler:
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        if self._proc is not None:
            self.stop()


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (p in 0..100), pure stdlib."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    idx = (p / 100.0) * (len(xs) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(xs) - 1)
    frac = idx - lo
    return float(xs[lo] + frac * (xs[hi] - xs[lo]))


def measure_wall_ms(fn, *args, **kwargs) -> tuple[object, float]:
    """Run one callable and return (result, elapsed_ms) using perf_counter."""
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    return res, (time.perf_counter() - t0) * 1000.0
