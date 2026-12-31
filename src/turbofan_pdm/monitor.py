"""Wall-clock, CPU and memory tracking for training steps."""

from __future__ import annotations

import threading
import time

import psutil


class ResourceMonitor:
    """Context manager that samples this process every 0.25 s."""

    def __enter__(self) -> ResourceMonitor:
        self._process = psutil.Process()
        self._peak = self._process.memory_info().rss
        self._cpu0 = sum(self._process.cpu_times()[:2])
        self._start = time.perf_counter()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self) -> None:
        while not self._stop.wait(0.25):
            self._peak = max(self._peak, self._process.memory_info().rss)

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        seconds = time.perf_counter() - self._start
        cpu = sum(self._process.cpu_times()[:2]) - self._cpu0
        self.stats = {
            "seconds": round(seconds, 3),
            "peak_rss_mb": round(self._peak / 1e6, 1),
            "mean_cores": round(cpu / seconds, 2) if seconds else 0.0,
        }
