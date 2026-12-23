"""Low-dependency stage profiler; records resource metrics, never claim text."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _optional_torch() -> Any | None:
    try:
        import torch

        return torch
    except ImportError:
        return None


def _optional_psutil() -> Any | None:
    try:
        import psutil

        return psutil
    except ImportError:
        return None


def _nvidia_smi() -> list[dict[str, int]]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        devices = []
        for line in result.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 3:
                devices.append(
                    {
                        "index": int(fields[0]),
                        "utilization_pct": int(fields[1]),
                        "memory_used_mb": int(fields[2]),
                    }
                )
        return devices
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


class StageProfiler:
    """Measure named pipeline stages and write compact, auditable JSON."""

    def __init__(
        self,
        *,
        stage_id: str,
        branch: str,
        run_id: str,
        output_dir: str | Path,
        sample_period_seconds: float = 2.0,
    ) -> None:
        self.stage_id = stage_id
        self.branch = branch
        self.run_id = run_id
        self.output_dir = Path(output_dir)
        self.sample_period_seconds = max(0.25, sample_period_seconds)
        self.events: list[dict[str, Any]] = []
        self.metadata: dict[str, Any] = {}
        self._monitor: threading.Thread | None = None
        self._stop = threading.Event()
        self._samples: list[dict[str, int]] = []
        self._lock = threading.Lock()
        self._started_at = ""
        self._started_clock = 0.0
        self._status = "not_started"
        self._error: str | None = None

    def __enter__(self) -> "StageProfiler":
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._started_clock = time.perf_counter()
        self._status = "running"
        torch = _optional_torch()
        cuda = bool(torch is not None and torch.cuda.is_available())
        self.metadata = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cuda_available": cuda,
            "gpu_names": (
                [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if cuda
                else []
            ),
        }
        psutil = _optional_psutil()
        if psutil is not None:
            self.metadata["ram_total_bytes"] = int(psutil.virtual_memory().total)
            psutil.Process(os.getpid()).cpu_percent(interval=None)
        self._stop.clear()
        self._monitor = threading.Thread(target=self._sample_loop, daemon=True)
        self._monitor.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self._stop.set()
        if self._monitor is not None:
            self._monitor.join(timeout=max(1.0, self.sample_period_seconds + 1.0))
        self._status = "failed" if exc_type else "complete"
        if exc is not None:
            # Keep exception messages out of the artifact; they may contain input text.
            self._error = exc_type.__name__
        self._write()
        return False

    def record(self, **values: Any) -> None:
        """Attach counts or experiment metadata (do not pass raw text)."""
        self.metadata.update(values)

    @contextmanager
    def measure(self, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        """Time one step and attach optional counts such as rows or tokens."""
        torch = _optional_torch()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            for device_id in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(device_id)
        start = time.perf_counter()
        result: dict[str, Any] = {}
        error: str | None = None
        try:
            yield result
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                result["torch_peak_allocated_bytes"] = [
                    int(torch.cuda.max_memory_allocated(device_id))
                    for device_id in range(torch.cuda.device_count())
                ]
                result["torch_peak_reserved_bytes"] = [
                    int(torch.cuda.max_memory_reserved(device_id))
                    for device_id in range(torch.cuda.device_count())
                ]
            elapsed = time.perf_counter() - start
            event = {"name": name, "wall_seconds": elapsed, **attributes, **result}
            for count_name in ("rows", "tokens", "pairs", "documents"):
                count = event.get(count_name)
                if isinstance(count, (int, float)) and elapsed > 0:
                    event[f"{count_name}_per_second"] = float(count) / elapsed
            if error:
                event["error"] = error
            psutil = _optional_psutil()
            if psutil is not None:
                process = psutil.Process(os.getpid())
                event["rss_bytes_after"] = int(process.memory_info().rss)
                event["cpu_percent_after"] = float(process.cpu_percent(interval=None))
            self.events.append(event)

    def _sample_loop(self) -> None:
        psutil = _optional_psutil()
        process = psutil.Process(os.getpid()) if psutil is not None else None
        while not self._stop.is_set():
            sample: dict[str, Any] = {"elapsed_seconds": time.monotonic()}
            if process is not None:
                try:
                    sample["rss_bytes"] = int(process.memory_info().rss)
                    sample["cpu_percent"] = float(process.cpu_percent(interval=None))
                except Exception:
                    pass
            sample["gpus"] = _nvidia_smi()
            with self._lock:
                self._samples.append(sample)
            self._stop.wait(self.sample_period_seconds)

    def _write(self) -> None:
        max_rss = max(
            (sample.get("rss_bytes", 0) for sample in self._samples), default=0
        )
        max_cpu_pct = max(
            (sample.get("cpu_percent", 0.0) for sample in self._samples), default=0.0
        )
        gpu_max: dict[int, dict[str, int]] = {}
        for sample in self._samples:
            for gpu in sample.get("gpus", []):
                slot = gpu_max.setdefault(
                    gpu["index"], {"utilization_pct": 0, "memory_used_mb": 0}
                )
                for field in slot:
                    slot[field] = max(slot[field], gpu[field])
        result = {
            "schema_version": 1,
            "run_id": self.run_id,
            "stage_id": self.stage_id,
            "branch": self.branch,
            "started_at_utc": self._started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": (
                time.perf_counter() - self._started_clock
                if self._started_clock
                else None
            ),
            "status": self._status,
            "error": self._error,
            "metadata": self.metadata,
            "peak_process_rss_bytes": max_rss or None,
            "peak_process_cpu_pct": max_cpu_pct or None,
            "gpu_sampled_max": [
                {"index": index, **values}
                for index, values in sorted(gpu_max.items())
            ],
            "events": self.events,
        }
        target = self.output_dir / "stage_metrics.json"
        target.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
