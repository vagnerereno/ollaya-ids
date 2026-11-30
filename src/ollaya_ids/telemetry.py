from __future__ import annotations

import argparse
import csv
import os
import platform
import subprocess
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from threading import Event, Thread
from time import monotonic, time

from .artifacts import write_json

FIELDS = (
    "utc", "elapsed_s", "cpu_seconds", "rss_bytes", "gpu_util_pct", "vram_bytes",
    "gpu_power_w", "gpu_energy_counter_j", "cpu_package_energy_j",
)


def _number(path: Path) -> int:
    return int(path.read_text().strip())


class PackageEnergy:
    """Linux powercap counters cover the whole CPU package, not just this run."""

    def __init__(self, root: Path = Path("/sys/class/powercap")):
        self.zones: dict[Path, tuple[int, int]] = {}
        self.total_uj = 0
        self.valid = True
        # Match top-level and driver-nested zones without counting symlink aliases twice.
        files = sorted({path.resolve() for path in root.glob("*/energy_uj")})
        for path in files:
            try:
                if not path.with_name("name").read_text().strip().startswith("package"):
                    continue
                previous = _number(path)
                limit = _number(path.with_name("max_energy_range_uj"))
                if limit > 0:
                    self.zones[path] = previous, limit
            except (OSError, ValueError):
                continue

    def read(self) -> float | None:
        if not self.zones or not self.valid:
            return None
        try:
            for path, (previous, limit) in self.zones.items():
                current = _number(path)
                self.total_uj += (current - previous) % limit
                self.zones[path] = current, limit
        except (OSError, ValueError):
            self.valid = False
            return None
        return self.total_uj / 1_000_000


class NvidiaDevice:
    def __init__(self, selector: str):
        try:
            import pynvml
        except ImportError as error:
            raise RuntimeError("Install the telemetry extra to read NVIDIA counters.") from error

        self.nvml = pynvml
        pynvml.nvmlInit()
        try:
            if selector == "auto":
                if pynvml.nvmlDeviceGetCount() != 1:
                    raise ValueError("Pass a GPU UUID explicitly when NVML sees more than one GPU.")
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            else:
                self.handle = pynvml.nvmlDeviceGetHandleByUUID(selector)
            self.metadata = {
                "uuid": pynvml.nvmlDeviceGetUUID(self.handle),
                "name": pynvml.nvmlDeviceGetName(self.handle),
                "driver": pynvml.nvmlSystemGetDriverVersion(),
                "vram_total_bytes": pynvml.nvmlDeviceGetMemoryInfo(self.handle).total,
            }
        except BaseException:
            pynvml.nvmlShutdown()
            raise

    def read(self) -> dict[str, float | int | None]:
        nv, handle = self.nvml, self.handle

        def metric(read):
            try:
                return read()
            except nv.NVMLError:
                return None

        return {
            "gpu_util_pct": metric(lambda: nv.nvmlDeviceGetUtilizationRates(handle).gpu),
            "vram_bytes": metric(lambda: nv.nvmlDeviceGetMemoryInfo(handle).used),
            "gpu_power_w": metric(lambda: nv.nvmlDeviceGetPowerUsage(handle) / 1000),
            "gpu_energy_counter_j": metric(
                lambda: nv.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000
            ),
        }

    def close(self) -> None:
        self.nvml.nvmlShutdown()


def _weighted_mean(rows: list[dict], key: str) -> float | None:
    weighted = duration = 0.0
    for left, right in pairwise(rows):
        if left.get(key) is None or right.get(key) is None:
            continue
        span = right["elapsed_s"] - left["elapsed_s"]
        weighted += span * (left[key] + right[key]) / 2
        duration += span
    return weighted / duration if duration > 0 else None


def _counter_delta(rows: list[dict], key: str) -> float | None:
    values = [row.get(key) for row in rows]
    if len(values) < 2 or values[0] is None or values[-1] is None:
        return None
    readings = [value for value in values if value is not None]
    if any(right < left for left, right in pairwise(readings)):
        return None
    return readings[-1] - readings[0]


class ResourceMonitor:
    """Sample a process tree and, when requested, one physical NVIDIA device."""

    def __init__(self, output: Path, *, interval=1.0, gpu=None, pids=None):
        try:
            import psutil
        except ImportError as error:
            raise RuntimeError("Install ollaya-ids with its telemetry extra.") from error
        if interval <= 0:
            raise ValueError("Sampling interval must be positive.")
        self.psutil = psutil
        self.output = Path(output)
        self.interval = interval
        self.gpu_selector = gpu
        self.pids = set(pids if pids is not None else (os.getpid(),))
        self.rows: list[dict] = []
        self.cpu: dict[tuple, float] = {}
        self.stop = Event()
        self.error: Exception | None = None
        self.child_cpu_seconds: float | None = None

    def add_pid(self, pid: int) -> None:
        # Called by the command wrapper after spawning a child.
        self.pids = self.pids | {pid}

    def _processes(self):
        ps = self.psutil
        found = {}
        for pid in self.pids:
            try:
                root = ps.Process(pid)
                found[root.pid] = root
                found.update((child.pid, child) for child in root.children(recursive=True))
            except ps.Error:
                continue
        return found.values()

    def _sample(self) -> None:
        ps = self.psutil
        elapsed = monotonic() - self.started
        rss = 0
        for process in self._processes():
            try:
                born = process.create_time()
                key = process.pid, born
                times = process.cpu_times()
                total = times.user + times.system
                previous = self.cpu.get(key, 0)
                if key not in self.cpu:
                    self.cpu[key] = 0 if born >= self.started_epoch else total
                    previous = self.cpu[key]
                self.cpu_seconds += max(0.0, total - previous)
                self.cpu[key] = total
                rss += process.memory_info().rss
            except ps.Error:
                continue
        row = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": elapsed,
            "cpu_seconds": self.cpu_seconds,
            "rss_bytes": rss,
            "cpu_package_energy_j": self.rapl.read(),
        }
        if self.gpu:
            row.update(self.gpu.read())
        self.rows.append(row)
        self.writer.writerow(row)
        self.csv_file.flush()

    def _loop(self) -> None:
        while not self.stop.wait(self.interval):
            try:
                self._sample()
            except Exception as error:  # noqa: BLE001 - propagate failures from the sampler thread
                self.error = error
                return

    def __enter__(self):
        self.output.mkdir(parents=True, exist_ok=False)
        self.gpu = NvidiaDevice(self.gpu_selector) if self.gpu_selector else None
        try:
            self.rapl = PackageEnergy()
            self.csv_file = (self.output / "samples.csv").open("w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.csv_file, fieldnames=FIELDS)
            self.writer.writeheader()
            self.started = monotonic()
            self.started_epoch = time()
            self.cpu_seconds = 0.0
            self._sample()
            self.thread = Thread(target=self._loop, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            if hasattr(self, "csv_file"):
                self.csv_file.close()
            if self.gpu:
                self.gpu.close()
            raise

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        try:
            self._sample()
            self._write_summary(exc)
        finally:
            self.csv_file.close()
            if self.gpu:
                self.gpu.close()
        if self.error and exc is None:
            raise RuntimeError("Resource sampling failed; see resources.json.") from self.error

    def _write_summary(self, error) -> None:
        rows = self.rows

        def peak(key):
            return max((row[key] for row in rows if row.get(key) is not None), default=None)

        elapsed = rows[-1]["elapsed_s"] - rows[0]["elapsed_s"]
        cpu_seconds = self.child_cpu_seconds
        cpu_source = "posix_waited_children"
        if cpu_seconds is None:
            cpu_seconds = rows[-1]["cpu_seconds"]
            cpu_source = "sampled_process_tree"
        write_json(self.output / "resources.json", {
            "status": "failed" if error or self.error else "completed",
            "error": str(error or self.error) if error or self.error else None,
            "host": platform.node(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "cpu_thread_limits": {
                name: os.environ.get(name) for name in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                )
            },
            "sampler_interval_s": self.interval,
            "samples": len(rows),
            "wall_seconds": elapsed,
            "cpu_seconds": cpu_seconds,
            "cpu_seconds_source": cpu_source,
            "cpu_cores_mean": cpu_seconds / elapsed if elapsed else None,
            "rss_peak_sampled_bytes": peak("rss_bytes"),
            "gpu": self.gpu.metadata if self.gpu else None,
            "gpu_utilization_mean_pct": _weighted_mean(rows, "gpu_util_pct"),
            "gpu_vram_initial_bytes": rows[0].get("vram_bytes"),
            "gpu_vram_peak_sampled_bytes": peak("vram_bytes"),
            "gpu_power_mean_w": _weighted_mean(rows, "gpu_power_w"),
            "gpu_energy_j": _counter_delta(rows, "gpu_energy_counter_j"),
            "cpu_package_energy_j": _counter_delta(rows, "cpu_package_energy_j"),
            "cpu_package_energy_zones": [str(path.parent) for path in self.rapl.zones],
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a local command.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu", help="Physical NVIDIA UUID, or auto when only one GPU is visible.")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Provide a command after --.")

    try:
        import resource
    except ImportError:
        resource = None

    def child_seconds():
        if resource is None:
            return 0.0
        info = resource.getrusage(resource.RUSAGE_CHILDREN)
        return info.ru_utime + info.ru_stime

    with ResourceMonitor(args.output, interval=args.interval, gpu=args.gpu, pids=()) as monitor:
        started = child_seconds()
        proc = subprocess.Popen(command)
        monitor.add_pid(proc.pid)
        try:
            code = proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        if resource is not None:
            monitor.child_cpu_seconds = child_seconds() - started
        write_json(args.output / "command.json", {"command": command, "exit_code": code})
        if code:
            raise SystemExit(code if code > 0 else 128 - code)


if __name__ == "__main__":
    main()
