"""Optional phase-level CUDA memory and NVIDIA GPU utilization measurements."""

import shutil
import subprocess
from contextlib import contextmanager
from statistics import mean
from threading import Event, Thread

import torch


SAMPLE_INTERVAL_SECONDS = 1.0
BYTES_PER_MIB = 1024 ** 2


def _sample(command, stop, readings, errors):
    # NVIDIA's utilization sample can cover the preceding second.
    while not stop.wait(SAMPLE_INTERVAL_SECONDS):
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=2)
            utilization, memory = result.stdout.strip().split(",")
            sample = tuple(int(value) if value.strip().isdigit() else None
                           for value in (utilization, memory))
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            if not stop.is_set():
                errors.append(str(error))
            return
        if not stop.is_set():
            readings.append(sample)


class GPUTracker:
    def __init__(self, enabled, device):
        self.metadata = {}
        self.device = None
        self.command = None
        if not enabled:
            return
        if device.type != "cuda":
            self.metadata["gpu_tracking"] = {
                "status": "unavailable", "reason": f"CUDA tracking requires a CUDA device, got {device}.",
            }
            return

        self.device = device if device.index is not None else torch.device("cuda", torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(self.device)
        uuid = getattr(properties, "uuid", None)
        if uuid is not None:
            uuid = str(uuid)
            if not uuid.startswith(("GPU-", "MIG-")):
                uuid = f"GPU-{uuid}"
        smi = shutil.which("nvidia-smi")
        status = "configured"
        if not smi:
            status = "nvidia-smi not found"
        elif not uuid:
            status = "CUDA device UUID unavailable"
        else:
            # CUDA_VISIBLE_DEVICES can reorder CUDA indices relative to nvidia-smi.
            self.command = [smi, f"--id={uuid}", "--query-gpu=utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits"]
        self.metadata["gpu_tracking"] = {
            "status": "enabled",
            "device": str(self.device),
            "name": properties.name,
            "uuid": uuid,
            "total_memory_mib": properties.total_memory / BYTES_PER_MIB,
            "nvidia_smi_status": status,
            "poll_interval_seconds": SAMPLE_INTERVAL_SECONDS,
        }

    @contextmanager
    def measure(self):
        if self.device is None:
            yield None
            return

        device = self.device
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        report = {"torch_start_allocated_mib": torch.cuda.memory_allocated(device) / BYTES_PER_MIB}
        readings, errors = [], []
        sampler = None
        if self.command:
            stop = Event()
            sampler = Thread(target=_sample, args=(self.command, stop, readings, errors), daemon=True)
            sampler.start()
        try:
            yield report
            torch.cuda.synchronize(device)
        finally:
            if sampler is not None:
                stop.set()
                sampler.join()
        utilization = [value for value, _ in readings if value is not None]
        memory = [value for _, value in readings if value is not None]
        report.update(
            torch_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / BYTES_PER_MIB,
            torch_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / BYTES_PER_MIB,
            device_utilization_samples=len(utilization),
            device_utilization_mean_pct=mean(utilization) if utilization else None,
            device_utilization_peak_pct=max(utilization, default=None),
            device_memory_samples=len(memory),
            device_memory_peak_mib=max(memory, default=None),
        )
        if errors:
            report["nvidia_smi_error"] = errors[0]

    def record(self, operation, *args, **kwargs):
        """Attach measurements to a phase that already returns a metrics dict."""
        with self.measure() as stats:
            result = operation(*args, **kwargs)
        if stats is not None:
            result["gpu"] = stats
        return result

    def pruning(self, variants):
        """Measure each generator step, leaving its caller's work outside the phase."""
        iterator = iter(variants)
        while True:
            try:
                with self.measure() as stats:
                    variant = next(iterator)
            except StopIteration:
                return
            yield variant, ({"pruning_gpu": stats} if stats is not None else {})
            del variant
