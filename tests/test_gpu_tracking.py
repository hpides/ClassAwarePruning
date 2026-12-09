import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from pruning.gpu_tracking import BYTES_PER_MIB, GPUTracker, _sample


class GPUTrackingTests(unittest.TestCase):
    def test_cpu_and_disabled_runs_never_access_cuda(self):
        with patch("pruning.gpu_tracking.torch.cuda") as cuda:
            disabled = GPUTracker(False, torch.device("cuda"))
            cpu = GPUTracker(True, torch.device("cpu"))
            self.assertEqual(disabled.metadata, {})
            self.assertEqual(cpu.metadata["gpu_tracking"]["status"], "unavailable")
            for tracker in (disabled, cpu):
                self.assertEqual(tracker.record(lambda: {"accuracy": 50}), {"accuracy": 50})
                self.assertEqual(list(tracker.pruning(iter(["variant"]))), [("variant", {})])
            self.assertEqual(cuda.mock_calls, [])

    def test_cuda_uses_uuid_and_collects_per_phase_peaks_and_samples(self):
        uuid = "12345678-9abc-4def-8123-456789abcdef"

        def fake_sampler(_command, _stop, readings, _errors):
            readings.extend([(0, 100), (80, 120), (None, 115)])

        with (
            patch("pruning.gpu_tracking.torch.cuda") as cuda,
            patch("pruning.gpu_tracking.shutil.which", return_value="/usr/bin/nvidia-smi"),
            patch("pruning.gpu_tracking._sample", side_effect=fake_sampler) as sample,
        ):
            cuda.current_device.return_value = 1
            cuda.get_device_properties.return_value = SimpleNamespace(
                name="Example GPU", uuid=uuid, total_memory=16000 * BYTES_PER_MIB,
            )
            cuda.memory_allocated.return_value = 32 * BYTES_PER_MIB
            cuda.max_memory_allocated.return_value = 64 * BYTES_PER_MIB
            cuda.max_memory_reserved.return_value = 96 * BYTES_PER_MIB
            tracker = GPUTracker(True, torch.device("cuda"))
            self.assertEqual(tracker.metadata["gpu_tracking"]["device"], "cuda:1")
            stats = tracker.record(lambda: {"accuracy": 50})["gpu"]
            self.assertIn(f"--id=GPU-{uuid}", sample.call_args.args[0])
            cuda.reset_peak_memory_stats.assert_called_once_with(torch.device("cuda:1"))
            self.assertEqual(cuda.synchronize.call_count, 2)
            self.assertEqual(stats["torch_start_allocated_mib"], 32)
            self.assertEqual(stats["torch_peak_allocated_mib"], 64)
            self.assertEqual(stats["torch_peak_reserved_mib"], 96)
            self.assertEqual(stats["device_utilization_samples"], 2)
            self.assertEqual(stats["device_utilization_mean_pct"], 40)
            self.assertEqual(stats["device_utilization_peak_pct"], 80)
            self.assertEqual(stats["device_memory_samples"], 3)
            self.assertEqual(stats["device_memory_peak_mib"], 120)

    def test_peak_memory_is_recorded_without_nvidia_smi(self):
        with (
            patch("pruning.gpu_tracking.torch.cuda") as cuda,
            patch("pruning.gpu_tracking.shutil.which", return_value=None),
        ):
            cuda.get_device_properties.return_value = SimpleNamespace(
                name="Example GPU", total_memory=16000 * BYTES_PER_MIB,
            )
            cuda.memory_allocated.return_value = 32 * BYTES_PER_MIB
            cuda.max_memory_allocated.return_value = 64 * BYTES_PER_MIB
            cuda.max_memory_reserved.return_value = 96 * BYTES_PER_MIB
            tracker = GPUTracker(True, torch.device("cuda:0"))
            ((variant, measurements),) = tracker.pruning(iter(["variant"]))
            self.assertEqual(variant, "variant")
            stats = measurements["pruning_gpu"]
            self.assertEqual(stats["torch_peak_allocated_mib"], 64)
            self.assertEqual(stats["device_utilization_samples"], 0)
            self.assertIsNone(stats["device_utilization_mean_pct"])

    def test_sampler_keeps_memory_when_utilization_is_unsupported(self):
        stop = Mock()
        stop.wait.side_effect = [False, True]
        stop.is_set.return_value = False
        readings, errors = [], []
        with patch("pruning.gpu_tracking.subprocess.run", return_value=SimpleNamespace(stdout="[N/A], 42\n")):
            _sample(["nvidia-smi"], stop, readings, errors)
        self.assertEqual(readings, [(None, 42)])
        self.assertEqual(errors, [])
