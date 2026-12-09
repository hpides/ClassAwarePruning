from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from torch import nn

from main import pruning_runs
from pruning.ratio_mapping import Mapping
from pruning.unstructured import WeightMask


class PruningTargetTests(unittest.TestCase):
    def config(self, path):
        directory = Path(__file__).resolve().parents[1] / "config"
        with initialize_config_dir(config_dir=str(directory), version_base=None):
            return compose(config_name="config", overrides=[
                "dataset=synthetic", "model=resnet18", "pruning=ocap",
                "replace_last_layer=false", "training.use_pretrained_model=false",
                f"pruning.mapping_path={path}",
            ])

    def test_retry_reuses_success_and_reports_unreachable_endpoint(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mapping.json"
            cfg = self.config(path)
            base = nn.Linear(100, 1, bias=False)
            data = SimpleNamespace(classes=[0, 1], calibration=None, calibration_counts={}, image_size=32)
            inputs = []

            def variants(base, cfg, ratios, *args):
                ratio, = ratios
                inputs.append(ratio)
                removed = int(74 * ratio)
                yield nn.Linear(100 - removed, 1, bias=False), {}, WeightMask({}), 0, 0, 0

            with patch("main.prune_variants", side_effect=variants):
                [(first, _)] = list(pruning_runs(cfg, base, [0.5], data, None, None))
                self.assertGreater(first["pruning_attempts"], 1)
                self.assertLessEqual(abs(first["achieved_pruning_fraction"] - 0.5), 0.03)
                inputs.clear()
                [(second, _)] = list(pruning_runs(cfg, base, [0.5], data, None, None))
                self.assertEqual(inputs, [first["input_ratio"]])
                self.assertEqual(second["pruning_attempts"], 1)
                saved = Mapping(path).read()
                [(limit, variant), (following, _)] = list(pruning_runs(cfg, base, [0.95, 0.5], data, None, None))
                self.assertIsNone(variant)
                self.assertEqual(limit["target_status"], "input_limit")
                self.assertEqual(limit["input_ratio"], 1.0)
                self.assertEqual(limit["achieved_pruning_fraction"], 0.74)
                self.assertEqual(limit["parameters"], 26)
                self.assertEqual(following["achieved_pruning_fraction"], second["achieved_pruning_fraction"])
                self.assertEqual(Mapping(path).read(), saved)

    def test_classifier_floor_skips_low_targets_and_keeps_zero_control(self):
        with TemporaryDirectory() as directory:
            cfg = self.config(Path(directory) / "mapping.json")
            cfg.replace_last_layer = True
            base = nn.Linear(10, 4)
            data = SimpleNamespace(classes=[0, 1], calibration=None, calibration_counts={}, image_size=32)

            def variants(base, cfg, ratios, *args):
                ratio, = ratios
                width = 8 if ratio else 10
                yield nn.Linear(width, 2), {}, WeightMask({}), 0, 0, 0

            with patch("main.prune_variants", side_effect=variants) as pruning:
                [(control, model), (low, skipped), (following, pruned)] = list(
                    pruning_runs(cfg, base, [0, 0.05, 0.60], data, None, None)
                )
            self.assertIsNotNone(model)
            self.assertEqual(control["achieved_pruning_fraction"], 0.50)
            self.assertIsNone(skipped)
            self.assertEqual(low["target_status"], "head_floor")
            self.assertEqual(low["achieved_pruning_fraction"], 0.50)
            self.assertEqual(low["pruning_attempts"], 0)
            self.assertIsNotNone(pruned)
            self.assertLessEqual(abs(following["achieved_pruning_fraction"] - 0.60), 0.03)
            self.assertEqual(pruning.call_count, 2)

    def test_exhausted_search_tries_endpoint_and_applies_normal_tolerance(self):
        for endpoint_removal in (74, 90, 99):
            with self.subTest(endpoint_removal=endpoint_removal), TemporaryDirectory() as directory:
                cfg = self.config(Path(directory) / "mapping.json")
                base = nn.Linear(100, 1, bias=False)
                data = SimpleNamespace(classes=[0, 1], calibration=None, calibration_counts={}, image_size=32)
                inputs = []

                def variants(base, cfg, ratios, *args):
                    ratio, = ratios
                    inputs.append(ratio)
                    removed = endpoint_removal if ratio == 1 else 70
                    yield nn.Linear(100 - removed, 1, bias=False), {}, WeightMask({}), 0, 0, 0

                with patch("main.prune_variants", side_effect=variants), patch("main.MAX_ATTEMPTS", 1):
                    [(result, variant)] = list(pruning_runs(cfg, base, [0.9], data, None, None))
                self.assertEqual(inputs, [0.9, 1.0])
                self.assertEqual(result["pruning_attempts"], 2)
                self.assertEqual(result["achieved_pruning_fraction"], endpoint_removal / 100)
                self.assertEqual(variant is not None, endpoint_removal == 90)
                if variant is None:
                    self.assertEqual(result["target_status"], "input_limit")
