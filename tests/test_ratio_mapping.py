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

    def test_retry_reuses_success_and_unreachable_target_does_not_save(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mapping.json"
            cfg = self.config(path)
            base = nn.Linear(100, 1, bias=False)
            data = SimpleNamespace(classes=[0, 1], calibration=None, calibration_counts={}, image_size=32)
            inputs = []

            def variants(base, cfg, ratios, *args, narrow_head=True):
                self.assertFalse(narrow_head)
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
                with self.assertRaisesRegex(ValueError, "Closest was 74.00%"):
                    list(pruning_runs(cfg, base, [0.95], data, None, None))
                self.assertEqual(Mapping(path).read(), saved)
