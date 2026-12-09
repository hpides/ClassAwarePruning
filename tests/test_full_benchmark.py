from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import torch

from main import run
from models import load_pruned_checkpoint


class FullBenchmarkTests(unittest.TestCase):
    def test_best_retrained_checkpoint_reloads_without_test_evaluation(self):
        config_dir = Path(__file__).resolve().parents[1] / "config"
        with TemporaryDirectory() as directory:
            output = Path(directory) / "metrics"
            output.mkdir()
            checkpoint_dir = Path(directory) / "models"
            with initialize_config_dir(config_dir=str(config_dir), version_base=None):
                cfg = compose(config_name="config", overrides=[
                    "model=resnet18", "dataset=synthetic", "selected_classes=[1,3]", "pruning=ln_structured",
                    "pruning.ratio_mode=raw", "pruning.pruning_ratio=0.25", "device=cpu",
                    "training.use_pretrained_model=false", "training.retrain_epochs=null", "training.patience=2",
                    "evaluation.test_inference=false", "evaluation.count_flops=false",
                    "evaluation.save_models=true", f"evaluation.checkpoint_dir={checkpoint_dir}",
                ])
            with (
                patch("main.evaluate", side_effect=AssertionError("Unexpected test inference")),
                patch("training.accuracy", side_effect=[40.0, 60.0, 55.0, 54.0]),
            ):
                report = run(cfg, output)

            row, = report["runs"]
            self.assertNotIn("after_pruning", row)
            self.assertNotIn("after_retraining", row)
            self.assertEqual(row["retraining"]["epochs_completed"], 4)
            self.assertTrue(row["retraining"]["stopped_early"])
            self.assertGreater(row["retraining_seconds"], 0)
            path = Path(row["checkpoint"])
            self.assertEqual(path.parent, checkpoint_dir)
            self.assertEqual(
                path.name,
                f"resnet18__synthetic__ln_structured__input-25.00pct"
                f"__actual-{100 * row['parameter_reduction']:.2f}pct__001.pt",
            )
            checkpoint = torch.load(path, weights_only=True)
            self.assertEqual(checkpoint["best_epoch"], 2)
            self.assertEqual(checkpoint["validation_accuracy_pct"], 60.0)
            self.assertTrue(checkpoint["plan"])
            model, classes = load_pruned_checkpoint(path)
            self.assertEqual(classes, [1, 3])
            self.assertEqual(sum(p.numel() for p in model.parameters()), row["model"]["parameters"])
            with torch.no_grad():
                self.assertEqual(model(torch.zeros(2, 3, 32, 32)).shape, (2, 2))
