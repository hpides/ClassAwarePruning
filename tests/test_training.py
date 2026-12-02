from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from finetune import run
from models import build_model
from training import fit


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = nn.Linear(2, 2)
        self.loader = DataLoader(TensorDataset(torch.tensor([[1., 0.], [0., 1.]]),
                                              torch.tensor([0, 1])), batch_size=2)
        self.cfg = SimpleNamespace(epochs=None, patience=5, lr=0.1, weight_decay=0., optimizer="sgd")

    def test_patience_counts_ties_and_restores_and_saves_the_best_epoch(self):
        snapshots = []
        scores = iter([20., 80., 80., 70., 75., 79., 80.])

        def validation(model, *_):
            snapshots.append({key: value.detach().clone() for key, value in model.state_dict().items()})
            return next(scores)

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            with patch("training.accuracy", side_effect=validation):
                result = fit(self.model, self.loader, self.loader, "cpu", self.cfg,
                             checkpoint_path=checkpoint)
            self.assertEqual(result["best_epoch"], 2)
            self.assertEqual(result["epochs_completed"], 7)
            self.assertEqual(result["validation_accuracy_pct"], 80.)
            self.assertTrue(result["stopped_early"])
            self.assertEqual(len(result["history"]), 7)
            saved = torch.load(checkpoint, weights_only=True)
            for key, value in self.model.state_dict().items():
                torch.testing.assert_close(value, snapshots[1][key])
                torch.testing.assert_close(saved[key], snapshots[1][key])
            self.assertFalse(torch.equal(saved["weight"], snapshots[-1]["weight"]))
            self.assertFalse(checkpoint.with_suffix(".pt.tmp").exists())

    def test_optional_epoch_limit(self):
        self.cfg.epochs = 2
        with patch("training.accuracy", side_effect=[20., 30.]):
            result = fit(self.model, self.loader, self.loader, "cpu", self.cfg)
        self.assertEqual(result["epochs_completed"], 2)
        self.assertEqual(result["best_epoch"], 2)
        self.assertFalse(result["stopped_early"])

    def test_best_checkpoint_survives_interrupted_training(self):
        best_state = {}
        epoch = 0

        def validation(model, *_):
            nonlocal epoch
            epoch += 1
            if epoch == 3:
                raise KeyboardInterrupt
            best_state.update({key: value.detach().clone() for key, value in model.state_dict().items()})
            return epoch * 10.

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            with patch("training.accuracy", side_effect=validation), self.assertRaises(KeyboardInterrupt):
                fit(self.model, self.loader, self.loader, "cpu", self.cfg, checkpoint_path=checkpoint)
            saved = torch.load(checkpoint, weights_only=True)
            for key in saved:
                torch.testing.assert_close(saved[key], best_state[key])


class FinetuneTests(unittest.TestCase):
    def config(self, *overrides):
        config = str(Path(__file__).resolve().parents[1] / "config")
        with initialize_config_dir(config_dir=config, version_base=None):
            return compose(config_name="finetune", overrides=list(overrides))

    def test_sweep_covers_all_models_and_uses_the_finetune_entrypoint(self):
        from experiments import main, preset

        runs = list(preset("finetune-gtsrb"))
        models_dir = Path(__file__).resolve().parents[1] / "config" / "model"
        self.assertEqual({run["model"] for run in runs}, {path.stem for path in models_dir.glob("*.yaml")})
        for run in runs:
            cfg = self.config(f"model={run['model']}")
            self.assertEqual(cfg.dataset.name, "gtsrb")
            self.assertEqual(cfg.dataset.num_classes, 43)
            self.assertTrue(cfg.training.use_pretrained_model)
            self.assertIsNone(cfg.training.epochs)
            self.assertEqual(cfg.training.patience, 5)
        with patch("sys.argv", ["experiments.py", "--experiment", "finetune-gtsrb"]):
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main(), 0)
        self.assertEqual(output.getvalue().count("/finetune.py "), len(runs))

    def test_checkpoint_roundtrip_with_real_training_without_downloads(self):
        cfg = self.config("model=resnet18", "dataset=synthetic", "training.epochs=1", "device=cpu")
        # Exercise real training and the production checkpoint loader, replacing
        # only ImageNet initialization so this test never needs a download.
        def offline_model(name, num_classes, **_):
            return build_model(name, num_classes)

        with TemporaryDirectory() as directory:
            with patch("finetune.build_model", side_effect=offline_model) as factory:
                report = run(cfg, directory)
            factory.assert_called_once_with("resnet18", 4, pretrained=True, imagenette_head=False)
            self.assertEqual(report["train_samples"], 12)
            self.assertEqual(report["validation_samples"], 4)
            self.assertEqual(report["test_samples"], 16)
            self.assertEqual(report["training"]["epochs_completed"], 1)
            restored = build_model("resnet18", 4, checkpoint=report["checkpoint"]).eval()
            with torch.no_grad():
                self.assertEqual(restored(torch.zeros(2, 3, 32, 32)).shape, (2, 4))
            self.assertTrue((Path(directory) / "metrics.json").is_file())
            with self.assertRaises(FileExistsError):
                run(cfg, directory)

    def test_finetune_rejects_random_initialization_and_selected_class_training(self):
        for override in ("training.use_pretrained_model=false", "selected_classes=[1,3]"):
            with self.subTest(override=override), TemporaryDirectory() as directory:
                with patch("finetune.make_loaders") as loaders, self.assertRaises(ValueError):
                    run(self.config(override), directory)
                loaders.assert_not_called()


if __name__ == "__main__":
    unittest.main()
