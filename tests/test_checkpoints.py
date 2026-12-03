import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir

from checkpoints import install_sweep, resolve_pretrained_checkpoint, sha256
from data import NORMALIZATION


class CheckpointTests(unittest.TestCase):
    def config(self, *overrides):
        directory = str(Path(__file__).resolve().parents[1] / "config")
        with initialize_config_dir(config_dir=directory, version_base=None):
            return compose(config_name="config", overrides=["dataset=gtsrb", "model=resnet18", *overrides])

    def metadata(self):
        return {"model": "resnet18", "dataset": "gtsrb", "image_size": 32,
                "classes": list(range(43)),
                "normalization": dict(zip(("mean", "std"), NORMALIZATION["gtsrb"]))}

    def test_import_uses_local_paths_preserves_source_and_verifies_copy(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "sweep" / "0001"
            run.mkdir(parents=True)
            original = run / "best.pt"
            original.write_bytes(b"checkpoint contents")
            (run / "metrics.json").write_text(json.dumps(self.metadata()))
            (run.parent / "runs.json").write_text(json.dumps([
                {"run": 1, "model": "resnet18", "exit_code": 0,
                 "output": "/old/server/0001", "checkpoint": "/old/server/0001/best.pt"},
            ]))
            destination = root / "checkpoints"
            result = install_sweep(run.parent, destination)
            copied = result["resnet18"]
            self.assertEqual(copied, destination / "gtsrb" / "resnet18.pt")
            self.assertTrue(original.is_file())
            self.assertEqual(copied.read_bytes(), original.read_bytes())
            metadata = json.loads(copied.with_suffix(".json").read_text())
            self.assertEqual(metadata["checkpoint_sha256"], sha256(original))
            self.assertEqual(metadata["checkpoint"], "resnet18.pt")
            self.assertEqual(install_sweep(run.parent, destination), result)
            copied.write_bytes(b"different existing weights")
            with self.assertRaises(FileExistsError):
                install_sweep(run.parent, destination)
            self.assertEqual(copied.read_bytes(), b"different existing weights")

    def test_pretrained_flag_resolves_dataset_weights_and_input_size(self):
        with TemporaryDirectory() as directory, patch("checkpoints.CHECKPOINT_ROOT", Path(directory)):
            path = Path(directory) / "gtsrb" / "resnet18.pt"
            path.parent.mkdir()
            path.touch()
            path.with_suffix(".json").write_text(json.dumps(self.metadata()))
            cfg = self.config()
            self.assertEqual(resolve_pretrained_checkpoint(cfg), path)
            self.assertEqual(cfg.dataset.image_size, 32)
            self.assertIsNone(resolve_pretrained_checkpoint(self.config("training.use_pretrained_model=false")))
            self.assertIsNone(resolve_pretrained_checkpoint(self.config("dataset=cifar10")))
            with self.assertRaisesRegex(ValueError, "32x32"):
                resolve_pretrained_checkpoint(self.config("dataset.image_size=224"))
            metadata = self.metadata()
            metadata["classes"] = [1, 3]
            path.with_suffix(".json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "complete dataset classifier"):
                resolve_pretrained_checkpoint(self.config())

    def test_explicit_checkpoint_wins_and_missing_pretrained_weights_fail_clearly(self):
        with TemporaryDirectory() as directory, patch("checkpoints.CHECKPOINT_ROOT", Path(directory)):
            with self.assertRaisesRegex(FileNotFoundError, "Pretrained GTSRB checkpoint not found"):
                resolve_pretrained_checkpoint(self.config())
            explicit = Path(directory) / "custom.pt"
            explicit.touch()
            for enabled in ("true", "false"):
                cfg = self.config(f"model.pretrained_weights_path={explicit}",
                                  f"training.use_pretrained_model={enabled}")
                self.assertEqual(resolve_pretrained_checkpoint(cfg), explicit)
            with self.assertRaisesRegex(FileNotFoundError, "Checkpoint not found"):
                resolve_pretrained_checkpoint(self.config(f"model.pretrained_weights_path={directory}/missing.pt"))


if __name__ == "__main__":
    unittest.main()
