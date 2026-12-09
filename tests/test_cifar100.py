from contextlib import contextmanager, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import numpy as np
import torch
from torchvision.datasets import CIFAR100

from checkpoints import install_sweep, resolve_pretrained_checkpoint
from data import make_loaders, selected_classes
from experiments import cifar100_matrix, main as launch, preset
from finetune import run as finetune
from main import run as prune
from models import build_model


# Standard fine-label ordering from the CIFAR-100 metadata, not our subset config.
CLASSES = """apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus
butterfly camel can castle caterpillar cattle chair chimpanzee clock cloud cockroach couch crab
crocodile cup dinosaur dolphin elephant flatfish forest fox girl hamster house kangaroo keyboard
lamp lawn_mower leopard lion lizard lobster man maple_tree motorcycle mountain mouse mushroom
oak_tree orange orchid otter palm_tree pear pickup_truck pine_tree plain plate poppy porcupine
possum rabbit raccoon ray road rocket rose sea seal shark shrew skunk skyscraper snail snake
spider squirrel streetcar sunflower sweet_pepper table tank telephone television tiger tractor
train trout tulip turtle wardrobe whale willow_tree wolf woman worm""".split()


@contextmanager
def cifar_fixture():
    """Exercise the real Torchvision loader and integrity checks using tiny local files."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        folder = root / "cifar-100-python"
        folder.mkdir()
        checksums = {}
        for split, count in (("train", 4), ("test", 2)):
            labels = list(range(100)) * count
            pixels = np.random.default_rng(count).integers(0, 256, (len(labels), 3072), dtype=np.uint8)
            path = folder / split
            path.write_bytes(pickle.dumps({"data": pixels, "fine_labels": labels}))
            checksums[split] = hashlib.md5(path.read_bytes()).hexdigest()
        meta = folder / "meta"
        meta.write_bytes(pickle.dumps({"fine_label_names": CLASSES}))
        with patch.multiple(CIFAR100, train_list=[["train", checksums["train"]]],
                            test_list=[["test", checksums["test"]]],
                            meta={"filename": "meta", "key": "fine_label_names",
                                  "md5": hashlib.md5(meta.read_bytes()).hexdigest()}):
            yield root


class Cifar100Tests(unittest.TestCase):
    def config(self, *overrides, finetuning=False):
        directory = str(Path(__file__).resolve().parents[1] / "config")
        with initialize_config_dir(config_dir=directory, version_base=None):
            return compose(config_name="finetune" if finetuning else "config",
                           overrides=["dataset=cifar100", "model=resnet18", *overrides])

    def test_subsets_are_ten_semantically_grouped_and_ten_diverse_classes(self):
        self.assertEqual(len(CLASSES), 100)
        similar = selected_classes(self.config("dataset.class_subset=similar"))
        distinct = selected_classes(self.config("dataset.class_subset=distinct"))
        self.assertEqual([CLASSES[index] for index in similar],
                         ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree",
                          "orchid", "poppy", "rose", "sunflower", "tulip"])
        self.assertEqual([CLASSES[index] for index in distinct],
                         ["apple", "aquarium_fish", "bicycle", "bottle", "cloud", "keyboard", "turtle", "road", "wardrobe", "worm"])
        self.assertEqual(len(set(similar)), 10)
        self.assertEqual(len(set(distinct)), 10)
        self.assertTrue(set(similar).isdisjoint(distinct))
        self.assertEqual(selected_classes(self.config()), list(range(100)))
        self.assertEqual(selected_classes(self.config("selected_classes=[99,0]")), [99, 0])
        for overrides in (("dataset.class_subset=unknown",),
                          ("dataset.class_subset=similar", "selected_classes=[1,3]")):
            with self.assertRaises(ValueError):
                selected_classes(self.config(*overrides))

    def test_real_cifar_loader_splits_calibration_labels_and_vit_resolution(self):
        with cifar_fixture() as root:
            cfg = self.config(f"dataset.root={root}", "dataset.class_subset=similar", "training.train=true",
                              "training.batch_size_test=2", "pruning.batch_size=2")
            data = make_loaders(cfg, calibrate=True, samples_per_class=2)
            self.assertEqual(len(data.train.dataset), 300)
            self.assertEqual(len(data.validation.dataset), 100)
            self.assertEqual(len(data.subset_train.dataset), 30)
            self.assertEqual(len(data.subset_test.dataset), 20)
            self.assertEqual(set(data.calibration_counts), set(selected_classes(cfg)))
            self.assertTrue(set(data.train.dataset.indices).isdisjoint(data.validation.dataset.indices))
            self.assertTrue(set(data.calibration.dataset.indices).issubset(data.subset_train.dataset.indices))
            labels = torch.cat([labels for _, labels in data.calibration]).tolist()
            self.assertEqual(set(labels), set(selected_classes(cfg)))
            self.assertEqual(set(torch.cat([labels for _, labels in data.subset_test]).tolist()), set(range(10)))
            cfg.model.name = "vit_b_16"
            vit = make_loaders(cfg, calibrate=False, samples_per_class=1)
            images, _ = next(iter(vit.subset_test))
            self.assertEqual(tuple(images.shape), (2, 3, 224, 224))

    def test_all_model_pretraining_and_subset_launchers(self):
        runs = list(preset("finetune-cifar100"))
        self.assertEqual(len(runs), 7)
        for run in runs:
            cfg = self.config(f"model={run['model']}", finetuning=True)
            self.assertEqual(run["dataset"], "cifar100")
            self.assertEqual(cfg.dataset.num_classes, 100)
            self.assertIsNone(cfg.dataset.class_subset)
            self.assertIsNone(cfg.training.epochs)
            self.assertEqual(cfg.training.patience, 5)
            self.assertTrue(cfg.training.use_pretrained_model)
        for subset in ("similar", "distinct"):
            runs, skipped = cifar100_matrix(subset)
            self.assertEqual(len(runs), 98)
            self.assertEqual(len(skipped), 7)
            self.assertTrue(all(run["dataset.class_subset"] == subset for run in runs))
            self.assertTrue(all(run["pruning.pruning_ratio"] == [0, .25, .5, .75, .9] for run in runs))
        with patch("sys.argv", ["experiments.py", "--experiment", "finetune-cifar100"]):
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(launch(), 0)
        self.assertEqual(output.getvalue().count("/finetune.py "), 7)
        self.assertEqual(output.getvalue().count('dataset="cifar100"'), 7)

    def test_train_all_classes_import_and_prune_named_subset(self):
        with cifar_fixture() as root, TemporaryDirectory() as directory:
            sweep = Path(directory) / "sweep"
            output = sweep / "0001"
            cfg = self.config(f"dataset.root={root}", "training.epochs=1", "device=cpu",
                              "dataset.subsample_size_per_class=2", "training.batch_size_test=32", finetuning=True)
            # Only replace the ImageNet download; use real CIFAR loading,
            # training, checkpoint persistence, import, and structured pruning.
            with patch("finetune.build_model", side_effect=lambda name, n, **_: build_model(name, n)) as factory:
                report = finetune(cfg, output)
            factory.assert_called_once_with("resnet18", 100, pretrained=True, imagenette_head=False)
            self.assertEqual(report["classes"], list(range(100)))
            self.assertEqual(report["train_samples"], 100)
            self.assertEqual(report["validation_samples"], 100)
            (sweep / "runs.json").write_text(json.dumps([{"run": 1, "model": "resnet18", "exit_code": 0}]))
            checkpoint_root = Path(directory) / "checkpoints"
            install_sweep(sweep, checkpoint_root)
            cfg = self.config(f"dataset.root={root}", "dataset.class_subset=similar", "device=cpu",
                              "training.retrain_after_pruning=false", "pruning=ln_structured",
                              "pruning.pruning_ratio=0.25", f"pruning.mapping_path={Path(directory) / 'mapping.json'}",
                              "num_pruning_samples=1", "evaluation.count_flops=false",
                              "evaluation.warmup_batches=0", "training.batch_size_test=10")
            output = Path(directory) / "pruned"
            output.mkdir()
            with patch("checkpoints.CHECKPOINT_ROOT", checkpoint_root):
                self.assertEqual(resolve_pretrained_checkpoint(cfg), checkpoint_root / "cifar100" / "resnet18.pt")
                result = prune(cfg, output)
            self.assertEqual(result["classes"], selected_classes(cfg))
            self.assertLessEqual(abs(result["runs"][0]["achieved_pruning_fraction"] - 0.25), 0.03)
            self.assertLess(result["runs"][0]["model"]["parameters"], result["baseline"]["parameters"])
            for override in ("dataset.class_subset=similar", "dataset.class_subset=distinct"):
                with self.assertRaisesRegex(ValueError, "all dataset classes"):
                    finetune(self.config(override, finetuning=True), Path(directory) / "invalid")


if __name__ == "__main__":
    unittest.main()
