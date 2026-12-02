from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hydra import compose, initialize_config_dir
from PIL import Image

from data import make_loaders


class DataTests(unittest.TestCase):
    def test_imagefolder_uses_holdout_and_preserves_class_order(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for split, count in (("train", 4), ("val", 2)):
                for label in range(3):
                    folder = root / split / f"class{label}"
                    folder.mkdir(parents=True)
                    for index in range(count):
                        Image.new("RGB", (32, 32), color=(100 * label, index, 0)).save(folder / f"{index}.png")
            config = (Path(__file__).resolve().parents[1] / "config").as_posix()
            with initialize_config_dir(config_dir=config, version_base=None):
                cfg = compose(config_name="config", overrides=[
                    "model=resnet18", f"dataset.root={root}", "dataset.image_size=32",
                    "training.use_pretrained_model=false", "training.train=true", "selected_classes=[2,0]",
                    "pruning.batch_size=1",
                ])
            data = make_loaders(cfg, calibrate=True, samples_per_class=2)
            self.assertEqual(data.classes, [2, 0])
            self.assertEqual(data.calibration_counts, {2: 2, 0: 2})
            self.assertEqual(sorted(int(labels.item()) for _, labels in data.calibration), [0, 0, 2, 2])
            self.assertEqual(sorted(next(iter(data.subset_test))[1].tolist()), [0, 0, 1, 1])
            self.assertTrue(set(data.train.dataset.indices).isdisjoint(data.validation.dataset.indices))
            self.assertTrue(set(data.calibration.dataset.indices).issubset(data.subset_train.dataset.indices))


if __name__ == "__main__":
    unittest.main()
