"""Dataset splits and class mappings shared by training, calibration and evaluation."""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from random import Random

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

from models import IMAGENETTE_ROWS

NORMALIZATION = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "cifar10": ((0.4940607, 0.4850613, 0.45037037), (0.20085774, 0.19870903, 0.20153421)),
    # Keep ImageNet normalization when transferring the pretrained backbones.
    "cifar100": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "gtsrb": ((0.3403, 0.3121, 0.3214), (0.2724, 0.2608, 0.2669)),
}


class LabeledSubset(Subset):
    def __init__(self, dataset, indices, label_map):
        super().__init__(dataset, indices)
        self.label_map = label_map

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return image, self.label_map[int(label)]

    def __getitems__(self, indices):
        return [self[index] for index in indices]


@dataclass
class Loaders:
    train: DataLoader | None
    validation: DataLoader | None
    subset_train: DataLoader
    subset_validation: DataLoader
    subset_test: DataLoader
    calibration: DataLoader | None
    classes: list[int]
    calibration_counts: dict[int, int]
    image_size: int


def class_ids(cfg):
    if cfg.dataset.name == "imagenette" and cfg.dataset.use_imagenet_labels:
        return list(IMAGENETTE_ROWS)
    return list(range(cfg.dataset.num_classes))


def selected_classes(cfg):
    subset = cfg.dataset.get("class_subset")
    if subset is not None:
        if cfg.selected_classes is not None:
            raise ValueError("Set either selected_classes or dataset.class_subset, not both.")
        subsets = cfg.dataset.get("subsets", {})
        if subset not in subsets:
            raise ValueError(f"Unknown class subset {subset!r} for {cfg.dataset.name}; choose from {list(subsets)}.")
        return list(subsets[subset])
    if cfg.selected_classes is not None:
        return list(cfg.selected_classes)
    if cfg.dataset.name == "imagenet":
        return [10, 20, 30]
    return class_ids(cfg)


def model_num_classes(cfg):
    if cfg.dataset.name == "imagenette" and cfg.dataset.use_imagenet_labels:
        return 1000
    return cfg.dataset.num_classes


def load_datasets(cfg, size):
    name = cfg.dataset.name
    if name == "synthetic":
        generator = torch.Generator().manual_seed(cfg.seed)
        labels = torch.arange(cfg.dataset.num_classes).repeat(4)
        shape = (len(labels), 3, size, size)
        train = TensorDataset(torch.randn(shape, generator=generator), labels)
        test = TensorDataset(torch.randn(shape, generator=generator), labels)
        return train, test, labels.tolist(), labels.tolist()

    root = Path(cfg.dataset.root or Path("data") / name).expanduser()
    mean, std = NORMALIZATION["imagenet" if name == "imagenette" else name]
    normalize = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    evaluation = transforms.Compose([transforms.Resize((size, size)), *normalize])
    augment = ([transforms.RandomCrop(32, padding=4), transforms.Resize((size, size))]
               if name == "cifar100" else [transforms.RandomResizedCrop(size)])
    if name != "gtsrb":
        augment.append(transforms.RandomHorizontalFlip())
    training = transforms.Compose([*augment, *normalize]) if cfg.training.use_data_augmentation else evaluation
    download = cfg.dataset.download

    if name == "imagenet":
        train = datasets.ImageFolder(root / "train", transform=training)
        test = datasets.ImageFolder(root / "val", transform=evaluation)
        if train.class_to_idx != test.class_to_idx:
            raise ValueError("ImageNet train and val must contain the same class directories.")
        if cfg.training.use_pretrained_model and not cfg.model.pretrained_weights_path and len(train.classes) != 1000:
            raise ValueError("ImageNet pretrained weights require all 1000 ImageNet class directories.")
        return train, test, train.targets, test.targets
    if name in {"cifar10", "cifar100"}:
        factory = datasets.CIFAR100 if name == "cifar100" else datasets.CIFAR10
        train = factory(root, train=True, transform=training, download=download)
        test = factory(root, train=False, transform=evaluation, download=download)
        return train, test, train.targets, test.targets
    if name == "imagenette":
        # torchvision's download raises when the extracted archive already exists.
        download = download and not (root / "imagenette2").is_dir()
        train = datasets.Imagenette(root, split="train", transform=training, download=download)
        test = datasets.Imagenette(root, split="val", transform=evaluation, download=False)
        return train, test, [label for _, label in train._samples], [label for _, label in test._samples]
    if name == "gtsrb":
        train = datasets.GTSRB(root, split="train", transform=training, download=download)
        test = datasets.GTSRB(root, split="test", transform=evaluation, download=download)
        return train, test, [label for _, label in train._samples], [label for _, label in test._samples]
    raise ValueError(f"Unknown dataset {name!r}.")


def group_indices(labels, rng, cap, fraction):
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    for label, indices in groups.items():
        rng.shuffle(indices)
        limit = cap if cap is not None else max(1, int(len(indices) * fraction))
        groups[label] = indices[:limit]
    return groups


def make_loaders(cfg, *, calibrate, samples_per_class):
    size = cfg.dataset.image_size or (
        224 if cfg.model.name == "vit_b_16" or cfg.dataset.name in ("imagenet", "imagenette") else 32
    )
    train_data, test_data, train_labels, test_labels = load_datasets(cfg, size)
    eval_train_data = copy(train_data)
    if hasattr(eval_train_data, "transform"):
        mean, std = NORMALIZATION.get(cfg.dataset.name, NORMALIZATION["imagenet"])
        eval_train_data.transform = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean, std),
        ])

    rng = Random(cfg.seed)
    cap, fraction = cfg.dataset.subsample_size_per_class, cfg.dataset.subsample_ratio
    train_groups = group_indices(train_labels, rng, cap, fraction or 1)
    test_groups = group_indices(test_labels, rng, cap, fraction or 1)
    val_groups = {}
    for label, group in train_groups.items():
        count = min(len(group) - 1, max(1, int(len(group) * cfg.dataset.val_split)))
        val_groups[label], train_groups[label] = group[:count], group[count:]

    ids = class_ids(cfg)
    classes = selected_classes(cfg)
    raw_classes = [ids.index(label) for label in classes]
    subset_labels = dict(zip(raw_classes, range(len(classes))))
    full_labels = dict(enumerate(ids))

    def indices_for(groups, keys):
        indices = [index for key in keys for index in groups.get(key, ())]
        rng.shuffle(indices)
        return indices

    def loader(dataset, indices, labels, batch_size, shuffle=False):
        return DataLoader(LabeledSubset(dataset, indices, labels), batch_size=batch_size,
                          num_workers=cfg.dataset.num_workers, shuffle=shuffle and bool(indices),
                          generator=torch.Generator().manual_seed(cfg.seed))

    for split, groups in (("train", train_groups), ("test", test_groups)):
        missing = [ids[raw] for raw in raw_classes if not groups.get(raw)]
        if missing:
            raise ValueError(f"Missing selected classes in {split} split: {missing}")
    if cfg.training.retrain_after_pruning and not any(val_groups.get(raw) for raw in raw_classes):
        raise ValueError("Subset validation is empty. Increase the training samples per class.")

    batch_train, batch_test = cfg.training.batch_size_train, cfg.training.batch_size_test
    train = validation = None
    if cfg.training.train:
        train = loader(train_data, indices_for(train_groups, range(len(ids))),
                       full_labels, batch_train, shuffle=True)
        validation = loader(eval_train_data, indices_for(val_groups, range(len(ids))), full_labels, batch_test)
        if not len(validation.dataset):
            raise ValueError("Base training requires a nonempty validation split.")

    subset_train = loader(train_data, indices_for(train_groups, raw_classes), subset_labels, batch_train, shuffle=True)
    subset_val = loader(eval_train_data, indices_for(val_groups, raw_classes), subset_labels, batch_test)
    subset_test = loader(test_data, indices_for(test_groups, raw_classes), subset_labels, batch_test)
    calibration = None
    counts = {}
    if calibrate:
        groups = {raw: train_groups[raw][:samples_per_class] for raw in raw_classes}
        counts = {ids[raw]: len(group) for raw, group in groups.items()}
        calibration = loader(eval_train_data, indices_for(groups, raw_classes), full_labels,
                             cfg.pruning.batch_size or batch_train)
    return Loaders(train, validation, subset_train, subset_val, subset_test, calibration, classes, counts, size)
