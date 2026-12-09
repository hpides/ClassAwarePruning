"""Prepare a full-dataset baseline checkpoint from Torchvision ImageNet weights."""

import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
import torch

from data import NORMALIZATION, class_ids, make_loaders, model_num_classes
from evaluation import accuracy
from models import MODELS, build_model
from pruning.gpu_tracking import GPUTracker
from training import fit


def run(cfg, output):
    if not cfg.training.train or not cfg.training.use_pretrained_model or cfg.model.pretrained_weights_path:
        raise ValueError("Baseline preparation requires training.train=true, training.use_pretrained_model=true "
                         "and model.pretrained_weights_path=null to start from ImageNet weights.")
    if cfg.selected_classes is not None or cfg.dataset.get("class_subset") is not None:
        raise ValueError("Use selected_classes=null and dataset.class_subset=null (if present) "
                         "to prepare a baseline on all dataset classes.")
    if not 0 < cfg.dataset.val_split < 1:
        raise ValueError("dataset.val_split must be between 0 and 1.")
    if min(cfg.training.batch_size_train, cfg.training.batch_size_test) < 1:
        raise ValueError("Training and test batch sizes must be positive.")
    if cfg.training.epochs is not None and (type(cfg.training.epochs) is not int or cfg.training.epochs < 1):
        raise ValueError("training.epochs must be a positive integer or null.")
    if type(cfg.training.patience) is not int or cfg.training.patience < 1:
        raise ValueError("training.patience must be a positive integer.")
    if not isfinite(cfg.training.lr) or cfg.training.lr <= 0:
        raise ValueError("training.lr must be positive and finite.")
    size = cfg.dataset.image_size
    if cfg.model.name == "vit_b_16" and size not in (None, 224):
        raise ValueError("ViT-B/16 requires 224-pixel inputs.")
    if size is not None and size < (32 if cfg.model.name == "vgg16" else 1):
        raise ValueError("dataset.image_size is too small for this model.")
    fraction, cap = cfg.dataset.subsample_ratio, cfg.dataset.subsample_size_per_class
    if (fraction is not None and not 0 < fraction <= 1) or (cap is not None and cap < 1):
        raise ValueError("Use a positive per-class sample cap or a fraction in (0, 1].")

    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable. Check your PyTorch build and NVIDIA driver.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best.pt"
    if checkpoint.exists() or (output / "metrics.json").exists():
        raise FileExistsError(f"{output} already contains baseline results. Choose a new hydra.run.dir.")

    torch.manual_seed(cfg.seed)
    data = make_loaders(cfg, calibrate=False, samples_per_class=1)
    model = build_model(cfg.model.name, model_num_classes(cfg), pretrained=True,
                        imagenette_head=cfg.dataset.name == "imagenette" and not cfg.dataset.use_imagenet_labels)
    model.to(device)
    tracker = GPUTracker(cfg.evaluation.track_gpu, device)
    print(f"Fine-tuning {cfg.model.name} on {cfg.dataset.name}, {len(class_ids(cfg))} classes, "
          f"{data.image_size}x{data.image_size} inputs, device={device}", flush=True)
    start = perf_counter()
    training = tracker.record(fit, model, data.train, data.validation, device, cfg.training,
                              checkpoint_path=checkpoint)
    seconds = perf_counter() - start
    # fit restores the best validation epoch. Test data never selects the checkpoint.
    with tracker.measure() as test_gpu:
        test_accuracy = accuracy(model, data.subset_test, device)
    mean, std = NORMALIZATION.get(cfg.dataset.name, NORMALIZATION["imagenet"])
    report = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "model": cfg.model.name, "dataset": cfg.dataset.name, "device": str(device),
        "initial_weights": str(MODELS[cfg.model.name][1]),
        "classes": class_ids(cfg), "image_size": data.image_size,
        "normalization": {"mean": mean, "std": std},
        "train_samples": len(data.train.dataset), "validation_samples": len(data.validation.dataset),
        "test_samples": len(data.subset_test.dataset),
        "training": training, "training_seconds": seconds, "checkpoint": str(checkpoint.resolve()),
        "test_accuracy_pct": test_accuracy,
        **tracker.metadata,
    }
    if test_gpu is not None:
        report["test_gpu"] = test_gpu
    temporary = output / "metrics.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "metrics.json")
    print(f"Best epoch {training['best_epoch']} | validation {training['validation_accuracy_pct']:.2f}% | "
          f"test {report['test_accuracy_pct']:.2f}% | checkpoint {checkpoint.resolve()}", flush=True)
    return report


@hydra.main(config_path="config", config_name="finetune", version_base=None)
def main(cfg):
    run(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()
