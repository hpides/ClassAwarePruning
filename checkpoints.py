"""Copy baseline checkpoints out of a sweep and resolve dataset-specific weights."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

REPO_ROOT = Path(__file__).resolve().parent
CHECKPOINT_ROOT = REPO_ROOT / "checkpoints"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_sweep(sweep, destination=CHECKPOINT_ROOT):
    """Copy successful runs using local run numbers, even after moving servers."""
    sweep, destination = Path(sweep).resolve(), Path(destination).resolve()
    runs = json.loads((sweep / "runs.json").read_text())
    installed, seen = {}, set()
    for run in runs:
        if run["exit_code"] != 0:
            continue
        folder = sweep / f"{run['run']:04d}"
        metadata = json.loads((folder / "metrics.json").read_text())
        model, dataset = metadata["model"], metadata["dataset"]
        if not (REPO_ROOT / "config" / "model" / f"{model}.yaml").is_file():
            raise ValueError(f"Unknown model {model!r} in {folder}.")
        if not (REPO_ROOT / "config" / "dataset" / f"{dataset}.yaml").is_file():
            raise ValueError(f"Unknown dataset {dataset!r} in {folder}.")
        if run.get("model", model) != model or (dataset, model) in seen:
            raise ValueError(f"Mismatched or duplicate model in {folder}.")
        seen.add((dataset, model))
        source = folder / "best.pt"
        checksum = sha256(source)
        target = destination / dataset / f"{model}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha256(target) != checksum:
                raise FileExistsError(f"{target} already contains different weights. Choose another destination.")
        else:
            temporary = target.with_suffix(".pt.tmp")
            shutil.copy2(source, temporary)
            if sha256(temporary) != checksum:
                raise OSError(f"Checkpoint copy verification failed for {source}.")
            temporary.replace(target)
        # Keep the source report and a portable path to its original run.
        try:
            provenance = str(folder.relative_to(REPO_ROOT))
        except ValueError:
            provenance = str(folder)
        metadata.update(checkpoint=target.name, checkpoint_sha256=checksum, source_run=provenance)
        sidecar = target.with_suffix(".json")
        temporary = sidecar.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        temporary.replace(sidecar)
        installed[model] = target
        print(f"{dataset} / {model}: {target}", flush=True)
    if not installed:
        raise ValueError(f"No successful baseline runs found in {sweep}.")
    return installed


def resolve_pretrained_checkpoint(cfg):
    """Resolve experiment weights; baseline preparation deliberately bypasses this."""
    explicit = cfg.model.pretrained_weights_path
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    if not cfg.training.use_pretrained_model or cfg.dataset.name not in {"gtsrb", "cifar100"}:
        return None

    path = CHECKPOINT_ROOT / cfg.dataset.name / f"{cfg.model.name}.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Pretrained {'GTSRB' if cfg.dataset.name == 'gtsrb' else 'CIFAR-100'} checkpoint not found: {path}. "
            "Import a fine-tuning sweep with checkpoints.py, set model.pretrained_weights_path explicitly, "
            "or use training.use_pretrained_model=false for random initialization. "
            "Use finetune.py to prepare a new baseline from ImageNet weights."
        )
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        metadata = json.loads(sidecar.read_text())
        if metadata["model"] != cfg.model.name or metadata["dataset"] != cfg.dataset.name:
            raise ValueError(f"Checkpoint metadata does not match the requested model/dataset: {sidecar}")
        if metadata["classes"] != list(range(cfg.dataset.num_classes)):
            raise ValueError(f"The checkpoint must have the complete dataset classifier: {sidecar}")
        size = metadata["image_size"]
        if cfg.dataset.image_size is not None and cfg.dataset.image_size != size:
            raise ValueError(f"Checkpoint {path} was trained at {size}x{size}. "
                             f"Use dataset.image_size={size} or leave it null.")
        from data import NORMALIZATION

        expected = {key: list(value) for key, value in zip(("mean", "std"), NORMALIZATION[cfg.dataset.name])}
        if metadata["normalization"] != expected:
            raise ValueError(f"Checkpoint normalization differs from the dataset loader: {sidecar}")
        cfg.dataset.image_size = size
    return path.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path, help="Fine-tuning sweep containing runs.json and numbered run folders")
    parser.add_argument("--output", type=Path, default=CHECKPOINT_ROOT,
                        help="Destination root (default: Repo_v2/checkpoints)")
    args = parser.parse_args()
    install_sweep(args.sweep, args.output)


if __name__ == "__main__":
    main()
