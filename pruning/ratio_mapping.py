"""Portable, measured mappings from algorithm ratios to parameter reduction."""

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from checkpoints import CHECKPOINT_ROOT, sha256

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "pruning_mapping.json"
TOLERANCE = 0.03
MAX_ATTEMPTS = 12


def context(config, classes, calibration_counts, baseline, checkpoint_digest):
    """Match conditions that affect selection, independent of server paths."""
    dataset = config["dataset"]
    training = config["training"]
    pruning = {key: value for key, value in config["pruning"].items()
               if key not in {"pruning_ratio", "ratio_mode", "mapping_path", "samples_per_class"}}
    pruning["batch_size"] = pruning.get("batch_size") or training["batch_size_train"]
    return {
        "dataset": {key: dataset.get(key) for key in
                    ("name", "num_classes", "image_size", "val_split", "subsample_ratio",
                     "subsample_size_per_class", "use_imagenet_labels")},
        "classes": list(classes),
        "calibration_samples_per_class": {str(key): value for key, value in calibration_counts.items()},
        "seed": config["seed"],
        "model": config["model"]["name"],
        "skip_first_layers": config["model"]["skip_first_layers"],
        "checkpoint_sha256": checkpoint_digest,
        "imagenet_initialization": training["use_pretrained_model"] if checkpoint_digest is None else None,
        "base_training": {key: value for key, value in training.items() if not key.startswith("retrain")}
        if training["train"] else None,
        "random_vit_smoke_head": config["model"]["name"] == "vit_b_16"
        and checkpoint_digest is None and not training["use_pretrained_model"]
        and (config["evaluation"]["pruning_smoke_test"] or config["evaluation"]["retraining_smoke_test"]),
        "baseline_parameters": baseline,
        **({"narrowed_head": True} if config["replace_last_layer"] else {}),
        "pruning": pruning,
    }


class Mapping:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()

    def read(self):
        if not self.path.exists():
            return {"version": 1, "curves": []}
        data = json.loads(self.path.read_text())
        if data["version"] != 1:
            raise ValueError(f"Unsupported pruning mapping version in {self.path}")
        return data

    @staticmethod
    def curve(data, key):
        return next((curve for curve in data["curves"] if curve["context"] == key), None)

    def points(self, key):
        curve = self.curve(self.read(), key)
        return [] if curve is None else curve["points"]

    @contextmanager
    def update(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(self.path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self.read()
            yield data
            # Keep the grouped table compact while leaving each curve readable.
            curves = ",\n".join("    " + json.dumps(curve, allow_nan=False) for curve in data["curves"])
            with NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write('{\n  "version": 1,\n  "curves": [\n' + curves + '\n  ]\n}\n')
            try:
                temporary.replace(self.path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def merge(cls, data, key, points):
        curve = cls.curve(data, key)
        if curve is None:
            curve = {"context": key, "points": []}
            data["curves"].append(curve)
        by_ratio = {point["input_ratio"]: point for point in curve["points"]}
        by_ratio.update((point["input_ratio"], point) for point in points)
        curve["points"] = [by_ratio[ratio] for ratio in sorted(by_ratio)]


def initial_ratio(points, target):
    if target == 0:
        return 0.0
    exact = [point for point in points if point.get("target_fraction") == target
             and abs(point["achieved_fraction"] - target) <= TOLERANCE]
    if exact:
        return min(exact, key=lambda point: abs(point["achieved_fraction"] - target))["input_ratio"]
    if not points:
        return target
    nearest = min(points, key=lambda point: abs(point["achieved_fraction"] - target))
    if abs(nearest["achieved_fraction"] - target) <= TOLERANCE:
        return nearest["input_ratio"]
    ordered = sorted(points, key=lambda point: point["input_ratio"])
    for lower, upper in zip(ordered, ordered[1:]):
        low, high = lower["achieved_fraction"], upper["achieved_fraction"]
        if low < target < high:
            weight = (target - low) / (high - low)
            return lower["input_ratio"] + weight * (upper["input_ratio"] - lower["input_ratio"])
    if max(point["achieved_fraction"] for point in points) < target:
        return 1.0
    return nearest["input_ratio"]


def retry_ratio(measured, target):
    """Bracket using fresh measurements; fall back to sampling unexplored intervals."""
    below = [ratio for ratio, achieved in measured.items() if achieved < target]
    above = [ratio for ratio, achieved in measured.items() if achieved > target]
    tested = sorted(measured)
    brackets = [(a, b) for a, b in zip(tested, tested[1:])
                if (measured[a] - target) * (measured[b] - target) < 0 and b - a > 1e-6]
    if brackets:
        a, b = max(brackets, key=lambda pair: pair[1] - pair[0])
        return (a + b) / 2
    if below and 1.0 not in measured:
        return 1.0
    if above and 0.0 not in measured:
        return 0.0
    intervals = [(a, b) for a, b in zip(tested, tested[1:]) if b - a > 1e-6]
    if not intervals:
        return None
    a, b = max(intervals, key=lambda pair: pair[1] - pair[0])
    return (a + b) / 2


def import_sweep(sweep, mapping):
    """Import completed raw curves. Associate server paths with installed checkpoints."""
    digests = {}
    count = 0
    with mapping.update() as table:
        for entry in json.loads((sweep / "runs.json").read_text()):
            if entry["exit_code"]:
                continue
            path = sweep / f"{entry['run']:04d}" / "metrics.json"
            report = json.loads(path.read_text())
            config = report["config"]
            if not config["evaluation"].get("pruning_curve"):
                raise ValueError(f"Expected a raw pruning curve in {path}")
            checkpoint = config["model"].get("pretrained_weights_path")
            digest = None
            if checkpoint:
                source = Path(checkpoint)
                dataset, model = config["dataset"]["name"], config["model"]["name"]
                if not source.is_file() and tuple(source.parts[-3:]) == ("checkpoints", dataset, f"{model}.pt"):
                    source = CHECKPOINT_ROOT / dataset / f"{model}.pt"
                if source not in digests:
                    digests[source] = sha256(source)
                digest = digests[source]
            baseline = report["baseline"]["parameters"]
            key = context(config, report["classes"], report["calibration_samples_per_class"], baseline, digest)
            points = [{
                "input_ratio": row["requested_ratio"],
                "achieved_fraction": row["effective_parameter_reduction"],
                "removed_parameters": row["removed_parameters"],
                "masked_weights": row["masked_weights"],
                "source": f"{sweep.name}/{entry['run']:04d}",
            } for row in report["runs"]]
            Mapping.merge(table, key, points)
            count += len(points)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    print(f"Imported {import_sweep(args.sweep, Mapping(args.mapping))} measurements into {args.mapping}")


if __name__ == "__main__":
    main()
