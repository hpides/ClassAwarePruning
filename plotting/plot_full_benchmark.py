"""Plot accuracy and latency grids for each dataset subset, including partial sweeps."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from plot_smoke import method_key, plot_grid, read_points

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import SUBSETS


def subset_key(dataset, subset, classes):
    if subset:
        return f"{dataset}-{subset}"
    if dataset == "imagenet" and classes:
        for name, ids in SUBSETS.items():
            if set(classes) == set(ids):
                return f"{dataset}-{name}"
    if classes:
        signature = sha256(json.dumps(sorted(classes)).encode()).hexdigest()[:10]
        return f"{dataset}-classes-{signature}"
    return dataset


def case_key(case):
    subset = subset_key(case["dataset"], case.get("dataset.class_subset"), case.get("selected_classes"))
    method = method_key({"name": case["pruning"], "variant": case.get("pruning.variant", "ab"),
                         "attribution": case.get("pruning.attribution", "taylor")})
    return subset, (case["model"], method)


def read_manifest(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return []
    except json.JSONDecodeError:
        # A running launcher can be rewriting the manifest when the plotter reads it.
        print(f"Could not read {path.name}. Plotting available metrics.", file=sys.stderr)
        return []


def plot_benchmark(sweep, *, degree="effective", dpi=150):
    sweep = Path(sweep).resolve()
    points, unsupported, failed = defaultdict(list), defaultdict(dict), defaultdict(dict)
    finished = {entry["run"]: entry for entry in read_manifest(sweep / "runs.json")}
    for path in sorted(sweep.glob("*/metrics.json")):
        if not path.parent.name.isdecimal():
            continue
        run = int(path.parent.name)
        report = json.loads(path.read_text())
        dataset = report["config"]["dataset"]
        subset = subset_key(dataset["name"], dataset.get("class_subset"), report.get("classes"))
        points[subset].extend({"dataset_subset": subset, **point} for point in read_points(report, run, path))
        if finished.get(run, {}).get("exit_code"):
            cfg = report["config"]
            failed[subset][(cfg["model"]["name"], method_key(cfg["pruning"]))] = run

    for entry in finished.values():
        if entry["exit_code"] and not (sweep / f"{entry['run']:04d}" / "metrics.json").is_file():
            overrides = {key: json.loads(value) if value.startswith(('"', '[')) or value == "null" else value
                         for arg in entry.get("command", []) if "=" in arg
                         for key, value in [arg.split("=", 1)]}
            subset, pair = case_key(overrides)
            failed[subset][pair] = entry["run"]
    for case in read_manifest(sweep / "skipped.json"):
        subset, pair = case_key(case)
        unsupported[subset][pair] = case["reason"]

    paths = []
    for subset, rows in sorted(points.items()):
        if not any(row["test_accuracy_pct"] is not None for row in rows):
            continue
        models = {row["model"] for row in rows} | {model for model, _ in failed[subset]}
        skipped = {pair: reason for pair, reason in unsupported[subset].items() if pair[0] in models}
        paths.extend(plot_grid(sweep.name, sweep / "plots" / subset, rows, skipped, failed[subset],
                               label=subset, degree=degree, dpi=dpi))
    if not paths:
        raise ValueError(f"No post-retraining test measurements found in {sweep}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--degree", choices=("effective", "physical"), default="effective")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    plot_benchmark(args.sweep, degree=args.degree, dpi=args.dpi)


if __name__ == "__main__":
    main()
