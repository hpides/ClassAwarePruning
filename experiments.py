"""Preview or execute isolated benchmark runs using the main.py CLI."""

import argparse
from datetime import datetime
from itertools import product
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import mkdtemp

SIMILAR = [724, 628, 484, 576, 625, 814, 472, 780, 554, 871]
DISTINCT = [985, 483, 812, 924, 107, 398, 970, 51, 145, 916]
SUBSETS = {"similar": SIMILAR, "distinct": DISTINCT}
PAPER_MODELS = ["vgg16", "resnet18"]
STANDARD = {"dataset": "imagenet", "training.use_pretrained_model": True, "dataset.subsample_size_per_class": 500}
RATIOS = {
    "unstructured_magnitude": [0, 0.33, 0.67, 0.9, 0.95, 0.97, 0.99],
    "ocap": [0.9, 0.93, 0.97, 0.99, 0.993, 0.997, 0.999, 0.9993, 0.9997, 0.9999],
    **dict.fromkeys(("ln_structured", "lrp", "torchpruner", "random"), [i / 10 for i in range(10)] + [0.99]),
}
PRIMARY = ["unstructured_magnitude", "ln_structured", "lrp", "torchpruner", "ocap"]
BENCHMARK_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
PRESET_NAMES = {
    **{str(3 * index + offset): f"{method}-{subset}"
       for index, method in enumerate(PRIMARY)
       for offset, subset in enumerate(("distinct", "similar", "amount"), start=1)},
    "16": "random-distinct",
    "17": "random-similar",
    "18": "layer-sparsity",
    "19": "pruning-speed",
    "20": "sanity",
    "21": "distillation",
    "22": "batch-size",
    "23": "ocap-samples",
    "24": "batch-size-one",
    "25": "no-retraining",
    "26": "vit",
    "27": "catro",
    "28": "mobilenet-smoke",
    "29": "efficientnet-smoke",
}
EXTRA_PRESETS = ("paper", "class-counts", "smoke", "smoke-all", "smoke-gtsrb", "finetune-gtsrb",
                 "finetune-cifar100", "cifar100-similar", "cifar100-distinct", "pruning-curve", "dataset-smoke",
                 "full-benchmark")
SMOKE_CONFIG = {
    "dataset": "synthetic", "selected_classes": [1, 3], "num_pruning_samples": 2,
    "training.use_pretrained_model": False, "training.retrain_after_pruning": False,
    "pruning.ratio_mode": "raw",
    "training.batch_size_test": 2, "pruning.batch_size": 2, "pruning.pruning_ratio": 0.25,
}


def spaced_classes(count):
    return [999 * i // (count - 1) for i in range(count)]


def grid_runs(base, grid):
    for values in product(*grid.values()):
        yield {**base, **dict(zip(grid, values))}


def study_grid(method, class_sets, ratios=None, **extra):
    return grid_runs(STANDARD, {
        "model": PAPER_MODELS, "pruning": [method], "selected_classes": class_sets,
        "pruning.pruning_ratio": RATIOS[method] if ratios is None else ratios, **extra,
    })


def model_method_matrix():
    from pruning import method_incompatibility

    config_dir = Path(__file__).with_name("config")
    models = sorted(path.stem for path in (config_dir / "model").glob("*.yaml"))
    methods = [{"pruning": path.stem} for path in sorted((config_dir / "pruning").glob("*.yaml"))]
    methods.extend({"pruning": "torchpruner", "pruning.attribution": metric} for metric in ("apoz", "sensitivity"))
    methods.append({"pruning": "ocap", "pruning.variant": "fr"})
    runs, skipped = [], []
    for model, method in product(models, methods):
        config = {"model": model, **method}
        reason = method_incompatibility(model, method["pruning"])
        if reason:
            skipped.append({**config, "reason": reason})
        else:
            runs.append(config)
    return runs, skipped


def smoke_matrix(*, dataset="synthetic"):
    base = {
        **SMOKE_CONFIG,
        "dataset": dataset,
        "training.train": False,
        "replace_last_layer": False,
        "evaluation.pruning_smoke_test": True,
    }
    if dataset == "gtsrb":
        base.update({
            "dataset.download": True,
            "training.retrain_after_pruning": True,
            "training.retrain_epochs": 1,
            "evaluation.pruning_smoke_test": False,
            "evaluation.retraining_smoke_test": True,
        })

    combinations, skipped = model_method_matrix()
    runs = []
    for config in combinations:
        ratio = 0.75 if config["pruning"] == "ocap" and "pruning.variant" not in config else 0.25
        run = {**base, **config, "pruning.pruning_ratio": ratio}
        if dataset == "gtsrb":
            run["training.batch_size_train"] = 8 if config["model"] == "vit_b_16" else 32
        runs.append(run)
    return runs, skipped


OPT_IN_METHODS = {"cap", "random", "unstructured_random"}


def cifar100_matrix(subset):
    """Use the supported model/method matrix with the standard evaluation path."""
    if subset not in {"similar", "distinct"}:
        raise ValueError("Choose the similar or distinct CIFAR-100 subset.")
    combinations, skipped = model_method_matrix()
    base = {
        "dataset": "cifar100", "dataset.download": True, "dataset.class_subset": subset,
        "selected_classes": None, "training.use_pretrained_model": True, "training.train": False,
        "training.retrain_after_pruning": True, "training.retrain_epochs": 5,
        "training.batch_size_train": 16, "training.batch_size_test": 16, "pruning.batch_size": 16,
        "pruning.pruning_ratio": [0, .25, .5, .75, .9], "replace_last_layer": True,
    }
    return [{**base, **combination} for combination in combinations], skipped


def dataset_subset_cases():
    for dataset, subset in product(("gtsrb", "imagenet", "cifar100"), ("distinct", "similar")):
        if dataset == "imagenet":
            yield {"dataset": dataset, "selected_classes": SUBSETS[subset]}
        else:
            yield {"dataset": dataset, "dataset.class_subset": subset, "dataset.download": True}


def full_benchmark_matrix():
    combinations, skipped = model_method_matrix()
    base = {
        "training.use_pretrained_model": True, "training.train": False,
        "training.retrain_after_pruning": True, "training.retrain_epochs": None, "training.patience": 10,
        "training.batch_size_train": 16, "training.batch_size_test": 16, "pruning.batch_size": 16,
        "replace_last_layer": True, "num_pruning_samples": 25, "pruning.ratio_mode": "target",
        "pruning.pruning_ratio": [percent / 100 for percent in range(0, 100, 5)] + [0.99],
        "evaluation.track_gpu": True, "evaluation.save_models": True,
    }
    return (
        [{**base, **dataset, **combination} for dataset, combination in product(dataset_subset_cases(), combinations)],
        [{**dataset, **combination} for dataset, combination in product(dataset_subset_cases(), skipped)],
    )


def preset(name, retrain_control=False):
    if name == "dataset-smoke":
        base = {
            "model": "resnet18", "pruning": "torchpruner", "pruning.attribution": "taylor",
            "pruning.ratio_mode": "target", "pruning.pruning_ratio": 0.30,
            "training.use_pretrained_model": True, "training.train": False,
            "training.retrain_after_pruning": True, "training.retrain_epochs": 5,
            "training.batch_size_train": 16, "training.batch_size_test": 16,
            "replace_last_layer": True, "num_pruning_samples": 8,
            "dataset.subsample_size_per_class": 64,
        }
        for dataset in dataset_subset_cases():
            yield {**base, **dataset}
        return
    if name == "pruning-curve":
        yield {
            "dataset": "cifar100", "dataset.download": True,
            "model": "resnet50", "pruning": "ocap", "num_pruning_samples": 25,
            "training.train": False, "training.retrain_after_pruning": False,
            "replace_last_layer": False, "evaluation.pruning_curve": True,
            "pruning.pruning_ratio": [percent / 100 for percent in range(0, 101, 5)],
        }
        return
    if name in {"finetune-gtsrb", "finetune-cifar100"}:
        config_dir = Path(__file__).with_name("config")
        for path in sorted((config_dir / "model").glob("*.yaml")):
            yield {"model": path.stem, "dataset": name.removeprefix("finetune-")}
        return

    for method in RATIOS:
        prefix = method + "-"
        if name.startswith(prefix) and name.removeprefix(prefix) in {"distinct", "similar", "amount"}:
            subset = name.removeprefix(prefix)
            classes = spaced_classes(50) if subset == "amount" else SUBSETS[subset]
            yield from study_grid(method, [classes])
            return

    if name in {"paper", "class-counts"}:
        counts = spaced_classes(30)
        subsets = list(SUBSETS.values()) if name == "paper" else [counts[:n] for n in (3, 10, 30)]
        methods = RATIOS if name == "paper" else ("ln_structured", "torchpruner", "lrp", "ocap")
        # With the default split, this leaves 500 training images per class.
        for method in methods:
            yield from study_grid(method, subsets, **{"dataset.subsample_size_per_class": [555]})
    elif name in {"layer-sparsity", "pruning-speed"}:
        choices = {"ln_structured": 0.489, "lrp": 0.348, "torchpruner": 0.375, "unstructured_magnitude": 0.5}
        models = ["resnet18"] if name == "layer-sparsity" else PAPER_MODELS
        for subset, classes in SUBSETS.items():
            for method, ratio in {**choices, "ocap": 0.9845 if subset == "similar" else 0.99}.items():
                yield from study_grid(method, [classes], [ratio], model=models)
    elif name == "sanity":
        for method in PRIMARY:
            yield from study_grid(method, list(SUBSETS.values()), [0.5],
                                  **{"training.batch_size_train": [32], "training.batch_size_test": [32]})
    elif name == "distillation":
        yield from study_grid("ln_structured", list(SUBSETS.values()), model=["resnet18"],
                              use_knowledge_distillation=[True])
    elif name in {"batch-size", "batch-size-one"}:
        for method in ("ln_structured", "torchpruner"):
            yield from study_grid(method, [[10, 20, 30, 40]], [0.3, 0.5, 0.9], **{
                "dataset.subsample_size_per_class": [300],
                "training.batch_size_train": [1] if name == "batch-size-one" else [128, 64],
            })
    elif name == "ocap-samples":
        yield from study_grid("ocap", [spaced_classes(10)], model=["resnet18"],
                              num_pruning_samples=[10, 20, 30, 50, 100, 200, 500])
    elif name == "no-retraining":
        ratios = dict.fromkeys(("catro", "lrp", "torchpruner", "random"), BENCHMARK_RATIOS)
        ratios.update(ln_structured=[0, *BENCHMARK_RATIOS],
                      ocap=[0.9, 0.97, 0.99, 0.997, 0.9997, 0.9999],
                      unstructured_magnitude=[0.1, 0.33, 0.5, 0.67, 0.9, 0.99])
        for method, values in ratios.items():
            yield from study_grid(method, list(SUBSETS.values()), values,
                                  **{"training.retrain_after_pruning": [retrain_control]})
    elif name == "vit":
        for method, ratios in (("ln_structured", [0, 0.1, 0.25, 0.5, 0.75, 0.9]),
                               ("ocap", [0.98, 0.99, 0.995, 0.997, 0.999, 0.9999])):
            yield from study_grid(method, list(SUBSETS.values()), ratios, model=["vit_b_16"],
                                  **{"training.retrain_after_pruning": [False], "training.batch_size_test": [16]})
    elif name == "catro":
        yield from study_grid("catro", list(SUBSETS.values()), [0, *BENCHMARK_RATIOS])
    else:
        models = {"smoke": "resnet18", "mobilenet-smoke": "mobilenetv2", "efficientnet-smoke": "efficientnet_b0"}
        methods = ["ln_structured", "catro"] if name != "smoke" else [*PRIMARY, "catro", "random"]
        yield from grid_runs({**SMOKE_CONFIG, "model": models[name]}, {"pruning": methods})


def parse_grid(items):
    grid = {}
    for item in items:
        key, separator, raw = item.partition("=")
        if not separator or not key or key in grid:
            raise ValueError(f"Expected a unique KEY=JSON_LIST, got {item!r}.")
        choices = json.loads(raw)
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"Grid dimension {key!r} must be a nonempty JSON list.")
        grid[key] = choices
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--experiment", help="Preset name or legacy experiment number")
    source.add_argument("--grid", action="append", metavar="KEY=JSON_LIST", help="Repeat to sweep multiple dimensions")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="Apply a Hydra override to every run")
    parser.add_argument("--list", action="store_true", help="List available presets")
    parser.add_argument("--execute", action="store_true", help="Launch the runs. Default is a dry run.")
    parser.add_argument("--reverse", action="store_true", help="Run jobs in reverse order, keeping their original IDs")
    parser.add_argument("--job-range", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="Run an inclusive range of original job IDs after applying pruning filters")
    parser.add_argument("--exclude-pruning", action="append", default=[], metavar="METHOD",
                        help="Exclude a pruning method from the sweep. Repeat for multiple methods.")
    parser.add_argument("--include-pruning", action="append", default=[], metavar="METHOD",
                        help="Opt into cap, random or unstructured_random in a comparison or full-benchmark preset.")
    parser.add_argument("--retrain-control", action="store_true", help="Enable retraining in the no-retraining preset")
    parser.add_argument("--output", type=Path, help="Parent directory for the sweep results")
    parser.add_argument("--data-dir", type=Path, help="Parent directory of the dataset folders")
    parser.add_argument("--checkpoint-dir", type=Path, help="Parent directory for pruned model checkpoints")
    errors = parser.add_mutually_exclusive_group()
    errors.add_argument("--fail-fast", action="store_true", help="Stop at the first failed run")
    errors.add_argument("--continue-on-error", action="store_true", help="Continue after failures (default)")
    args = parser.parse_args()
    if args.list:
        for number, name in PRESET_NAMES.items():
            print(f"{number:>2}  {name}")
        print("\n".join(EXTRA_PRESETS))
        return 0

    name = PRESET_NAMES.get(args.experiment, args.experiment) or "paper"
    if args.retrain_control and (name != "no-retraining" or args.grid):
        parser.error("--retrain-control requires --experiment no-retraining")
    if name not in {*PRESET_NAMES.values(), *EXTRA_PRESETS}:
        parser.error(f"Unknown preset {name!r}. See --list.")
    skipped = []
    try:
        if args.grid:
            runs = list(grid_runs({}, parse_grid(args.grid)))
        elif name in {"smoke-all", "smoke-gtsrb"}:
            runs, skipped = smoke_matrix(dataset="gtsrb" if name == "smoke-gtsrb" else "synthetic")
        elif name in {"cifar100-similar", "cifar100-distinct"}:
            runs, skipped = cifar100_matrix(name.removeprefix("cifar100-"))
        elif name == "full-benchmark":
            runs, skipped = full_benchmark_matrix()
        else:
            runs = list(preset(name, args.retrain_control))
    except ValueError as exc:
        parser.error(str(exc))
    included = set(args.include_pruning)
    opt_in_comparison = name in {"cifar100-similar", "cifar100-distinct", "full-benchmark"}
    if included and (not opt_in_comparison or included - OPT_IN_METHODS):
        parser.error("--include-pruning accepts cap, random or unstructured_random on comparison and full-benchmark presets.")
    excluded = set(args.exclude_pruning)
    if opt_in_comparison:
        excluded |= OPT_IN_METHODS - included
    if excluded:
        known = {case.get("pruning") for case in [*runs, *skipped]}
        if excluded - known:
            parser.error(f"Pruning methods not in this sweep: {', '.join(sorted(excluded - known))}")
        runs = [case for case in runs if case.get("pruning") not in excluded]
        skipped = [case for case in skipped if case.get("pruning") not in excluded]
        if not runs:
            parser.error("No runs remain after excluding pruning methods.")
    jobs = list(enumerate(runs, 1))
    if args.job_range:
        first, last = args.job_range
        if not 1 <= first <= last <= len(jobs):
            parser.error(f"--job-range requires 1 <= FIRST <= LAST <= {len(jobs)}")
        jobs = jobs[first - 1:last]
    if args.reverse:
        jobs.reverse()
    finetuning = name in {"finetune-gtsrb", "finetune-cifar100"} and not args.grid
    if finetuning and args.checkpoint_dir:
        parser.error("Use --output to place baseline fine-tuning checkpoints and metrics together.")
    entrypoint = Path(__file__).with_name("finetune.py" if finetuning else "main.py").resolve()
    prefix = f"{'grid' if args.grid else name}-{datetime.now():%Y%m%d-%H%M%S}-"
    destination = (args.output or Path("outputs") / "sweeps").absolute()
    if args.execute:
        destination.mkdir(parents=True, exist_ok=True)
        sweep = Path(mkdtemp(prefix=prefix, dir=destination))
    else:
        sweep = destination / (prefix + "preview")
    print(f"{len(jobs)} runs | {'execute' if args.execute else 'dry run'} | {sweep}", flush=True)
    if skipped:
        for case in skipped:
            method = case.get("pruning.attribution", case["pruning"])
            dataset = f"{case['dataset']} / " if name == "full-benchmark" else ""
            print(f"Skipped {dataset}{case['model']} / {method} ({case['reason']})")
        if args.execute:
            (sweep / "skipped.json").write_text(json.dumps(skipped, indent=2) + "\n")

    def override(key, value):
        return f"{key}={json.dumps(value, separators=(',', ':'))}"

    results = []
    for index, config in jobs:
        output = sweep / f"{index:04d}"
        if args.data_dir:
            config = {**config, "dataset.root": str(args.data_dir.expanduser().resolve() / config.get("dataset", "imagenet"))}
        if args.checkpoint_dir:
            checkpoint_dir = args.checkpoint_dir.expanduser().resolve() / sweep.name / output.name
            config = {**config, "evaluation.save_models": True, "evaluation.checkpoint_dir": str(checkpoint_dir)}
        command = [sys.executable, "-u", str(entrypoint), *[override(key, value) for key, value in config.items()],
                   override("run_name", f"{sweep.name}-{output.name}"), *args.overrides,
                   override("hydra.run.dir", str(output))]
        print(shlex.join(command), flush=True)
        if args.execute:
            result = subprocess.run(command, check=False)
            results.append({"run": index, "exit_code": result.returncode, "command": command, "output": str(output)})
            if finetuning:
                results[-1]["model"] = config["model"]
                if result.returncode == 0:
                    results[-1]["checkpoint"] = str(output / "best.pt")
            (sweep / "runs.json").write_text(json.dumps(results, indent=2) + "\n")
            if result.returncode and args.fail_fast:
                break
    if args.execute:
        (sweep / "runs.json").write_text(json.dumps(results, indent=2) + "\n")
        failed = sum(result["exit_code"] != 0 for result in results)
        summary = f"{len(results) - failed} succeeded, {failed} failed"
        if skipped:
            summary += f", {len(skipped)} unsupported"
        print(summary)
        return int(bool(failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
