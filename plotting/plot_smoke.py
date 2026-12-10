"""Plot measured pruning, post-retraining test accuracy and sample latency for a sweep.

Run from Repo_v2 with:
    python plotting/plot_smoke.py outputs/sweeps/<sweep>
"""

import argparse
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path

MODEL_ORDER = ["vgg16", "resnet18", "resnet50", "resnet152", "mobilenetv2", "efficientnet_b0", "vit_b_16"]
METHOD_ORDER = ["cap", "catro", "ocap:ab", "ocap:fr", "ln_structured", "lrp", "lrp_opt", "random",
                "torchpruner:taylor", "torchpruner:apoz", "torchpruner:sensitivity",
                "unstructured_magnitude", "unstructured_random", "unstructured_gradient", "unstructured_taylor"]
MODEL_LABELS = dict(zip(MODEL_ORDER, ["VGG-16", "ResNet-18", "ResNet-50", "ResNet-152",
                                     "MobileNetV2", "EfficientNet-B0", "ViT-B/16"]))
METHOD_LABELS = dict(zip(METHOD_ORDER, ["CAP", "CATRO", "OCAP-AB", "OCAP-FR", "Ln-norm", "LRP\n(Yeom)",
    "LRP-opt\n(Hatefi)", "Random", "TorchPruner\nTaylor", "TorchPruner\nAPoZ", "TorchPruner\nSensitivity",
    "Unstructured\nmagnitude", "Unstructured\nrandom", "Unstructured\ngradient", "Unstructured\nTaylor"]))


def method_key(pruning):
    name = pruning["name"]
    if name == "ocap":
        return f"ocap:{pruning.get('variant', 'ab')}"
    if name == "torchpruner":
        return f"torchpruner:{pruning.get('attribution', 'taylor')}"
    return name


def read_points(report, run, path):
    cfg = report["config"]
    model, method = cfg["model"]["name"], method_key(cfg["pruning"])
    baseline = report["baseline"]["parameters"]
    if baseline <= 0:
        raise ValueError(f"Invalid baseline parameter count in {path}")
    for result in report["runs"]:
        parameters = result["parameters"] if "parameters" in result else result["model"]["parameters"]
        masked = result.get("masked_weights", result.get("pruning_masked_weights", 0))
        removed = baseline - parameters
        if not 0 <= removed <= removed + masked <= baseline:
            raise ValueError(f"Invalid measured parameter counts in {path}")
        status = result.get("target_status")
        metrics = result.get("after_retraining")
        if metrics is None and not status:
            continue
        metrics = metrics or {}
        accuracy, latency = metrics.get("accuracy_pct"), metrics.get("sample_latency_ms")
        if metrics and (accuracy is None or latency is None or not isfinite(accuracy)
                        or not 0 <= accuracy <= 100 or not isfinite(latency) or latency < 0):
            raise ValueError(f"Invalid test metrics in {path}")
        yield {
            "run": run, "model": model, "method": method,
            "requested_ratio": result["requested_ratio"],
            "input_ratio": result.get("input_ratio", result["requested_ratio"]),
            "baseline_parameters": baseline,
            "parameters": parameters, "removed_parameters": removed, "masked_weights": masked,
            "physical_fraction": removed / baseline, "effective_fraction": (removed + masked) / baseline,
            "test_accuracy_pct": accuracy, "sample_latency_ms": latency,
            "target_status": result.get("target_status"),
            "test_samples": result.get("test_samples"),
            "batch_size_test": cfg["training"]["batch_size_test"],
        }


def read_sweep(sweep):
    """Use local numbered folders, since manifests may refer to a different server."""
    points, unsupported, failed = [], {}, {}
    for entry in json.loads((sweep / "runs.json").read_text()):
        path = sweep / f"{entry['run']:04d}" / "metrics.json"
        if entry["exit_code"]:
            overrides = dict(arg.split("=", 1) for arg in entry.get("command", []) if "=" in arg)
            model = overrides.get("model", "unknown").strip('"')
            pruning = {"name": overrides.get("pruning", "unknown").strip('"')}
            for key in ("variant", "attribution"):
                if f"pruning.{key}" in overrides:
                    pruning[key] = overrides[f"pruning.{key}"].strip('"')
            failed[(model, method_key(pruning))] = entry["run"]
            if not path.is_file():
                continue
        report = json.loads(path.read_text())
        points.extend(read_points(report, entry["run"], path))
    skipped_path = sweep / "skipped.json"
    if skipped_path.exists():
        for entry in json.loads(skipped_path.read_text()):
            method = method_key({"name": entry["pruning"], **{
                key.split(".", 1)[1]: value for key, value in entry.items() if key.startswith("pruning.")}})
            unsupported[(entry["model"], method)] = entry["reason"]
    if not points:
        raise ValueError("No post-retraining measurements found in the sweep.")
    return points, unsupported, failed


def plot_grid(sweep_name, output, points, unsupported, failed, *, degree="effective", dpi=150, label=None):
    # Import plotting dependencies only when rendering; metric extraction is stdlib-only.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter, PercentFormatter

    grouped = defaultdict(list)
    for point in points:
        grouped[(point["model"], point["method"])].append(point)
    models = {point["model"] for point in points} | {key[0] for key in unsupported | failed}
    methods = {point["method"] for point in points} | {key[1] for key in unsupported | failed}
    models = sorted(models, key=lambda value: (MODEL_ORDER.index(value) if value in MODEL_ORDER else 999, value))
    methods = sorted(methods, key=lambda value: (METHOD_ORDER.index(value) if value in METHOD_ORDER else 999, value))
    blue, orange = "#1764ab", "#c65c00"
    fig, axes = plt.subplots(len(models), len(methods), squeeze=False,
                             figsize=(3.5 * len(methods) + 1, 2.8 * len(models) + 2.3))
    fig.subplots_adjust(left=.045, right=.97, top=.90, bottom=.08, wspace=.70, hspace=.45)
    for row, model in enumerate(models):
        latency_max = max((point["sample_latency_ms"] for point in points
                           if point["model"] == model and point["sample_latency_ms"] is not None), default=0)
        for col, method in enumerate(methods):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(METHOD_LABELS.get(method, method), fontsize=12, pad=12)
            values = sorted(grouped.get((model, method), []), key=lambda point: point[f"{degree}_fraction"])
            if not values:
                ax.set_facecolor("#f0f0f0")
                pair = (model, method)
                label = "Unsupported" if pair in unsupported else "No results"
                if pair in failed:
                    label = f"Failed ({failed[pair]:04d})"
                ax.text(.5, .5, label,
                        ha="center", va="center", transform=ax.transAxes, color="#666666", fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            latency_ax = ax.twinx()
            for point in values:
                if point["target_status"] in {"input_limit", "head_floor"}:
                    ax.axvline(point[f"{degree}_fraction"], color="#666666",
                               linestyle=":" if point["target_status"] == "input_limit" else "-.", linewidth=1.5)
            measured = [point for point in values if point["test_accuracy_pct"] is not None]
            x = [point[f"{degree}_fraction"] for point in measured]
            ax.plot(x, [point["test_accuracy_pct"] for point in measured], color=blue,
                    marker="o", markersize=5, linewidth=1.5)
            latency_ax.plot(x, [point["sample_latency_ms"] for point in measured], color=orange,
                            marker="s", markersize=5, linestyle="--", linewidth=1.5)
            ax.set_xlim(-.025, 1.025)
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(-2, 102)
            ax.set_yticks([0, 25, 50, 75, 100])
            latency_ax.set_ylim(0, max(latency_max * 1.12, .001))
            latency_ax.yaxis.set_major_formatter(FormatStrFormatter("%.2g"))
            ax.tick_params(axis="y", labelcolor=blue, labelsize=8)
            ax.tick_params(axis="x", labelsize=8)
            latency_ax.tick_params(axis="y", labelcolor=orange, labelsize=8)
            ax.grid(alpha=.22)
            if col == 0:
                ax.set_ylabel("Test accuracy (%)", color=blue, fontsize=9)
            if col == len(methods) - 1:
                latency_ax.set_ylabel("Sample latency (ms)", color=orange, fontsize=9)
        bounds = axes[row, 0].get_position()
        fig.text(.012, (bounds.y0 + bounds.y1) / 2, MODEL_LABELS.get(model, model),
                 rotation=90, ha="center", va="center", fontsize=13, fontweight="bold")

    fig.suptitle("Post-retraining test accuracy and sample latency", fontsize=22, y=.982)
    fig.text(.5, .952, f"{label} | {sweep_name}" if label else sweep_name, ha="center", fontsize=12, color="#555555")
    fig.legend(handles=[Line2D([], [], color=blue, marker="o", label="Test accuracy (left axis)"),
                        Line2D([], [], color=orange, marker="s", linestyle="--", label="Sample latency (right axis)")],
               loc="upper center", bbox_to_anchor=(.5, .944), ncol=2, frameon=False, fontsize=12)
    label = "(removed parameters + masked weights) / original parameters" if degree == "effective" else \
            "physically removed parameters / original parameters"
    fig.supxlabel(f"Actual pruning degree: {label}", y=.047, fontsize=15)
    note = ("Effective reduction includes physically removed parameters and remaining masked weights. "
            if degree == "effective" else "Physical reduction includes any classifier narrowing. ")
    single_points = all(len(values) == 1 for values in grouped.values())
    note += ("One measured degree per pair: markers show observations; no curves can be inferred. " if single_points else
             "Lines connect measured degrees. ")
    if any(point["target_status"] == "input_limit" for point in points):
        note += "Dotted lines mark measured results at 100% input that missed the target. "
    else:
        note += "Latency scale is shared within each model row. "
    if any(point["target_status"] == "head_floor" for point in points):
        note += "Dash-dot lines mark the classifier-only minimum."
    fig.text(.5, .022, note, ha="center", fontsize=11)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"accuracy_latency_grid_{degree}"
    paths = []
    for extension in ("png", "pdf"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=dpi, facecolor="white")
        paths.append(path)
    plt.close(fig)
    with (output / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    summary = {"sweep": sweep_name, "models": models, "methods": methods, "degree": degree,
               "measurements": len(points), "single_degree_per_pair": single_points, "failed_runs": list(failed.values()),
               "unsupported": [{"model": key[0], "method": key[1], "reason": reason}
                               for key, reason in unsupported.items()], "notes": note}
    (output / "plot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for path in paths:
        print(path)
    print(f"{len(models)} models x {len(methods)} strategies; {len(points)} measurements; "
          f"{len(unsupported)} unsupported pairs; {len(failed)} failed runs.")
    return paths


def plot_sweep(sweep, *, degree="effective", dpi=150):
    sweep = Path(sweep).resolve()
    return plot_grid(sweep.name, sweep / "plots", *read_sweep(sweep), degree=degree, dpi=dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--degree", choices=("effective", "physical"), default="effective",
                        help="Count removed + masked parameters (default), or physical removal only")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    plot_sweep(args.sweep, degree=args.degree, dpi=args.dpi)


if __name__ == "__main__":
    main()
