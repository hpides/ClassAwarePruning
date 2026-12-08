"""Plot requested versus measured pruning from an experiments.py sweep."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from plot_smoke import METHOD_LABELS, METHOD_ORDER, MODEL_LABELS, MODEL_ORDER, method_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    args = parser.parse_args()
    sweep = args.sweep

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    curves = defaultdict(dict)
    for entry in json.loads((sweep / "runs.json").read_text()):
        if entry["exit_code"]:
            continue
        path = sweep / f"{entry['run']:04d}" / "metrics.json"
        report = json.loads(path.read_text())
        cfg = report["config"]
        curves[cfg["model"]["name"]][method_key(cfg["pruning"])] = sorted(
            report["runs"], key=lambda row: row["requested_ratio"]
        )
    if not curves:
        raise ValueError(f"No successful runs in {sweep}")

    models = sorted(curves, key=lambda model: (model not in MODEL_ORDER, MODEL_ORDER.index(model)
                                              if model in MODEL_ORDER else model))
    methods = {method for model in curves.values() for method in model}
    methods = [method for method in METHOD_ORDER if method in methods] + sorted(methods - set(METHOD_ORDER))

    columns = min(3, len(models))
    rows = (len(models) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(5 * columns, 3.8 * rows + 1.4),
                             sharex=True, sharey=True)
    colors = plt.get_cmap("tab20").colors
    handles = {}
    for ax, model in zip(axes.flat, models):
        ax.plot([0, 1], [0, 1], ":", color="0.7", linewidth=1)
        for index, method in enumerate(methods):
            if method not in curves[model]:
                continue
            points = curves[model][method]
            masked = method.startswith("unstructured_")
            field = "effective_parameter_reduction" if masked else "parameter_reduction"
            line, = ax.plot([row["requested_ratio"] for row in points], [row[field] for row in points],
                            "--" if masked else "-", color=colors[index % len(colors)],
                            marker=("o", "s", "^", "D")[index % 4], markersize=3,
                            label=METHOD_LABELS.get(method, method).replace("\n", " "))
            handles[method] = line
        ax.set_title(MODEL_LABELS.get(model, model))
        ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xticks=[0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(labelbottom=True)
        ax.grid(alpha=.22)
    for ax in list(axes.flat)[len(models):]:
        ax.set_visible(False)

    fig.suptitle(f"Requested vs. measured pruning\n{sweep.name}", fontsize=17, y=.98)
    fig.supxlabel("Requested pruning ratio", y=.19)
    fig.supylabel("Share of original parameters removed or masked")
    fig.legend([handles[method] for method in methods], [handles[method].get_label() for method in methods],
               loc="lower center", bbox_to_anchor=(.5, .065), ncol=4, frameon=False)
    fig.text(.5, .035, "Solid: physically removed  •  Dashed: masked (model size unchanged)  •  Dotted: equality",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=.085, right=.97, top=.88, bottom=.24, wspace=.15, hspace=.36)
    output = sweep / "plots"
    output.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        path = output / f"requested_vs_measured_pruning.{suffix}"
        fig.savefig(path, dpi=160)
        print(path)
    print(f"{len(curves)} models, {sum(map(len, curves.values()))} curves, "
          f"{sum(len(points) for model in curves.values() for points in model.values())} points")


if __name__ == "__main__":
    main()
