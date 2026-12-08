"""Shared pruning entry point for the benchmark and custom experiments."""

from copy import deepcopy
from math import floor
from time import perf_counter

import torch

from .activation import activation_source, attribution_scores, ocap_plans
from .catro import scatter_diagonals, trace_ratio_indices
from .lrp import lrp_scores
from .lrp_opt import lrp_opt_scores
from .structure import apply_plan, cut_conv, dependency_graph, eligible_layers
from .unstructured import WeightMask, global_masks, weight_scores

DATA_FREE = {"ln_structured", "random", "unstructured_magnitude", "unstructured_random"}
VIT_STRUCTURED = {"ln_structured", "lrp_opt", "ocap", "random", "torchpruner"}
MOBILE_MODELS = {"mobilenetv2", "efficientnet_b0"}
LRP_MODELS = {"vgg16", "resnet18", "resnet50", "resnet152"}


def method_incompatibility(model, method):
    if model == "vit_b_16" and method not in VIT_STRUCTURED and not method.startswith("unstructured_"):
        return (f"{method} is unavailable for ViT. Use OCAP, Ln-norm, LRP-opt, random, "
                "TorchPruner (Taylor/APoZ/sensitivity) or an unstructured method.")
    if method == "lrp" and model not in LRP_MODELS:
        return "LRP supports VGG-16 and the configured ResNets."
    if method == "lrp_opt" and model not in LRP_MODELS | {"vit_b_16"}:
        return "LRP-opt supports VGG-16, the configured ResNets and ViT-B/16."
    return None


def validate_method(model, pruning):
    reason = method_incompatibility(model, pruning.name)
    if reason:
        raise ValueError(reason)
    if pruning.get("expansion_only") and model not in MOBILE_MODELS:
        raise ValueError("Expansion-only pruning requires MobileNetV2 or EfficientNet-B0.")
    if pruning.get("pruning_scope", "layer") not in {"layer", "global"}:
        raise ValueError("pruning.pruning_scope must be layer or global.")
    if pruning.get("attribution", "taylor") not in {"taylor", "apoz", "sensitivity"}:
        raise ValueError("pruning.attribution must be taylor, apoz or sensitivity.")
    if pruning.get("variant", "ab") not in {"ab", "fr"}:
        raise ValueError("pruning.variant must be ab or fr.")
    if pruning.get("activation_func", "auto") not in {None, "auto", "leaky_relu", "relu", "gelu", "elu", "tanh", "sigmoid", "none"}:
        raise ValueError("Unknown OCAP activation function.")
    if pruning.get("tolerance", 0) < 0:
        raise ValueError("pruning.tolerance must be nonnegative.")


def channel_plan(scores, ratio, *, global_scope=False):
    for name, values in scores.items():
        if not torch.isfinite(values).all():
            raise ValueError(f"Nonfinite pruning scores for {name}.")
    if not global_scope:
        return {name: values.argsort(stable=True)[:min(floor(len(values) * ratio), len(values) - 1)].tolist()
                for name, values in scores.items()}

    # Reserve one highest-scoring channel in each layer before global ranking.
    candidates = []
    total = sum(len(values) for values in scores.values())
    for name, values in scores.items():
        candidates.extend((float(values[i]), name, i) for i in values.argsort(stable=True)[:-1].tolist())
    candidates.sort(key=lambda candidate: candidate[0])
    plan = {}
    for _, name, index in candidates[:floor(total * ratio)]:
        plan.setdefault(name, []).append(index)
    return plan


def _catro_batches(loader):
    batches = []
    for images, labels in loader:
        positions = {
            label: (labels == label).nonzero(as_tuple=True)[0]
            for label in labels.unique().tolist()
        }
        batches.append((images, positions))
    return batches


def _catro(model, layers, batches, ratio, example, device, tolerance):
    budgets = {name: min(floor(layer.out_channels * ratio), layer.out_channels - 1)
               for name, layer in layers.items()}
    plan = {}
    selection_seconds = 0.0
    if not any(budgets.values()):
        return plan, selection_seconds

    graph = dependency_graph(model, example)
    for name, count in budgets.items():
        if not count:
            continue
        synchronize(device)
        start = perf_counter()
        layer = model.get_submodule(name)
        between, within = scatter_diagonals(model, layer, batches, device)
        indices = trace_ratio_indices(between, within, layer.out_channels - count, tolerance)
        selection_seconds += perf_counter() - start
        cut_conv(model, graph, name, indices)
        plan[name] = indices
    return plan, selection_seconds


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def prune_variants(base, cfg, ratios, loader, example, device, classes, *, narrow_head=True):
    """Yield independently pruned copies and reuse scores across compatible ratios."""
    method = cfg.pruning.name
    unstructured = method.startswith("unstructured_")
    class_rows = None if cfg.pruning.use_original_labels else classes
    scores = {}
    plans = None
    catro_batches = []
    layers = {} if unstructured else eligible_layers(base, cfg.model.skip_first_layers, cfg.pruning.get("expansion_only", False))
    if not layers and not unstructured and any(ratios):
        raise ValueError("No eligible pruning roots. Check model.skip_first_layers.")
    synchronize(device)
    start = perf_counter()
    if any(ratios):
        if unstructured:
            scores = weight_scores(base, method, loader, device, cfg.seed, class_rows)
        elif method == "ocap":
            plans = list(ocap_plans(base, layers, loader, ratios, device, cfg.pruning))
        elif method == "lrp":
            scores = lrp_scores(base, layers, loader, device)
        elif method == "lrp_opt":
            scores = lrp_opt_scores(base, layers, loader, device, cfg.model.name)
        elif method == "catro":
            # Reuse the same decoded inputs as the network changes layer by layer.
            catro_batches = _catro_batches(loader)
        elif method in {"torchpruner", "cap"}:
            metric = cfg.pruning.attribution if method == "torchpruner" else "cap"
            sources = layers
            if metric in {"cap", "apoz"}:
                sources = {name: activation_source(base, name, layer) for name, layer in layers.items()}
            scores = attribution_scores(base, sources, loader, device, metric, class_rows)
            if method == "torchpruner":
                scores = {name: values / values.norm().clamp_min(torch.finfo(values.dtype).tiny)
                          for name, values in scores.items()}
        elif method == "ln_structured":
            scores = {name: layer.weight.detach().flatten(1).norm(p=cfg.pruning.norm, dim=1).cpu()
                      for name, layer in layers.items()}
        elif method == "random":
            generator = torch.Generator().manual_seed(cfg.seed)
            scores = {name: torch.rand(layer.weight.shape[0], generator=generator) for name, layer in layers.items()}
    synchronize(device)
    shared_time = perf_counter() - start if any(ratios) else 0.0

    for index, ratio in enumerate(ratios):
        start = perf_counter()
        model = deepcopy(base)
        plan = {}
        mask = WeightMask({})
        select_seconds = 0.0
        if method == "catro":
            plan, select_seconds = _catro(model, layers, catro_batches, ratio, example, device, cfg.pruning.tolerance)
        else:
            start_scores = perf_counter()
            if unstructured:
                mask = WeightMask(global_masks(scores, ratio))
            elif ratio:
                global_scope = method in {"torchpruner", "lrp", "lrp_opt"} or cfg.pruning.get("pruning_scope") == "global"
                plan = plans[index] if plans is not None else channel_plan(scores, ratio, global_scope=global_scope)
                if method == "ocap" and cfg.pruning.variant == "ab" and not any(plan.values()):
                    print(f"OCAP-AB selected no channels at ratio {ratio:g}; recording zero channel removal.",
                          flush=True)
            select_seconds = perf_counter() - start_scores
            apply_plan(model, plan, example)

        if narrow_head and cfg.replace_last_layer:
            mask.select_classes(model, classes)
        mask.to(device).apply(model)
        synchronize(device)
        removal_seconds = max(0.0, perf_counter() - start - select_seconds)
        yield model, plan, mask, shared_time if ratio else 0.0, select_seconds, removal_seconds
        del model, mask
