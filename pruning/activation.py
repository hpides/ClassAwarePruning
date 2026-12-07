"""Streaming OCAP masks and activation-based attribution scores."""

from contextlib import ExitStack
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.vision_transformer import VisionTransformer

from .structure import mlp_blocks


def activation_source(model, name, layer):
    """Use a CNN's BatchNorm when present, or a ViT MLP's GELU."""
    if isinstance(model, VisionTransformer):
        return mlp_blocks(model)[name][1]
    parent_name, _, key = name.rpartition(".")
    parent = model.get_submodule(parent_name)
    if key.isdigit():
        following = str(int(key) + 1)
    else:
        following = key.replace("conv", "bn", 1)
    candidate = getattr(parent, following, None)
    return candidate if isinstance(candidate, nn.BatchNorm2d) else layer


def ocap_votes(scores, ratio):
    # The order statistic leaves floor(C * ratio) weaker channels per image
    # when scores are distinct. At a tie, preserve all equally relevant units.
    count = min(int(scores.shape[1] * ratio), scores.shape[1] - 1)
    threshold = scores.kthvalue(count + 1, dim=1, keepdim=True).values
    return (scores >= threshold).sum(0)


@torch.no_grad()
def ocap_plans(model, layers, loader, ratios, device, cfg):
    vit = isinstance(model, VisionTransformer)
    blocks = mlp_blocks(model) if vit else {}
    preprocess = {
        "auto": partial(F.leaky_relu, negative_slope=cfg.negative_slope),
        "leaky_relu": partial(F.leaky_relu, negative_slope=cfg.negative_slope),
        "relu": F.relu,
        "gelu": F.gelu,
        "elu": F.elu,
        "tanh": torch.tanh,
        "sigmoid": torch.sigmoid,
        "none": nn.Identity(),
    }[str(cfg.activation_func).lower()]
    votes = {ratio: {} for ratio in ratios if ratio}

    def collect(name, _module, _inputs, output):
        scores = output.norm(dim=1) if vit else preprocess(output).flatten(2).norm(dim=2)
        for ratio, totals in votes.items():
            batch_votes = ocap_votes(scores, ratio)
            totals[name] = totals[name] + batch_votes if name in totals else batch_votes

    if votes:
        with ExitStack() as stack:
            for name, layer in layers.items():
                source = blocks[name][1] if vit else activation_source(model, name, layer)
                hook = source.register_forward_hook(partial(collect, name))
                stack.callback(hook.remove)
            for images, _ in loader:
                model(images.to(device))

    for ratio in ratios:
        plan = {}
        for name, counts in votes.get(ratio, {}).items():
            if cfg.variant == "ab":
                indices = (counts == 0).nonzero(as_tuple=True)[0]
            else:
                count = min(int(counts.numel() * ratio), counts.numel() - 1)
                indices = counts.argsort(stable=True)[:count]
            plan[name] = indices.tolist()
        yield plan


def attribution_scores(model, layers, loader, device, method, class_rows=None):
    """Score CNN channels or ViT MLP features in one calibration pass.

    CNN tensors are [batch, channels, height, width]; ViT tensors are
    [batch, tokens, features]. Reduce spatial positions/tokens, never features.
    APoZ follows TorchPruner's positive-activation convention, including GELU.
    """
    scores = {}
    row_index = torch.tensor(class_rows, device=device) if class_rows is not None else None
    needs_gradient = method in ("taylor", "sensitivity")
    feature_axis = -1 if isinstance(model, VisionTransformer) else 1

    def features(tensor):
        tensor = tensor.movedim(feature_axis, 1)
        return tensor.flatten(2) if tensor.ndim > 2 else tensor.unsqueeze(-1)

    def accumulate(name, values):
        total = values.detach().sum(0)
        scores[name] = scores[name] + total if name in scores else total

    def capture(name, _module, _inputs, output):
        if method == "apoz":
            accumulate(name, (features(output) > 0).float().mean(-1))
        elif method == "cap":
            accumulate(name, features(output).abs().sum(-1))
        elif method == "sensitivity":
            output.register_hook(lambda grad: accumulate(name, features(grad).abs().sum(-1)))
        else:
            activation = features(output).detach().clone()
            output.register_hook(lambda grad: accumulate(name, (features(grad) * activation).sum(-1).abs()))

    with ExitStack() as stack, torch.set_grad_enabled(needs_gradient):
        for name, layer in layers.items():
            hook = layer.register_forward_hook(partial(capture, name))
            stack.callback(hook.remove)
        for images, labels in loader:
            images = images.to(device).requires_grad_(needs_gradient)
            logits = model(images)
            if needs_gradient:
                labels = labels.to(device)
                if row_index is not None:
                    logits, labels = logits[:, row_index], (labels[:, None] == row_index).long().argmax(1)
                loss = F.cross_entropy(logits, labels, reduction="sum")
                torch.autograd.grad(loss, images)

    return {name: scores[name].cpu() for name in layers}
