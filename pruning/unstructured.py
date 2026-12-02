"""Global element-wise ranking and masks that survive optimizer steps."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from models import classifier, select_classes


def weights(model):
    return {name: layer.weight for name, layer in model.named_modules()
            if isinstance(layer, (nn.Conv2d, nn.Linear))}


def weight_scores(model, method, loader, device, seed, class_rows=None):
    parameters = weights(model)
    if method == "unstructured_magnitude":
        return {name: p.detach().cpu().abs() for name, p in parameters.items()}
    if method == "unstructured_random":
        generator = torch.Generator().manual_seed(seed)
        return {name: torch.rand(p.shape, generator=generator) for name, p in parameters.items()}

    scores = {name: torch.zeros_like(p) for name, p in parameters.items()}
    row_index = torch.tensor(class_rows, device=device) if class_rows is not None else None
    for images, labels in loader:
        logits, labels = model(images.to(device)), labels.to(device)
        if row_index is not None:
            logits, labels = logits[:, row_index], (labels[:, None] == row_index).long().argmax(1)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        grads = torch.autograd.grad(loss, tuple(parameters.values()))
        for name, grad in zip(parameters, grads):
            scores[name].add_(grad.detach())
    if method == "unstructured_taylor":
        return {name: (p.detach() * scores[name]).abs().cpu() for name, p in parameters.items()}
    return {name: grad.abs().cpu() for name, grad in scores.items()}


def global_masks(scores, ratio):
    """Choose exactly floor(ratio * N) entries, with stable ties by position."""
    if not ratio:
        return {}
    total = sum(values.numel() for values in scores.values())
    count = int(ratio * total)
    if not count:
        return {}
    if count == total:
        return {name: torch.zeros_like(values, dtype=torch.bool) for name, values in scores.items()}
    flattened = torch.cat([values.reshape(-1) for values in scores.values()])
    if not torch.isfinite(flattened).all():
        raise ValueError("Nonfinite unstructured pruning scores.")
    # Partition one contiguous CPU buffer in place. kthvalue also allocates a
    # full-size index tensor, which is costly for the VGG classifier.
    ordered = flattened.numpy()
    ordered.partition(count - 1)
    threshold = float(ordered[count - 1])
    ties_remaining = count - (flattened < threshold).count_nonzero().item()
    del flattened, ordered
    masks = {}
    for name, values in scores.items():
        flat = values.reshape(-1)
        drop = flat < threshold
        if ties_remaining:
            equal = flat == threshold
            tie_count = equal.count_nonzero().item()
            if tie_count <= ties_remaining:
                drop |= equal
                ties_remaining -= tie_count
            else:
                # Bound temporary index storage even when an entire layer ties.
                for start in range(0, flat.numel(), 1_000_000):
                    section = slice(start, start + 1_000_000)
                    ties = equal[section].nonzero(as_tuple=True)[0][:ties_remaining]
                    drop[start + ties] = True
                    ties_remaining -= len(ties)
                    if not ties_remaining:
                        break
        masks[name] = (~drop).reshape_as(values)
    return masks


@dataclass
class WeightMask:
    keep: dict[str, torch.Tensor]

    def select_classes(self, model, rows):
        name, layer = classifier(model)
        if name in self.keep:
            self.keep[name] = self.keep[name][rows]
        select_classes(model, rows)

    @torch.no_grad()
    def apply(self, model):
        for name, mask in self.keep.items():
            weight = model.get_submodule(name).weight
            weight.mul_(mask)

    def to(self, device):
        self.keep = {name: mask.to(device) for name, mask in self.keep.items()}
        return self
