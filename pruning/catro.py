"""Fixed-budget CATRO channel selection (Hu et al., Algorithm 1)."""

import torch


class _CalibrationLayerReached(Exception):
    """Stop a calibration forward once the requested convolution has run."""


def trace_ratio_indices(between, within, num_keep, tolerance):
    """Return channels to remove by maximizing the ratio of scatter traces."""
    # The paper's indicator matrix selects rows of the identity, so each trace
    # is the sum of the corresponding diagonal entries. No inverse is needed.
    between = between.double()
    within = within.double()
    if not (torch.isfinite(between).all() and torch.isfinite(within).all()):
        raise ValueError("CATRO calibration produced non-finite scatter values.")
    scale = torch.maximum(between.max(), within.max())
    within = within + 1e-12 * (scale if scale > 0 else 1.0)

    ratio = 0.0
    while True:
        keep = (between - ratio * within).argsort(descending=True, stable=True)[:num_keep]
        next_ratio = (between[keep].sum() / within[keep].sum()).item()
        if next_ratio - ratio <= tolerance:
            break
        ratio = next_ratio

    remove = torch.ones_like(within, dtype=torch.bool)
    remove[keep] = False
    return remove.nonzero(as_tuple=True)[0].tolist()


@torch.no_grad()
def scatter_diagonals(model, layer, batches, device):
    """Compute Fisher scatter diagonals from full feature maps in a batch stream."""
    moments = {}

    def capture(_module, _inputs, activation):
        for label, positions in class_positions.items():
            samples = activation.index_select(0, positions.to(device)).float()
            count = len(positions)
            variance, mean = torch.var_mean(samples, dim=0, correction=0)
            scatter = variance.sum(dim=(1, 2)) * count
            if label in moments:
                # Merge per-class moments so feature maps need not be kept per image.
                prev_count, prev_mean, prev_scatter = moments[label]
                delta = mean - prev_mean
                total = prev_count + count
                scatter = prev_scatter + scatter + delta.square().sum(dim=(1, 2)) * (
                    prev_count * count / total
                )
                mean = prev_mean + delta * (count / total)
                count = total
            moments[label] = count, mean, scatter
        raise _CalibrationLayerReached

    hook = layer.register_forward_hook(capture)
    try:
        for inputs, class_positions in batches:
            try:
                model(inputs.to(device))
            except _CalibrationLayerReached:
                continue
            raise RuntimeError("The convolution selected for CATRO calibration did not run.")
    finally:
        hook.remove()

    sample_count = sum(count for count, _, _ in moments.values())
    mean = sum(count * mean for count, mean, _ in moments.values()) / sample_count
    between = sum(
        count * (class_mean - mean).square().sum(dim=(1, 2))
        for count, class_mean, _ in moments.values()
    )
    within = sum(scatter for _, _, scatter in moments.values())
    return between.cpu(), within.cpu()
