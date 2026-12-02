"""Class-conditioned relevance propagation for Torchvision VGG and ResNet."""

from collections import defaultdict
import operator

import torch
from torch import fx, nn
from torch.nn import functional as F
from torchvision.models.resnet import ResNet


def stabilize(value, eps=1e-6):
    return value + torch.where(value >= 0, eps, -eps)


def conv_relevance(layer, inputs, relevance, weight):
    """LRP alpha=1, beta=0 with positive and negative input contributions."""
    pos, neg = inputs.clamp_min(0), inputs.clamp_max(0)
    w_pos, w_neg = weight.clamp_min(0), weight.clamp_max(0)
    kwargs = dict(stride=layer.stride, padding=layer.padding,
                  dilation=layer.dilation, groups=layer.groups)
    total = F.conv2d(pos, w_pos, **kwargs) + F.conv2d(neg, w_neg, **kwargs)
    scaled = relevance / stabilize(total)
    return (pos * torch.nn.grad.conv2d_input(inputs.shape, w_pos, scaled, **kwargs)
            + neg * torch.nn.grad.conv2d_input(inputs.shape, w_neg, scaled, **kwargs))


def pool_relevance(layer, inputs, outputs, relevance, *, route_max=False):
    with torch.enable_grad():
        inputs = inputs.detach().requires_grad_()
        if route_max and isinstance(layer, nn.MaxPool2d):
            gradient, = torch.autograd.grad(layer(inputs), inputs, relevance)
            return gradient
        gradient, = torch.autograd.grad(layer(inputs), inputs, relevance / stabilize(outputs))
    return inputs.detach() * gradient


class RelevanceGraph(fx.Interpreter):
    def __init__(self, model):
        super().__init__(fx.symbolic_trace(model), garbage_collect_values=False)
        self.resnet = isinstance(model, ResNet)
        self.bn_pairs = {}
        for node in self.graph.nodes:
            if node.op != "call_module" or not isinstance(self.fetch_attr(node.target), nn.BatchNorm2d):
                continue
            conv = node.args[0]
            if conv.op != "call_module" or not isinstance(self.fetch_attr(conv.target), nn.Conv2d):
                raise ValueError(f"LRP expected a convolution before BatchNorm {node.target}.")
            self.bn_pairs[conv.target] = self.fetch_attr(node.target)

    def call_module(self, target, args, kwargs):
        if isinstance(self.fetch_attr(target), nn.ReLU):
            # Keep the original values of residual sums and convolution outputs.
            return F.relu(args[0])
        return super().call_module(target, args, kwargs)

    def score_channels(self, relevance):
        return relevance.abs().sum(dim=(0, 2, 3))

    def propagate_convolution(self, node, layer, inputs, relevance):
        weight = layer.weight
        if node.target in self.bn_pairs:
            bn = self.bn_pairs[node.target]
            scale = bn.weight * (bn.running_var + bn.eps).rsqrt()
            weight = weight * scale[:, None, None, None]
        return conv_relevance(layer, inputs, relevance, weight)

    def propagate_linear(self, layer, inputs, relevance):
        weight = layer.weight if self.resnet else layer.weight.clamp_min(0)
        bias = layer.bias if self.resnet else None
        scaled = relevance / stabilize(F.linear(inputs, weight, bias))
        return inputs * (scaled @ weight)

    def propagate_pool(self, layer, inputs, outputs, relevance):
        return pool_relevance(layer, inputs, outputs, relevance)

    def backpropagate(self, anchor, layer_names):
        nodes = list(self.graph.nodes)
        pending = defaultdict(list, {nodes[-1].args[0]: [anchor]})
        scores = {}
        for node in reversed(nodes[:-1]):
            if node not in pending or node.op == "placeholder":
                continue
            relevance = sum(pending.pop(node))
            parent = node.args[0]
            inputs = self.env[parent]
            if node.op == "call_module":
                layer = self.fetch_attr(node.target)
                if isinstance(layer, nn.Conv2d):
                    if node.target in layer_names:
                        scores[node.target] = self.score_channels(relevance)
                    if parent.op == "placeholder":
                        continue  # Input-pixel relevance is outside the channel-ranking objective.
                    relevance = self.propagate_convolution(node, layer, inputs, relevance)
                elif isinstance(layer, nn.Linear):
                    relevance = self.propagate_linear(layer, inputs, relevance)
                elif isinstance(layer, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
                    relevance = self.propagate_pool(layer, inputs, self.env[node], relevance)
                elif not isinstance(layer, (nn.ReLU, nn.Dropout, nn.BatchNorm2d)):
                    raise ValueError(f"LRP has no propagation rule for {type(layer).__name__}.")
            elif node.op == "call_function" and node.target is operator.add:
                right = node.args[1]
                scaled = relevance / stabilize(self.env[node])
                pending[right].append(self.env[right] * scaled)
                relevance = inputs * scaled
            elif node.op == "call_function" and node.target is torch.flatten:
                relevance = relevance.reshape_as(inputs)
            else:
                raise ValueError(f"LRP has no propagation rule for {node.format_node()}.")
            pending[parent].append(relevance)
        return scores


@torch.no_grad()
def lrp_scores(model, layers, loader, device):
    graph = RelevanceGraph(model)
    scores = {name: torch.zeros(layer.out_channels, device=device) for name, layer in layers.items()}
    for images, labels in loader:
        logits = graph.run(images.to(device))
        anchor = torch.zeros_like(logits).scatter_(1, labels.to(device)[:, None], 1)
        for name, values in graph.backpropagate(anchor, layers).items():
            scores[name].add_(values)
    return {
        name: (values / values.sum().clamp_min(torch.finfo(values.dtype).tiny)).cpu()
        for name, values in scores.items()
    }
