"""Choose independent pruning roots and apply channel cuts with DepGraph."""

import torch
import torch_pruning as tp
from torch import nn
from torchvision.models.efficientnet import EfficientNet, MBConv
from torchvision.models.mobilenetv2 import InvertedResidual, MobileNetV2
from torchvision.models.resnet import BasicBlock, Bottleneck, ResNet
from torchvision.models.vision_transformer import VisionTransformer


def mlp_blocks(model):
    return {f"encoder.layers.{name}.mlp.0": block.mlp for name, block in model.encoder.layers.named_children()}


def eligible_layers(model, skip, expansion_only=False):
    if isinstance(model, VisionTransformer):
        return {name: block[0] for name, block in list(mlp_blocks(model).items())[skip:]}
    layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, nn.Conv2d)}
    unprotected = set(list(layers)[skip:])
    if isinstance(model, ResNet):
        roots = {}
        for name, block in model.named_modules():
            if isinstance(block, (BasicBlock, Bottleneck)):
                suffixes = ("conv1",) if isinstance(block, BasicBlock) else ("conv1", "conv2")
                for suffix in suffixes:
                    root = f"{name}.{suffix}"
                    roots[root] = layers[root]
    elif isinstance(model, (MobileNetV2, EfficientNet)):
        roots = {}
        for name, block in model.named_modules():
            if isinstance(block, InvertedResidual):
                root = f"{name}.conv.0.0"
            elif isinstance(block, MBConv):
                root = f"{name}.block.0.0"
            else:
                continue
            layer = layers[root]
            if layer.kernel_size == (1, 1) and layer.out_channels > layer.in_channels:
                roots[root] = layer
    elif expansion_only:
        raise ValueError("Expansion-only pruning requires MobileNetV2 or EfficientNet-B0.")
    else:
        roots = {name: layer for name, layer in layers.items() if layer.groups == 1}
    return {name: layer for name, layer in roots.items() if name in unprotected}


def dependency_graph(model, example):
    with torch.enable_grad():
        return tp.DependencyGraph().build_dependency(model.eval(), example_inputs=example, verbose=False)


def cut_conv(model, graph, name, indices):
    group = graph.get_pruning_group(model.get_submodule(name), tp.prune_conv_out_channels, idxs=indices)
    if not graph.check_pruning_group(group):
        raise ValueError(f"Pruning {name} would remove all channels of a dependent layer.")
    group.prune()


def apply_plan(model, plan, example):
    plan = {name: indices for name, indices in plan.items() if indices}
    if not plan:
        return
    if isinstance(model, VisionTransformer):
        blocks = mlp_blocks(model)
        for name, indices in plan.items():
            block = blocks[name]
            tp.prune_linear_out_channels(block[0], indices)
            tp.prune_linear_in_channels(block[3], indices)
        return
    graph = dependency_graph(model, example)
    # Plans use original output indices. The supported roots only change other
    # roots' input widths, preserving the coordinates of their output channels.
    for name in sorted(plan, key=list(dict(model.named_modules())).index):
        cut_conv(model, graph, name, plan[name])
