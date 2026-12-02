"""Torchvision model construction and classifier row selection."""

import torch
from torch import nn
from torchvision import models

IMAGENETTE_ROWS = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)

MODELS = {
    "vgg16": (models.vgg16, models.VGG16_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "resnet152": (models.resnet152, models.ResNet152_Weights.IMAGENET1K_V2),
    "mobilenetv2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1),
}


def classifier(model):
    return next((name, layer) for name, layer in reversed(list(model.named_modules()))
                if isinstance(layer, nn.Linear))


@torch.no_grad()
def select_classes(model, rows):
    name, old = classifier(model)
    if list(rows) == list(range(old.out_features)):
        return
    new = nn.Linear(old.in_features, len(rows), bias=old.bias is not None,
                    device=old.weight.device, dtype=old.weight.dtype)
    new.weight.copy_(old.weight[list(rows)])
    if old.bias is not None:
        new.bias.copy_(old.bias[list(rows)])
    model.set_submodule(name, new)


def build_model(name, num_classes, *, pretrained=False, imagenette_head=False, checkpoint=None):
    factory, weights = MODELS[name]
    model = factory(weights=weights if pretrained and not checkpoint else None)
    if imagenette_head and pretrained and not checkpoint:
        select_classes(model, IMAGENETTE_ROWS)
    elif num_classes != 1000:
        head_name, head = classifier(model)
        model.set_submodule(head_name, nn.Linear(head.in_features, num_classes))
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("state_dict", state))
    return model


def load_pruned_checkpoint(path, device="cpu"):
    """Restore a checkpoint from evaluation.save_models without rerunning selection."""
    from pruning.structure import apply_plan

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model"], checkpoint["num_classes"]).eval()
    size = checkpoint["image_size"]
    apply_plan(model, checkpoint["plan"], torch.zeros(1, 3, size, size))
    if checkpoint["narrowed"]:
        select_classes(model, checkpoint["classes"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device), checkpoint["classes"]
