"""Hatefi et al.'s pruning composites for Torchvision CNNs and ViT MLPs."""

import torch
from torch.nn import functional as F
from torchvision.models.vision_transformer import VisionTransformer

from .lrp import RelevanceGraph, pool_relevance, stabilize


def linear_relevance(inputs, weight, bias, relevance, rule):
    if rule == "epsilon":
        scaled = relevance / stabilize(F.linear(inputs, weight, bias))
        return inputs * (scaled @ weight)

    x_pos, x_neg = inputs.clamp_min(0), inputs.clamp_max(0)
    w_pos, w_neg = weight.clamp_min(0), weight.clamp_max(0)

    def redistribute(weight_pos_input, weight_neg_input, offset, output_relevance):
        contributions = F.linear(x_pos, weight_pos_input, offset) + F.linear(x_neg, weight_neg_input)
        scaled = output_relevance / stabilize(contributions)
        return x_pos * (scaled @ weight_pos_input) + x_neg * (scaled @ weight_neg_input)

    bias_pos = bias.clamp_min(0) if bias is not None else None
    bias_neg = bias.clamp_max(0) if bias is not None else None
    if rule == "alpha_beta":
        positive = redistribute(w_pos, w_neg, bias_pos, relevance)
        negative = redistribute(w_neg, w_pos, bias_neg, relevance)
        return 2 * positive - negative

    # Zennit's generalized gamma rule also handles negative inputs after GELU
    # or LayerNorm. Appendix F uses gamma=0.25.
    if rule != "gamma":
        raise ValueError(f"Unknown LRP rule {rule!r}.")
    output = F.linear(inputs, weight, bias)
    positive_bias = None if bias is None else bias + 0.25 * bias_pos
    negative_bias = None if bias is None else bias + 0.25 * bias_neg
    return (
        redistribute(weight + 0.25 * w_pos, weight + 0.25 * w_neg, positive_bias, relevance * (output > 0))
        + redistribute(weight + 0.25 * w_neg, weight + 0.25 * w_pos, negative_bias, relevance * (output < 0))
    )


class OptimizedCNNGraph(RelevanceGraph):
    def __init__(self, model, model_name):
        super().__init__(model)
        # Table A.2 applies epsilon throughout, with a different FC rule on ResNet-18.
        self.classifier_rule = "alpha_beta" if model_name == "resnet18" else "epsilon"

    def score_channels(self, relevance):
        return relevance.sum(dim=(0, 2, 3))

    def propagate_convolution(self, node, layer, inputs, relevance):
        weight, output = layer.weight, self.env[node]
        if node.target in self.bn_pairs:
            bn = self.bn_pairs[node.target]
            scale = bn.weight * (bn.running_var + bn.eps).rsqrt()
            weight = weight * scale[:, None, None, None]
            output = bn(output)
        scaled = relevance / stabilize(output)
        return inputs * torch.nn.grad.conv2d_input(inputs.shape, weight, scaled, layer.stride,
                                                   layer.padding, layer.dilation, layer.groups)

    def propagate_linear(self, layer, inputs, relevance):
        return linear_relevance(inputs, layer.weight, layer.bias, relevance, self.classifier_rule)

    def propagate_pool(self, layer, inputs, outputs, relevance):
        return pool_relevance(layer, inputs, outputs, relevance, route_max=True)


def norm_relevance(layer, inputs, relevance):
    # Treat the standard deviation as constant, while propagating through centering.
    variance, mean = torch.var_mean(inputs, dim=-1, correction=0, keepdim=True)
    gain = (variance + layer.eps).rsqrt() * layer.weight
    output = (inputs - mean) * gain + layer.bias
    scaled = gain * relevance / stabilize(output)
    return inputs * (scaled - scaled.mean(dim=-1, keepdim=True))


def attention_values(attention, inputs):
    """Expose the attention probabilities and value projections of a ViT block."""
    packed = F.linear(inputs, attention.in_proj_weight, attention.in_proj_bias)
    batch, tokens, _ = packed.shape
    packed = packed.reshape(batch, tokens, 3, attention.num_heads, attention.head_dim)
    query, key, value = packed.permute(2, 0, 3, 1, 4).unbind(0)
    probabilities = ((query @ key.transpose(-2, -1)) * attention.head_dim ** -0.5).softmax(dim=-1)
    return probabilities, value


def vit_block_relevance(block, inputs, relevance, rule):
    attention = block.self_attention
    normalized = block.ln_1(inputs)
    probabilities, values = attention_values(attention, normalized)
    context = probabilities @ values
    merged_context = context.transpose(1, 2).reshape_as(inputs)
    attended = attention.out_proj(merged_context)
    residual = inputs + attended

    mlp_inputs = block.ln_2(residual)
    expand = block.mlp[0]
    activated = block.mlp[1](expand(mlp_inputs))
    contract = block.mlp[3]
    mlp_output = contract(activated)
    scale = relevance / stabilize(residual + mlp_output)
    hidden_relevance = linear_relevance(activated, contract.weight, contract.bias,
                                        mlp_output * scale, rule)
    mlp_relevance = linear_relevance(mlp_inputs, expand.weight, expand.bias, hidden_relevance, rule)
    residual_relevance = residual * scale + norm_relevance(block.ln_2, residual, mlp_relevance)

    scale = residual_relevance / stabilize(residual)
    context_relevance = linear_relevance(merged_context, attention.out_proj.weight, attention.out_proj.bias,
                                          attended * scale, rule)
    context_relevance = context_relevance.reshape_as(context.transpose(1, 2)).transpose(1, 2)
    # CP-LRP treats the attention probabilities as fixed and attributes the value path.
    value_relevance = values * (probabilities.transpose(-2, -1) @ (context_relevance / stabilize(context)))
    value_weight = attention.in_proj_weight.chunk(3)[2]
    value_bias = None if attention.in_proj_bias is None else attention.in_proj_bias.chunk(3)[2]
    value_relevance = linear_relevance(normalized, value_weight, value_bias,
                                        value_relevance.transpose(1, 2).reshape_as(inputs), rule)
    return inputs * scale + norm_relevance(block.ln_1, inputs, value_relevance), hidden_relevance.sum(dim=(0, 1))


def output_relevance(logits, labels):
    return torch.zeros_like(logits).scatter_(1, labels[:, None], 1)


def vit_relevance(model, images, labels, layers):
    blocks = list(model.encoder.layers.named_children())
    patches = model._process_input(images)
    tokens = torch.cat((model.class_token.expand(len(images), -1, -1), patches), dim=1)
    states = [tokens + model.encoder.pos_embedding]
    for _, block in blocks:
        states.append(block(states[-1]))

    head = model.heads.head
    cls = model.encoder.ln(states[-1][:, 0])
    logits = head(cls)
    relevance = linear_relevance(cls, head.weight, head.bias, output_relevance(logits, labels), "gamma")
    relevance = norm_relevance(model.encoder.ln, states[-1][:, 0], relevance)
    token_relevance = torch.zeros_like(states[-1])
    token_relevance[:, 0] = relevance
    scores = {}
    quarter = len(blocks) // 4
    for index in reversed(range(len(blocks))):
        name, block = blocks[index]
        # Table A.3's optimized composite for pruning linear-layer neurons.
        rule = "epsilon" if index < quarter else "alpha_beta" if index < len(blocks) - quarter else "gamma"
        token_relevance, score = vit_block_relevance(block, states[index], token_relevance, rule)
        root = f"encoder.layers.{name}.mlp.0"
        if root in layers:
            scores[root] = score
        if len(scores) == len(layers):
            break
    return scores


@torch.no_grad()
def lrp_opt_scores(model, layers, loader, device, model_name):
    vit = isinstance(model, VisionTransformer)
    graph = None if vit else OptimizedCNNGraph(model, model_name)
    totals = {name: layer.weight.new_zeros(layer.weight.shape[0]) for name, layer in layers.items()}
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if vit:
            scores = vit_relevance(model, images, labels, layers)
        else:
            logits = graph.run(images)
            scores = graph.backpropagate(output_relevance(logits, labels), layers)
        for name, score in scores.items():
            totals[name].add_(score)
    # MAG in Appendix F ranks the magnitude of the signed aggregate globally.
    return {name: score.abs().cpu() for name, score in totals.items()}
