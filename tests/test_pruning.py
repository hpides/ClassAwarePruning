import itertools
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models.vision_transformer import VisionTransformer

from pruning import channel_plan, method_incompatibility, prune_variants
from pruning.activation import activation_source, attribution_scores, ocap_plans, ocap_votes
from pruning.catro import scatter_diagonals, trace_ratio_indices
from pruning.lrp import conv_relevance, lrp_scores
from pruning.lrp_opt import attention_values, linear_relevance, lrp_opt_scores
from pruning.structure import apply_plan, eligible_layers
from pruning.unstructured import WeightMask, global_masks
from training import fit


class PruningTests(unittest.TestCase):
    def test_ln_and_global_budget_include_ties_and_keep_a_channel(self):
        scores = {"first": torch.tensor([4., 1., 3., 2.]), "second": torch.zeros(2)}
        self.assertEqual(channel_plan(scores, 0.5), {"first": [1, 3], "second": [0]})
        self.assertEqual(channel_plan(scores, 1, global_scope=True), {"second": [0], "first": [1, 3, 2]})

    def test_global_mask_has_exact_count_and_prevents_regrowth(self):
        scores = {"0": torch.tensor([[2., 1., 1.], [1., 2., 2.]])}
        keep = global_masks(scores, 0.5)
        self.assertEqual(keep["0"].tolist(), [[True, False, False], [False, True, True]])
        expected = keep["0"][[1, 0]]
        model = nn.Sequential(nn.Linear(3, 2, bias=False))
        mask = WeightMask(keep)
        mask.select_classes(model, [1, 0])
        mask.apply(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        for _ in range(2):
            optimizer.zero_grad()
            model(torch.ones(1, 3)).sum().backward()
            optimizer.step()
            mask.apply(model)
        self.assertTrue(torch.equal(model[0].weight != 0, expected))

    def test_ocap_unions_images_from_different_batches(self):
        layer = nn.Conv2d(3, 3, 1, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.eye(3).reshape_as(layer.weight))
        model = nn.Sequential(layer)
        images = torch.tensor([[5., 1., 0.], [1., 5., 0.]]).view(2, 3, 1, 1)
        data = TensorDataset(images, torch.tensor([0, 1]))

        class Config:
            variant, negative_slope, activation_func = "ab", 0.14, "none"

        ratio = 2 / 3
        for batch_size in (1, 2):
            plans = list(ocap_plans(model, {"0": layer}, DataLoader(data, batch_size=batch_size),
                                    [0, ratio], torch.device("cpu"), Config()))
            self.assertEqual(plans, [{}, {"0": [2]}])
        self.assertEqual(ocap_votes(torch.zeros(2, 3), ratio).tolist(), [2, 2, 2])
        config = Config()
        config.variant = "fr"
        plans = list(ocap_plans(model, {"0": layer}, DataLoader(data, batch_size=1),
                                [ratio], torch.device("cpu"), config))
        self.assertEqual(plans, [{"0": [2, 0]}])

    def test_taylor_matches_per_example_loss_derivatives(self):
        torch.manual_seed(7)
        layer = nn.Conv2d(2, 3, 1)
        model = nn.Sequential(layer, nn.ReLU(inplace=True), nn.Flatten(), nn.Linear(12, 2)).eval()
        inputs, labels = torch.randn(3, 2, 2, 2), torch.tensor([1, 0, 1])
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
        actual = attribution_scores(model, {"0": layer}, loader, torch.device("cpu"), "taylor")["0"]
        expected = torch.zeros(3)
        for image, label in zip(inputs, labels):
            activations = model[0](image[None])
            output = model[3](F.relu(activations).flatten(1))
            gradient, = torch.autograd.grad(F.cross_entropy(output, label[None]), activations)
            expected += (gradient * activations).flatten(2).sum(-1).abs()[0].detach()
        torch.testing.assert_close(actual, expected)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_catro_scatter_matches_laplacian_and_trace_ratio_matches_exhaustive_search(self):
        labels = torch.tensor([0, 1, 0, 1, 0])
        inputs = torch.randn(5, 3, 2, 2, generator=torch.Generator().manual_seed(7))
        layer = nn.Identity()
        positions = [
            (inputs[start:end], {label: (labels[start:end] == label).nonzero(as_tuple=True)[0]
                                 for label in labels[start:end].unique().tolist()})
            for start, end in [(0, 3), (3, 5)]
        ]
        between, within = scatter_diagonals(layer, layer, positions, torch.device("cpu"))
        membership = F.one_hot(labels).float()
        within_graph = (membership / membership.sum(0)) @ membership.T
        between_graph = torch.full((5, 5), 1 / 5) - within_graph

        def diagonal(graph):
            laplacian = graph.sum(1).diag() - graph
            return torch.einsum("icp,ij,jcp->c", inputs.flatten(2), laplacian, inputs.flatten(2))

        torch.testing.assert_close(between, diagonal(between_graph))
        torch.testing.assert_close(within, diagonal(within_graph))
        removed = trace_ratio_indices(between, within, 2, 1e-10)
        keep = [i for i in range(len(within)) if i not in removed]

        def trace_ratio(indices):
            return between[indices].sum() / within[indices].sum()

        self.assertEqual(trace_ratio(keep), max(trace_ratio(list(pair)) for pair in itertools.combinations(range(3), 2)))

    def test_lrp_positive_paths_and_true_class_anchor(self):
        first = nn.Conv2d(2, 2, 1, bias=False)
        with torch.no_grad():
            first.weight.copy_(torch.eye(2).reshape_as(first.weight))
        head = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.eye(2))
        model = nn.Sequential(first, nn.ReLU(inplace=True), Flatten(), head).eval()
        images = torch.ones(3, 2, 1, 1)
        labels = torch.tensor([0, 1, 1])
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        score = lrp_scores(model, {"0": first}, loader, torch.device("cpu"))["0"]
        torch.testing.assert_close(score, torch.tensor([1 / 3, 2 / 3]))
        relevance = conv_relevance(first, images, torch.ones_like(images), first.weight)
        torch.testing.assert_close(relevance, torch.ones_like(relevance))

    def test_lrp_opt_takes_magnitude_after_signed_aggregation(self):
        mixed = linear_relevance(torch.ones(1, 2), torch.tensor([[2., -1.]]),
                                 None, torch.ones(1, 1), "epsilon")
        torch.testing.assert_close(mixed, torch.tensor([[2., -1.]]))
        first = nn.Conv2d(2, 2, 1, bias=False)
        head = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            first.weight.copy_(torch.eye(2).reshape_as(first.weight))
            head.weight.fill_(1)
        model = nn.Sequential(first, Flatten(), head).eval()
        images = torch.tensor([[2., -1.], [-2., 3.]]).view(2, 2, 1, 1)
        loader = DataLoader(TensorDataset(images, torch.zeros(2, dtype=torch.long)), batch_size=1)
        # The first filter's scores cancel across calibration batches.
        score = lrp_opt_scores(model, {"0": first}, loader, torch.device("cpu"), "vgg16")["0"]
        torch.testing.assert_close(score, torch.tensor([0., 2.]))

    def test_lrp_opt_vit_scores_and_physically_removes_mlp_neurons(self):
        torch.manual_seed(5)
        model = VisionTransformer(image_size=16, patch_size=8, num_layers=4, num_heads=2,
                                  hidden_dim=8, mlp_dim=16, num_classes=3).eval()
        with torch.no_grad():
            model.heads.head.weight.normal_(std=0.1)
            attention = model.encoder.layers[0].self_attention
            tokens = torch.randn(2, 5, 8)
            probabilities, values = attention_values(attention, tokens)
            explicit = attention.out_proj((probabilities @ values).transpose(1, 2).reshape_as(tokens))
            expected, _ = attention(tokens, tokens, tokens, need_weights=False)
            torch.testing.assert_close(explicit, expected)

        images = torch.randn(3, 3, 16, 16)
        loader = DataLoader(TensorDataset(images, torch.tensor([2, 0, 2])), batch_size=2)
        layers = eligible_layers(model, 0)
        scores = lrp_opt_scores(model, layers, loader, torch.device("cpu"), "vit_b_16")
        self.assertEqual(set(scores), set(layers))
        self.assertTrue(all(values.shape == (16,) and values.count_nonzero() for values in scores.values()))
        plan = channel_plan(scores, 0.25, global_scope=True)
        self.assertEqual(sum(map(len, plan.values())), 16)
        original_params = sum(parameter.numel() for parameter in model.parameters())
        apply_plan(model, plan, images[:1])
        self.assertLess(sum(parameter.numel() for parameter in model.parameters()), original_params)
        self.assertEqual(model(images).shape, (3, 3))

    def test_vit_attributions_match_per_example_token_reductions(self):
        torch.manual_seed(17)
        model = VisionTransformer(image_size=16, patch_size=8, num_layers=2, num_heads=2,
                                  hidden_dim=8, mlp_dim=16, num_classes=3).eval()
        with torch.no_grad():
            model.heads.head.weight.normal_(std=0.1)
        layers = eligible_layers(model, 0)
        images = torch.randn(3, 3, 16, 16)
        labels = torch.tensor([2, 0, 1])
        for metric in ("taylor", "sensitivity", "apoz"):
            sources = ({name: activation_source(model, name, layer) for name, layer in layers.items()}
                       if metric == "apoz" else layers)
            expected = {name: torch.zeros(16) for name in layers}
            captured = {}
            handles = [layer.register_forward_hook(
                lambda _module, _inputs, output, name=name: captured.__setitem__(name, output))
                for name, layer in sources.items()]
            try:
                for image, label in zip(images, labels):
                    logits = model(image[None])
                    if metric == "apoz":
                        for name, values in captured.items():
                            # TorchPruner's positive-activation rate, including
                            # both class and patch tokens after the actual GELU.
                            expected[name] += (values > 0).float().mean(dim=1)[0]
                    else:
                        gradients = torch.autograd.grad(F.cross_entropy(logits, label[None]),
                                                        tuple(captured.values()))
                        for (name, values), gradient in zip(captured.items(), gradients):
                            contribution = ((values * gradient).sum(dim=1).abs() if metric == "taylor"
                                            else gradient.abs().sum(dim=1))
                            expected[name] += contribution[0].detach()
            finally:
                for handle in handles:
                    handle.remove()
            for batch_size in (1, 2, 3):
                with self.subTest(metric=metric, batch_size=batch_size):
                    loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size)
                    actual = attribution_scores(model, sources, loader, torch.device("cpu"), metric)
                    for name in layers:
                        self.assertEqual(actual[name].shape, (16,))
                        torch.testing.assert_close(actual[name], expected[name], atol=1e-6, rtol=1e-5)
                    self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
                    self.assertTrue(all(not layer._forward_hooks for layer in sources.values()))

    def test_vit_four_strategies_remove_neurons_and_retrain_at_all_requested_ratios(self):
        torch.manual_seed(19)
        model = VisionTransformer(image_size=16, patch_size=8, num_layers=2, num_heads=2,
                                  hidden_dim=8, mlp_dim=16, num_classes=3).eval()
        with torch.no_grad():
            model.heads.head.weight.normal_(std=0.1)
        images, labels = torch.randn(3, 3, 16, 16), torch.tensor([2, 0, 1])
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        device = torch.device("cpu")
        ratios = [.25, .5, .75, .9]
        training = SimpleNamespace(epochs=1, patience=5, lr=.001, weight_decay=0., optimizer="adamw")
        original_params = sum(parameter.numel() for parameter in model.parameters())
        for metric in ("random", "taylor", "apoz", "sensitivity"):
            method = "random" if metric == "random" else "torchpruner"
            cfg = SimpleNamespace(model=SimpleNamespace(name="vit_b_16", skip_first_layers=1), seed=42,
                                  replace_last_layer=False)
            # Use OmegaConf for the same attribute/.get API as the CLI.
            from omegaconf import OmegaConf
            cfg.pruning = OmegaConf.create({"name": method, "attribution": metric,
                                           "use_original_labels": True})
            self.assertIsNone(method_incompatibility("vit_b_16", method))
            plans = []
            variants = prune_variants(model, cfg, ratios, loader, images[:1], device, [0, 1, 2])
            for ratio, (pruned, plan, _, *_timing) in zip(ratios, variants):
                with self.subTest(metric=metric, ratio=ratio):
                    plans.append(plan)
                    self.assertEqual(sum(map(len, plan.values())), int(16 * ratio))
                    self.assertEqual(pruned.encoder.layers[0].mlp[0].out_features, 16)
                    self.assertEqual(pruned.encoder.layers[1].mlp[0].out_features, 16 - int(16 * ratio))
                    self.assertEqual(pruned.encoder.layers[1].mlp[3].in_features, 16 - int(16 * ratio))
                    self.assertEqual(pruned.encoder.layers[1].self_attention.embed_dim, 8)
                    self.assertLess(sum(parameter.numel() for parameter in pruned.parameters()), original_params)
                    result = fit(pruned, loader, loader, device, training)
                    self.assertEqual(result["epochs_completed"], 1)
                    output = pruned(images)
                    self.assertEqual(output.shape, (3, 3))
                    self.assertTrue(torch.isfinite(output).all())
            if metric == "random":
                repeat = prune_variants(model, cfg, ratios, None, images[:1], device, [0, 1, 2])
                self.assertEqual([plan for _, plan, *_ in repeat], plans)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), original_params)
        self.assertTrue(all(layer.mlp[0].out_features == 16 for layer in model.encoder.layers))

    def test_vit_new_strategies_are_in_smoke_matrix(self):
        from experiments import smoke_matrix

        runs, skipped = smoke_matrix(dataset="gtsrb")
        vit = {(run["pruning"], run.get("pruning.attribution", "taylor"))
               for run in runs if run["model"] == "vit_b_16"}
        self.assertTrue({("random", "taylor"), ("torchpruner", "taylor"),
                         ("torchpruner", "apoz"), ("torchpruner", "sensitivity")} <= vit)
        self.assertEqual({run["pruning"] for run in skipped if run["model"] == "vit_b_16"},
                         {"cap", "catro", "lrp"})


class Flatten(nn.Module):
    def forward(self, inputs):
        return torch.flatten(inputs, 1)


if __name__ == "__main__":
    unittest.main()
