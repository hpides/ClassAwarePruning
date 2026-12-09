"""Run one model/dataset/strategy combination at one or more pruning ratios."""

import json
from copy import deepcopy
from math import isfinite
from pathlib import Path
from time import perf_counter

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import ListConfig, OmegaConf

from checkpoints import resolve_pretrained_checkpoint, sha256
from data import class_ids, make_loaders, model_num_classes, selected_classes
from evaluation import evaluate, profile_model
from models import build_model, classifier, select_classes
from pruning import DATA_FREE, prune_variants, synchronize, validate_method
from pruning.gpu_tracking import GPUTracker
from pruning.ratio_mapping import DEFAULT_PATH, MAX_ATTEMPTS, TOLERANCE, Mapping, context, initial_ratio, retry_ratio
from pruning.structure import apply_plan
from pruning.unstructured import WeightMask, global_masks, weight_scores, weights
from training import fit, save_checkpoint


def validate(cfg):
    if cfg.pruning.ratio_mode not in {"target", "raw"}:
        raise ValueError("pruning.ratio_mode must be target or raw.")
    value = cfg.pruning.pruning_ratio
    ratios = list(value) if isinstance(value, (list, tuple, ListConfig)) else [value]
    if not ratios or any(not isinstance(ratio, (int, float)) or isinstance(ratio, bool)
                         or not isfinite(ratio) or not 0 <= ratio <= 1 for ratio in ratios):
        raise ValueError("pruning.pruning_ratio must contain numbers between 0 and 1.")
    classes, available = selected_classes(cfg), set(class_ids(cfg))
    if not classes or len(set(classes)) != len(classes) or any(
        type(label) is not int or label not in available for label in classes
    ):
        raise ValueError(f"selected_classes must contain distinct class IDs from {cfg.dataset.name}.")
    if len(classes) < 2 and cfg.pruning.name == "catro" and any(ratios):
        raise ValueError("CATRO requires at least two selected classes.")
    validate_method(cfg.model.name, cfg.pruning)
    if cfg.model.name == "vit_b_16" and cfg.dataset.image_size not in (None, 224):
        raise ValueError("ViT-B/16 requires 224-pixel inputs.")
    if cfg.dataset.image_size is not None:
        minimum = 32 if cfg.model.name == "vgg16" else 1
        if cfg.dataset.image_size < minimum:
            raise ValueError(f"{cfg.model.name} requires images of at least {minimum} pixels per side.")
    if not 0 < cfg.dataset.val_split < 1:
        raise ValueError("dataset.val_split must be between 0 and 1.")
    fraction = cfg.dataset.subsample_ratio
    cap = cfg.dataset.subsample_size_per_class
    if (fraction is not None and not 0 < fraction <= 1) or (cap is not None and cap < 1):
        raise ValueError("Use a positive per-class sample cap or a fraction in (0, 1].")
    if cfg.training.train and cfg.training.epochs is not None and cfg.training.epochs < 1:
        raise ValueError("training.epochs must be positive or null for base training.")
    epochs = cfg.training.retrain_epochs
    if cfg.training.retrain_after_pruning and epochs is not None and (type(epochs) is not int or epochs < 1):
        raise ValueError("training.retrain_epochs must be a positive integer or null for fine-tuning.")
    if cfg.evaluation.retraining_smoke_test and not cfg.training.retrain_after_pruning:
        raise ValueError("Retraining smoke tests require training.retrain_after_pruning=true.")
    if min(cfg.training.batch_size_train, cfg.training.batch_size_test, cfg.training.patience) < 1:
        raise ValueError("Training batch sizes and patience must be positive.")
    if cfg.pruning.batch_size is not None and cfg.pruning.batch_size < 1:
        raise ValueError("pruning.batch_size must be positive or null.")
    if cfg.use_knowledge_distillation and (
        not cfg.training.retrain_after_pruning or cfg.pruning.name.startswith("unstructured_")
    ):
        raise ValueError("Distillation requires structured pruning with retraining enabled.")
    return ratios


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_weight_mask(model, mask):
    masked_weights = 0
    for name, keep in mask.keep.items():
        weight = model.get_submodule(name).weight.detach()
        weight_chunks = weight.reshape(-1).split(1_000_000)
        keep_chunks = keep.reshape(-1).split(1_000_000)
        if any(weight_chunk.masked_select(~keep_chunk).count_nonzero().item()
               for weight_chunk, keep_chunk in zip(weight_chunks, keep_chunks)):
            raise ValueError(f"Unstructured pruning left nonzero weights at masked positions in {name}.")
        masked_weights += keep.numel() - keep.count_nonzero().item()
    return masked_weights


def pruning_runs(cfg, base, ratios, data, example, device):
    """Yield accepted variants or diagnostics for targets that cannot be met."""
    arguments = (data.calibration, example, device, data.classes)
    if cfg.pruning.ratio_mode == "raw":
        for ratio, variant in zip(ratios, prune_variants(base, cfg, ratios, *arguments)):
            yield {"requested_ratio": ratio, "input_ratio": ratio}, variant
        return

    baseline = sum(parameter.numel() for parameter in base.parameters())
    head_removed = 0
    if cfg.replace_last_layer:
        _, head = classifier(base)
        head_removed = (head.out_features - len(data.classes)) * (head.in_features + int(head.bias is not None))
    head_fraction = head_removed / baseline
    checkpoint = cfg.model.pretrained_weights_path
    digest = sha256(checkpoint) if checkpoint else None
    config = OmegaConf.to_container(cfg, resolve=True)
    config["dataset"]["image_size"] = data.image_size
    key = context(config, data.classes, data.calibration_counts, baseline, digest)
    mapping = Mapping(cfg.pruning.mapping_path or DEFAULT_PATH)
    points = mapping.points(key)

    for target in ratios:
        if target > 0 and head_fraction - target > TOLERANCE + 1e-12:
            print(f"Pruning target {target:.2%} skipped | classifier narrowing alone removes {head_fraction:.2%}.",
                  flush=True)
            yield {
                "requested_ratio": target, "input_ratio": 0.0, "target_status": "head_floor",
                "achieved_pruning_fraction": head_fraction, "pruning_removed_parameters": head_removed,
                "pruning_masked_weights": 0, "parameters": baseline - head_removed, "masked_weights": 0,
                "parameter_reduction": head_fraction, "effective_parameter_reduction": head_fraction,
                "pruned_channels": 0, "pruning_attempts": 0,
            }, None
            continue
        ratio = 0.0 if target <= head_fraction else initial_ratio(points, target)
        measured = {}
        endpoint = None
        calibration = selection = removal = 0.0
        while True:
            # Each retry starts from the original weights, then applies the configured head change.
            candidate = prune_variants(base, cfg, [ratio], *arguments)
            try:
                model, plan, mask, calibrated, selected, cut = next(candidate)
            finally:
                candidate.close()
            calibration += calibrated
            selection += selected
            removal += cut
            removed = baseline - sum(parameter.numel() for parameter in model.parameters())
            masked = verify_weight_mask(model, mask) if mask.keep else 0
            achieved = (removed + masked) / baseline
            measured[ratio] = achieved
            measurement = {
                "requested_ratio": target, "input_ratio": ratio,
                "achieved_pruning_fraction": achieved, "pruning_removed_parameters": removed,
                "pruning_masked_weights": masked,
            }
            if ratio == 1:
                endpoint = {
                    **measurement, "target_status": "input_limit",
                    "parameters": baseline - removed, "masked_weights": masked,
                    "parameter_reduction": removed / baseline,
                    "effective_parameter_reduction": achieved,
                    "pruned_channels": sum(map(len, plan.values())),
                }
            print(f"Pruning target {target:.2%} | input {ratio:.4%} | measured {achieved:.2%}", flush=True)
            within_tolerance = abs(achieved - target) <= TOLERANCE + 1e-12
            if target == 0 or within_tolerance:
                point = {"input_ratio": ratio, "target_fraction": target, "achieved_fraction": achieved,
                         "removed_parameters": removed, "masked_weights": masked,
                         "source": cfg.run_name or "direct run"}
                if within_tolerance:
                    with mapping.update() as table:
                        mapping.merge(table, key, [point])
                        points = mapping.curve(table, key)["points"]
                yield {**measurement, "pruning_attempts": len(measured)}, (
                    model, plan, mask, calibration, selection, removal
                )
                del model, plan, mask
                break

            del model, plan, mask
            next_ratio = retry_ratio(measured, target)
            if next_ratio is None or len(measured) >= MAX_ATTEMPTS:
                if 1.0 not in measured:
                    ratio = 1.0
                    continue
                print(f"Pruning target {target:.2%} missed. Recording {measured[1.0]:.2%} "
                      "measured at 100% input.", flush=True)
                yield {**endpoint, "pruning_attempts": len(measured)}, None
                break
            ratio = next_ratio


def smoke_test(cfg, output, base, ratios, data, example, device, tracker):
    if cfg.replace_last_layer or (cfg.pruning.ratio_mode == "raw" and any(ratio <= 0 for ratio in ratios)):
        raise ValueError("Pruning smoke tests require replace_last_layer=false and positive ratios in raw mode.")
    _, head = classifier(base)
    # The randomly initialized torchvision ViT head is all zero. A nonzero
    # head gives supervised scoring methods a signal on synthetic inputs.
    if cfg.model.name == "vit_b_16" and not cfg.training.use_pretrained_model and not cfg.model.pretrained_weights_path:
        head.reset_parameters()
    base.eval()
    base_parameters = sum(parameter.numel() for parameter in base.parameters())
    report = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "device": str(device),
        "classes": data.classes,
        "calibration_samples_per_class": data.calibration_counts,
        "baseline": {"parameters": base_parameters},
        "runs": [],
        **tracker.metadata,
    }
    variants = pruning_runs(cfg, base, ratios, data, example, device)
    unstructured = cfg.pruning.name.startswith("unstructured_")
    ocap_ab = cfg.pruning.name == "ocap" and cfg.pruning.variant == "ab"
    total_weights = sum(weight.numel() for weight in weights(base).values()) if unstructured else 0
    for (measurement, variant), pruning_gpu in tracker.pruning(variants):
        measurement.update(pruning_gpu)
        if variant is None:
            report["runs"].append(measurement)
            write_json(output / "metrics.json", report)
            continue
        model, plan, mask, _, _, _ = variant
        ratio = measurement["input_ratio"]
        parameters = sum(parameter.numel() for parameter in model.parameters())
        pruned_channels = sum(map(len, plan.values()))
        masked_weights = 0
        if unstructured:
            masked_weights = verify_weight_mask(model, mask)
            if (masked_weights != int(ratio * total_weights) or parameters != base_parameters
                    or (cfg.pruning.ratio_mode == "raw" and not masked_weights)):
                raise ValueError("Unstructured pruning must meet the mask budget and preserve parameter count.")
        else:
            removed_parameters = parameters < base_parameters
            valid_noop = (ocap_ab or cfg.pruning.ratio_mode == "target") and (
                pruned_channels == 0 and parameters == base_parameters
            )
            if not valid_noop and (pruned_channels == 0 or not removed_parameters):
                raise ValueError("Structured pruning must remove channels and reduce parameter count.")

        with tracker.measure() as forward_gpu, torch.no_grad():
            images, _ = next(iter(data.subset_test if cfg.evaluation.test_inference else data.subset_train))
            logits = model(images.to(device))
            if logits.shape != (len(images), head.out_features) or not torch.isfinite(logits).all():
                raise ValueError("The pruned model must produce finite logits with the expected shape.")
        row = {
            **measurement, "parameters": parameters, "masked_weights": masked_weights,
            "pruned_channels": pruned_channels, "output_shape": list(logits.shape),
        }
        if forward_gpu is not None:
            row["forward_check_gpu"] = forward_gpu
        if cfg.evaluation.retraining_smoke_test:
            torch.manual_seed(cfg.seed)
            data.subset_train.generator.manual_seed(cfg.seed)
            rows = torch.tensor(data.classes, device=device)
            start = perf_counter()
            row["retraining"] = tracker.record(
                fit, model, data.subset_train, data.subset_validation, device, cfg.training,
                retrain=True, rows=rows, mask=mask,
            )
            synchronize(device)
            row["retraining_seconds"] = perf_counter() - start
            if unstructured:
                verify_weight_mask(model, mask)
            if cfg.evaluation.test_inference:
                row["test_samples"] = len(data.subset_test.dataset)
                row["after_retraining"] = tracker.record(
                    evaluate, model, data.subset_test, device, data.classes, False,
                    cfg.evaluation.warmup_batches, cfg.inference_with_onnx,
                    expected_outputs=head.out_features,
                )
                print(f"Test accuracy after retraining: {row['after_retraining']['accuracy_pct']:.2f}%", flush=True)
        report["runs"].append(row)
        write_json(output / "metrics.json", report)
        print(f"Pruning smoke test passed at ratio {ratio:g}", flush=True)
        del model, mask, variant
    return report


def pruning_curve(cfg, output, base, ratios, data, example, device, tracker):
    base.eval()
    baseline = sum(parameter.numel() for parameter in base.parameters())
    report = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "device": str(device),
        "classes": data.classes,
        "calibration_samples_per_class": data.calibration_counts,
        "baseline": {"parameters": baseline},
        "runs": [],
        **tracker.metadata,
    }
    variants = prune_variants(base, cfg, ratios, data.calibration, example, device, data.classes)
    for ratio, ((model, plan, mask, _, _, _), pruning_gpu) in zip(ratios, tracker.pruning(variants)):
        parameters = sum(parameter.numel() for parameter in model.parameters())
        removed = baseline - parameters
        masked = sum(keep.numel() - keep.count_nonzero().item() for keep in mask.keep.values())
        report["runs"].append({
            "requested_ratio": ratio,
            "parameters": parameters,
            "removed_parameters": removed,
            "parameter_reduction": removed / baseline,
            "pruned_channels": sum(map(len, plan.values())),
            "masked_weights": masked,
            "effective_parameter_reduction": (removed + masked) / baseline,
            **pruning_gpu,
        })
        write_json(output / "metrics.json", report)
        print(f"Requested {ratio:.0%} | removed {removed:,} ({removed / baseline:.2%}) | "
              f"masked {masked:,}", flush=True)
        del model
    return report


def run(cfg, output):
    if cfg.evaluation.pruning_curve and (
        cfg.training.train or cfg.training.retrain_after_pruning
        or cfg.evaluation.pruning_smoke_test or cfg.evaluation.retraining_smoke_test
    ):
        raise ValueError("Pruning curves require training, retraining and smoke modes to be disabled.")
    checkpoint = resolve_pretrained_checkpoint(cfg)
    if checkpoint is not None:
        cfg.model.pretrained_weights_path = str(checkpoint)
        print(f"Loading checkpoint: {checkpoint}", flush=True)
    ratios = validate(cfg)
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    samples = cfg.num_pruning_samples
    if samples is None:
        samples = cfg.pruning.get("samples_per_class", 500)
    if type(samples) is not int or samples < 1:
        raise ValueError("num_pruning_samples must be a positive number of samples per class.")
    data = make_loaders(cfg, calibrate=cfg.pruning.name not in DATA_FREE and any(ratios), samples_per_class=samples)
    classes = data.classes
    example = torch.zeros(1, 3, data.image_size, data.image_size, device=device)
    num_classes = model_num_classes(cfg)
    base = build_model(cfg.model.name, num_classes, pretrained=cfg.training.use_pretrained_model,
                       imagenette_head=cfg.dataset.name == "imagenette" and not cfg.dataset.use_imagenet_labels,
                       checkpoint=cfg.model.pretrained_weights_path).to(device)
    tracker = GPUTracker(cfg.evaluation.track_gpu, device)
    print(f"{cfg.model.name} / {cfg.dataset.name} / {cfg.pruning.name} on {device}, classes {classes}", flush=True)

    if cfg.evaluation.pruning_curve:
        return pruning_curve(cfg, output, base, ratios, data, example, device, tracker)
    if cfg.evaluation.pruning_smoke_test or cfg.evaluation.retraining_smoke_test:
        return smoke_test(cfg, output, base, ratios, data, example, device, tracker)

    checkpoint_dir = None
    if cfg.evaluation.save_models:
        checkpoint_dir = Path(cfg.evaluation.checkpoint_dir or output).expanduser().resolve()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def test(model, narrowed):
        return tracker.record(evaluate, model, data.subset_test, device, classes, narrowed,
                              cfg.evaluation.warmup_batches, cfg.inference_with_onnx)

    base_training = None
    if cfg.training.train:
        base_training = tracker.record(
            fit, base, data.train, data.validation, device, cfg.training,
            checkpoint_path=checkpoint_dir / "base.pt" if checkpoint_dir is not None else None,
        )

    baseline = test(base, False) if cfg.evaluation.test_inference else {}
    baseline.update(profile_model(base, example, cfg.evaluation.count_flops))
    base_weight_counts = {name: p.numel() for name, p in weights(base).items()}
    report = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "device": str(device),
        "classes": classes,
        "calibration_samples_per_class": data.calibration_counts,
        "base_training": base_training,
        "baseline": baseline,
        "runs": [],
        **tracker.metadata,
    }

    rows = None if cfg.replace_last_layer else torch.tensor(classes, device=device)
    variants = pruning_runs(cfg, base, ratios, data, example, device)
    for index, ((measurement, variant), pruning_gpu) in enumerate(tracker.pruning(variants), start=1):
        measurement.update(pruning_gpu)
        if variant is None:
            report["runs"].append(measurement)
            write_json(output / "metrics.json", report)
            continue
        ratio = measurement["requested_ratio"]
        model, plan, mask, calibration, selection, removal = variant
        immediate = test(model, cfg.replace_last_layer) if cfg.evaluation.test_inference else None
        model_stats = profile_model(model, example, cfg.evaluation.count_flops)
        current_weights = weights(model)
        counts = {name: p.numel() for name, p in current_weights.items()}
        original_channels = {name: base.get_submodule(name).weight.shape[0] for name in plan}
        row = {
            **measurement,
            "selection_seconds": calibration + selection,
            "shared_calibration_seconds": calibration,
            "removal_seconds": removal,
            "pruning_seconds": calibration + selection + removal,
            "model": model_stats,
            "parameter_reduction": 1 - model_stats["parameters"] / baseline["parameters"],
            "pruned_channels": sum(map(len, plan.values())),
            "layer_weight_reduction": {name: 1 - counts[name] / old for name, old in base_weight_counts.items()},
            "root_channel_reduction": {name: len(indices) / original_channels[name] for name, indices in plan.items()},
        }
        if immediate is not None:
            row["after_pruning"] = immediate
        if "flops" in baseline:
            row["flops_reduction"] = 1 - model_stats["flops"] / baseline["flops"]
        unstructured = cfg.pruning.name.startswith("unstructured_")
        if unstructured:
            masked = measurement.get("pruning_masked_weights")
            if masked is None:
                masked = sum(m.numel() - m.count_nonzero().item() for m in mask.keep.values())
            row["masked_weights"] = masked
            row["masked_weight_fraction"] = masked / sum(counts.values())
            row["effective_parameter_reduction"] = 1 - (model_stats["parameters"] - masked) / baseline["parameters"]
        path = metadata = None
        if checkpoint_dir is not None:
            dataset = cfg.dataset.name
            if cfg.dataset.get("class_subset"):
                dataset += f"-{cfg.dataset.class_subset}"
            method = cfg.pruning.name
            if method == "torchpruner":
                method += f"-{cfg.pruning.attribution}"
            elif method == "ocap":
                method += f"-{cfg.pruning.variant}"
            actual = row.get("effective_parameter_reduction", row["parameter_reduction"])
            requested = "target" if cfg.pruning.ratio_mode == "target" else "input"
            path = checkpoint_dir / (
                f"{cfg.model.name}__{dataset}__{method}__{requested}-{100 * ratio:.2f}pct"
                f"__actual-{100 * actual:.2f}pct__{index:03d}.pt"
            )
            metadata = {
                "model": cfg.model.name, "num_classes": num_classes, "image_size": data.image_size,
                "classes": classes, "narrowed": cfg.replace_last_layer, "plan": plan,
                "dataset": cfg.dataset.name, "pruning": OmegaConf.to_container(cfg.pruning, resolve=True),
                "run_name": cfg.run_name, "requested_ratio": ratio, "input_ratio": measurement["input_ratio"],
                "parameter_reduction": row["parameter_reduction"],
                "achieved_pruning_fraction": actual,
            }
        if cfg.training.retrain_after_pruning:
            torch.manual_seed(cfg.seed)
            data.subset_train.generator.manual_seed(cfg.seed)
            start = perf_counter()
            teacher = None
            if cfg.use_knowledge_distillation:
                teacher = deepcopy(base)
                if cfg.replace_last_layer:
                    select_classes(teacher, classes)
                excess = sum(p.numel() for p in teacher.parameters()) - model_stats["parameters"]
                magnitude = weight_scores(teacher, "unstructured_magnitude", None, device, cfg.seed)
                prunable = sum(values.numel() for values in magnitude.values())
                teacher_mask = WeightMask(global_masks(magnitude, min(1.0, excess / prunable)))
                del magnitude
                teacher_mask.to(device).apply(teacher)
                teacher_training = tracker.record(
                    fit, teacher, data.subset_train, data.subset_validation, device, cfg.training,
                    retrain=True, rows=rows, mask=teacher_mask,
                )
                if "gpu" in teacher_training:
                    row["teacher_training_gpu"] = teacher_training["gpu"]
                del teacher_mask
            row["retraining"] = tracker.record(
                fit, model, data.subset_train, data.subset_validation, device, cfg.training,
                retrain=True, rows=rows, mask=mask, teacher=teacher,
                checkpoint_path=path, checkpoint_metadata=metadata,
            )
            del teacher
            synchronize(device)
            row["retraining_seconds"] = perf_counter() - start
            if cfg.evaluation.test_inference:
                row["after_retraining"] = test(model, cfg.replace_last_layer)
        row["total_preparation_seconds"] = row["pruning_seconds"] + row.get("retraining_seconds", 0)

        if unstructured:
            zeros = {name: p.numel() - p.count_nonzero().item() for name, p in current_weights.items()}
            row["weight_sparsity"] = sum(zeros.values()) / sum(counts.values())
            row["layer_sparsity"] = {name: zeros[name] / count for name, count in counts.items()}

        if path is not None:
            if not cfg.training.retrain_after_pruning:
                save_checkpoint(path, {**metadata, "state_dict": model.state_dict()})
            row["checkpoint"] = str(path) if cfg.evaluation.checkpoint_dir else path.name
        report["runs"].append(row)
        write_json(output / "metrics.json", report)
        reduction = (f"weight sparsity {row['weight_sparsity']:.2%}" if "weight_sparsity" in row
                     else f"parameters removed {row['parameter_reduction']:.2%}")
        accuracy_note = f" | accuracy {immediate['macro_accuracy_pct']:.2f}%" if immediate is not None else ""
        print(f"Ratio {ratio:g}{accuracy_note} | {reduction}", flush=True)
        del model, mask, current_weights, variant
    return report


@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg):
    output = Path(HydraConfig.get().runtime.output_dir)
    if cfg.log_results:
        import wandb

        with wandb.init(project="ClassAwarePruning", name=cfg.run_name,
                        config=OmegaConf.to_container(cfg, resolve=True)) as tracking:
            report = run(cfg, output)
            for row in report["runs"]:
                tracking.log({"baseline": report["baseline"], **row})
    else:
        run(cfg, output)
    print(f"Metrics saved to {output / 'metrics.json'}")


if __name__ == "__main__":
    main()
