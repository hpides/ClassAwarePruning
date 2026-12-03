# Class-Aware Pruning v2

This repository runs the pruning benchmark from [Analyzing the Efficiency of Class-Aware Pruning](../Paper/Analyzing%20the%20Efficiency%20of%20Class-Aware%20Pruning.pdf) and the additional model and method comparisons from `Repo_with_additions`. A run loads or trains a base model, prunes it at the requested ratios, optionally fine-tunes it on the target classes, and records the model and accuracy measurements. The [method audit](METHOD_AUDIT.md) records the source comparisons and deviations from the original algorithms.

## Install and run

For an x86-64 Linux server running on CPU, create the Conda environment from the repository root. It installs CPU builds of PyTorch and Torchvision and the rest of the runtime dependencies from `pyproject.toml`.

```bash
conda env create -f environment.yml
conda activate cap-v2
python -m pip check
python experiments.py --experiment smoke-all --execute --set device=cpu
```

In a new shell, run `conda activate cap-v2` again before launching experiments.

For an x86-64 Linux server with an NVIDIA GPU and a driver compatible with CUDA 12.6, use `environment.cuda.yml`.

```bash
conda env create -f environment.cuda.yml
conda activate cap-v2-cuda
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python experiments.py --experiment smoke-gtsrb --execute --fail-fast --set device=cuda
```

To switch an existing `cap-v2` environment to the same CUDA build, activate it and run `python -m pip install --upgrade torch==2.7.1+cu126 torchvision==0.22.1+cu126 --index-url https://download.pytorch.org/whl/cu126`. This uses the [official PyTorch version pairing](https://pytorch.org/get-started/previous-versions/). The wheels install the CUDA runtime dependencies. The server needs a compatible NVIDIA driver, which you can inspect with `nvidia-smi`.

Python 3.10 or later is supported. Install a matching PyTorch and Torchvision build for your hardware, then install the project.

```bash
cd Repo_v2
python -m pip install -e .
```

Run a download-free CPU smoke test. Both ratios use the same starting model, and each gets its own result.

```bash
python main.py dataset=synthetic model=resnet18 pruning=catro \
  'selected_classes=[3,1]' 'pruning.pruning_ratio=[0,0.5]' \
  training.use_pretrained_model=false training.retrain_after_pruning=false
```

Run on ImageNet with the original Torchvision pretrained weights. Set the root to an ImageFolder layout with `train/<synset>/` and `val/<synset>/`. Pretrained weights use the standard ordering of the full 1,000 class directories.

```bash
python main.py dataset=imagenet dataset.root=/path/to/imagenet \
  model=resnet18 pruning=ocap pruning.pruning_ratio=0.99 \
  'selected_classes=[724,628,484,576,625,814,472,780,554,871]'
```

For a local checkpoint, set `model.pretrained_weights_path=/path/to/weights.pth`. It must have the full dataset-specific head and can be either a state dict or a dictionary with a `state_dict` key. Explicit paths take precedence over automatic checkpoint selection, including when `training.use_pretrained_model=false`. On GTSRB, `training.use_pretrained_model=true` loads `checkpoints/gtsrb/<model>.pt`. A missing checkpoint raises an error. On CIFAR-10, the flag initializes ImageNet features and a new classifier; set `training.train=true` to fit them before pruning. Imagenette can initialize a ten-output head directly from the matching ImageNet rows. Use `finetune.py` to prepare new GTSRB baselines from ImageNet.

| Component | Available values |
|---|---|
| Datasets | `imagenet`, `imagenette`, `cifar10`, `gtsrb`, `synthetic` |
| Models | `vgg16`, `resnet18`, `resnet50`, `resnet152`, `mobilenetv2`, `efficientnet_b0`, `vit_b_16` |
| Structured methods | `ln_structured`, `torchpruner` (Taylor, APoZ or sensitivity), `lrp` (Yeom et al.), `lrp_opt` (Hatefi et al.), `ocap`, `catro`, `random`, `cap` |
| Unstructured methods | `unstructured_magnitude`, `unstructured_random`, `unstructured_gradient`, `unstructured_taylor` |

Structured ViT pruning supports Ln-norm, OCAP and LRP-opt on the MLP hidden dimension. Both LRP variants support VGG-16 and the three ResNets. Select Hatefi et al.'s strategy with `pruning=lrp_opt`. CATRO requires at least two classes. Structured pruning preserves residual outputs in ResNet and uses internal expansion channels on MobileNetV2 and EfficientNet-B0.

Dataset roots default to `data/<dataset>`. CIFAR-10, Imagenette and GTSRB can download via `dataset.download=true`. Class IDs follow each dataset's label order. `dataset.use_imagenet_labels=true` on Imagenette uses ImageNet IDs and a 1,000-output base head. When omitted, `selected_classes` defaults to `[10,20,30]` on ImageNet and all dataset classes elsewhere.

`num_pruning_samples` sets the calibration cap per class. The default is 10 for LRP-opt, 25 for OCAP and CATRO, and 500 for the other data-based methods. A seeded stratified split reserves validation images before choosing calibration data. Set `dataset.subsample_size_per_class` or `dataset.subsample_ratio` to reduce the dataset before splitting. `pruning.batch_size` controls calibration batching independently of training. Calibration and validation use deterministic transforms.

## Prepare GTSRB baseline checkpoints

Fine-tune all seven models once, each starting from its configured Torchvision ImageNet weights. This runs baseline training without pruning. Preview the commands first, or add `--execute` to run them sequentially on your GPU.

```bash
python experiments.py --experiment finetune-gtsrb --set device=cuda
python experiments.py --experiment finetune-gtsrb --execute --fail-fast --set device=cuda
```

Defaults are AdamW with learning rate `0.0001`, batch size 16, seed 42, data augmentation, and all 43 classes. All model parameters are trainable. There is no fixed epoch limit. Each model stops after **five consecutive epochs without a strictly higher validation accuracy**, so ties count toward patience. `best.pt` is saved atomically on every improvement and remains available if training is interrupted. The best validation epoch is restored before a single test accuracy evaluation; the test split never selects the checkpoint.

Each sweep writes `outputs/sweeps/finetune-gtsrb-<timestamp>-<id>/runs.json`, which maps model names to their checkpoint paths. Each numbered run directory contains `best.pt`, `metrics.json` with the validation history, best epoch, training time and test accuracy, and `.hydra/config.yaml` with the settings. The weights load directly through `model.pretrained_weights_path`. Initial runs download GTSRB and the ImageNet weights if they are not cached. W&B is not used by this entry point.

To prepare just one model, use `finetune.py` directly. You can optionally impose an epoch limit or change patience with `training.epochs=30` or `training.patience=5`.

```bash
python finetune.py model=resnet18 device=cuda
python finetune.py model=vit_b_16 device=cuda training.epochs=30
```

Use `--set dataset.root=/path/to/gtsrb --set dataset.download=false` with the sweep to use an existing dataset, or the same Hydra overrides without `--set` with `finetune.py`. Inputs keep the existing defaults of 32x32 for CNNs and 224x224 for ViT. Pass `--set dataset.image_size=224` to fine-tune every model at 224x224 instead. When reusing a checkpoint, retain its input size and dataset preprocessing. The existing validation split is seeded and stratified by class at the image level.

Copy completed sweep checkpoints into the permanent model directory:

```bash
python checkpoints.py outputs/sweeps/finetune-gtsrb-20261202-142956-y4a3spcj
```

This creates `checkpoints/gtsrb/<model>.pt` and `<model>.json` for each successful run. The JSON sidecar keeps the source report, preprocessing, source run and SHA-256 checksum. Copies are verified and the original sweep is retained. The importer works after transferring a sweep from another server and refuses to replace different existing weights. The `.pt` files are ignored by Git, so copy the `checkpoints/` folder separately when transferring the repository without its data files.

`main.py` and experiments launched through `experiments.py` select these GTSRB weights with `training.use_pretrained_model=true`. Loading uses the repository directory regardless of the current working directory. Saved input sizes are applied when `dataset.image_size=null`; conflicting sizes or preprocessing raise an error. `finetune.py` and the `finetune-gtsrb` preset always start from ImageNet weights to create new baselines.

For example, reuse a registered baseline for a pruning experiment without training the base again:

```bash
python main.py dataset=gtsrb model=resnet18 device=cuda \
  training.use_pretrained_model=true \
  training.train=false pruning=ocap pruning.pruning_ratio=0.75 \
  'selected_classes=[1,3]'
```

Use the registered checkpoint for each model in the GTSRB smoke matrix:

```bash
python experiments.py --experiment smoke-gtsrb --execute --fail-fast \
  --set device=cuda --set training.use_pretrained_model=true
```

## Launch experiments

The launcher previews the exact commands by default and creates an isolated output directory for each run with `--execute`. It returns a nonzero exit code if any launched run fails and records exit codes in `runs.json`.

```bash
python experiments.py --list
python experiments.py --experiment paper --set dataset.root=/path/to/imagenet
python experiments.py --experiment 25 --retrain-control --set dataset.root=/path/to/imagenet --execute
python experiments.py --experiment smoke --execute
python experiments.py --experiment smoke-all --execute
python experiments.py --experiment smoke-gtsrb --execute --fail-fast
```

The `paper` preset sweeps Similar and Distinct ImageNet subsets on VGG-16 and ResNet-18. `class-counts` provides the 3-, 10- and 30-class sweeps. Legacy preset numbers 1–29 are still available, including the 50-class presets, the ViT comparison, CATRO, and mobile smoke tests. Ratios from earlier experiments are starting points for sweeps. Compare the measured reduction across methods because the same input ratio has different meanings.

`smoke-all` tests every configured model and pruning strategy on synthetic data. It also exercises APoZ, sensitivity, and OCAP-FR. It runs pruning and one post-pruning forward pass with the original classifier head. Each supported pair must produce finite logits and either reduce the parameter count (structured) or meet its weight-mask budget (unstructured). The sweep records supported runs in `runs.json` and incompatible combinations in `skipped.json`.

`smoke-gtsrb` uses the same model/strategy matrix, pruning ratios, and two calibration images per class. It calibrates on GTSRB, fine-tunes for one epoch on its training subset, and records accuracy on the official test split in `metrics.json` under `after_retraining`. It keeps the 43-output classifier and uses classes `[1,3]` for calibration, training, and accuracy by default. Pass `--set selected_classes=null` to include all 43 classes. As in `smoke-all`, the base models start from random weights.

The GTSRB preset enables [Torchvision's dataset download](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html) to `data/gtsrb` on first use. To use an existing Torchvision-format copy, pass `--set dataset.root=/path/to/gtsrb --set dataset.download=false`. The loader expects the `gtsrb/GTSRB/Training` and `gtsrb/GTSRB/Final_Test/Images` directories and the `gtsrb/GT-final_test.csv` file below that root. The preset requires the regular project dependencies and makes no pretrained-weight downloads.

Build a custom Cartesian product using repeated `--grid` options. Each grid dimension is a JSON list. Use `--set` for Hydra `key=value` overrides shared by the runs.

```bash
python experiments.py --grid 'dataset=["synthetic"]' \
  --grid 'model=["resnet18","mobilenetv2"]' \
  --grid 'pruning=["ln_structured","catro"]' \
  --grid 'pruning.pruning_ratio=[0.25,0.5]' \
  --set 'selected_classes=[3,1]' --set training.use_pretrained_model=false \
  --set training.retrain_after_pruning=false --execute
```

## Outputs

Plot a GTSRB retraining smoke sweep with one model per row and one pruning strategy per column:

```bash
python -m pip install -e '.[plotting]'
python plotting/plot_smoke.py outputs/sweeps/smoke-gtsrb-20261203-131212-1f7q73bv
```

The sweep's `plots/` folder receives a PNG and a vector PDF, plus `measurements.csv` and `plot_summary.json`. Each panel shows post-retraining test accuracy on the left axis and measured sample latency in milliseconds on the right. The default x-axis is `(removed parameters + masked weights) / original parameters`: physical removal for structured pruning and masks for unstructured pruning. Use `--degree physical` for physical removal only, which places unstructured results at zero. Requested pruning ratios are never used as measured fractions. Unsupported pairs are marked, and OCAP-AB/FR and TorchPruner attribution variants get separate columns. A sweep with one degree per pair produces isolated markers; sweeps with multiple degrees connect the measured points. Accuracy scales are shared across the grid and latency scales within each model row.

Each run writes `metrics.json` with baseline and per-ratio accuracy, per-class and macro accuracy, batch and per-sample inference latency, dense FLOPs, parameter counts, state-dict size, pruning distribution, and preparation timings. Fine-tuning restores the best validation epoch before test evaluation. The baseline uses the full classifier. The pruned model defaults to a physically narrowed head in the order of `selected_classes`. A zero-ratio control measures the effect of this classifier change alone.

`parameter_reduction` measures physical parameter removal. Unstructured methods additionally report actual weight sparsity and `effective_parameter_reduction`, which includes masked weights. FLOPs and size describe the dense PyTorch representation, including when its weights are sparse.

Set `evaluation.save_models=true` to store each pruned model's weights and channel plan. Use `models.load_pruned_checkpoint(path, device="cpu")` to reload it. Install `.[tracking]` and set `log_results=true` to log to W&B. Install `.[onnx]` for CPU ONNX Runtime or `.[onnx-gpu]` for CUDA, then set `inference_with_onnx=true` for ONNX accuracy and latency evaluation.

```bash
python -m unittest discover -s tests -v
```
