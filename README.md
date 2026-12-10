# Class-Aware Pruning v2

This repository runs the pruning benchmark from [Analyzing the Efficiency of Class-Aware Pruning](../Paper/Analyzing%20the%20Efficiency%20of%20Class-Aware%20Pruning.pdf) and the additional model and method comparisons from `Repo_with_additions`. A run loads or trains a base model, prunes it at the requested ratios, optionally fine-tunes it on the target classes, and records the model and accuracy measurements. The [method audit](METHOD_AUDIT.md) records the source comparisons and deviations from the original algorithms.

## Benchmark class subsets

The numbers are zero-based class IDs in the original dataset classifier. The labels below follow the order used by the experiments.

| Dataset | Subset | Class ID and label |
|---|---|---|
| ImageNet | Distinct | 985 daisy, 483 castle, 812 space shuttle, 924 guacamole, 107 jellyfish, 398 abacus, 970 alp, 51 triceratops, 145 king penguin, 916 website |
| ImageNet | Similar | 724 pirate ship, 628 ocean liner, 484 catamaran, 576 gondola, 625 lifeboat, 814 speedboat, 472 canoe, 780 schooner, 554 fireboat, 871 trimaran |
| CIFAR-100 | Distinct | 0 apple, 1 aquarium fish, 8 bicycle, 9 bottle, 23 cloud, 39 keyboard, 93 turtle, 68 road, 94 wardrobe, 99 worm |
| CIFAR-100 | Similar | 47 maple, 52 oak, 56 palm, 59 pine, 96 willow, 54 orchid, 62 poppy, 70 rose, 82 sunflower, 92 tulip |
| GTSRB | Distinct | 12 priority road, 13 yield, 14 stop, 17 no entry, 25 road work, 33 turn right ahead, 40 mandatory roundabout, 41 end of no passing |
| GTSRB | Similar | 0 speed limit 20 km/h, 1 speed limit 30 km/h, 2 speed limit 50 km/h, 3 speed limit 60 km/h, 4 speed limit 70 km/h, 5 speed limit 80 km/h, 7 speed limit 100 km/h, 8 speed limit 120 km/h |

ImageNet presets use the class lists in [experiments.py](experiments.py). CIFAR-100 and GTSRB support `dataset.class_subset=distinct` and `dataset.class_subset=similar` using [the CIFAR-100 config](config/dataset/cifar100.yaml) and [the GTSRB config](config/dataset/gtsrb.yaml).

## Install and run

For an x86-64 Linux server running on CPU, create the Conda environment from the repository root. It installs CPU builds of PyTorch and Torchvision and the rest of the runtime dependencies from `pyproject.toml`.

```bash
conda env create -f environment.yml
conda activate cap-v2
python -m pip check
python experiments.py --experiment smoke-all --execute --set device=cpu
```

In a new shell, run `conda activate cap-v2` again before launching experiments.

For an x86-64 Linux server with an NVIDIA GPU supported by the PyTorch CUDA 12.6 wheels, use `environment.cuda.yml`. For Blackwell GPUs such as the RTX PRO 6000, use `conda env create -f environment.blackwell.yml -n cap` and `conda activate cap`. That file uses the [PyTorch CUDA 12.8 wheels](https://pytorch.org/blog/pytorch-2-7/) with Blackwell support.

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

For a local checkpoint, set `model.pretrained_weights_path=/path/to/weights.pth`. It must have the full dataset-specific head and can be either a state dict or a dictionary with a `state_dict` key. Explicit paths take precedence over automatic checkpoint selection, including when `training.use_pretrained_model=false`. On GTSRB and CIFAR-100, `training.use_pretrained_model=true` loads `checkpoints/<dataset>/<model>.pt`. A missing checkpoint raises an error. On CIFAR-10, the flag initializes ImageNet features and a new classifier; set `training.train=true` to fit them before pruning. Imagenette can initialize a ten-output head directly from the matching ImageNet rows. Use `finetune.py` to prepare new GTSRB or CIFAR-100 baselines from ImageNet.

| Component | Available values |
|---|---|
| Datasets | `imagenet`, `imagenette`, `cifar10`, `cifar100`, `gtsrb`, `synthetic` |
| Models | `vgg16`, `resnet18`, `resnet50`, `resnet152`, `mobilenetv2`, `efficientnet_b0`, `vit_b_16` |
| Structured methods | `ln_structured`, `torchpruner` (Taylor, APoZ or sensitivity), `lrp` (Yeom et al.), `lrp_opt` (Hatefi et al.), `ocap`, `catro`, `random`, `cap` |
| Unstructured methods | `unstructured_magnitude`, `unstructured_random`, `unstructured_gradient`, `unstructured_taylor` |

Structured ViT pruning supports Ln-norm, OCAP, LRP-opt, random, and TorchPruner's Taylor, APoZ and sensitivity scores on the MLP hidden dimension. Taylor sums activation times loss gradient over tokens before taking the absolute value per image. Sensitivity sums absolute activation gradients over tokens. Both score the first MLP linear layer, while APoZ measures positive activation frequency after its GELU. All tokens, including the class token, contribute. Scores for the three TorchPruner criteria are L2-normalized per layer and ranked globally; `random` uses seeded scores and defaults to per-layer budgets. Removal physically slices the first linear layer's output neurons and the second linear layer's matching inputs, preserving attention and embedding widths. The smoke presets automatically include these four ViT combinations.

APoZ preserves the [TorchPruner implementation's positive-activation convention](https://github.com/marcoancona/TorchPruner/blob/65f6e3a377b68783765aa473bcbab874dce18e5c/torchpruner/attributions/methods/apoz.py). On GELU this is a positive-frequency score, not a literal measurement of exact zeros. These are explicit ViT adaptations of the CNN criteria, rather than a reproduction of a published ViT-specific APoZ/Taylor/sensitivity experiment.

Both LRP variants support VGG-16 and the three ResNets. Select Hatefi et al.'s strategy with `pruning=lrp_opt`. CATRO requires at least two classes. Structured pruning preserves residual outputs in ResNet and uses internal expansion channels on MobileNetV2 and EfficientNet-B0.

Dataset roots default to `data/<dataset>`. CIFAR-10, CIFAR-100, Imagenette and GTSRB can download via `dataset.download=true`. Class IDs follow each dataset's label order. `dataset.use_imagenet_labels=true` on Imagenette uses ImageNet IDs and a 1,000-output base head. When omitted, `selected_classes` defaults to `[10,20,30]` on ImageNet and all dataset classes elsewhere, unless a named `dataset.class_subset` is selected on CIFAR-100 or GTSRB.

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

## CIFAR-100 checkpoints and class subsets

Prepare all seven 100-class baseline checkpoints from their configured ImageNet weights:

```bash
# Preview the seven training commands.
python experiments.py --experiment finetune-cifar100 --set device=cuda
# Run baseline training once per model.
python experiments.py --experiment finetune-cifar100 --execute --fail-fast --set device=cuda
```

This uses `finetune.py` with the same baseline defaults as GTSRB: all layers trainable, AdamW at `1e-4`, batch size 16, no epoch limit, patience 5, and the best validation epoch saved to `best.pt` on every improvement. All 100 classes are used; selecting a named subset during baseline preparation raises an error. Each class contributes 450 training and 50 validation images under the default 10% split; the official 10,000-image test set is evaluated only after restoring the best epoch. CIFAR-100 and missing ImageNet weights download automatically. For one model, run `python finetune.py dataset=cifar100 model=resnet18 device=cuda`.

The sweep is saved under `outputs/sweeps/finetune-cifar100-<timestamp>-<id>/`. After training, import its checkpoints using the actual sweep path printed by the launcher:

```bash
python checkpoints.py outputs/sweeps/finetune-cifar100-<timestamp>-<id>
```

Weights and metadata are copied into `checkpoints/cifar100/<model>.pt` and `<model>.json`. Subsequent pruning experiments load these automatically with `training.use_pretrained_model=true`. Baseline preparation continues to start from ImageNet even when imported CIFAR-100 checkpoints exist.

CIFAR-100 uses its standard fine-label IDs. Two fixed, disjoint, ten-class subsets are defined in [config/dataset/cifar100.yaml](config/dataset/cifar100.yaml), using the [official superclass hierarchy](https://www.cs.toronto.edu/~kriz/cifar.html):

| Subset | Fine-label IDs | Classes and rationale |
|---|---|---|
| `similar` | `[47,52,56,59,96,54,62,70,82,92]` | Maple, oak, palm, pine, and willow, plus orchid, poppy, rose, sunflower, and tulip. All members of the trees and flowers superclasses. |
| `distinct` | `[0,1,8,9,23,39,93,68,94,99]` | Apple, aquarium fish, bicycle, bottle, cloud, keyboard, turtle, road, wardrobe, and worm. One member from each of ten different superclasses. |

These are reproducible semantic groupings, not an empirically measured ranking of visual similarity. Both subsets have equal per-class sample counts. Select them with `dataset.class_subset=similar` or `dataset.class_subset=distinct`; leave it null for all 100 classes. To provide explicit `selected_classes`, leave `dataset.class_subset=null` so the two selectors cannot conflict.

After preparing checkpoints, run a single model/method or the full implemented model/method matrix:

```bash
python main.py dataset=cifar100 dataset.class_subset=similar \
  model=resnet18 pruning=ln_structured device=cuda \
  'pruning.pruning_ratio=[0,0.25,0.5,0.75,0.9]' \
  training.retrain_epochs=5 training.batch_size_train=16 training.batch_size_test=16

python experiments.py --experiment cifar100-similar --execute --fail-fast --set device=cuda
python experiments.py --experiment cifar100-distinct --execute --fail-fast --set device=cuda
```

The two matrix presets each run 78 supported model/strategy combinations by default. CAP, structured random, and unstructured random are opt-in. Pass `--include-pruning cap`, `--include-pruning random`, or `--include-pruning unstructured_random` to add them back to a sweep. The presets record unavailable combinations in `skipped.json`, use ratios `[0,0.25,0.5,0.75,0.9]`, batch size 16, and up to five epochs of retraining per ratio. They use the normal evaluation path with a classifier narrowed to the ten selected classes, matching the ImageNet subset protocol. The zero-ratio control isolates the effect of classifier narrowing and subsequent retraining. Override shared settings with `--set`; omit `--execute` to preview.

CNNs default to 32x32 inputs and ViT-B/16 to 224x224. Training uses a native 32-pixel random crop with four-pixel padding, resizing to the model's input size, and a random horizontal flip. Validation/calibration/test transforms are deterministic. ImageNet mean/std normalization is used consistently for baseline training and pruning. Use `--set dataset.image_size=224` during fine-tuning to train every model at 224x224 instead. Imported metadata retains that size and rejects conflicting sizes when loading. Pass `--set dataset.root=/path/to/cifar100 --set dataset.download=false` to use an existing dataset.

## Launch experiments

Run `python experiments.py --experiment dataset-smoke --execute --set device=cuda` to check the similar and distinct subsets of GTSRB, ImageNet and CIFAR-100. Each of the six runs uses pretrained ResNet-18, structured Taylor pruning targeting 30% measured removal, and five retraining epochs. The check caps each source split at 64 images per class and uses eight calibration images per class. It expects ImageNet under `data/imagenet` and the GTSRB/CIFAR-100 ResNet-18 checkpoints under `checkpoints/`.

GTSRB accepts `dataset.class_subset=similar` for the eight numeric maximum speed-limit signs, or `dataset.class_subset=distinct` for eight signs chosen to vary in shape, color, and purpose. See [the class IDs](config/dataset/gtsrb.yaml).

The launcher previews the exact commands by default and creates an isolated output directory for each run with `--execute`. It returns a nonzero exit code if any launched run fails and records exit codes in `runs.json`.

### GPU tracking

GPU tracking and FLOP counting are enabled by default, including for `dataset-smoke`. Disable either with `--set evaluation.track_gpu=false` or `--set evaluation.count_flops=false`.

In `metrics.json`, `gpu_tracking` describes the selected CUDA device. Training and inference metrics store their measurements under `gpu`, and each pruning ratio stores them under `pruning_gpu`. Pruning measurements include calibration when performed and any retries for that ratio. The same setting works in pruning-only runs and the baseline fine-tuning launcher.

Each phase reports starting PyTorch allocation and peak allocated and reserved memory in MiB. These counts include allocations already live in the experiment process, such as a resident baseline model. When `nvidia-smi` is available, the phase also reports sampled mean and peak GPU utilization and sampled peak device memory. Those readings cover the whole GPU, including other processes and ONNX Runtime allocations. Sampled values are `null` when no readings are collected, which can occur for phases shorter than the one-second polling interval. A CPU or MPS run records that CUDA tracking is unavailable and continues.

### Experiment presets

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

`smoke-gtsrb` uses the same model/strategy matrix, pruning ratios, and two calibration images per class. It calibrates on GTSRB, fine-tunes for one epoch on its training subset, and records accuracy on the official test split in `metrics.json` under `after_retraining`. It keeps the 43-output classifier and uses classes `[1,3]` for calibration, training, and accuracy by default. Pass `--set selected_classes=null` to include all 43 classes, or add `--set dataset.class_subset=similar` or `--set dataset.class_subset=distinct` to select a named subset. As in `smoke-all`, the base models start from random weights.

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

## Full pruning benchmark

```bash
python experiments.py --experiment full-benchmark --execute --set device=cuda \
  --data-dir /data_sata/jonas.schulze/data/CAP-datasets \
  --checkpoint-dir /data_sata/jonas.schulze/data/CAP-model-checkpoints
```

The preset covers all supported combinations of the seven models and twelve pruning strategies or variants across the similar and distinct subsets of GTSRB, ImageNet, and CIFAR-100. CAP, structured random, and unstructured random are opt-in through `--include-pruning`. By default there are 468 jobs with 21 targets each. Omit `--execute` to preview them. The launcher expects the dataset folders `gtsrb`, `imagenet`, and `cifar100` under `--data-dir`, and the seven pretrained GTSRB and CIFAR-100 baselines under their respective repo `checkpoints/` subdirectories. ImageNet starts from the configured Torchvision weights.

For a second GPU, add `--reverse` to process jobs from 0468 down to 0001 while keeping their original IDs. Use `--job-range 235 468` with `--reverse` to stop the second launcher after job 0235. Each launcher creates its own sweep and checkpoint subdirectory. To check coverage, compare successful job IDs in the two `runs.json` files. Run both launchers with the same pruning filters and experiment settings.

The targets are 0%, 5%, 10%, and so on through 95%, followed by 99%. The 0% control narrows the classifier and fine-tunes it. Every other target includes classifier savings in the measured reduction. Each job uses the full training subset and up to 25 calibration images per class. For each accepted target, fine-tuning runs until validation accuracy has gone 10 consecutive epochs without strictly improving. Test accuracy, batch and sample latency, and GPU measurements are recorded for the baseline, immediately after pruning, and after restoring the best retraining checkpoint. FLOP profiling uses a synthetic input.

The model file is updated atomically each time validation accuracy improves. Files go under `<checkpoint-dir>/<sweep>/<run>/` with names such as `resnet18__gtsrb-distinct__torchpruner-taylor__target-30.00pct__actual-27.72pct__007.pt`. The actual percentage counts both physical removal and masked weights. Each completed ratio lists its file in `metrics.json` alongside `retraining_seconds`, the validation history, and GPU utilization and memory measurements. To evaluate the saved weights later, call `models.load_pruned_checkpoint(path, device="cuda")` to reconstruct the pruned model and recover its output class order.

To plot a full benchmark, including one that is still running, use:

```bash
python plotting/plot_full_benchmark.py outputs/sweeps/full-benchmark-20261209-164720-r6k_s_qe
```

Each subset with post-retraining measurements gets its own PNG, PDF, and CSV under `plots/<dataset>-<subset>/`. Rerun the command as new results arrive. The plots use measured pruning on the x-axis, test accuracy on the left axis, and inference latency per sample on the right. Use `--degree physical` to plot physical parameter removal alone.

## Outputs

### Target an actual parameter reduction

By default, `pruning.pruning_ratio` is a target fraction of the original model's parameters. For structured pruning it measures physical removal. For unstructured pruning it counts masked weights still present in the final model as well as physically removed parameters. If classifier narrowing is enabled, its savings count toward the target. An explicit zero target retains the head-only control, whose measured reduction can be positive. The launcher tries a value from the mapping, measures the result, and retries from the same base weights and calibration set. A result within three percentage points of the target advances to evaluation and any requested retraining. The search tries up to 12 inputs, then makes one final attempt at 100% input if it has not already tried it. If no attempt meets the tolerance, the run records the measured endpoint with `target_status: input_limit` and continues to the next target. These rows have no accuracy or latency measurements and appear as gray dotted lines in the plot.

If narrowing the classifier alone removes more than a positive target plus its tolerance, the run records the minimum reduction with `target_status: head_floor` and proceeds to the next target.

```bash
python main.py dataset=cifar100 dataset.class_subset=distinct model=resnet50 \
  pruning=ocap pruning.pruning_ratio=0.5 num_pruning_samples=25 device=cuda
```

The shared [mapping](config/pruning_mapping.json) starts with 1,638 measurements from the CIFAR-100 distinct sweep. Successful matches are saved there and verified again on reuse. The table keys on the model, checkpoint hash, dataset, selected classes, calibration budget, seed, head narrowing, and pruning settings. Use `pruning.mapping_path=/path/to/mapping.json` for a separate writable table. Metrics record `requested_ratio` (target), `input_ratio` (value passed to the method), and `achieved_pruning_fraction` (measured result after any head narrowing). Accuracy and latency plots use measured pruning on the horizontal axis.

Set `pruning.ratio_mode=raw` to pass ratios directly, for example when reproducing a historical threshold sweep. The built-in smoke presets set raw mode for execution checks. The pruning-curve experiment also always uses raw inputs. Import additional completed raw curves with `python -m pruning.ratio_mapping /path/to/sweep`.

Measure requested versus actual pruning at 5 percentage point intervals from 0% to 100%:

```bash
python experiments.py --experiment pruning-curve --execute \
  --set device=cuda --set dataset.class_subset=distinct
```

By default this uses the CIFAR-100 ResNet-50 checkpoint, OCAP-AB, and 25 calibration images per class. Change the model or strategy with `--set model=...` or `--set pruning=...`. Each ratio starts from the same checkpoint. Set `replace_last_layer=true` to include classifier narrowing in the measurement. The run skips training, retraining, and test evaluation. Its `metrics.json` reports physical parameter removal and masked weights separately. OCAP-AB ratios that select no channels are recorded as valid zero-removal points.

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
