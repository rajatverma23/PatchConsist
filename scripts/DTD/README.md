# DTD — Describable Textures Dataset

**Source:** Cimpoi et al., "Describing Textures in the Wild", CVPR 2014.
**License:** [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)

---

## Overview

DTD is a benchmark texture database of in-the-wild photographs, each labelled with one of 47 human-centric texture attributes. In this project it serves as an auxiliary texture corpus for semi-supervised experiments on the manuscript dating pipeline (see [repository overview](../../README.md)).

---

## Dataset Statistics

| Property | Value |
|---|---|
| Total images | **5,640** |
| Classes (texture attributes) | **47** |
| Images per class | **120** (balanced) |
| Image format | JPEG (RGB) |
| Resolution | Variable (not fixed); typical range ~300 × 300 – 640 × 512 px |
| Multi-label images | **894** images carry ≥ 2 texture labels |
| Official splits | **10** independent train / val / test folds |
| Images per split partition | **1,880** each (train / val / test) |

---

## Class List (47 texture attributes)

```
banded      blotchy     braided     bubbly      bumpy
chequered   cobwebbed   cracked     crosshatched crystalline
dotted      fibrous     flecked     freckled    frilly
gauzy       grid        grooved     honeycombed interlaced
knitted     lacelike    lined       marbled     matted
meshed      paisley     perforated  pitted      pleated
polka-dotted porous     potholed    scaly       smeared
spiralled   sprinkled   stained     stratified  striped
studded     swirly      veined      waffled     woven
wrinkled    zigzagged
```

---

## Directory Layout

The scripts expect the following input layout under `data/DTD/`. This checkout stores the input dataset under `dataset/DTD/`.

```
data/DTD/
├── images/                  # Raw JPEG images
│   ├── banded/              # 120 images per class
│   ├── blotchy/
│   │   ...
│   └── zigzagged/
│
├── imdb/
│   └── imdb.mat             # MATLAB metadata: image IDs, filenames,
│                            #   set assignments (1=train, 2=val, 3=test),
│                            #   and integer class labels
│
└── labels/
    ├── labels_joint_anno.txt   # Full-dataset multi-label annotations
    │                          #   Format: "<category/filename.jpg> <label1> [label2] ..."
    ├── train{1..10}.txt        # 10 official training splits (1 880 paths each)
    ├── val{1..10}.txt          # 10 official validation splits
    └── test{1..10}.txt         # 10 official test splits
```

---

## File Formats

### `labels/train|val|test{N}.txt`

Each line is a relative image path `<category>/<filename>.jpg`. The category directory name encodes the **primary** texture label.

```
banded/banded_0005.jpg
banded/banded_0011.jpg
...
```

Switching between official splits is done by changing `N` (1–10).

### `labels/labels_joint_anno.txt`

Space-separated multi-label file covering all 5,640 images.
Format: `<relative_path> <primary_label> [<secondary_label> ...]`

```
banded/banded_0006.jpg banded striped
banded/banded_0002.jpg banded
```

894 of 5,640 images carry more than one label. When using DTD as a single-label benchmark (as done in most baselines), only the **primary label** (the category directory name) is used.

### `imdb/imdb.mat`

MATLAB v5 format, loadable with `scipy.io.loadmat`. Key arrays:

| Field | Description |
|---|---|
| `images.id` | Integer image ID (1-indexed) |
| `images.name` | Relative path string, e.g. `banded/banded_0002.jpg` |
| `images.set` | Split assignment: `1`=train, `2`=val, `3`=test (for split 1) |
| `images.class` | Integer class index |
| `meta.classes` | Ordered list of 47 class name strings |
| `meta.sets` | `['train', 'val', 'test']` |

---

## Quick Start

All scripts are invoked from the **repository root** (not from this directory).

```bash
# Step 1 — cache DINOv2 embeddings (required for linear probe, self-training, weak supervision)
python scripts/DTD/setup_dtd_project.py

# Step 2 — run the supervised baseline sweep
bash "scripts/DTD/Supervised Baselines/dtd-balanced-baselines.sh"

# Step 3 — monitor with TensorBoard
tensorboard --logdir runs --samples_per_plugin images=50

# Step 4 — manage runs
python scripts/DTD/Management/manage_runs.py list
python scripts/DTD/Management/manage_runs.py plot
```

---

## Workflow Overview

Run the workflow from the repository root. The preparation scripts live directly under `scripts/DTD/` and the remaining scripts are grouped by stage.

| Stage | Scripts |
|---|---|
| Preparation | [`setup_dtd_project.py`](setup_dtd_project.py), [`visualize_splits.py`](visualize_splits.py) |
| [Supervised Baselines](Supervised%20Baselines/) | [`train_skyline.py`](Supervised%20Baselines/train_skyline.py), [`dtd-balanced-baselines.sh`](Supervised%20Baselines/dtd-balanced-baselines.sh) |
| [Semi-Supervised](Semi-Supervised/) | [`train_semi_sup.py`](Semi-Supervised/train_semi_sup.py), [`train_fixmatch.py`](Semi-Supervised/train_fixmatch.py), [`train_flexmatch.py`](Semi-Supervised/train_flexmatch.py), [`train_freematch.py`](Semi-Supervised/train_freematch.py), [`train_softmatch.py`](Semi-Supervised/train_softmatch.py), [`train_meanteacher.py`](Semi-Supervised/train_meanteacher.py) |
| [Weak Supervision](Weak%20Supervision/) | [`train_weak_sup.py`](Weak%20Supervision/train_weak_sup.py) |
| [Patch-Global Consistency SSL](Patch-Global%20Consistency%20SSL/) training | [`train_patchconsist.py`](Patch-Global%20Consistency%20SSL/train_patchconsist.py), [`dtd-balanced-patchconsist.sh`](Patch-Global%20Consistency%20SSL/dtd-balanced-patchconsist.sh) |
| PatchConsist ablations | [`run_ablation_patchconsist.py`](Patch-Global%20Consistency%20SSL/run_ablation_patchconsist.py), [`run_ablation_head.py`](Patch-Global%20Consistency%20SSL/run_ablation_head.py), [`run_ablation_patch_selector.py`](Patch-Global%20Consistency%20SSL/run_ablation_patch_selector.py), [`run_ablation_joint.py`](Patch-Global%20Consistency%20SSL/run_ablation_joint.py) |
| PatchConsist validation and plots | [`run_validation.py`](Patch-Global%20Consistency%20SSL/run_validation.py), [`retrain_and_validate.py`](Patch-Global%20Consistency%20SSL/retrain_and_validate.py), [`plot_test_results.py`](Patch-Global%20Consistency%20SSL/plot_test_results.py), [`plot_confusion_matrix.py`](Patch-Global%20Consistency%20SSL/plot_confusion_matrix.py) |
| [Management](Management/) | [`manage_runs.py`](Management/manage_runs.py) |

PatchConsist loads its [patch selectors](patch-selection/patch_selectors.py) and [calibration helpers](reliability-diagrams/calibration_utils.py) from the companion folders.

---

## Script Reference

All scripts share these common conventions:

- `--split N` selects the official DTD fold (1–10, default **1**).
- `--balance {proportional,balanced}` controls how labeled gold images are sampled: `proportional` takes a per-class fraction, `balanced` enforces equal count per class.
- `--seed` seeds PyTorch/NumPy/random; `--subsample_seed` seeds the gold/unlabeled split independently.
- `--wandb` enables Weights & Biases logging (requires `wandb` installed and logged in).
- `--run_name STR` overrides the auto-generated run directory name under `runs/`.
- Each run writes `metrics.json` and `config.json` alongside TensorBoard events in `runs/<run_name>/`.

---

### `setup_dtd_project.py` — One-time Setup

Scans `data/DTD/images/`, prints per-class counts, and extracts DINOv2 ViT-B/14 CLS embeddings for every image. Results are cached to `data/dtd_embeddings_dinov2.pkl` (resumable — already-processed images are skipped).

```bash
python scripts/DTD/setup_dtd_project.py
```

No arguments. Must be run before `train_skyline.py --model linear_dino`, `train_semi_sup.py`, `train_weak_sup.py`, and the patch-consistency pipeline.

---

### `visualize_splits.py` — Split Distribution Plot

Loads the official split text files for a given fold, prints a per-class count table, writes a CSV to `logs-results/`, and saves a grouped bar chart.

```bash
python scripts/DTD/visualize_splits.py [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold to visualise. |
| `--output` | str | auto | Path to save the PNG (default: `logs-results/dtd_splits_split{N}_{ts}.png`). |
| `--show` | flag | off | Open the plot interactively after saving. |

**Examples**

```bash
# Visualise split 1 (default)
python scripts/DTD/visualize_splits.py

# Visualise split 3, save to a custom path, and display
python scripts/DTD/visualize_splits.py --split 3 --output /tmp/dtd_split3.png --show
```

---

### `train_skyline.py` — Fully Supervised Baselines

Trains one of three supervised models: a frozen DINOv2 linear probe (`linear_dino`), a fine-tuned ResNet-50 (`resnet50`), or an end-to-end fine-tuned DINOv2 ViT-B/14 (`dinov2`). Saves `checkpoint_best.pt`, `metrics.json`, and `config.json` to `runs/<run_name>/`.

```bash
python "scripts/DTD/Supervised Baselines/train_skyline.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--model` | `linear_dino` \| `resnet50` \| `dinov2` | `linear_dino` | Model architecture. `linear_dino` requires the DINOv2 cache from `setup_dtd_project.py`. |
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--epochs` | int | `15` | Training epochs. |
| `--batch_size` | int | `32` | Mini-batch size. |
| `--lr` | float | `1e-4` | Adam learning rate. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_frac` | float (0, 1] | `1.0` | Fraction of train images to use as labeled gold. |
| `--subsample_seed` | int | same as `--seed` | Seed for gold subsampling (allows separate control). |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--wandb` | flag | off | Log metrics to Weights & Biases. |
| `--run_name` | str | auto | Override the run directory name. |

**Examples**

```bash
# Linear probe on full training set, split 1
python "scripts/DTD/Supervised Baselines/train_skyline.py" \
  --model linear_dino --split 1 --epochs 500 --batch_size 64

# Linear probe on 20% of training set, balanced sampling
python "scripts/DTD/Supervised Baselines/train_skyline.py" \
  --model linear_dino --split 1 --epochs 400 --batch_size 64 \
  --subsample_frac 0.20 --balance balanced --subsample_seed 42

# ResNet-50 fine-tune on 40% gold
python "scripts/DTD/Supervised Baselines/train_skyline.py" \
  --model resnet50 --split 1 --epochs 20 --batch_size 32 --lr 1e-4 \
  --subsample_frac 0.40 --subsample_seed 42 --balance balanced

# DINOv2 end-to-end fine-tune on 10% gold with W&B logging
python "scripts/DTD/Supervised Baselines/train_skyline.py" \
  --model dinov2 --split 1 --epochs 50 --batch_size 16 --lr 1e-5 \
  --subsample_frac 0.10 --subsample_seed 42 --balance balanced --wandb
```

---

### `train_semi_sup.py` — Self-Training (3-Phase Pseudo-Labeling)

Embedding-based self-training on DINOv2 CLS features. Phase 1 trains a linear probe on gold embeddings; Phase 2 pseudo-labels the unlabeled pool by confidence threshold; Phase 3 retrains on the combined gold + pseudo-labeled set.

```bash
python scripts/DTD/Semi-Supervised/train_semi_sup.py [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--gold_fraction` | float (0, 1] | `0.10` | Fraction of training images treated as labeled gold. |
| `--threshold` | float | `0.85` | Minimum softmax confidence required to accept a pseudo-label. |
| `--epochs` | int | `50` | Epochs for each training phase (phases 1 and 3 use the same count). |
| `--batch_size` | int | `32` | Mini-batch size. |
| `--lr` | float | `1e-3` | Adam learning rate. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--wandb` | flag | off | Log metrics to Weights & Biases. |
| `--run_name` | str | auto | Override the run directory name. |

**Examples**

```bash
# 10% labeled gold, confidence threshold 0.85
python scripts/DTD/Semi-Supervised/train_semi_sup.py \
  --split 1 --gold_fraction 0.10 --threshold 0.85 \
  --epochs 100 --batch_size 64 --balance balanced

# 40% labeled gold, higher threshold, more epochs
python scripts/DTD/Semi-Supervised/train_semi_sup.py \
  --split 1 --gold_fraction 0.40 --threshold 0.90 \
  --epochs 200 --batch_size 64 --subsample_seed 42 --balance balanced
```

---

### `train_fixmatch.py` — FixMatch

Semi-supervised training with a fixed global confidence threshold on weak-view pseudo-labels and RandAugment strong augmentation (falls back to manual augmentations if `RandAugment` is unavailable).

```bash
python scripts/DTD/Semi-Supervised/train_fixmatch.py [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--model` | `resnet50` \| `dinov2` | `resnet50` | Pixel-space backbone. |
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--gold_fraction` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--threshold` | float | `0.95` | Confidence threshold τ for accepting pseudo-labels. |
| `--lambda_u` | float | `1.0` | Weight of the unsupervised consistency loss. |
| `--epochs` | int | `10` | Training epochs. |
| `--batch_size` | int | `16` | Labeled mini-batch size. Unlabeled batch size = `batch_size × mu`. |
| `--mu` | int | `4` | Unlabeled-to-labeled batch size ratio. |
| `--lr` | float | `1e-4` | Adam learning rate. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--wandb` | flag | off | Log metrics to Weights & Biases. |
| `--run_name` | str | auto | Override the run directory name. |

**Examples**

```bash
# ResNet-50, 10% gold, default threshold
python scripts/DTD/Semi-Supervised/train_fixmatch.py \
  --model resnet50 --split 1 --gold_fraction 0.10 --threshold 0.95 \
  --epochs 50 --batch_size 16 --balance balanced

# DINOv2 backbone, 40% gold, higher lambda_u
python scripts/DTD/Semi-Supervised/train_fixmatch.py \
  --model dinov2 --split 1 --gold_fraction 0.40 --threshold 0.95 \
  --lambda_u 2.0 --epochs 50 --batch_size 8 --mu 4 --lr 1e-5 --balance balanced
```

---

### `train_flexmatch.py` — FlexMatch

Extends FixMatch with a per-class curriculum threshold: each class threshold is remapped via `β/(2−β)` where `β = classwise_acc / max(classwise_acc)`, allowing easier classes to use a softer threshold.

```bash
python scripts/DTD/Semi-Supervised/train_flexmatch.py [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--model` | `resnet50` \| `dinov2` | `resnet50` | Pixel-space backbone. |
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--gold_fraction` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--threshold` | float | `0.95` | Global base threshold τ (per-class thresholds are derived from this). |
| `--lambda_u` | float | `1.0` | Weight of the unsupervised consistency loss. |
| `--epochs` | int | `10` | Training epochs. |
| `--batch_size` | int | `16` | Labeled mini-batch size. Unlabeled batch = `batch_size × mu`. |
| `--mu` | int | `7` | Unlabeled-to-labeled batch size ratio. |
| `--lr` | float | `1e-4` | Adam learning rate. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--wandb` | flag | off | Log metrics to Weights & Biases. |
| `--run_name` | str | auto | Override the run directory name. |

**Examples**

```bash
# ResNet-50, 10% gold
python scripts/DTD/Semi-Supervised/train_flexmatch.py \
  --model resnet50 --split 1 --gold_fraction 0.10 --threshold 0.95 \
  --epochs 50 --batch_size 16 --balance balanced

# DINOv2, 60% gold, smaller batches
python scripts/DTD/Semi-Supervised/train_flexmatch.py \
  --model dinov2 --split 1 --gold_fraction 0.60 --threshold 0.95 \
  --epochs 100 --batch_size 8 --mu 7 --lr 1e-5 --balance balanced
```

---

### `train_freematch.py` — FreeMatch

Extends FixMatch with per-class EMA-tracked confidence thresholds and a Self-Adaptive Training (SAT) fairness regulariser (`-mean(log(p_marginal))`).

```bash
python scripts/DTD/Semi-Supervised/train_freematch.py [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--model` | `resnet50` \| `dinov2` | `resnet50` | Pixel-space backbone. |
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--gold_fraction` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--threshold` | float | `0.95` | Global confidence threshold (scaled per class via EMA). |
| `--lambda_u` | float | `1.0` | Weight of the unsupervised consistency loss. |
| `--sat_lambda` | float | `1.0` | Weight of the SAT fairness regularisation term. |
| `--ema_momentum` | float | `0.999` | EMA decay for per-class confidence tracker `e_t`. |
| `--epochs` | int | `10` | Training epochs. |
| `--batch_size` | int | `16` | Labeled mini-batch size. Unlabeled batch = `batch_size × mu`. |
| `--mu` | int | `7` | Unlabeled-to-labeled batch size ratio. |
| `--lr` | float | `1e-4` | Adam learning rate. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--wandb` | flag | off | Log metrics to Weights & Biases. |
| `--run_name` | str | auto | Override the run directory name. |

**Examples**

```bash
# ResNet-50, 10% gold, default SAT
python scripts/DTD/Semi-Supervised/train_freematch.py \
  --model resnet50 --split 1 --gold_fraction 0.10 --threshold 0.95 \
  --epochs 100 --batch_size 16 --balance balanced

# Higher SAT weight, slower EMA, 60% gold
python scripts/DTD/Semi-Supervised/train_freematch.py \
  --model resnet50 --split 1 --gold_fraction 0.60 --threshold 0.95 \
  --sat_lambda 2.0 --ema_momentum 0.995 \
  --epochs 400 --batch_size 8 --subsample_seed 42 --balance balanced
```

---

### `train_softmatch.py` — SoftMatch

Replaces the hard threshold with a soft truncated-Gaussian weight derived from EMA confidence statistics (`mu_t`, `var_t`) and applies uniform alignment via the EMA marginal distribution `p_t`.

```bash
python scripts/DTD/Semi-Supervised/train_softmatch.py [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--model` | `resnet50` \| `dinov2` | `resnet50` | Pixel-space backbone. |
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--gold_fraction` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--lambda_u` | float | `1.0` | Weight of the soft unsupervised loss. |
| `--ema_momentum` | float | `0.999` | EMA decay for confidence statistics `mu_t`, `var_t`, and marginal `p_t`. |
| `--n_sigma` | float | `2.0` | Number of standard deviations for the truncated Gaussian cutoff. |
| `--epochs` | int | `10` | Training epochs. |
| `--batch_size` | int | `16` | Labeled mini-batch size. Unlabeled batch = `batch_size × mu`. |
| `--mu` | int | `7` | Unlabeled-to-labeled batch size ratio. |
| `--lr` | float | `1e-4` | Adam learning rate. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--wandb` | flag | off | Log metrics to Weights & Biases. |
| `--run_name` | str | auto | Override the run directory name. |

**Examples**

```bash
# ResNet-50, 10% gold, default Gaussian width
python scripts/DTD/Semi-Supervised/train_softmatch.py \
  --model resnet50 --split 1 --gold_fraction 0.10 \
  --epochs 100 --batch_size 16 --balance balanced

# Tighter Gaussian (1σ), slower EMA, 40% gold
python scripts/DTD/Semi-Supervised/train_softmatch.py \
  --model resnet50 --split 1 --gold_fraction 0.40 \
  --n_sigma 1.0 --ema_momentum 0.995 \
  --epochs 400 --batch_size 16 --subsample_seed 42 --balance balanced
```

---

### `train_meanteacher.py` — Mean Teacher

Student/teacher framework where the teacher is an exponential moving average of the student. Consistency loss (MSE between softmax outputs) is ramped up via sigmoid over `--rampup_epochs`.

```bash
python scripts/DTD/Semi-Supervised/train_meanteacher.py [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--model` | `resnet50` \| `dinov2` | `resnet50` | Pixel-space backbone. |
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--gold_fraction` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--ema_decay` | float | `0.999` | EMA decay rate for the teacher model parameters. |
| `--consistency_lambda` | float | `1.0` | Maximum weight of the consistency loss (after ramp-up). |
| `--rampup_epochs` | int | `5` | Number of epochs over which the consistency weight is sigmoid-ramped from 0 to `consistency_lambda`. |
| `--consistency_on_labeled` | flag | off | Also apply consistency loss on the labeled batch in addition to the unlabeled batch. |
| `--epochs` | int | `10` | Training epochs. |
| `--batch_size` | int | `16` | Labeled mini-batch size. Unlabeled batch = `batch_size × mu`. |
| `--mu` | int | `7` | Unlabeled-to-labeled batch size ratio. |
| `--lr` | float | `1e-4` | Adam learning rate. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--wandb` | flag | off | Log metrics to Weights & Biases. |
| `--run_name` | str | auto | Override the run directory name. |

**Examples**

```bash
# ResNet-50, 10% gold, consistency on labeled too
python scripts/DTD/Semi-Supervised/train_meanteacher.py \
  --model resnet50 --split 1 --gold_fraction 0.10 \
  --consistency_on_labeled --rampup_epochs 10 \
  --epochs 100 --batch_size 16 --balance balanced

# Slower EMA, stronger consistency, 40% gold
python scripts/DTD/Semi-Supervised/train_meanteacher.py \
  --model resnet50 --split 1 --gold_fraction 0.40 \
  --ema_decay 0.9999 --consistency_lambda 2.0 --rampup_epochs 20 \
  --consistency_on_labeled \
  --epochs 300 --batch_size 16 --subsample_seed 42 --balance balanced
```

---

### `train_weak_sup.py` — KMeans Weak Supervision

Embedding-based weak supervision without SPEAR/CAGE. Fits K-Means on all DINOv2 embeddings, generates cosine-centroid labeling functions from gold cluster assignments, and combines them with cluster-majority LFs via majority vote. The final linear probe is trained on gold (true labels) plus weakly labeled images.

```bash
python "scripts/DTD/Weak Supervision/train_weak_sup.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--gold_fraction` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--n_clusters` | int | `47` | Number of K-Means clusters (default matches number of classes). |
| `--epochs` | int | `50` | Training epochs for the final linear probe. |
| `--batch_size` | int | `32` | Mini-batch size. |
| `--lr` | float | `1e-3` | Adam learning rate. |
| `--seed` | int | `42` | Global random seed (also seeds K-Means via `random_state`). |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--wandb` | flag | off | Log metrics to Weights & Biases. |
| `--run_name` | str | auto | Override the run directory name. |

**Examples**

```bash
# 10% gold, 47 clusters (one per class)
python "scripts/DTD/Weak Supervision/train_weak_sup.py" \
  --split 1 --gold_fraction 0.10 --n_clusters 47 \
  --epochs 50 --batch_size 32 --balance balanced

# 40% gold, 94 clusters (2× over-segmentation)
python "scripts/DTD/Weak Supervision/train_weak_sup.py" \
  --split 1 --gold_fraction 0.40 --n_clusters 94 \
  --epochs 100 --batch_size 32 --subsample_seed 42 --balance balanced
```

---

### `train_patchconsist.py` — Patch-Global Consistency (PatchConsist)

Extracts DINOv2 CLS and patch token embeddings (cached to `data/dtd_patch_embeddings.pkl`), then performs a grid search over patch sample count `s`, Omega threshold `delta`, confidence gate `tau`, and consistency loss weight `lambda_omega`. Selects the best hyperparameter combination and trains a final consistency-regularised classifier with a dual gate (confidence ≥ τ **and** Omega ≤ δ).

```bash
python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--skyline_run` | str | auto | Path to a `runs/<name>/` directory containing a pre-trained `checkpoint_best.pt` linear probe (auto-selects latest `dtd_skyline_linear_dino*` run). |
| `--checkpoint_name` | str | `checkpoint_best.pt` | Filename of the checkpoint to load from `--skyline_run`. |
| `--labeled_frac` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--lr` | float | `1e-4` | Adam learning rate for grid-search and final training. |
| `--grid_epochs` | int | `3` | Epochs per hyperparameter combination during grid search. |
| `--final_epochs` | int | `10` | Epochs for the final training run using the best hyperparameters. |
| `--lambda_u` | float | `1.0` | Base weight scaling factor for the Omega consistency loss. |
| `--labeled_batch_size` | int | `16` | Labeled batch size during training. |
| `--unlabeled_batch_size` | int | `64` | Unlabeled batch size during training. |
| `--grid_unlabeled_size` | int | `400` | Number of unlabeled images sampled per grid-search trial. |
| `--s_grid` | int+ | `8 16 32 64 128 256` | Grid of patch sample counts `s` (number of patch tokens sampled per image). |
| `--delta_grid` | float+ | `0.5 0.8 1.2` | Grid of Omega gate thresholds δ (KL divergence upper bound). |
| `--tau_grid` | float+ | `0.50 0.70 0.80 0.90 0.95` | Grid of confidence gate thresholds τ. |
| `--lambda_omega_grid` | float+ | `0.05 0.1 0.2` | Grid of consistency loss weights λ_ω. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--patch_selector` | `random` \| `embedding_norm` \| `entropy` \| `cls_attention` \| `pixel_density` \| `skeleton` \| `hybrid` | `random` | Patch-sampling strategy used inside the Omega computation (see [`patch-selection/patch_selectors.py`](patch-selection/patch_selectors.py)). `random` is a per-image, no-replacement uniform sample (fixes an earlier bug where indices were shared with replacement across the whole batch); the others rank patches by embedding norm, per-patch prediction entropy, DINOv2 CLS attention, or (for manuscript-style images) pixel-level ink-density/skeleton priors. |
| `--head_config` | `shared_pretrained` \| `separate_joint_pretrained` \| `shared_mlp` \| `separate_joint_mlp` | `shared_pretrained` | Classification-head design used for both the grid search and final training (see `run_ablation_head.py`'s `CONFIGS`). Default `shared_pretrained` reproduces this script's original behavior exactly — one `nn.Linear` head, checkpoint-init — verified bit-identical (`torch.equal` on every saved parameter) before/after the head-config generalization was added. |
| `--mlp_hidden_dim` | int | `128` | Hidden layer size for `*_mlp` head configs (~2.9× the linear head's parameter count). Unused for `*_pretrained` configs. |
| `--mlp_dropout` | float | `0.1` | Dropout inside the MLP head. Unused for `*_pretrained` configs. |
| `--lambda_patch` | float | `1.0` | Weight of `h_patch`'s gold per-patch CE loss when `--head_config` is `separate_joint_pretrained`/`separate_joint_mlp`. Unused for `shared_*` configs. |
| `--patch_labeled_batch_size` | int | `256` | Batch size for `h_patch`'s per-step gold-patch supervision loader (only built when `--head_config` is a `separate_joint_*` config — gated, not built unconditionally, so the default path never touches this code at all). |
| `--gpu` | int | `None` | GPU device index (default: use `cuda:0` if available). |

**Examples**

```bash
# Full grid search + final training, 10% labeled
python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" \
  --split 1 --labeled_frac 0.10 --grid_epochs 3 --final_epochs 10 --balance balanced

# Smaller grid, 40% labeled, specify GPU
python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" \
  --split 1 --labeled_frac 0.40 \
  --s_grid 16 32 64 --delta_grid 0.5 1.2 --tau_grid 0.80 0.95 --lambda_omega_grid 0.1 0.2 \
  --grid_epochs 5 --final_epochs 20 --balance balanced --gpu 0

# Entropy-based patch selection instead of the random default
python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" \
  --split 1 --labeled_frac 0.10 --balance balanced --patch_selector entropy

# Full grid search with a non-default head architecture + selector (e.g. the winning
# configuration found by the 2-step best-configuration search below)
python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356 \
  --head_config separate_joint_pretrained --patch_selector entropy
```

---

### `run_ablation_patchconsist.py` — Component Ablation (Table 3)

Ablates individual loss/gate components of PatchConsist under one fixed protocol (no gate, confidence-only = balanced FixMatch, confidence-only matched to PatchConsist's own utilization count, Omega-only, dual gate without `L_Omega`, patch-averaging inference with no SSL training at all, and the full method) and reports `Images Used`/`Acc. (%)` per row. Reuses `train_patchconsist.py`'s dataset/embedding helpers, `compute_omega_batch`, `evaluate_model`, `build_head`, and `PATCH_SELECTORS`. The classification head (`--head_config`) and patch-sampling strategy (`--patch_selector`) are held fixed across every row — point both at the winning `(head_config, patch_selector)` pair from `run_ablation_joint.py` so this table's `full` row reconciles with the headline number reported for the actually-trained model.

```bash
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patchconsist.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--seed` | int | `42` | Random seed for model training. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabelled sub-sampling. |
| `--skyline-run` | str | **required** | Path to `runs/DTD/<name>/` containing the skyline linear-probe checkpoint. |
| `--checkpoint_name` | str | `checkpoint_best.pt` | Skyline checkpoint filename. Only required to exist when `--head_config` resolves to a `*_pretrained` arch — `*_mlp` configs train from random init and skip the check. |
| `--labeled_frac` | float | `0.10` | Fraction of train split used as labeled gold. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sub-sampling mode within the train split. |
| `--lr` | float | `1e-4` | Learning rate for the head. |
| `--final_epochs` | int | `500` | Training epochs per config. |
| `--lambda_u` | float | `1.0` | Weight for `L_u` (FixMatch). |
| `--lambda_omega` | float | `0.1` | Weight for `L_Omega` regularizer. |
| `--tau` | float | `0.90` | Confidence gate threshold. |
| `--delta` | float | `0.80` | Omega gate threshold. |
| `--s` | int | `64` | Patch sample count for Omega. |
| `--labeled_batch_size` | int | `16` | Labeled loader batch size. |
| `--unlabeled_batch_size` | int | `64` | Unlabeled loader batch size. |
| `--gpu` | int | `None` | GPU index (default: first CUDA device). |
| `--head_config` | `shared_pretrained` \| `separate_joint_pretrained` \| `shared_mlp` \| `separate_joint_mlp` | `shared_pretrained` | Classification-head design held fixed for every gate/loss ablation row (see `run_ablation_head.py`'s `CONFIGS`). |
| `--patch_selector` | `random` \| `embedding_norm` \| `entropy` \| `cls_attention` \| `pixel_density` \| `skeleton` \| `hybrid` | `random` | Patch-sampling strategy held fixed for every row; default matches `train_patchconsist.py`'s own default (per-image, no-replacement uniform sample). |
| `--mlp_hidden_dim` / `--mlp_dropout` | int / float | `128` / `0.1` | Hidden size / dropout for `*_mlp` head configs; unused for `*_pretrained`. |
| `--lambda_patch` | float | `1.0` | Weight of `h_patch`'s gold per-patch CE loss for `separate_joint_*` head configs. |
| `--patch_labeled_batch_size` | int | `256` | Batch size for `h_patch`'s gold-patch supervision loader (`separate_joint_*` only). |
| `--configs` | str+ | all 7 | Subset of `no_gate` / `conf_only` / `conf_matched_n` / `omega_only` / `wo_lomega` / `patch_avg` / `full` to run. |

**Examples**

```bash
# Full Table-3 ablation, all 7 configs, on the winning head-config/selector pair
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260824_163447 \
  --head_config separate_joint_pretrained --patch_selector embedding_norm --final_epochs 50 --gpu 0

# Cheaper subset, fewer epochs (dry run)
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260824_163447 \
  --final_epochs 5 --configs no_gate conf_only full
```

**Outputs:** `<skyline-run>/ablation/dtd_patchconsist_ablation.md` (Table 3, full/winner row bolded) and `<skyline-run>/ablation/dtd_patchconsist_ablation_summary.pkl` (raw results + resolved config + `matched_N`), written under whichever `--skyline-run` directory was passed in.

---

### `run_ablation_head.py` — Classification-Head Ablation

Ablates the classification head that `train_patchconsist.py` fine-tunes, across two axes: **head-sharing** (one head scores both the CLS token and sampled patch tokens, vs. two independent `h_cls`/`h_patch` heads trained jointly) and **architecture/init** (today's linear probe, initialized from the skyline checkpoint, vs. a new randomly-initialized MLP head that trains from scratch). Reuses `train_patchconsist.py`'s dataset classes, `compute_omega_batch`, and the new `MLPHead`/`DualLinearHead` classes. Reports CLS-only accuracy, CLS+patch-ensembled accuracy, a full per-class accuracy breakdown, and calibration (ECE/MCE + reliability diagrams, CLS-only and ensembled) for each config.

```bash
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_head.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--skyline-run` | str | **required** | Path to a `runs/<name>/` directory with the pre-trained `checkpoint_best.pt` linear probe. Required for all 4 configs; ignored (with a log line) by the MLP-arch configs, which cannot load it (shape mismatch). |
| `--checkpoint_name` | str | `checkpoint_best.pt` | Filename of the checkpoint to load from `--skyline-run`. |
| `--labeled_frac` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--lr` | float | `1e-4` | Adam learning rate. |
| `--final_epochs` | int | `10` | Training epochs — **shared across all 4 configs**, even though the MLP configs train from random init while the pretrained configs start from an already-converged checkpoint (an accepted, documented confound). |
| `--lambda_u` | float | `1.0` | Weight of the FixMatch pseudo-label loss. |
| `--labeled_batch_size` | int | `16` | Labeled batch size. |
| `--unlabeled_batch_size` | int | `64` | Unlabeled batch size. |
| `--patch_selector` | see above | `random` | Held fixed for this ablation (not swept as a third axis). |
| `--s`, `--tau`, `--delta`, `--lambda_omega` | int/float | auto | Gate hyperparameters. Auto-loaded from `data/dtd_patchconsist_summary.pkl`'s `best_params` when its `split` matches `--split`; any of these flags overrides the auto-loaded value. |
| `--mlp_hidden_dim` | int | `128` | Hidden layer size for the new MLP head (~2.9× the linear head's parameter count). |
| `--mlp_dropout` | float | `0.1` | Dropout inside the MLP head. |
| `--lambda_patch` | float | `1.0` | Weight of `h_patch`'s gold per-patch CE loss in the `separate_joint` configs. |
| `--patch_labeled_batch_size` | int | `256` | Batch size for `h_patch`'s per-step gold-patch supervision loader. |
| `--calib_bins` | int | `10` | Number of confidence bins for ECE/MCE and reliability diagrams. |
| `--gpu` | int | `None` | GPU device index. |
| `--configs` | str+ | all 4 | Subset of `shared_pretrained` / `separate_joint_pretrained` / `shared_mlp` / `separate_joint_mlp` to run. |

**Examples**

```bash
# Full ablation, all 4 configs, 10% labeled
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_head.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356

# Only the two "pretrained" configs, custom gate override
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_head.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356 \
  --configs shared_pretrained separate_joint_pretrained --tau 0.85
```

Outputs: `results/dtd_patchconsist_head_ablation.md` (summary table + a per-class accuracy table + a reliability-diagrams section comparing all configs) and `data/dtd_patchconsist_head_ablation_summary.pkl` (raw results, including per-class accuracy and calibration metrics, + resolved config). Calibration artifacts (`reliability_diagrams.png` — one diagram per config, CLS-only — and `calibration.csv` with ECE/MCE for both CLS-only and ensembled) are saved into a new per-run directory under `runs/DTD/`, named `head_ablation_{balance}_split{N}_seed{seed}_ss{subsample_seed}_frac{frac}_{timestamp}` (same convention as `train_skyline.py`'s run directories) and linked from the markdown report. See [`IMPROVEMENTS.md`](IMPROVEMENTS.md) for the full design rationale and caveats.

---

### `run_ablation_patch_selector.py` — Patch-Selector Ablation

Ablates the patch-sampling strategy used inside `compute_omega_batch`'s Omega gate (`train_patchconsist.py`'s `--patch_selector`). Classification-head design defaults to today's baseline (a single `nn.Linear(768, n_classes)`, checkpoint-init) via `--head_config`, but can be set to any of `run_ablation_head.py`'s 4 configs (e.g. to sweep selectors under whichever head architecture won that ablation, not just the baseline). Trains one head per selector in `PATCH_SELECTORS` (all 7 by default), reports CLS-only accuracy, CLS+patch-ensembled accuracy, per-class accuracy, and calibration (ECE/MCE + reliability diagrams, CLS-only and ensembled) for each selector.

```bash
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patch_selector.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--skyline-run` | str | **required** | Path to a `runs/<name>/` directory with the pre-trained `checkpoint_best.pt` linear probe. |
| `--checkpoint_name` | str | `checkpoint_best.pt` | Filename of the checkpoint to load from `--skyline-run`. |
| `--labeled_frac` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--lr` | float | `1e-4` | Adam learning rate. |
| `--final_epochs` | int | `10` | Training epochs — shared across all selectors (same accepted confound as `run_ablation_head.py`). |
| `--lambda_u` | float | `1.0` | Weight of the FixMatch pseudo-label loss. |
| `--labeled_batch_size` | int | `16` | Labeled batch size. |
| `--unlabeled_batch_size` | int | `64` | Unlabeled batch size. |
| `--s`, `--tau`, `--delta`, `--lambda_omega` | int/float | auto | Gate hyperparameters. Auto-loaded from `data/dtd_patchconsist_summary.pkl`'s `best_params` when its `split` matches `--split`; any of these flags overrides the auto-loaded value. Held fixed across all selectors (not re-searched per selector). |
| `--calib_bins` | int | `10` | Number of confidence bins for ECE/MCE and reliability diagrams. |
| `--head_config` | `shared_pretrained` \| `separate_joint_pretrained` \| `shared_mlp` \| `separate_joint_mlp` | `shared_pretrained` | Classification-head design held fixed while sweeping selectors (see `run_ablation_head.py`). Default matches this script's original hardcoded behavior. |
| `--mlp_hidden_dim` | int | `128` | Hidden layer size for `*_mlp` head configs. Unused for `*_pretrained` configs. |
| `--mlp_dropout` | float | `0.1` | Dropout inside the MLP head. Unused for `*_pretrained` configs. |
| `--lambda_patch` | float | `1.0` | Weight of `h_patch`'s gold patch CE loss when `--head_config` is a `separate_joint_*` config. |
| `--patch_labeled_batch_size` | int | `256` | Batch size for `h_patch`'s per-step gold-patch supervision loader (built unconditionally here, unlike `train_patchconsist.py`'s gated version — this script has no legacy default path to protect). |
| `--gpu` | int | `None` | GPU device index. |
| `--selectors` | str+ | all 7 | Subset of `random` / `embedding_norm` / `entropy` / `cls_attention` / `pixel_density` / `skeleton` / `hybrid` to run. |

**Examples**

```bash
# Full ablation, all 7 selectors, 10% labeled, baseline shared head
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patch_selector.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356

# Cheaper subset
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patch_selector.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356 \
  --selectors random entropy hybrid

# Sweep selectors under a non-baseline head architecture (e.g. the winner of
# run_ablation_head.py's ablation)
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patch_selector.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356 \
  --head_config separate_joint_pretrained
```

Outputs: `results/dtd_patchconsist_patch_selector_ablation.md` (summary table + per-class accuracy table + reliability-diagrams section) and `data/dtd_patchconsist_patch_selector_ablation_summary.pkl` (raw results + resolved config). Calibration artifacts (`reliability_diagrams.png` and `calibration.csv` with ECE/MCE for both CLS-only and ensembled, per selector) are saved into a new per-run directory under `runs/DTD/`, named `patch_selector_ablation_{balance}_split{N}_seed{seed}_ss{subsample_seed}_frac{frac}_{timestamp}`, and linked from the markdown report. See [`IMPROVEMENTS.md`](IMPROVEMENTS.md) for the full design rationale and caveats.

---

### `run_ablation_joint.py` — Joint Head-Config × Patch-Selector Ablation

Fixes the methodological gap in `run_ablation_head.py` / `run_ablation_patch_selector.py`:
those two ablate one axis at a time, holding the other fixed at a baseline value, which is a
*greedy* search — it never actually evaluates most of the `7 selectors × 4 head configs = 28`
possible combinations. This script runs the full joint sweep instead, so "the best
combination" is picked from an actual comparison across all 28, not two separate
one-axis-at-a-time winners. Gate hyperparameters (`s`/`tau`/`delta`/`lambda_omega`) are held
fixed across all combos (auto-loaded from `data/dtd_patchconsist_summary.pkl`'s `best_params`,
same convention as the other two ablation scripts) — this script finds the best
`(head_config, selector)` pair; a full 270-config grid search on that winning pair (via
`train_patchconsist.py --head_config ... --patch_selector ...`) is the natural next step, not
reproduced here. Reuses `train_patchconsist.py`'s `train_one_config`, `evaluate_per_class`,
`evaluate_ensembled`, `count_utilization`, `evaluate_calibration`, `plot_single_diagram`,
`_resolve_gates`, `PatchLabeledDataset`, and `build_patch_supervision_arrays` directly — no
dependency on `run_ablation_head.py` or `run_ablation_patch_selector.py`.

```bash
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--seed` | int | `42` | Global random seed. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--skyline-run` | str | **required** | Path to a `runs/<name>/` directory with the pre-trained `checkpoint_best.pt` linear probe. |
| `--checkpoint_name` | str | `checkpoint_best.pt` | Filename of the checkpoint to load from `--skyline-run`. |
| `--labeled_frac` | float (0, 1] | `0.10` | Fraction of training images used as labeled gold. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--lr` | float | `1e-4` | Adam learning rate. |
| `--final_epochs` | int | `10` | Training epochs — shared across all combos (same accepted confound as the other two ablation scripts). |
| `--lambda_u` | float | `1.0` | Weight of the FixMatch pseudo-label loss. |
| `--labeled_batch_size` | int | `16` | Labeled batch size. |
| `--unlabeled_batch_size` | int | `64` | Unlabeled batch size. |
| `--s`, `--tau`, `--delta`, `--lambda_omega` | int/float | auto | Gate hyperparameters. Auto-loaded from `data/dtd_patchconsist_summary.pkl`'s `best_params` when its `split` matches `--split`; any of these flags overrides the auto-loaded value. Held fixed across all combos (not re-searched per combo). |
| `--calib_bins` | int | `10` | Number of confidence bins for ECE/MCE and reliability diagrams. |
| `--mlp_hidden_dim` | int | `128` | Hidden layer size for `*_mlp` head configs. Unused for `*_pretrained` configs. |
| `--mlp_dropout` | float | `0.1` | Dropout inside the MLP head. Unused for `*_pretrained` configs. |
| `--lambda_patch` | float | `1.0` | Weight of `h_patch`'s gold patch CE loss for `separate_joint_*` head configs. |
| `--patch_labeled_batch_size` | int | `256` | Batch size for `h_patch`'s per-step gold-patch supervision loader (built unconditionally — this script has no legacy default path to protect). |
| `--gpu` | int | `None` | GPU device index. |
| `--head_configs` | str+ | all 4 | Subset of `shared_pretrained` / `separate_joint_pretrained` / `shared_mlp` / `separate_joint_mlp` to sweep. |
| `--selectors` | str+ | all 7 | Subset of `random` / `embedding_norm` / `entropy` / `cls_attention` / `pixel_density` / `skeleton` / `hybrid` to sweep. |

**Examples**

```bash
# Full joint sweep: 4 head configs x 7 selectors = 28 combos, 10% labeled, 50 epochs each
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356 \
  --final_epochs 50

# Cheaper subset: 2 head configs x 2 selectors = 4 combos, 1 epoch (dry run)
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356 \
  --final_epochs 1 --head_configs shared_pretrained separate_joint_pretrained --selectors random entropy
```

Outputs: `results/dtd_patchconsist_joint_ablation.md` (all combos sorted by CLS-only test
accuracy descending, winner bolded, plus a head-config × selector pivot table of `acc_cls`
values) and `data/dtd_patchconsist_joint_ablation_summary.pkl` (raw results per combo,
including per-class accuracy and calibration metrics, keyed by `f"{head_key}__{sel_key}"`, +
resolved config/gates). Calibration artifacts are saved into a new per-run directory under
`runs/DTD/`, named `joint_ablation_{balance}_split{N}_seed{seed}_ss{subsample_seed}_frac{frac}_{timestamp}`:
one single-panel reliability-diagram PNG **per combo** (named `<selector>_<head_config>.png`,
not one giant 28-panel figure) plus a `calibration.csv` with ECE/MCE for every combo (both
CLS-only and ensembled — the full numeric data backing the markdown table). See
[`IMPROVEMENTS.md`](IMPROVEMENTS.md) for the full design rationale and caveats.

---

### 2-Step Joint Best-Configuration Search (recommended)

`run_ablation_joint.py` and `train_patchconsist.py` chain into a 2-step search for the best
overall PatchConsist configuration that fixes the greedy-search weakness of the 3-step
pipeline below (see next section) by sweeping **all** `(head_config, selector)` combinations
jointly, rather than one axis at a time.

**Step 1 — joint head-config × patch-selector sweep** (`run_ablation_joint.py`, all 28
combos, real `--final_epochs`, gates auto-loaded from a prior `train_patchconsist.py` run's
`data/dtd_patchconsist_summary.pkl`):
```bash
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356 \
  --final_epochs 50
```
Cheap dry-run first (optional but recommended before committing real compute): restrict to a
few combos and 1 epoch each to confirm the run completes, the CSV/PNGs land where expected, and
the markdown table renders correctly, before launching the real 28-combo sweep above:
```bash
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356 \
  --final_epochs 1 --head_configs shared_pretrained separate_joint_pretrained --selectors random entropy
```
Read `data/dtd_patchconsist_joint_ablation_summary.pkl` (or just the printed/`.md` sorted
table) to find the winning `(head_config, selector)` pair — watch for near-ties rather than
trusting the top row blindly:
```bash
python3 -c "
import pickle
d = pickle.load(open('data/dtd_patchconsist_joint_ablation_summary.pkl', 'rb'))
for k, r in sorted(d['results'].items(), key=lambda kv: -kv[1]['acc_cls']):
    print(f\"{k:45s} acc_cls={r['acc_cls']:.2f}\")
print('WINNER:', d['winner'])
"
```

**Step 2 — full grid search** (`train_patchconsist.py`, default 270-config grid,
`--head_config` and `--patch_selector` set to Step 1's winning pair — substitute your own run's
winner in place of `separate_joint_pretrained`/`entropy` below if it differs):
```bash
python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356 \
  --head_config separate_joint_pretrained --patch_selector entropy
```
This overwrites `data/dtd_patchconsist_summary.pkl` with the new result — the intended final
output of the search, not something to protect. Back up that file first if it holds a result
you still care about (Step 1's own gate auto-loading also reads from it):
```bash
cp data/dtd_patchconsist_summary.pkl /tmp/dtd_patchconsist_summary_backup.pkl
```

**Result on split 1** (`labeled_frac=0.10`, `balance=balanced`, skyline checkpoint
`skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260822_054356`): Step 1's full
28-combo joint sweep (`--final_epochs 50`) found `separate_joint_pretrained` + `entropy` best
at **67.34%** CLS-only test accuracy (67.93% ensembled, 1,062 unlabeled images admitted) —
ahead of `separate_joint_pretrained` + `hybrid` (66.86%) and `separate_joint_mlp` + `entropy`
(65.85%), and a combination the old greedy 3-step pipeline never evaluated. Step 2's full
270-config grid search on that winning pair found `best_params: s=128, delta=0.5, tau=0.95,
lambda_omega=0.2` and a **final test accuracy of 66.28%**. That result is 0.5–1pp below the
same run's own `shared_pretrained` + `random` row in the Step 1 sweep (62.61% at
`--final_epochs 50`, fixed gates) by comparison to the *searched* baseline — i.e. the head/
selector choice, not the grid search, is doing essentially all of the work here (66.28% vs.
62.61%, roughly **+3.7pp**); the grid search itself landed slightly *below* Step 1's own
fixed-gate number for the winning pair (67.34% → 66.28%), a gap plausibly attributable to
single-split test-set noise rather than the searched hyperparameters being worse. All numbers
are CLS-only (`acc_cls`), matching `train_patchconsist.py`'s own `"Final Test Accuracy"`.

---

### 3-Step Best-Configuration Pipeline (superseded by the 2-step search above)

**Superseded**: this pipeline picks head architecture and patch selector *greedily and
sequentially* (fix selector, sweep head; fix that head, sweep selector), which never actually
evaluates most of the 28 possible `(head_config, selector)` combinations and isn't guaranteed
to find the true best pair. The 2-step joint search above fixes this by sweeping all 28
combinations jointly and is the recommended path for finding "the best" configuration going
forward. This section is kept because the pipeline was actually run (against an earlier
skyline checkpoint, since superseded) and its 64.20% result is a real, valid data point — just
not as rigorous a search as the joint sweep, and not on the same skyline checkpoint as the
current best result above.

`train_patchconsist.py`, `run_ablation_head.py`, and `run_ablation_patch_selector.py` can be
chained sequentially to search for the best overall PatchConsist configuration: which
classification-head architecture, which patch-selector strategy, and which
`(s, delta, tau, lambda_omega)` gate hyperparameters, together. Each step's winner (by
highest CLS-only test accuracy, `acc_cls`) feeds into the next step's `--head_config`/
`--patch_selector` flag. Run manually, one step at a time — each step is expensive (real
training, not a smoke test), so results should be eyeballed before committing compute to the
next step; this is not auto-chained by any single script.

**Step 1 — head-architecture ablation** (`run_ablation_head.py`, all 4 configs, real
`--final_epochs`, gates auto-loaded from a prior `train_patchconsist.py` run's
`data/dtd_patchconsist_summary.pkl`):
```bash
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_head.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/old-exps/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260704_165246 \
  --final_epochs 10
```
Read `data/dtd_patchconsist_head_ablation_summary.pkl`, print all 4 `acc_cls` values, and pick
the highest (watch for near-ties rather than trusting `max()` blindly):
```bash
python3 -c "
import pickle
d = pickle.load(open('data/dtd_patchconsist_head_ablation_summary.pkl', 'rb'))
for k, r in d['results'].items():
    print(f\"{k:30s} acc_cls={r['acc_cls']:.2f}\")
print('WINNER:', max(d['results'], key=lambda k: d['results'][k]['acc_cls']))
"
```

**Step 2 — patch-selector ablation** (`run_ablation_patch_selector.py`, all 7 selectors, real
`--final_epochs`, `--head_config` set to Step 1's winner):
```bash
python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patch_selector.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/old-exps/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260704_165246 \
  --head_config separate_joint_pretrained --final_epochs 10
```
Same pattern against `data/dtd_patchconsist_patch_selector_ablation_summary.pkl` to find the
winning selector.

**Step 3 — full grid search** (`train_patchconsist.py`, default 270-config grid, `--head_config`
and `--patch_selector` set to the Steps 1/2 winners):
```bash
python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/old-exps/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260704_165246 \
  --head_config separate_joint_pretrained --patch_selector entropy
```
This overwrites `data/dtd_patchconsist_summary.pkl` with the new result — the intended final
output of the pipeline, not something to protect.

**Example result** (split 1, `labeled_frac=0.10`, `balance=balanced`, older skyline checkpoint
`skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260704_165246`): Step 1 found
`separate_joint_pretrained` best (63.67% vs. 63.09% for the `shared_pretrained` baseline);
Step 2 (under that head) found `entropy` best (64.73% vs. 64.63% for `random`, within noise but
a clean win); Step 3's full grid search on that combination reached **64.20% final test
accuracy** (`best_params: s=8, delta=0.5, tau=0.7, lambda_omega=0.05`), a **+1.33pp**
improvement over the 62.87% baseline (today's defaults: `shared_pretrained` + `random`, same
split/settings). All test-accuracy numbers here are CLS-only (`acc_cls`) — the metric that
matches `train_patchconsist.py`'s own `"Final Test Accuracy"` and the original GBM-9
PatchConsist script's `"Final Test Set Accuracy"`; `acc_ensembled` (CLS+patch-averaged) is a
separate, additional metric (see `IMPROVEMENTS.md` Pending Item #5) and was not used to pick
any of these winners.

Before running this pipeline for real, back up `data/dtd_patchconsist_summary.pkl` if you have
a result in it you care about — every `train_patchconsist.py` run (including short smoke
tests) overwrites it unconditionally, and Steps 1-2 both read `best_params` from it.

---

### `run_validation.py` — Omega / AUROC Validation

Loads patch embeddings and a pre-trained CLS linear probe, computes per-image Omega scores (KL divergence between CLS and sampled patch predictions) across a range of `s` values, and produces KDE plots and an AUROC-vs-s table saved to `results/plots/`.

```bash
python "scripts/DTD/Patch-Global Consistency SSL/run_validation.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--labeled_frac` | float (0, 1] | `0.10` | Labeled fraction used when the skyline model was trained. |
| `--subsample_seed` | int | `42` | Seed used for gold/unlabeled split (must match training run). |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy (must match training run). |
| `--skyline_run` | str | auto | Path to the `runs/<name>/` directory with the linear probe checkpoint (auto-selects latest `dtd_skyline_linear_dino*` run). |
| `--checkpoint_name` | str | `checkpoint_best.pt` | Checkpoint filename inside `--skyline_run`. |
| `--s_values` | int+ | `8 16 32 64 128 256` | Patch sample counts to evaluate. |
| `--gpu` | int | `None` | GPU device index. |

**Examples**

```bash
# Default: auto-select latest skyline run, split 1, 10% labeled
python "scripts/DTD/Patch-Global Consistency SSL/run_validation.py" \
  --split 1 --labeled_frac 0.10 --balance balanced

# Custom run, specific s values, GPU 1
python "scripts/DTD/Patch-Global Consistency SSL/run_validation.py" \
  --split 1 --labeled_frac 0.40 \
  --skyline_run runs/dtd_skyline_linear_dino_split1_20250101_120000 \
  --s_values 16 32 64 128 --balance balanced --gpu 1
```

---

### `retrain_and_validate.py` — Balanced h_patch / h_cls Retraining

Trains two separate linear heads using `WeightedRandomSampler`: `h_patch` on patch token embeddings and `h_cls` on CLS token embeddings. Re-runs the Omega/AUROC analysis on the retrained heads and saves `checkpoint_patch.pt` and `checkpoint_cls.pt` to the skyline run directory.

```bash
python "scripts/DTD/Patch-Global Consistency SSL/retrain_and_validate.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold. |
| `--labeled_frac` | float (0, 1] | `0.10` | Labeled fraction for the gold split. |
| `--subsample_seed` | int | `42` | Seed for gold/unlabeled split. |
| `--balance` | `proportional` \| `balanced` | `proportional` | Gold sampling strategy. |
| `--skyline_run` | str | auto | Path to the `runs/<name>/` directory (auto-selects latest `dtd_skyline_linear_dino*` run). |
| `--patch_epochs` | int | `15` | Training epochs for the patch head `h_patch`. |
| `--cls_epochs` | int | `100` | Training epochs for the CLS head `h_cls`. |
| `--patch_batch_size` | int | `256` | Batch size for `h_patch` training. |
| `--cls_batch_size` | int | `32` | Batch size for `h_cls` training. |
| `--lr` | float | `1e-3` | Adam learning rate for both heads. |
| `--s_values` | int+ | `8 16 32 64 128 256` | Patch sample counts for Omega/AUROC re-validation. |
| `--gpu` | int | `None` | GPU device index. |

**Examples**

```bash
# Default settings
python "scripts/DTD/Patch-Global Consistency SSL/retrain_and_validate.py" \
  --split 1 --labeled_frac 0.10 --balance balanced

# More epochs, specific s values, GPU 0
python "scripts/DTD/Patch-Global Consistency SSL/retrain_and_validate.py" \
  --split 1 --labeled_frac 0.40 \
  --patch_epochs 30 --cls_epochs 200 \
  --s_values 16 32 64 --balance balanced --gpu 0
```

---

### `plot_test_results.py` — Test Split Omega / AUROC Analysis

Loads the `checkpoint_patch.pt` and `checkpoint_cls.pt` heads trained by `retrain_and_validate.py`, computes Omega scores on the test split across `--s_values`, and saves AUROC plots and a per-class boxplot to `results/plots/`.

```bash
python "scripts/DTD/Patch-Global Consistency SSL/plot_test_results.py" [OPTIONS]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--split` | int (1–10) | `1` | Official DTD fold (test partition to evaluate). |
| `--skyline_run` | str | auto | Path to the `runs/<name>/` directory containing `checkpoint_patch.pt` and `checkpoint_cls.pt` (auto-selects latest `dtd_skyline_linear_dino*` run). |
| `--checkpoint_patch` | str | `checkpoint_patch.pt` | Filename of the patch head checkpoint. |
| `--checkpoint_cls` | str | `checkpoint_cls.pt` | Filename of the CLS head checkpoint. |
| `--s_values` | int+ | `8 16 32 64 128 256` | Patch sample counts for Omega computation. |
| `--gpu` | int | `None` | GPU device index. |

**Examples**

```bash
# Auto-detect run, default s values
python "scripts/DTD/Patch-Global Consistency SSL/plot_test_results.py" --split 1

# Specific run directory and narrower s range
python "scripts/DTD/Patch-Global Consistency SSL/plot_test_results.py" \
  --split 1 \
  --skyline_run runs/dtd_skyline_linear_dino_split1_20250101_120000 \
  --s_values 16 32 64 --gpu 0
```

---

### `manage_runs.py` — Run Management

Lists, deletes, or plots sample-efficiency curves across all DTD runs stored under `runs/`.

```bash
python scripts/DTD/Management/manage_runs.py <command> [OPTIONS]
```

| Command | Description |
|---|---|
| `list` | Print a table of all DTD runs with task, model, split, gold fraction, val accuracy, and test accuracy. |
| `delete <run_name>` | Delete the `runs/<run_name>/` directory after confirmation. |
| `plot` | Plot test accuracy vs. gold fraction curves per task/model combination and save to `results/plots/`. |

**Examples**

```bash
# List all runs
python scripts/DTD/Management/manage_runs.py list

# Delete a specific run (will prompt for confirmation)
python scripts/DTD/Management/manage_runs.py delete dtd_skyline_linear_dino_split1_frac0.10_20250101_120000

# Plot sample efficiency curves
python scripts/DTD/Management/manage_runs.py plot
```

---

### `plot_confusion_matrix.py` — Publication-Quality Confusion Matrix Figures

Parses a `confusion_matrix.txt` (as written by `train_patchconsist.py` / `run_validation.py` into a `runs/DTD/<run_name>/` directory) and renders it as heatmap figures suitable for a paper, plus a per-class accuracy CSV. Unlike a raw per-cell-annotated heatmap, the default figure uses color only (no dense text) so all 47×47 cells stay legible at print size; a second annotated variant labels only cells at or above a confidence threshold.

```bash
python "scripts/DTD/Patch-Global Consistency SSL/plot_confusion_matrix.py" <confusion_matrix.txt> [out_dir]
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `confusion_matrix.txt` | str | **required** | Path to the run's `confusion_matrix.txt`. |
| `out_dir` | str | same dir as input | Directory to write the figures and CSV into. |

**Examples**

```bash
python "scripts/DTD/Patch-Global Consistency SSL/plot_confusion_matrix.py" \
  runs/DTD/patchconsist_balanced_split1_seed42_ss42_frac0.10_20260825_022714/confusion_matrix.txt
```

Outputs (written next to the input file unless `out_dir` is given), each as both a vector PDF — use this in LaTeX/Overleaf, it stays crisp at any figure width — and a 600 dpi PNG:

- `confusion_matrix_paper_normalized.{pdf,png}` — row-normalized recall heatmap, no per-cell text (recommended main figure)
- `confusion_matrix_paper_normalized_annotated.{pdf,png}` — same, with numeric recall labeled on cells ≥ 0.10
- `confusion_matrix_paper_counts.{pdf,png}` — raw-count heatmap
- `per_class_accuracy.csv` — per-class support/correct/accuracy, sorted worst-to-best

---

## Shell Runners

Run these launchers from the repository root.

```bash
bash "scripts/DTD/Supervised Baselines/dtd-balanced-baselines.sh"
bash "scripts/DTD/Patch-Global Consistency SSL/dtd-balanced-patchconsist.sh"
```

The baseline launcher runs the Linear DINOv2 Skyline on official split 1 at seven training fractions, from 10% to 100%. It also includes commented commands for other baseline methods.

The PatchConsist launcher runs the joint head and patch-selector ablation on official split 1 at six labeled fractions, from 10% to 90%. It uses the Skyline checkpoints specified in the launcher.

---

## Role in This Project

DTD is used alongside the manuscript image corpus in the WACV 2026 semi-supervised experiments as a source of texture-diverse unlabelled images. The 47 perceptually motivated texture attributes overlap naturally with the surface characteristics observed in historical manuscript folios (ink oxidation patterns, parchment grain, degradation textures), making DTD a principled auxiliary domain for:

- **Augmenting the unlabelled pool** in FreeMatch / SoftMatch / FlexMatch / Mean Teacher training runs.
- **Domain-transfer probing**: evaluating how well representations learned from manuscript images generalise to natural texture recognition.
- **Pre-training data** for the patch-global consistency head (`train_patchconsist.py`).

See the [workflow overview](#workflow-overview) for the DTD training scripts.

---

## Citation

```bibtex
@inproceedings{cimpoi2014dtd,
  title     = {Describing Textures in the Wild},
  author    = {Cimpoi, M. and Maji, S. and Kokkinos, I. and Mohamed, S. and Vedaldi, A.},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2014},
  pages     = {3606--3613}
}
```
