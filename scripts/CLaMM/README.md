# CLaMM Dataset — ICDAR 2017

**CLaMM** (*Classification of Medieval Handwritings in Latin Manuscripts*) is the benchmark dataset from the ICDAR 2017 competition. This project uses it for two specific tasks:

- **Task 3 — Manuscript Dating (closed-set):** date-range classification on in-distribution IRHT images from the same collection as training.
- **Task 4 — Manuscript Dating (heterogeneous encoding):** date-range classification on out-of-distribution images sourced from different institutions, scanning conditions, and file formats — the harder, more realistic setting.

Script-type tasks (Tasks 1 & 2) are out of scope for this project.

---

## Relevance to This Project

The manuscript-dating research pipeline reads image files and labels directly from the CLaMM dataset. CLaMM provides:

- **Task 3** as a controlled benchmark where the test domain matches training (same IRHT collection, same `.tif` format). Useful for ablations and direct comparison with ICDAR 2017 baselines.
- **Task 4** as a stress test of domain generalization: images from BnF, municipal libraries, and other institutions, in mixed `.jpg`/`.tif` encoding with heterogeneous scan quality. A model that holds up on Task 4 is more likely to generalize to unseen manuscript collections.
- The `splitting_strategy_clamm.py` utility demonstrates an optional stratified train/val split from the CLaMM training CSV, stratified on `DATE_TYPE`.

---

## Data Location

The scripts expect the following input layout under `data/CLaMM/` at the repository root. This checkout stores the input dataset under `dataset/CLaMM/`.

```
data/CLaMM/
├── ICDAR2017_CLaMM_Training/          # 3,540 training images (.tif) + label CSV
│   └── @ICDAR2017_CLaMM_Training.csv
├── ICDAR2017_CLaMM_task1_task3/       # 2,000 closed-set test images (.tif) + label CSV  ← Task 3
│   └── @ICDAR2017_CLaMM_task1_task3.csv
├── ICDAR2017_CLaMM_task2_task4/       # 1,000 open-set test images (.jpg + .tif) + label CSV  ← Task 4
│   └── @ICDAR2017_CLaMM_task2_task4.csv
├── ICDAR2017_CLaMM_outputs/           # Competitor prediction CSVs (dating tasks only: task3, task4)
└── README.md                          # Label file location reference
```

---

## Task Overview

| | Task 3 | Task 4 |
|---|---|---|
| **Goal** | Manuscript dating | Manuscript dating |
| **Test set** | `ICDAR2017_CLaMM_task1_task3/` | `ICDAR2017_CLaMM_task2_task4/` |
| **Test size** | 2,000 images | 1,000 images |
| **Image format** | `.tif` only | `.jpg` + `.tif` mixed |
| **Source** | IRHT (same as training) | BnF, municipal libraries, other institutions |
| **Difficulty** | Closed-set, in-domain | Open-set, heterogeneous encoding |
| **Date classes** | 15 | 15 |

**Heterogeneous encoding in Task 4** refers to variation across multiple axes: image format (JPEG compression artifacts vs. lossless TIFF), scan resolution, digitization pipeline, colour profile, and physical manuscript condition. A model must be invariant to all of these to date reliably.

---

## Dataset Statistics

| Split | Images | Format | Date Classes |
|---|---|---|---|
| Training | 3,540 | `.tif` | 15 |
| Task 3 test (closed-set) | 2,000 | `.tif` | 15 |
| Task 4 test (open-set / heterogeneous) | 1,000 | `.jpg` + `.tif` | 15 |
| **Total** | **6,540** | | |

---

## Date Range Labels (15 classes)

The target label for both Task 3 and Task 4 is `DATE_TYPE` (training) / `DATE_ICDAR` (test), an integer in `[1, 15]` representing a century-level date range.

| ID | Century Range | Train | Task 3 Test | Task 4 Test |
|---|---|---|---|---|
| 1 | 7th–8th century | 671 | 226 | 104 |
| 2 | 8th–9th century | 78 | 189 | 90 |
| 3 | 9th–10th century | 417 | 251 | 116 |
| 4 | 10th–11th century | 125 | 59 | 100 |
| 5 | 11th–12th century | 192 | 79 | 94 |
| 6 | 12th–13th century | 233 | 128 | 104 |
| 7 | 13th century | 184 | 112 | 95 |
| 8 | 13th–14th century | 169 | 105 | 67 |
| 9 | 14th century | 226 | 151 | 58 |
| 10 | 14th–15th century | 675 | 352 | 86 |
| 11 | 15th century | 262 | 158 | 41 |
| 12 | 15th–16th century | 158 | 106 | 19 |
| 13 | 16th century | 80 | 55 | 18 |
| 14 | 16th–17th century | 39 | 23 | 4 |
| 15 | 17th century | 31 | 6 | 4 |

**Class imbalance:** classes 1 and 10 dominate training (671 and 675 samples), while classes 14 and 15 have only 39 and 31 samples. Task 4 has a notably more uniform distribution across early date classes (IDs 1–6 each ≈ 94–116 samples), which makes it a harder calibration target than Task 3. Use stratified sampling or class weighting for all training runs.

**Label encoding:** integers are **1-indexed**. Subtract 1 before passing to PyTorch loss functions.

---

## CSV File Formats

All files are semicolon-delimited (`;`). The relevant dating column differs between splits.

### Training — `@ICDAR2017_CLaMM_Training.csv`

```
FILENAME;SCRIPT_TYPE;DATE_TYPE
IRHT_P_000001.tif;7;3
IRHT_P_000003.tif;9;6
```

| Column | Type | Notes |
|---|---|---|
| `FILENAME` | string | Image filename relative to `ICDAR2017_CLaMM_Training/` |
| `SCRIPT_TYPE` | int 1–12 | Not used in this project |
| `DATE_TYPE` | int 1–15 | **Target label for dating** |

### Test — `@ICDAR2017_CLaMM_task1_task3.csv` (Task 3) and `@ICDAR2017_CLaMM_task2_task4.csv` (Task 4)

```
ICDAR_CLAMM;FILE_NAME;Script_type_ICDAR2017;DATE_ICDAR
Task_1_3;IRHT_P_005431.tif;9;6
Task_2_4;IRHT_070838_2.jpg;6;8
```

| Column | Type | Notes |
|---|---|---|
| `ICDAR_CLAMM` | string | `Task_1_3` or `Task_2_4` — identifies which test set the row belongs to |
| `FILE_NAME` | string | Image filename relative to the respective test directory |
| `Script_type_ICDAR2017` | int 1–12 | Not used in this project |
| `DATE_ICDAR` | int 1–15 | **Target label for dating** |

> Column names differ between train and test CSVs. When loading both together, map `FILENAME` → `FILE_NAME` and `DATE_TYPE` → `DATE_ICDAR`.

---

## ICDAR 2017 Baseline Outputs (Task 3 & Task 4)

`data/CLaMM/ICDAR2017_CLaMM_outputs/` contains prediction files for the dating tasks from three participant teams:

| Participant | Task 3 | Task 4 |
|---|---|---|
| Christlein & Kestemont (3 methods) | ✓ | ✓ |
| Pondenkandath | ✓ | — |
| Tensmeyer | ✓ | ✓ |

Each submission provides two file types:

- `*_belonging.csv` — soft probability vector per test image. No header; each row is one image, each column is a class (15 columns for dating tasks). Values are floating-point class membership scores. Row order matches the test CSV.
- `*_distance.csv` / `*_matrix.csv` — pairwise distance/similarity matrix between test images or per-image distance to prototypes. Tensmeyer uses `_matrix.csv` naming. Shape and semantics vary by participant.

The `belonging` files are directly usable as soft-label baselines for comparison against our weak-supervision and semi-supervised outputs.

---

## Utility Script

`scripts/CLaMM/splitting_strategy_clamm.py` loads the training CSV and creates a stratified train/val split on `DATE_TYPE`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/CLaMM/ICDAR2017_CLaMM_Training/@ICDAR2017_CLaMM_Training.csv", sep=';')

# Stratified 85/15 split on date label
train_df, val_df = train_test_split(df, test_size=0.15, stratify=df['DATE_TYPE'], random_state=42)
```

For manuscript-level group splitting (to prevent folio-level leakage from the same manuscript appearing in both train and val), the script extracts a `MANUSCRIPT_ID` from the filename via regex before splitting.

---

## Usage Notes

- Training and Task 3 test images are `.tif` only; Task 4 mixes `.jpg` and `.tif`. Load with PIL/Pillow or OpenCV — both handle both formats.
- A typical training image is approximately **1353 × 1825 px**; Task 4 JPEG scans may differ in resolution and aspect ratio.
- The dataset is not loaded into the Django database; it is consumed directly from disk via the CSV labels.
- CLaMM images originate from French libraries (IRHT, BnF, municipal collections). Redistribution is subject to ICDAR 2017 competition terms.

---

## Research Pipeline

Scripts under `scripts/CLaMM/` implement the full WACV 2026 research pipeline for CLaMM, mirroring the DTD pipeline. All scripts must be run from the **repo root**.

### Workflow Overview

Run the scripts from the repository root. The links below follow the layout under `scripts/CLaMM/`.

| Step | Script | Output or purpose |
|---|---|---|
| | **Preparation (`scripts/CLaMM/`)** | |
| 1 | [`create_splits.py`](create_splits.py) | Writes `data/CLaMM/splits/split_seed{seed}_val{val_pct}.json`. |
| 2 | [`setup_clamm_project.py`](setup_clamm_project.py) | Builds `data/clamm_embeddings_dinov2.pkl` once. |
| 3 | [`visualize_splits.py`](visualize_splits.py) | Optionally inspects the splits and writes to `logs-results/`. |
| | **[Supervised Baselines](Supervised%20Baselines/)** | |
| 4 | [`train_skyline.py`](Supervised%20Baselines/train_skyline.py) | Trains fully supervised `linear_dino`, `resnet50`, or `dinov2` models. |
| | **[Semi-Supervised](Semi-Supervised/)** | |
| 5 | [`train_semi_sup.py`](Semi-Supervised/train_semi_sup.py) | Self-training with pseudo-labels on DINOv2 features. |
| 6 | [`train_fixmatch.py`](Semi-Supervised/train_fixmatch.py) | FixMatch with weak and strong augmentation. |
| 7 | [`train_flexmatch.py`](Semi-Supervised/train_flexmatch.py) | FlexMatch with per-class adaptive thresholds. |
| 8 | [`train_freematch.py`](Semi-Supervised/train_freematch.py) | FreeMatch with EMA class-wise thresholds and SAT loss. |
| 9 | [`train_softmatch.py`](Semi-Supervised/train_softmatch.py) | SoftMatch with Gaussian confidence weighting. |
| 10 | [`train_meanteacher.py`](Semi-Supervised/train_meanteacher.py) | Mean Teacher with an EMA teacher. |
| | **[Weak Supervision](Weak%20Supervision/)** | |
| 11 | [`train_weak_sup.py`](Weak%20Supervision/train_weak_sup.py) | KMeans weak supervision on DINOv2 embeddings. |
| | **[Patch-Global Consistency SSL](Patch-Global%20Consistency%20SSL/)** | |
| 12 | [`train_patchconsist.py`](Patch-Global%20Consistency%20SSL/train_patchconsist.py) | Runs the grid search and final PatchConsist training. |
| 12a | [`run_ablation_patchconsist.py`](Patch-Global%20Consistency%20SSL/run_ablation_patchconsist.py) | Compares PatchConsist components for Table 3. |
| 12b | [`run_ablation_head.py`](Patch-Global%20Consistency%20SSL/run_ablation_head.py) | Compares shared and separate heads with linear and MLP architectures. |
| 12c | [`run_ablation_patch_selector.py`](Patch-Global%20Consistency%20SSL/run_ablation_patch_selector.py) | Compares the eight patch selectors. |
| 12d | [`run_ablation_joint.py`](Patch-Global%20Consistency%20SSL/run_ablation_joint.py) | Sweeps head configurations and patch selectors jointly. |
| 13 | [`run_validation.py`](Patch-Global%20Consistency%20SSL/run_validation.py) | Measures Omega AUROC on the gold training subset. |
| 14 | [`retrain_and_validate.py`](Patch-Global%20Consistency%20SSL/retrain_and_validate.py) | Retrains and validates `h_patch` and `h_cls`. |
| 15 | [`plot_test_results.py`](Patch-Global%20Consistency%20SSL/plot_test_results.py) | Plots Omega distributions and AUROC on Test3 and Test4. |
| | [`retrain_and_validate_test.py`](Patch-Global%20Consistency%20SSL/retrain_and_validate_test.py) | Evaluates the saved heads from step 14 on Test3 and Test4. |
| | **[Management](Management/)** | |
| 16 | [`manage_runs.py`](Management/manage_runs.py) | Lists or deletes runs and plots sample-efficiency curves. |

The optional [split utility](splitting_strategy_clamm.py) stays at the CLaMM root. PatchConsist imports its [patch selectors](Patch-Selection/patch_selectors.py) and [calibration helpers](Reliability-Diagrams/calibration_utils.py) from the companion folders. See [Shell Runners](#shell-runners) for the Bash launchers.

### Seed Convention

CLaMM uses three seed types. Each controls a different part of the experiment.

| Argument | What it controls |
|---|---|
| `--seed` | Creates the train/validation split in [`create_splits.py`](create_splits.py). In training scripts, it selects the saved `split_seed{seed}_val{val_pct}.json` file. |
| `--model_seed` | Controls model weight initialization and training randomness. |
| `--subsample_seed` | Controls which examples in the training split go into the labeled subset and which go into the unlabeled pool. |

The [baseline launcher](Supervised%20Baselines/clamm-unbalanced-baselines.sh) currently sets all three seeds to `42`. You can vary them independently. Use the same three values when rerunning an experiment with the same configuration.

---

### Script Reference

#### `create_splits.py` — Create Train / Val / Test Splits

Reads the training CSV and both test CSVs, applies a stratified per-class split, and writes a JSON file consumed by all training scripts.

```bash
# Default: 50% val per class
python scripts/CLaMM/create_splits.py --seed 42

# Custom val fraction (30% val, 70% train per class)
python scripts/CLaMM/create_splits.py --seed 42 --val-frac 0.30
```

| Argument | Description | Default |
|---|---|---|
| `--seed` | Random seed for the stratified split | `42` |
| `--val-frac` | Fraction of each class's training samples assigned to validation (applied per-class, stratified). Range: `[0.05, 0.95]`. | `0.50` |
| `--output` | Output directory for the JSON file | `data/CLaMM/splits/` |

**Output:** `data/CLaMM/splits/split_seed{seed}_val{val_pct}.json`

where `val_pct = int(round(val_frac * 100))` — e.g., `val50` for the default 0.50, `val30` for 0.30.

**Important:** every training and evaluation script also accepts `--val-frac` (default `0.50`). Pass the same value used in `create_splits.py` so the scripts find the correct split file.

JSON keys: `seed`, `val_frac`, `train`, `val`, `test3`, `test4`, `stats`. Each record has `filename`, `date_type`, `script_type`, `image_path`.

---


#### `setup_clamm_project.py` — Compute DINOv2 Embeddings (One-Time)

Extracts DINOv2 ViT-B/14 CLS token embeddings for every image in the dataset (training + Task 3 + Task 4) and saves them to a pickle cache. Must be run once before `train_skyline.py` (linear_dino mode), `train_semi_sup.py`, or `train_weak_sup.py`.

```bash
python scripts/CLaMM/setup_clamm_project.py
```

**Output:** `data/clamm_embeddings_dinov2.pkl` — dict keyed by absolute image path, value is a 768-dimensional `float32` numpy array.

---

#### `visualize_splits.py` — Inspect Split Class Distribution

Prints a per-class breakdown table (train / val / test3 / test4 counts) and saves a bar chart PNG and a CSV summary to `logs-results/`. Run before training to verify the split looks correct.

```bash
python scripts/CLaMM/visualize_splits.py --seed 42
python scripts/CLaMM/visualize_splits.py --seed 42 --show
python scripts/CLaMM/visualize_splits.py --seed 42 --val-frac 0.30
```

| Argument | Description | Default |
|---|---|---|
| `--seed` | Split seed — used to locate the split file; must match `create_splits.py` | `42` |
| `--val-frac` | Val fraction used when creating the split — must match `create_splits.py` | `0.50` |
| `--output` | Output dir for PNG + CSV | `logs-results/` |
| `--show` | Display the plot interactively | off |

---

#### `train_skyline.py` — Fully Supervised Baselines

Three backbone modes: linear probe on frozen DINOv2 CLS features (`linear_dino`), ResNet50 fine-tune (`resnet50`), and DINOv2 end-to-end fine-tune (`dinov2`). Evaluates on both Test3 and Test4.

```bash
# Linear DINOv2 probe, full training set
python "scripts/CLaMM/Supervised Baselines/train_skyline.py" \
    --model linear_dino --seed 42 \
    --epochs 500 --batch_size 64 --subsample_frac 1.0

# ResNet50 fine-tune, 10% of training data
python "scripts/CLaMM/Supervised Baselines/train_skyline.py" \
    --model resnet50 --seed 42 \
    --epochs 40 --batch_size 32 --lr 1e-4 --subsample_frac 0.10

# DINOv2 end-to-end fine-tune
python "scripts/CLaMM/Supervised Baselines/train_skyline.py" \
    --model dinov2 --seed 42 \
    --epochs 20 --batch_size 16 --lr 1e-5 --subsample_frac 1.0
```

| Argument | Description | Default |
|---|---|---|
| `--model` | `linear_dino`, `resnet50`, or `dinov2` | `linear_dino` |
| `--seed` | Split seed — used to locate the split file; must match `create_splits.py` | `42` |
| `--epochs` | Training epochs | `100` |
| `--batch_size` | Batch size | `64` |
| `--lr` | Learning rate | `1e-3` |
| `--subsample_frac` | Fraction of train set to use (1.0 = all) | `1.0` |
| `--subsample_seed` | Seed for dividing the train split into labeled and unlabeled subsets | `42` |
| `--subsample_balance` | `proportional` or `balanced` subsampling | `proportional` |
| `--model_seed` | Seed for model weight init and training randomness | `42` |
| `--wandb` | Enable W&B logging | off |
| `--run_name` | Override run name | `""` |

**Run name:** `clamm_skyline_{model}_{frac}_{timestamp}`

**Outputs:** `checkpoint_best.pt`, `metrics.json` (includes `test3_accuracy`, `test4_accuracy`), `config.json`, TensorBoard events.

---

#### `train_semi_sup.py` — Self-Training (Pseudo-Labeling)

Three-phase pipeline on frozen DINOv2 CLS features: (1) train a linear head on gold-labeled samples, (2) generate pseudo-labels for unlabeled samples above a confidence threshold, (3) retrain on gold + pseudo-labeled combined.

```bash
python scripts/CLaMM/Semi-Supervised/train_semi_sup.py \
    --seed 42 \
    --gold_fraction 0.10 --threshold 0.85 \
    --epochs 100 --batch_size 64 --subsample_seed 42
```

| Argument | Description | Default |
|---|---|---|
| `--seed` | Split seed — used to locate the split file; must match `create_splits.py` | `42` |
| `--gold_fraction` | Fraction of train set used as labeled gold | `0.10` |
| `--threshold` | Minimum confidence to accept a pseudo-label | `0.85` |
| `--epochs` | Epochs for each of the 3 phases | `50` |
| `--batch_size` | Batch size | `64` |
| `--lr` | Learning rate | `1e-3` |
| `--model_seed` | Seed for model weight init and training randomness | `42` |
| `--subsample_seed` | Seed for dividing the train split into labeled and unlabeled subsets | `42` |
| `--subsample_balance` | `proportional` or `balanced` subsampling | `proportional` |
| `--wandb` | Enable W&B logging | off |
| `--run_name` | Override run name | `""` |

**Run name:** `clamm_self_training_frac{gold_fraction}_{timestamp}`

---

#### `train_fixmatch.py` — FixMatch

Semi-supervised training with consistency regularization. Weak-augmented unlabeled images produce pseudo-labels; strong-augmented views are trained only when the pseudo-label confidence exceeds a fixed threshold. Uses image-level loading (not cached features).

```bash
python scripts/CLaMM/Semi-Supervised/train_fixmatch.py \
    --model resnet50 --seed 42 \
    --gold_fraction 0.10 --threshold 0.95 --lambda_u 1.0 \
    --epochs 50 --batch_size 16 --mu 4 --subsample_seed 42
```

| Argument | Description | Default |
|---|---|---|
| `--model` | `resnet50` or `dinov2` | `resnet50` |
| `--seed` | Split seed — used to locate the split file; must match `create_splits.py` | `42` |
| `--gold_fraction` | Labeled fraction | `0.10` |
| `--threshold` | Pseudo-label confidence cutoff | `0.95` |
| `--lambda_u` | Unsupervised loss weight | `1.0` |
| `--epochs` | Training epochs | `10` |
| `--batch_size` | Labeled batch size | `16` |
| `--mu` | Unlabeled batch multiplier (unlabeled batch = `batch_size * mu`) | `4` |
| `--lr` | Learning rate | `1e-4` |
| `--model_seed` | Seed for model weight init and training randomness | `42` |
| `--subsample_seed` | Seed for dividing the train split into labeled and unlabeled subsets | `42` |
| `--subsample_balance` | `proportional` or `balanced` | `proportional` |
| `--wandb` | Enable W&B logging | off |
| `--run_name` | Override run name | `""` |

**Run name:** `clamm_fixmatch_{model}_frac{gold_fraction}_{timestamp}`

---

#### `train_flexmatch.py` — FlexMatch

Extends FixMatch with per-class adaptive thresholds. Each class threshold is scaled by the normalized class-wise pseudo-label accuracy from the previous epoch, so under-performing classes get lower thresholds and produce more pseudo-labels.

```bash
python scripts/CLaMM/Semi-Supervised/train_flexmatch.py \
    --model resnet50 --seed 42 \
    --gold_fraction 0.10 --threshold 0.95 --lambda_u 1.0 \
    --epochs 50 --batch_size 16 --mu 7 --subsample_seed 42
```

All arguments are the same as `train_fixmatch.py`. Default `--mu` is `7` (vs. `4` for FixMatch).

**Run name:** `clamm_flexmatch_{model}_frac{gold_fraction}_{timestamp}`

**Extra logged metrics:** `mean_class_threshold` (average adaptive threshold across 15 classes per epoch).

---

#### `train_freematch.py` — FreeMatch

Extends FixMatch with EMA-tracked per-class mean confidence. The class threshold is proportionally scaled relative to the global EMA mean confidence, so classes whose predicted confidence evolves faster get higher thresholds. Adds a self-adaptive thresholding (SAT) entropy regularization loss on the unlabeled marginal distribution.

```bash
python scripts/CLaMM/Semi-Supervised/train_freematch.py \
    --model resnet50 --seed 42 \
    --gold_fraction 0.10 --threshold 0.95 \
    --lambda_u 1.0 --sat_lambda 1.0 --ema_momentum 0.999 \
    --epochs 100 --batch_size 16 --mu 7 --subsample_seed 42
```

| Extra Argument | Description | Default |
|---|---|---|
| `--sat_lambda` | Weight for SAT entropy regularization loss | `1.0` |
| `--ema_momentum` | EMA decay for per-class confidence tracking | `0.999` |

**Run name:** `clamm_freematch_{model}_frac{gold_fraction}_{timestamp}`

---

#### `train_softmatch.py` — SoftMatch

Replaces the hard confidence mask with a soft Gaussian weight that peaks at confidence = 1.0 and decays with variance tracked by EMA. Also applies Uniform Alignment (UA) weighting to re-balance pseudo-labels by inverse class frequency, preventing collapse to majority classes.

```bash
python scripts/CLaMM/Semi-Supervised/train_softmatch.py \
    --model resnet50 --seed 42 \
    --gold_fraction 0.10 --lambda_u 1.0 \
    --ema_momentum 0.999 --n_sigma 2.0 \
    --epochs 100 --batch_size 16 --mu 7 --subsample_seed 42
```

| Extra Argument | Description | Default |
|---|---|---|
| `--ema_momentum` | EMA decay for mean/variance confidence tracking | `0.999` |
| `--n_sigma` | Number of sigma in Gaussian kernel denominator (`σ² = var/n_sigma²`) | `2.0` |

No `--threshold` argument — SoftMatch uses continuous weighting instead of a hard cutoff.

**Run name:** `clamm_softmatch_{model}_frac{gold_fraction}_{timestamp}`

**Extra logged metrics:** `mean_confidence` (EMA μ_t), `effective_pseudo_count` (sum of soft weights per step).

---

#### `train_meanteacher.py` — Mean Teacher

Maintains a teacher model as an exponential moving average of the student weights. The consistency loss penalizes disagreement between the student's strong-augmented view and the teacher's weak-augmented view. Supports sigmoid rampup for the consistency weight.

```bash
python scripts/CLaMM/Semi-Supervised/train_meanteacher.py \
    --model resnet50 --seed 42 \
    --gold_fraction 0.10 --consistency_lambda 1.0 \
    --ema_decay 0.999 --rampup_epochs 5 \
    --epochs 100 --batch_size 16 --subsample_seed 42

# Enable consistency loss on labeled data too
python scripts/CLaMM/Semi-Supervised/train_meanteacher.py \
    --model resnet50 --seed 42 \
    --gold_fraction 0.10 --consistency_on_labeled \
    --epochs 100 --batch_size 16
```

| Extra Argument | Description | Default |
|---|---|---|
| `--ema_decay` | EMA decay for teacher model update | `0.999` |
| `--consistency_lambda` | Max weight for consistency loss | `1.0` |
| `--rampup_epochs` | Epochs over which consistency weight ramps up (sigmoid) | `5` |
| `--consistency_on_labeled` | Also apply consistency loss on labeled batches | off |

**Run name:** `clamm_meanteacher_{model}_frac{gold_fraction}_{timestamp}`

**Checkpoints:** saves both `checkpoint_best_student.pt` and `checkpoint_best_teacher.pt`; evaluates and reports accuracy for both.

---

#### `train_weak_sup.py` — KMeans Weak Supervision

Uses cached DINOv2 CLS embeddings. Runs KMeans on all training embeddings, computes DINOv2 centroids from gold-labeled samples, then assigns pseudo-labels to unlabeled samples by a voting scheme: cosine similarity to class centroids (accepted if ≥ 0.60) + cluster majority vote. Trains a linear head on gold + pseudo-labeled combined.

```bash
python "scripts/CLaMM/Weak Supervision/train_weak_sup.py" \
    --seed 42 \
    --gold_fraction 0.10 --n_clusters 15 \
    --epochs 50 --batch_size 32 --subsample_seed 42
```

| Argument | Description | Default |
|---|---|---|
| `--seed` | Split seed — used to locate the split file; must match `create_splits.py` | `42` |
| `--gold_fraction` | Labeled fraction | `0.10` |
| `--n_clusters` | Number of KMeans clusters | `15` |
| `--epochs` | Linear probe training epochs | `50` |
| `--batch_size` | Batch size | `32` |
| `--lr` | Learning rate | `1e-3` |
| `--model_seed` | Seed for model weight init and training randomness | `42` |
| `--subsample_seed` | Seed for dividing the train split into labeled and unlabeled subsets | `42` |
| `--subsample_balance` | `proportional` or `balanced` | `proportional` |
| `--wandb` | Enable W&B logging | off |
| `--run_name` | Override run name | `""` |

**Requires:** `data/clamm_embeddings_dinov2.pkl` — run `setup_clamm_project.py` first.

**Run name:** `clamm_weak_sup_kmeans_frac{gold_fraction}_{timestamp}`

**Extra metric reported:** `pseudo_label_accuracy` (fraction of pseudo-labels matching true labels on the unlabeled pool).

---

#### `train_patchconsist.py` — Patch-Global Consistency SSL

Extracts DINOv2 CLS + patch tokens (256 × 768 per image) and caches them to `data/clamm_patch_embeddings.pkl`. Trains a linear classification head using a combined loss:
- **L_s**: supervised cross-entropy on gold-labeled CLS tokens
- **L_u**: cross-entropy on strong-augmented CLS features of unlabeled samples passing confidence + consistency filters
- **L_ω**: mean patch-global KL divergence (consistency regularizer)

Runs a grid search over `(s, δ, τ, λ_ω)`, then retrains with the best hyperparameters on the full unlabeled pool.

```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" \
    --seed 42 \
    --labeled_frac 0.10 --lr 1e-4 \
    --grid_epochs 3 --final_epochs 10 \
    --lambda_u 1.0 \
    --skyline-run runs/CLaMM/seed42_mseed42_ss42/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103
```

| Argument | Description | Default |
|---|---|---|
| `--seed` | Split seed — used to locate the split file; must match `create_splits.py` | `42` |
| `--val-frac` | Validation fraction — used together with `--seed` to locate the split file `split_seed{seed}_val{pct}.json` | `0.50` |
| `--model_seed` | Seed for model weight init and training randomness | `42` |
| `--subsample_seed` | Seed for dividing the train split into labeled and unlabeled subsets | `42` |
| `--labeled_frac` | Fraction of train used as gold | `0.10` |
| `--lr` | Learning rate | `1e-4` |
| `--grid_epochs` | Epochs per grid search config | `3` |
| `--final_epochs` | Epochs for final retraining | `10` |
| `--lambda_u` | Unsupervised loss weight | `1.0` |
| `--labeled_batch_size` | Labeled batch size | `16` |
| `--unlabeled_batch_size` | Unlabeled batch size | `64` |
| `--grid_unlabeled_size` | Number of unlabeled samples for grid search | `400` |
| `--s_grid` | Patch sample sizes to grid-search | `[8,16,32,64,128,256]` |
| `--delta_grid` | Omega thresholds to grid-search | `[0.5,0.8,1.2]` |
| `--tau_grid` | Confidence thresholds to grid-search | `[0.50,0.70,0.80,0.90,0.95]` |
| `--lambda_omega_grid` | L_ω weights to grid-search | `[0.05,0.1,0.2]` |
| `--skyline-run` | Path to skyline run dir (loads `checkpoint_best.pt` as init). Auto-discovery scans only the top level of `runs/CLaMM/` for `clamm_skyline_linear_dino_*` dirs, but real runs live one level deeper, under `runs/CLaMM/seed{X}_mseed{Y}_ss{Z}/clamm_skyline_linear_dino_*` — auto-discovery currently finds nothing at the top level, so **always pass this explicitly**, e.g. `--skyline-run runs/CLaMM/seed42_mseed42_ss42/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103` | auto (non-functional today) |
| `--checkpoint_name` | Checkpoint filename to load | `checkpoint_best.pt` |
| `--subsample_balance` | `proportional` or `balanced` | `proportional` |
| `--gpu` | GPU index to use | auto |
| `--patch_selector` | Patch sampling strategy for Omega computation (see `Patch-Selection/patch_selectors.py`). `legacy_random_with_replacement` reproduces this script's pre-refactor sampling exactly (with-replacement, shared across the batch) — the other 7 selectors (`random`, `embedding_norm`, `entropy`, `cls_attention`, `pixel_density`, `skeleton`, `hybrid`) are DTD-ported, per-image strategies | `legacy_random_with_replacement` |
| `--head_config` | Classification-head design for both grid search and final training: `shared_pretrained` (today's baseline), `separate_joint_pretrained`, `shared_mlp`, `separate_joint_mlp` (see `run_ablation_head.py`) | `shared_pretrained` |
| `--mlp_hidden_dim` | Hidden dim for `mlp`-arch head configs | `128` |
| `--mlp_dropout` | Dropout for `mlp`-arch head configs | `0.1` |
| `--lambda_patch` | Weight of h_patch's gold patch CE loss for `separate_joint_*` head configs | `1.0` |
| `--patch_labeled_batch_size` | Batch size for the gold-patch supervision loader (`separate_joint_*` configs only) | `256` |

**Outputs:** saves best-config PatchConsist head to `{skyline_run}/checkpoint_patchconsist_clamm.pt`. Writes both a fixed-path copy (for scripts like `gate_utilization_table.py` and this script's own `_load_gate_defaults()` auto-loading) **and** a per-run-dir copy of the confusion matrix and summary:
- Confusion matrix PNG: `results/plots/clamm_patchconsist_confusion_matrix.png` (fixed) and `{run_dir}/clamm_patchconsist_confusion_matrix.png`
- Summary pickle: `data/clamm_patchconsist_summary.pkl` (fixed) and `{run_dir}/clamm_patchconsist_summary.pkl` — now also carries `acc_ensembled_test3`, `acc_ensembled_test4`, `calib_cls_test3`, `calib_ensembled_test3` alongside the original keys (`seed`, `labeled_frac`, `best_params`, `test3_accuracy`, `test4_accuracy`, `task`, `cm`, `utilization`)

Per-run dir: `runs/CLaMM/patchconsist_{subsample_balance}_seed{seed}_mseed{model_seed}_ss{subsample_seed}_val{val_pct}[_frac{labeled_frac}]_{timestamp}/`.

---

#### `run_ablation_patchconsist.py` — Component Ablation (Table 3)

Ablates individual PatchConsist components (no gate, confidence-only, Omega-only, dual gate without L_ω, patch-averaging with no SSL, full method, etc.) under one fixed protocol, scoring each configuration on both Test3 and Test4. Previously crashed with default arguments due to a positional-argument bug in its `load_clamm_split(...)` call (`args.balance`, a string, was bound to `load_clamm_split`'s `seed` parameter); this has been fixed as a 1-line drive-by — the script now runs correctly with default args. The `--balance` flag itself is left defined but inert (no longer passed to `load_clamm_split`) rather than removed, to avoid breaking any external caller passing `--balance`.

The classification head (`--head_config`) and patch-sampling strategy (`--patch_selector`) used during training are now pluggable and held fixed across every ablation row (previously hardcoded to a plain `nn.Linear` head with the pre-refactor with-replacement sampling). Point both at the winning `(head_config, patch_selector)` pair from `run_ablation_joint.py` so this table's `full` row reconciles with the headline number reported for the actually-trained model, rather than silently ablating on top of a different, weaker configuration.

```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
    --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.10 \
    --skyline-run runs/CLaMM/seed42_mseed42_ss42/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103 \
    --head_config shared_mlp --patch_selector embedding_norm
```

| Argument | Description | Default |
|---|---|---|
| `--balance` | CLaMM split-file variant name, retained for CLI compatibility but no longer used to select the split file (see bug-fix note above) | `unbalanced` |
| `--seed` | Split seed — must match the seed used in `create_splits.py` | `42` |
| `--model_seed` | Seed for model weight init and training randomness, independent of `--seed` (previously conflated — `--seed` alone drove both split selection and `set_seed()`) | `42` |
| `--subsample_seed` | Seed for gold/unlabelled sub-sampling | `42` |
| `--subsample_balance` | `proportional` or `balanced` gold sub-sampling within train | `proportional` |
| `--skyline-run` | Path to skyline run directory | auto |
| `--checkpoint-name` | Skyline checkpoint filename (hyphenated — differs from `train_patchconsist.py`'s underscored `--checkpoint_name`, a pre-existing inconsistency left as-is). Only required to exist when `--head_config` resolves to a `*_pretrained` arch — `*_mlp` configs train from random init and skip the check. | `checkpoint_best.pt` |
| `--labeled_frac` | Fraction of train split used as labeled gold | `0.10` |
| `--lr` | Learning rate for the head | `1e-4` |
| `--final_epochs` | Training epochs per config | `500` |
| `--lambda_u` | Weight for L_u (FixMatch) | `1.0` |
| `--lambda_omega` | Weight for L_Ω regularizer | `0.1` |
| `--tau` | Confidence gate threshold | `0.90` |
| `--delta` | Omega gate threshold | `0.80` |
| `--s` | Patch sample count for Omega | `64` |
| `--labeled_batch_size` | Labeled loader batch size | `16` |
| `--unlabeled_batch_size` | Unlabeled loader batch size | `64` |
| `--gpu` | GPU index | auto |
| `--head_config` | `shared_pretrained` \| `separate_joint_pretrained` \| `shared_mlp` \| `separate_joint_mlp`, held fixed for every gate/loss ablation row (see `run_ablation_head.py`'s `CONFIGS`) | `shared_pretrained` |
| `--patch_selector` | Patch-sampling strategy held fixed for every row (see `Patch-Selection/patch_selectors.py`); default reproduces this script's original inline sampling byte-identically | `legacy_random_with_replacement` |
| `--mlp_hidden_dim` / `--mlp_dropout` | Hidden size / dropout for `*_mlp` head configs; unused for `*_pretrained` | `128` / `0.1` |
| `--lambda_patch` | Weight of `h_patch`'s gold per-patch CE loss for `separate_joint_*` head configs | `1.0` |
| `--patch_labeled_batch_size` | Batch size for `h_patch`'s gold-patch supervision loader (`separate_joint_*` only) | `256` |
| `--configs` | Subset of ablation config keys to run (default: all 7) | all |

**Outputs:** `<skyline-run>/ablation/patchconsist_ablation.md` (Table 3) and `<skyline-run>/ablation/patchconsist_ablation_summary.pkl` — written under the skyline run directory passed via `--skyline-run` (previously fixed paths at `results/clamm_patchconsist_ablation.md` / `data/clamm_patchconsist_ablation_summary.pkl`, overwritten on every run regardless of which skyline run or head/selector config produced them).

---

#### `run_ablation_head.py` — Classification-Head Ablation

Ablates the classification head's design across two axes: head-sharing (one head for both CLS and patch roles, vs. separate `h_cls`/`h_patch` heads trained jointly) and architecture (pretrained linear probe vs. a small from-scratch MLP). Scores each of the 4 configurations on **both Test3 and Test4** (CLS-only and CLS+patch-ensembled accuracy); calibration (ECE/MCE, reliability diagrams) is computed for Test3 only.

```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_head.py" \
    --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.10 \
    --skyline-run runs/CLaMM/seed42_mseed42_ss42/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103
```

| Argument | Description | Default |
|---|---|---|
| `--seed` | Split seed — must match `create_splits.py` | `42` |
| `--model_seed` | Seed for model weight init and training randomness | `42` |
| `--subsample_seed` | Seed for dividing the train split into labeled and unlabeled subsets | `42` |
| `--val-frac` | Val fraction — must match `create_splits.py` | `0.50` |
| `--skyline-run` | Path to skyline run dir (required) | — |
| `--checkpoint_name` | Skyline checkpoint filename | `checkpoint_best.pt` |
| `--labeled_frac` | Fraction of train used as gold | `0.10` |
| `--subsample_balance` | `proportional` or `balanced` | `proportional` |
| `--lr` | Learning rate | `1e-4` |
| `--final_epochs` | Training epochs per config | `10` |
| `--lambda_u` | Unsupervised loss weight | `1.0` |
| `--labeled_batch_size` | Labeled batch size | `16` |
| `--unlabeled_batch_size` | Unlabeled batch size | `64` |
| `--patch_selector` | Patch selector, held fixed for this ablation | `legacy_random_with_replacement` |
| `--s` / `--tau` / `--delta` / `--lambda_omega` | Gate overrides — auto-loaded from `data/clamm_patchconsist_summary.pkl` if unset | auto |
| `--mlp_hidden_dim` / `--mlp_dropout` | MLP-arch head hyperparameters | `128` / `0.1` |
| `--lambda_patch` | Weight of h_patch's gold patch CE loss for separate_joint configs | `1.0` |
| `--patch_labeled_batch_size` | Batch size for the gold-patch supervision loader | `256` |
| `--calib_bins` | Confidence bins for ECE/MCE and reliability diagrams | `10` |
| `--gpu` | GPU index | auto |
| `--configs` | Subset of head-config keys to run (default: all 4) | all |

**Outputs:** report `results/clamm_patchconsist_head_ablation.md` and summary `data/clamm_patchconsist_head_ablation_summary.pkl` (both fixed paths) — Table 1 (Test3, ranked by CLS-only accuracy, winner bolded) and Table 2 (Test4, same row order). Per-run dir (`runs/CLaMM/head_ablation_{subsample_balance}_seed{seed}_mseed{model_seed}_ss{subsample_seed}_val{val_pct}[_frac{labeled_frac}]_{timestamp}/`) holds `reliability_diagrams.png` and `calibration.csv`.

---

#### `run_ablation_patch_selector.py` — Patch-Selector Ablation

Ablates the patch-sampling strategy used inside the Omega gate, holding classification-head design fixed (`--head_config`, default `shared_pretrained`). Sweeps all 8 selectors in `PATCH_SELECTORS` by default (including `hybrid` and CLaMM's own `legacy_random_with_replacement`). Scores each selector on both Test3 and Test4; calibration is computed for Test3 only.

```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_patch_selector.py" \
    --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.10 \
    --skyline-run runs/CLaMM/seed42_mseed42_ss42/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103
```

Argument set mirrors `run_ablation_head.py` (same seeds, `--labeled_frac`, gate overrides, `--calib_bins`, etc.), with `--head_config` held fixed instead of `--patch_selector`, and `--selectors` (subset of the 8 selector keys, default: all) in place of `--configs`.

**Outputs:** report `results/clamm_patchconsist_patch_selector_ablation.md` and summary `data/clamm_patchconsist_patch_selector_ablation_summary.pkl` (fixed paths), same Table 1 (Test3, ranked)/Table 2 (Test4) design. Per-run dir (`runs/CLaMM/patch_selector_ablation_{subsample_balance}_seed{seed}_mseed{model_seed}_ss{subsample_seed}_val{val_pct}[_frac{labeled_frac}]_{timestamp}/`) holds `reliability_diagrams.png` and `calibration.csv`.

---

#### `run_ablation_joint.py` — Joint Head-Config × Patch-Selector Ablation

Runs the full joint sweep of head configs (4) × patch selectors (6, excluding `hybrid` and `legacy_random_with_replacement` by default — both still reachable via `--selectors`) = 24 combinations by default, rather than ablating one axis at a time. Gate hyperparameters are auto-loaded once and held fixed across all combos. Scores every combo on both Test3 and Test4; calibration is computed for Test3 only.

```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_joint.py" \
    --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.10 \
    --skyline-run runs/CLaMM/seed42_mseed42_ss42/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103
```

Argument set mirrors `run_ablation_head.py`/`run_ablation_patch_selector.py`, with `--head_configs` (subset of the 4 head-config keys, default: all) and `--selectors` (subset of selector keys, default: the 6-selector joint set) in place of a single fixed axis.

**Outputs:** unlike the other two ablation scripts, **everything** lives under one per-run directory (`runs/CLaMM/joint_ablation_{subsample_balance}_seed{seed}_mseed{model_seed}_ss{subsample_seed}_val{val_pct}[_frac{labeled_frac}]_{timestamp}/`) — no fixed-path outputs:
- `clamm_patchconsist_joint_ablation.md` — Table 1 (Test3, ranked, winner bolded), Table 2 (Test4, same order), and a head-config × selector pivot table (Test3 CLS-only accuracy)
- `clamm_patchconsist_joint_ablation_summary.pkl`
- `calibration.csv` (one row per combo)
- `<selector>_<head_config>.png` — one single-panel reliability diagram per combo

---

### 2-Step Joint Best-Configuration Search (recommended)

`run_ablation_joint.py` and `train_patchconsist.py` chain into a 2-step search for the best
overall PatchConsist configuration, sweeping **all** `(head_config, selector)` combinations
jointly (rather than one axis at a time, which `run_ablation_head.py` /
`run_ablation_patch_selector.py` do individually and which can miss the true joint optimum).

**Step 1 — joint head-config × patch-selector sweep** (`run_ablation_joint.py`, all 24 combos
by default, real `--final_epochs`, gates auto-loaded from a prior `train_patchconsist.py` run's
`data/clamm_patchconsist_summary.pkl`):
```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --seed 42 --model_seed 42 --subsample_seed 42 --val-frac 0.50 --labeled_frac 0.10 \
  --skyline-run runs/CLaMM/seed42_mseed42_ss42/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103 \
  --final_epochs 50
```
Cheap dry-run first (optional but recommended before committing real compute): restrict to a
few combos and 1 epoch each to confirm the run completes, the CSV/PNGs land where expected, and
the markdown table renders correctly, before launching the real 24-combo sweep above:
```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.10 \
  --skyline-run runs/CLaMM/seed42_mseed42_ss42/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103 \
  --final_epochs 1 --head_configs shared_pretrained separate_joint_pretrained --selectors random entropy
```
Read the run directory's `clamm_patchconsist_joint_ablation_summary.pkl` (or just the
printed/`.md` sorted table) to find the winning `(head_config, selector)` pair — ranked by
**Test3** CLS-only accuracy; check Test4 too, since a config that wins on the in-domain Test3
split may not hold up on Test4's harder, out-of-domain images:
```bash
python3 -c "
import pickle
d = pickle.load(open('runs/CLaMM/joint_ablation_.../clamm_patchconsist_joint_ablation_summary.pkl', 'rb'))
for k, r in sorted(d['results'].items(), key=lambda kv: -kv[1]['acc_cls_test3']):
    print(f\"{k:55s} test3={r['acc_cls_test3']:.2f} test4={r['acc_cls_test4']:.2f}\")
print('WINNER:', d['winner'])
"
```

**Step 2 — full grid search** (`train_patchconsist.py`, default grid, `--head_config` and
`--patch_selector` set to Step 1's winning pair — substitute your own run's winner in place of
`separate_joint_pretrained`/`entropy` below if it differs):
```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" \
  --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.10 \
  --skyline-run runs/CLaMM/seed42_mseed42_ss42/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103 \
  --head_config separate_joint_pretrained --patch_selector entropy
```

`[Insert real numbers here after running the pipeline once]`

---

#### `run_validation.py` — Omega Score Analysis on Gold Train Split

Validates the Omega patch-global consistency score on gold-labeled training images using a pre-trained head from the skyline run. Plots KDE distributions of Ω_s for correct vs. misclassified images and computes AUROC (predicting errors) for each patch sample size `s`.

```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/run_validation.py" \
    --seed 42 \
    --labeled_frac 0.10 --subsample_seed 42
```

| Argument | Description | Default |
|---|---|---|
| `--seed` | Split seed — used to locate the split file; must match `create_splits.py` | `42` |
| `--labeled_frac` | Fraction used as gold | `0.10` |
| `--subsample_seed` | Seed for dividing the train split into labeled and unlabeled subsets | `42` |
| `--subsample_balance` | `proportional` or `balanced` | `proportional` |
| `--skyline_run` | Path to skyline run dir | auto (latest `clamm_skyline_linear_dino_*`) |
| `--checkpoint_name` | Checkpoint filename | `checkpoint_best.pt` |
| `--s_values` | Patch sample sizes to evaluate | `[8,16,32,64,128,256]` |
| `--gpu` | GPU index | auto |

**Requires:** `data/clamm_patch_embeddings.pkl` — run `train_patchconsist.py` first.

**Outputs:** KDE distribution PNGs at `results/plots/clamm_omega_distribution_s{s}.png`; AUROC-vs-s curve at `results/plots/clamm_auroc_vs_s.png`; summary at `data/clamm_validation_summary.pkl`.

**Conclusion printed:** `"Omega separation observed -- proceed to retrain_and_validate.py"` if any `s` has AUROC > 0.60.

---

#### `retrain_and_validate.py` — Retrain h_patch + h_cls

Retrains two separate linear heads: `h_cls` on CLS tokens and `h_patch` on individual patch tokens. Re-computes Omega distributions and AUROC using the retrained heads. If AUROC remains weak, falls back to computing per-patch entropy statistics.

```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/retrain_and_validate.py" \
    --seed 42 \
    --labeled_frac 0.10 --patch_epochs 15 --cls_epochs 100 \
    --lr 1e-3
```

| Argument | Description | Default |
|---|---|---|
| `--seed` | Split seed — used to locate the split file; must match `create_splits.py` | `42` |
| `--labeled_frac` | Fraction used as gold | `0.10` |
| `--subsample_seed` | Seed for dividing the train split into labeled and unlabeled subsets | `42` |
| `--subsample_balance` | `proportional` or `balanced` | `proportional` |
| `--skyline_run` | Path to skyline run dir | auto |
| `--patch_epochs` | Epochs to train h_patch | `15` |
| `--cls_epochs` | Epochs to train h_cls | `100` |
| `--patch_batch_size` | Batch size for patch head | `256` |
| `--cls_batch_size` | Batch size for CLS head | `32` |
| `--lr` | Learning rate | `1e-3` |
| `--s_values` | Patch sample sizes | `[8,16,32,64,128,256]` |
| `--gpu` | GPU index | auto |

**Outputs:** saves `{skyline_run}/checkpoint_patch.pt` and `{skyline_run}/checkpoint_cls.pt`; plots Omega distributions and AUROC curves to `results/plots/`; saves `data/clamm_validation_summary_retrained.pkl`.

---

#### `plot_test_results.py` — Omega Analysis on Test3 and Test4

Runs the same Omega score + AUROC analysis as `run_validation.py`, but on the two held-out test sets (Test3 and Test4) using the retrained `checkpoint_patch.pt` and `checkpoint_cls.pt` heads.

```bash
python "scripts/CLaMM/Patch-Global Consistency SSL/plot_test_results.py" \
    --seed 42
```

| Argument | Description | Default |
|---|---|---|
| `--seed` | Split seed — used to locate the split file; must match `create_splits.py` | `42` |
| `--skyline_run` | Path to skyline run dir | auto |
| `--checkpoint_patch` | Patch head filename | `checkpoint_patch.pt` |
| `--checkpoint_cls` | CLS head filename | `checkpoint_cls.pt` |
| `--s_values` | Patch sample sizes | `[8,16,32,64,128,256]` |
| `--gpu` | GPU index | auto |

**Requires:** `checkpoint_patch.pt` and `checkpoint_cls.pt` — run `retrain_and_validate.py` first.

**Outputs:** KDE distribution PNGs for Test3 and Test4 separately at `results/plots/clamm_omega_distribution_{test3|test4}_s{s}.png`; AUROC curves at `results/plots/clamm_auroc_vs_s_{test3|test4}.png`.

---

#### `manage_runs.py` — Run Management and Plotting

```bash
# List all CLaMM runs with model, method, gold %, Test3 %, Test4 %
python scripts/CLaMM/Management/manage_runs.py list

# Permanently delete a run and its checkpoints (interactive confirmation)
python scripts/CLaMM/Management/manage_runs.py delete clamm_fixmatch_resnet50_frac0.10_20250621_123456

# Plot Test3 and Test4 sample efficiency curves (accuracy vs. gold fraction per method)
python scripts/CLaMM/Management/manage_runs.py plot
```

`plot` saves two PNGs to `data/`: `clamm_sample_efficiency_test3.png` and `clamm_sample_efficiency_test4.png`.

---

### Runs Directory Structure

All experiments write to `runs/CLaMM/<run_name>/`:

```
runs/CLaMM/<run_name>/
├── checkpoint_best.pt          # Student model with best validation accuracy
├── checkpoint_best_teacher.pt  # Teacher model (Mean Teacher only)
├── metrics.json                # Final metrics: best_val_accuracy, test3_accuracy, test4_accuracy
├── config.json                 # Full hyperparameter config
└── events.out.tfevents.*       # TensorBoard event file
```

Run name patterns:

| Script | Run name pattern |
|---|---|
| `train_skyline.py` | `clamm_skyline_{model}_{frac}_{ts}` |
| `train_semi_sup.py` | `clamm_self_training_frac{frac}_{ts}` |
| `train_fixmatch.py` | `clamm_fixmatch_{model}_frac{frac}_{ts}` |
| `train_flexmatch.py` | `clamm_flexmatch_{model}_frac{frac}_{ts}` |
| `train_freematch.py` | `clamm_freematch_{model}_frac{frac}_{ts}` |
| `train_softmatch.py` | `clamm_softmatch_{model}_frac{frac}_{ts}` |
| `train_meanteacher.py` | `clamm_meanteacher_{model}_frac{frac}_{ts}` |
| `train_weak_sup.py` | `clamm_weak_sup_kmeans_frac{frac}_{ts}` |
| `train_patchconsist.py` | `patchconsist_{subsample_balance}_seed{seed}_mseed{model_seed}_ss{subsample_seed}_val{val_pct}[_frac{frac}]_{ts}` |
| `run_ablation_head.py` | `head_ablation_{subsample_balance}_seed{seed}_mseed{model_seed}_ss{subsample_seed}_val{val_pct}[_frac{frac}]_{ts}` |
| `run_ablation_patch_selector.py` | `patch_selector_ablation_{subsample_balance}_seed{seed}_mseed{model_seed}_ss{subsample_seed}_val{val_pct}[_frac{frac}]_{ts}` |
| `run_ablation_joint.py` | `joint_ablation_{subsample_balance}_seed{seed}_mseed{model_seed}_ss{subsample_seed}_val{val_pct}[_frac{frac}]_{ts}` |

`run_ablation_patchconsist.py` does not create a new timestamped run directory — its two
outputs (`patchconsist_ablation.md`, `patchconsist_ablation_summary.pkl`) are written into an
`ablation/` subdirectory inside whichever `--skyline-run` directory was passed in, so results
from different skyline runs / head configs / patch selectors don't overwrite each other.

---

### Shell Runners

Run these scripts from the **repo root**.

```bash
bash "scripts/CLaMM/Supervised Baselines/clamm-unbalanced-baselines.sh"
bash "scripts/CLaMM/Patch-Global Consistency SSL/clamm-unbalanced-patchconsist.sh"
```

The baseline launcher runs the active Skyline commands and includes commented commands for other methods. The PatchConsist launcher contains commented training and validation commands to enable as needed.

---

### TensorBoard

```bash
tensorboard --logdir runs/CLaMM
```

---

### Embeddings Cache

| File | Created by | Used by |
|---|---|---|
| `data/clamm_embeddings_dinov2.pkl` | `setup_clamm_project.py` | `train_skyline.py` (linear_dino), `train_semi_sup.py`, `train_weak_sup.py` |
| `data/clamm_patch_embeddings.pkl` | `train_patchconsist.py` (first run) | `run_validation.py`, `retrain_and_validate.py`, `plot_test_results.py` |

Both caches are keyed by absolute image path. The patch cache additionally stores `cls_token` (768-d float16) and `patch_tokens` (256 × 768 float16) per image.
