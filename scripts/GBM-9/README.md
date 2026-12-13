# GBM-9 manuscript-dating experiments

These scripts run directly from the repository root and use a standalone JSON
manifest plus image files. They do not import Django or query the platform
database.

## Data

The local manifest at `dataset/GBM-9/gbm9_manifest.json` records the nine classes,
relative image paths, `true_century`, train/validation/test splits, and gold
labels. It does not contain manuscript titles or image binaries.

Place the image tree so that paths such as
`manuscripts/manuscript_1/pages/1.png` resolve under its root. Set
`GBM9_IMAGE_ROOT` to that root if it is not the repository's `media/` directory
(the loader also recognizes `data/media/` when `media/` is absent):

```bash
export GBM9_MANIFEST="$PWD/dataset/GBM-9/gbm9_manifest.json"
export GBM9_IMAGE_ROOT="/path/to/media"
```

For example, if the files are under `data/media/manuscripts/`, set
`GBM9_IMAGE_ROOT="$PWD/data/media"`. No image files are copied or modified by
the experiment scripts.

The loader defaults to `data/gbm9_manifest.json` when `GBM9_MANIFEST` is unset. The century-named image directories in this checkout need a manifest with matching paths or a separate image root with the `manuscripts/` layout expected by the local manifest.
To create a new split, `create_splits.py` updates the manifest (not the
database), and writes an audit log under `logs-results/`:

```bash
python scripts/GBM-9/create_splits.py \
  --train-ratio 0.10 --val-ratio 0.10 --seed 42
```

Keep a copy of the manifest first if you need to preserve the existing split.
The script also accepts `--manifest` and `--image-root`.

## Environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The [experiment requirements](../../requirements.txt) include the dependencies for training, feature extraction, and plotting.

## Prepare features

Image-model baselines read original images directly. Linear-probe, self-training,
and weak-supervision experiments use the ResNet50 and/or DINOv2 feature caches:

```bash
python scripts/GBM-9/prepare_embeddings.py
```

This writes `data/embeddings.pkl` and `data/embeddings_dinov2.pkl`. ResNet50
uses the original Keras ImageNet preprocessing; DINOv2 uses the same
`dinov2_vitb14` model and transforms as the existing pipeline. Missing images,
invalid caches, or extraction errors are reported rather than silently skipped.
The DINOv2 model weights are downloaded on first use.

## Run experiments

Examples:

```bash
# Fully supervised linear probe
python "scripts/GBM-9/Supervised Baselines/train_skyline.py" \
  --model linear_dino --epochs 15 --batch_size 64 --subsample_frac 1.0

# Semi-supervised FixMatch
python scripts/GBM-9/Semi-Supervised/train_fixmatch.py \
  --model resnet50 --gold_fraction 0.10 --threshold 0.95 --epochs 10

# Patch-global consistency
python "scripts/GBM-9/Patch-Global Consistency SSL/train_patchconsist.py" \
  --labeled_frac 0.10 --model_seed 42 --sample_seed 42

# Validate gold train annotations using the manifest
python "scripts/GBM-9/Patch-Global Consistency SSL/run_validation.py" --help
```

See each script's `--help` output for model and experiment-specific options.
Outputs are written under `runs/`, `results/`, and `logs-results/`.

## Workflow Overview

Run commands from the repository root. Preparation scripts live directly under `scripts/GBM-9/`.

| Stage | Scripts |
|---|---|
| Split and feature preparation | [`create_splits.py`](create_splits.py), [`visualize_splits.py`](visualize_splits.py), [`prepare_embeddings.py`](prepare_embeddings.py) |
| Manifest inspection | [`inspect_metadata.py`](inspect_metadata.py) |
| [Supervised Baselines](Supervised%20Baselines/) | [`train_skyline.py`](Supervised%20Baselines/train_skyline.py), [`gbm-9-balanced.sh`](Supervised%20Baselines/gbm-9-balanced.sh) |
| [Semi-Supervised](Semi-Supervised/) | [`train_semi_sup.py`](Semi-Supervised/train_semi_sup.py), [`train_fixmatch.py`](Semi-Supervised/train_fixmatch.py), [`train_flexmatch.py`](Semi-Supervised/train_flexmatch.py), [`train_freematch.py`](Semi-Supervised/train_freematch.py), [`train_softmatch.py`](Semi-Supervised/train_softmatch.py), [`train_meanteacher.py`](Semi-Supervised/train_meanteacher.py) |
| [Weak Supervision](Weak%20Supervision/) | [`train_weak_sup.py`](Weak%20Supervision/train_weak_sup.py), [`run_ablation_study.py`](Weak%20Supervision/run_ablation_study.py), [`check_proba.py`](Weak%20Supervision/check_proba.py) |
| [Patch-Global Consistency SSL](Patch-Global%20Consistency%20SSL/) training | [`train_patchconsist.py`](Patch-Global%20Consistency%20SSL/train_patchconsist.py) |
| PatchConsist ablations | [`run_ablation_patchconsist.py`](Patch-Global%20Consistency%20SSL/run_ablation_patchconsist.py), [`run_ablation_head.py`](Patch-Global%20Consistency%20SSL/run_ablation_head.py), [`run_ablation_patch_selector.py`](Patch-Global%20Consistency%20SSL/run_ablation_patch_selector.py), [`run_ablation_joint.py`](Patch-Global%20Consistency%20SSL/run_ablation_joint.py) |
| PatchConsist validation and plots | [`run_validation.py`](Patch-Global%20Consistency%20SSL/run_validation.py), [`retrain_and_validate.py`](Patch-Global%20Consistency%20SSL/retrain_and_validate.py), [`retrain_and_validate_test.py`](Patch-Global%20Consistency%20SSL/retrain_and_validate_test.py), [`plot_test_results.py`](Patch-Global%20Consistency%20SSL/plot_test_results.py) |
| [Management](Management/) | [`manage_runs.py`](Management/manage_runs.py) |

The experiment scripts share the [manifest loader](dataset.py). PatchConsist also uses the [patch selectors](patch-selection/patch_selectors.py) and [calibration helpers](reliability-diagrams/calibration_utils.py).

## Shell Runner

```bash
bash "scripts/GBM-9/Supervised Baselines/gbm-9-balanced.sh"
```

The launcher updates the configured manifest with its balanced split, then runs the Linear DINOv2 Skyline sweep. Its active split uses seed `42`, 10% each for train and validation, and test-only assignment for centuries with fewer than 20 images. See [Data](#data) for the manifest and image-root settings.
