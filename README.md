# PatchConsist
Proposed PatchConsist, a semi-supervised pipeline with a dual pseudo-label gate (confidence plus patch-global KL consistency Ω) and a patch-level consistency regularizer.

# Manuscript-Dating Experiments

This repository contains research scripts for three image datasets: **GBM-9**,
**CLaMM**, and **DTD**. Run commands from the repository root. Dataset images
and experiment outputs are kept outside the Python package requirements.

## Set up the Python environment

Use Python **3.10–3.12**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The root `requirements.txt` includes
[`scripts/wacv/requirements-experiments.txt`](scripts/wacv/requirements-experiments.txt).
It installs the experiment dependencies without Django. W&B is optional; install
it separately if you use the `--wandb` options.

## Set up the datasets

Keep datasets under `data/`. The large image files are not installed by pip.

| Dataset | Source | Local directory |
|---|---|---|
| GBM-9 | [Hugging Face](https://huggingface.co/datasets/rajatverma23/GBM-9) | `data/GBM-9/` |
| CLaMM | [Zenodo record 5527690](https://zenodo.org/records/5527690) | `data/CLaMM/` |
| DTD | See the [DTD dataset guide](scripts/DTD/README.md) | `data/DTD/` |

### GBM-9

The public Hugging Face release contains 2,683 images in nine
century-named folders (about 2.15 GB). Install the Hugging Face CLI and download
the dataset from the repository root:

```bash
python -m pip install --upgrade huggingface_hub
hf download rajatverma23/GBM-9 \
  --repo-type dataset \
  --local-dir data/GBM-9
```

This is an `imagefolder` release; it does not include predefined
train/validation/test splits or gold annotations. The GBM-9 experiment scripts
also require a compatible JSON manifest and image-root layout. Downloading the
Hugging Face files alone does not create that manifest; see the
[GBM-9 experiment guide](scripts/GBM-9/README.md) before running its
training scripts. The dataset card says redistribution rights have not been
verified, so check the source terms before publishing the images.

### CLaMM

The CLaMM archive is approximately 12.1 GB. Download and extract it under
`data/CLaMM/`:

```bash
mkdir -p data/CLaMM
wget -O data/CLaMM/ICDAR2017_CLaMM_outputs.zip \
  https://zenodo.org/records/5527690/files/ICDAR2017_CLaMM_outputs.zip
unzip data/CLaMM/ICDAR2017_CLaMM_outputs.zip -d data/CLaMM/
```

Confirm the extracted training, Task 3, and Task 4 directories match the
[CLaMM guide](scripts/CLaMM/README.md).

### DTD

Obtain the DTD archive separately and extract it under `data/DTD/`. The
experiments expect class folders under `data/DTD/images/` plus the split and
label metadata described in the [DTD guide](scripts/DTD/README.md). DTD is
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Start an experiment

Use a script's `--help` to see its options. For example:

```bash
python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --help
python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --help
python "scripts/DTD/Supervised Baselines/train_skyline.py" --help
```

The dataset-specific guides document split preparation, feature extraction,
training, validation, and ablations. Experiment outputs are written to
`runs/`, `results/`, `logs/`, and `logs-results/`.
