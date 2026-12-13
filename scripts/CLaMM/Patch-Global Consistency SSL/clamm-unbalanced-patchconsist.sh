## CLaMM UNBALANCED PIPELINE
## Run from repo root: bash "scripts/CLaMM/Patch-Global Consistency SSL/clamm-unbalanced-patchconsist.sh"

# Step 1: Create train/val/test splits (stratified per class)
# python scripts/CLaMM/create_splits.py --seed 42 --val-frac 0.50

# Step 2: (One-time) Cache DINOv2 embeddings for all images
# python scripts/CLaMM/setup_clamm_project.py

## PATCH-GLOBAL CONSISTENCY

# PatchConsist
# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" --seed 42 --model_seed 42 --labeled_frac 0.10 --final_epochs 500 --grid_epochs 50 --labeled_batch_size 16 --subsample_seed 123 --skyline-run runs/CLaMM/clamm_skyline_linear_dino_unbalanced_frac0.10_20260621_175103
# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" --seed 42 --model_seed 42 --labeled_frac 0.20 --final_epochs 500 --grid_epochs 50 --labeled_batch_size 16 --subsample_seed 123 --skyline-run runs/CLaMM/clamm_skyline_linear_dino_unbalanced_frac0.20_20260621_175051
# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" --seed 42 --model_seed 42 --labeled_frac 0.40 --final_epochs 500 --grid_epochs 50 --labeled_batch_size 16 --subsample_seed 123 --skyline-run runs/CLaMM/clamm_skyline_linear_dino_unbalanced_frac0.40_20260621_175038
# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" --seed 42 --model_seed 42 --labeled_frac 0.60 --final_epochs 500 --grid_epochs 50 --labeled_batch_size 16 --subsample_seed 123 --skyline-run runs/CLaMM/clamm_skyline_linear_dino_unbalanced_frac0.60_20260621_175023
# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" --seed 42 --model_seed 42 --labeled_frac 0.75 --final_epochs 500 --grid_epochs 50 --labeled_batch_size 16 --subsample_seed 123 --skyline-run runs/CLaMM/clamm_skyline_linear_dino_unbalanced_frac0.75_20260621_175006
# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" --seed 42 --model_seed 42 --labeled_frac 0.90 --final_epochs 500 --grid_epochs 50 --labeled_batch_size 16 --unlabeled_batch_size 128 --lr 1e-7 --subsample_seed 123 --skyline-run runs/CLaMM/skyline_linear_dino_frac0.90_20260618_200557

# Grid search + final training (requires setup_clamm_project.py first)
# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" --seed 42 --model_seed 42 --labeled_frac 0.10 --grid_epochs 3 --final_epochs 10 --subsample_seed 123

# Validate omega separation on gold train split
# python "scripts/CLaMM/Patch-Global Consistency SSL/run_validation.py" --seed 42 --labeled_frac 0.10 --subsample_seed 123

# Retrain h_patch + h_cls and re-validate
# python "scripts/CLaMM/Patch-Global Consistency SSL/retrain_and_validate.py" --seed 42 --labeled_frac 0.10 --subsample_seed 123

# Plot test split omega + AUROC results
# python "scripts/CLaMM/Patch-Global Consistency SSL/plot_test_results.py" --seed 42

## MANAGEMENT

# List all CLaMM runs
# python scripts/CLaMM/Management/manage_runs.py list

# Plot sample efficiency curve
# python scripts/CLaMM/Management/manage_runs.py plot

# TensorBoard
# tensorboard --logdir runs/CLaMM --samples_per_plugin images=50
