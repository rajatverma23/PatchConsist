## STEP 1 : FIND BEST CHOICE OF PATCH SELECTION AND HEAD CONFIGURATION

# python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
#   --split 1 --labeled_frac 0.10 --balance balanced \
#   --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260824_163447 \
#   --final_epochs 50 --gpu 0

# python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_joint.py" \
#     --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.10 \
#     --skyline-run runs/CLaMM/seed42_mseed42_ss42/skyline_linear_dino_seed42_mseed42_ss42_frac0.10_20260824_171204 \
#     --final_epochs 50 --gpu 0

# python "scripts/GBM-9/Patch-Global Consistency SSL/run_ablation_joint.py" \
#   --labeled_frac 0.10 --balance balanced \
#   --skyline-run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.10_ep400_bs64_lr0.0001_20260825_130517 \
#   --final_epochs 100 --gpu 0

## STEP 2 : RUN ON BEST PATCH SELECTOR AND HEAD CONFIGURATION

# python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" \
#   --split 1 --labeled_frac 0.10 --balance balanced \
#   --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260824_163447 \
#   --head_config separate_joint_pretrained --patch_selector embedding_norm --final_epochs 50 --gpu 0

# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" \
#   --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.10 \
#   --skyline-run runs/CLaMM/seed42_mseed42_ss42/skyline_linear_dino_seed42_mseed42_ss42_frac0.10_20260824_171204 \
#   --head_config shared_mlp --patch_selector embedding_norm --final_epochs 50 --gpu 0

# python "scripts/GBM-9/Patch-Global Consistency SSL/train_patchconsist.py" \
#   --labeled_frac 0.10 --balance balanced \
#   --skyline-run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.10_ep400_bs64_lr0.0001_20260825_130517 \
#   --head_config shared_mlp --patch_selector random --final_epochs 50 --gpu 0

## STEP 3 : MISCLASSIFCATION-BASED PATCH SELECTION

# python "scripts/DTD/Patch-Global Consistency SSL/run_validation.py" \
#   --gpu 0 --split 1 --labeled_frac 0.10 --subsample_seed 42 --balance balanced \
#   --skyline_run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260824_163447

# python "scripts/CLaMM/Patch-Global Consistency SSL/run_validation.py" \
#   --gpu 0 \
#   --skyline_run runs/CLaMM/skyline_linear_dino_seed42_mseed42_ss42_frac0.10_20260824_171204

# python "scripts/GBM-9/Patch-Global Consistency SSL/run_validation.py" \
#   --skyline_run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.10_ep400_bs64_lr0.0001_20260825_130517

## STEP 4 : ABLATION ON PATCHCONSIST COMPONENTS

python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260824_163447 \
  --head_config separate_joint_pretrained --patch_selector embedding_norm --final_epochs 50 --gpu 0

python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
  --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.10 \
  --skyline-run runs/CLaMM/seed42_mseed42_ss42/skyline_linear_dino_seed42_mseed42_ss42_frac0.10_20260824_171204 \
  --head_config shared_mlp --patch_selector embedding_norm --final_epochs 50 --gpu 0

python "scripts/GBM-9/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
  --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.10_ep400_bs64_lr0.0001_20260825_130517 \
  --head_config shared_mlp --patch_selector random --final_epochs 50 --gpu 0