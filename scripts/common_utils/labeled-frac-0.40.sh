## STEP 1 : FIND BEST CHOICE OF PATCH SELECTION AND HEAD CONFIGURATION

# python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
#   --split 1 --labeled_frac 0.40 --balance balanced \
#   --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.40_20260824_163421 \
#   --final_epochs 50 --gpu 6

# python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_joint.py" \
#     --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.40 \
#     --skyline-run runs/CLaMM/seed42_mseed42_ss42/skyline_linear_dino_seed42_mseed42_ss42_frac0.40_20260824_171139 \
#     --final_epochs 50 --gpu 6

# python "scripts/GBM-9/Patch-Global Consistency SSL/run_ablation_joint.py" \
#   --labeled_frac 0.40 --balance balanced \
#   --skyline-run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.40_ep300_bs64_lr0.0001_20260825_130431 \
#   --final_epochs 50 --gpu 6

## STEP 2 : RUN ON BEST PATCH SELECTOR AND HEAD CONFIGURATION

# python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" \
#   --split 1 --labeled_frac 0.40 --balance balanced \
#   --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.40_20260824_163421 \
#   --head_config separate_joint_pretrained --patch_selector entropy --final_epochs 50 --gpu 6

# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" \
#   --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.40 \
#   --skyline-run runs/CLaMM/seed42_mseed42_ss42/skyline_linear_dino_seed42_mseed42_ss42_frac0.40_20260824_171139 \
#   --head_config separate_joint_mlp --patch_selector pixel_density --final_epochs 50 --gpu 6

# python "scripts/GBM-9/Patch-Global Consistency SSL/train_patchconsist.py" \
#   --labeled_frac 0.40 --balance balanced \
#   --skyline-run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.40_ep300_bs64_lr0.0001_20260825_130431 \
#   --head_config shared_pretrained --patch_selector pixel_density --final_epochs 50 --gpu 6

## STEP 4 : ABLATION ON PATCHCONSIST COMPONENTS

python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
  --split 1 --labeled_frac 0.40 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.40_20260824_163421 \
  --head_config separate_joint_pretrained --patch_selector entropy --final_epochs 50 --gpu 6

python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
    --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.40 \
    --skyline-run runs/CLaMM/skyline_linear_dino_seed42_mseed42_ss42_frac0.40_20260824_171139 \
    --head_config separate_joint_mlp --patch_selector pixel_density --final_epochs 50 --gpu 6

python "scripts/GBM-9/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
  --labeled_frac 0.40 --balance balanced \
  --skyline-run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.40_ep300_bs64_lr0.0001_20260825_130431 \
  --head_config shared_pretrained --patch_selector pixel_density --final_epochs 50 --gpu 6