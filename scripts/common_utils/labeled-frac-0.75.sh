## STEP 1 : FIND BEST CHOICE OF PATCH SELECTION AND HEAD CONFIGURATION

# python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
#   --split 1 --labeled_frac 0.75 --balance balanced \
#   --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.75_20260824_163347 \
#   --final_epochs 50 --gpu 4

# python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_joint.py" \
#     --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.75 \
#     --skyline-run runs/CLaMM/seed42_mseed42_ss42/skyline_linear_dino_seed42_mseed42_ss42_frac0.75_20260824_171107 \
#     --final_epochs 50 --gpu 4

# python "scripts/GBM-9/Patch-Global Consistency SSL/run_ablation_joint.py" \
#   --labeled_frac 0.75 --balance balanced \
#   --skyline-run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.75_ep400_bs64_lr0.0001_20260825_130336 \
#   --final_epochs 50 --gpu 4

## STEP 2 : RUN ON BEST PATCH SELECTOR AND HEAD CONFIGURATION

# python "scripts/DTD/Patch-Global Consistency SSL/train_patchconsist.py" \
#   --split 1 --labeled_frac 0.75 --balance balanced \
#   --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.75_20260824_163347 \
#   --head_config separate_joint_pretrained --patch_selector embedding_norm --final_epochs 100 --gpu 4

# python "scripts/CLaMM/Patch-Global Consistency SSL/train_patchconsist.py" \
#   --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.75 \
#   --skyline-run runs/CLaMM/seed42_mseed42_ss42/skyline_linear_dino_seed42_mseed42_ss42_frac0.75_20260824_171107 \
#   --head_config shared_mlp --patch_selector entropy --final_epochs 50 --gpu 4

# python "scripts/GBM-9/Patch-Global Consistency SSL/train_patchconsist.py" \
#   --labeled_frac 0.75 --balance balanced \
#   --skyline-run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.75_ep400_bs64_lr0.0001_20260825_130336 \
#   --head_config shared_pretrained --patch_selector cls_attention --final_epochs 50 --gpu 4

## STEP 4 : ABLATION ON PATCHCONSIST COMPONENTS

python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
  --split 1 --labeled_frac 0.75 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.75_20260824_163347 \
  --head_config separate_joint_pretrained --patch_selector embedding_norm --final_epochs 100 --gpu 4

python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
    --seed 42 --model_seed 42 --subsample_seed 42 --labeled_frac 0.75 \
    --skyline-run runs/CLaMM/skyline_linear_dino_seed42_mseed42_ss42_frac0.75_20260824_171107 \
    --head_config shared_mlp --patch_selector entropy --final_epochs 50 --gpu 4

python "scripts/GBM-9/Patch-Global Consistency SSL/run_ablation_patchconsist.py" \
  --labeled_frac 0.75 --balance balanced \
  --skyline-run runs/GBM-9/skyline_linear_dino_balanced_mseed42_sseed42_frac0.75_ep400_bs64_lr0.0001_20260825_130336 \
  --head_config shared_pretrained --patch_selector cls_attention --final_epochs 50 --gpu 4