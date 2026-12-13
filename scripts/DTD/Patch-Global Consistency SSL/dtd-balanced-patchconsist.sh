## PATCH-GLOBAL CONSISTENCY

python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.10 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.10_20260824_163447 \
  --final_epochs 50 --gpu 0

python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.20 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.20_20260824_163434 \
  --final_epochs 50 --gpu 1

python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.40 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.40_20260824_163421 \
  --final_epochs 50 --gpu 2

python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.60 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.60_20260824_163406 \
  --final_epochs 50 --gpu 3

python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.75 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.75_20260824_163347 \
  --final_epochs 50 --gpu 4

python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" \
  --split 1 --labeled_frac 0.90 --balance balanced \
  --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_seed42_ss42_frac0.90_20260824_163325 \
  --final_epochs 50 --gpu 5
