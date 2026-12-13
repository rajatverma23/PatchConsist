#!/bin/bash
set -e

run_sweep() {
    # local tag="$1"
    local seed="42"

    ## SUPERVISED TECHNIQUES

    # LINEAR DINO
    python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model linear_dino --epochs 500 --batch_size 64 --subsample_frac 1.0 --balance balanced --model_seed "$seed" --sample_seed "$seed"
    python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model linear_dino --epochs 450 --batch_size 64 --subsample_frac 0.9 --balance balanced --model_seed "$seed" --sample_seed "$seed" 
    python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model linear_dino --epochs 400 --batch_size 64 --subsample_frac 0.75 --balance balanced --model_seed "$seed" --sample_seed "$seed" 
    python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model linear_dino --epochs 350 --batch_size 64 --subsample_frac 0.60 --balance balanced --model_seed "$seed" --sample_seed "$seed" 
    python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model linear_dino --epochs 300 --batch_size 64 --subsample_frac 0.40 --balance balanced --model_seed "$seed" --sample_seed "$seed" 
    python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model linear_dino --epochs 400 --batch_size 64 --subsample_frac 0.20 --balance balanced --model_seed "$seed" --sample_seed "$seed" 
    python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model linear_dino --epochs 400 --batch_size 64 --subsample_frac 0.10 --balance balanced --model_seed "$seed" --sample_seed "$seed" 

    # RESNET 50
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model resnet50 --subsample_frac 1.0 --epochs 40 --batch_size 32 --lr 1e-4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model resnet50 --subsample_frac 0.9 --epochs 40 --batch_size 32 --lr 1e-4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model resnet50 --subsample_frac 0.75 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model resnet50 --subsample_frac 0.6 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model resnet50 --subsample_frac 0.4 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model resnet50 --subsample_frac 0.2 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model resnet50 --subsample_frac 0.1 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"

    # # DinoV2
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model dinov2 --subsample_frac 1.0 --epochs 20 --batch_size 16 --lr 1e-5 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model dinov2 --subsample_frac 0.9 --epochs 50 --batch_size 16 --lr 1e-5 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model dinov2 --subsample_frac 0.75 --epochs 150 --batch_size 16 --lr 1e-5 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model dinov2 --subsample_frac 0.6 --epochs 50 --batch_size 16 --lr 1e-5 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model dinov2 --subsample_frac 0.4 --epochs 20 --batch_size 16 --lr 1e-5 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model dinov2 --subsample_frac 0.2 --epochs 50 --batch_size 16 --lr 1e-5 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python "scripts/GBM-9/Supervised Baselines/train_skyline.py" --model dinov2 --subsample_frac 0.1 --epochs 50 --batch_size 16 --lr 1e-5 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"

    # ## SELF SUPERVISED TECHNIQUES

    # # Self Training
    # python scripts/GBM-9/Semi-Supervised/train_semi_sup.py --gold_fraction 0.10 --threshold 0.85 --epochs 100 --batch_size 64 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_semi_sup.py --gold_fraction 0.20 --threshold 0.85 --epochs 200 --batch_size 64 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_semi_sup.py --gold_fraction 0.40 --threshold 0.85 --epochs 200 --batch_size 64 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_semi_sup.py --gold_fraction 0.60 --threshold 0.85 --epochs 200 --batch_size 64 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_semi_sup.py --gold_fraction 0.75 --threshold 0.85 --epochs 300 --batch_size 64 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_semi_sup.py --gold_fraction 0.90 --threshold 0.85 --epochs 400 --batch_size 64 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"

    # # Fix Match
    # python scripts/GBM-9/Semi-Supervised/train_fixmatch.py --model resnet50 --gold_fraction 0.10 --threshold 0.95 --epochs 50 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_fixmatch.py --model resnet50 --gold_fraction 0.20 --threshold 0.95 --epochs 50 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_fixmatch.py --model resnet50 --gold_fraction 0.40 --threshold 0.95 --epochs 50 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_fixmatch.py --model resnet50 --gold_fraction 0.60 --threshold 0.95 --epochs 100 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_fixmatch.py --model resnet50 --gold_fraction 0.75 --threshold 0.95 --epochs 100 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_fixmatch.py --model resnet50 --gold_fraction 0.90 --threshold 0.95 --epochs 500 --batch_size 4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"

    # # Flex Match
    # python scripts/GBM-9/Semi-Supervised/train_flexmatch.py --model resnet50 --gold_fraction 0.10 --threshold 0.95 --epochs 50 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_flexmatch.py --model resnet50 --gold_fraction 0.20 --threshold 0.95 --epochs 50 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_flexmatch.py --model resnet50 --gold_fraction 0.40 --threshold 0.95 --epochs 100 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_flexmatch.py --model resnet50 --gold_fraction 0.60 --threshold 0.95 --epochs 100 --batch_size 8 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_flexmatch.py --model resnet50 --gold_fraction 0.75 --threshold 0.95 --epochs 300 --batch_size 8 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_flexmatch.py --model resnet50 --gold_fraction 0.90 --threshold 0.95 --epochs 600 --batch_size 4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"

    # # Mean Teacher
    # python scripts/GBM-9/Semi-Supervised/train_meanteacher.py --model resnet50 --gold_fraction 0.10 --consistency_on_labeled --epochs 100 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_meanteacher.py --model resnet50 --gold_fraction 0.20 --consistency_on_labeled --epochs 200 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_meanteacher.py --model resnet50 --gold_fraction 0.40 --consistency_on_labeled --epochs 300 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_meanteacher.py --model resnet50 --gold_fraction 0.60 --consistency_on_labeled --epochs 500 --batch_size 8 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_meanteacher.py --model resnet50 --gold_fraction 0.75 --consistency_on_labeled --epochs 500 --batch_size 8 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_meanteacher.py --model resnet50 --gold_fraction 0.90 --consistency_on_labeled --epochs 800 --batch_size 4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"

    # # Free Match
    # python scripts/GBM-9/Semi-Supervised/train_freematch.py --model resnet50 --gold_fraction 0.10 --threshold 0.95 --epochs 100 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_freematch.py --model resnet50 --gold_fraction 0.20 --threshold 0.95 --epochs 200 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_freematch.py --model resnet50 --gold_fraction 0.40 --threshold 0.95 --epochs 200 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_freematch.py --model resnet50 --gold_fraction 0.60 --threshold 0.95 --epochs 400 --batch_size 8 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_freematch.py --model resnet50 --gold_fraction 0.75 --threshold 0.95 --epochs 500 --batch_size 8 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_freematch.py --model resnet50 --gold_fraction 0.90 --threshold 0.95 --epochs 600 --batch_size 4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"

    # # Soft Match
    # python scripts/GBM-9/Semi-Supervised/train_softmatch.py --model resnet50 --gold_fraction 0.10 --epochs 100 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_softmatch.py --model resnet50 --gold_fraction 0.20 --epochs 100 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_softmatch.py --model resnet50 --gold_fraction 0.40 --epochs 400 --batch_size 16 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_softmatch.py --model resnet50 --gold_fraction 0.60 --epochs 400 --batch_size 8 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_softmatch.py --model resnet50 --gold_fraction 0.75 --epochs 400 --batch_size 8 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
    # python scripts/GBM-9/Semi-Supervised/train_softmatch.py --model resnet50 --gold_fraction 0.90 --epochs 600 --batch_size 4 --balance balanced --model_seed "$seed" --sample_seed "$seed" --run_tag "$tag"
}

## SPLIT 1: 
seed=42
python scripts/GBM-9/create_splits.py --balance balanced --train-ratio 0.1 --val-ratio 0.1 --min-threshold 20 --seed "$seed"
run_sweep "split_1_1_8_seed${seed}" "$seed"

## SPLIT 2: train:val:test = 8:1:1
# for seed in 42 123 321; do
#     python scripts/GBM-9/create_splits.py --balance balanced --train-ratio 0.8 --val-ratio 0.1 --min-threshold 20 --seed "$seed"
#     run_sweep "split_8_1_1_seed${seed}" "$seed"
# done
