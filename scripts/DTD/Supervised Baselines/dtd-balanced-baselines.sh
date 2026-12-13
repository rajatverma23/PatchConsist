#!/bin/bash

LOGDIR="logs/dtd-balanced/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"
SUMMARY="$LOGDIR/run_summary.log"
FAILURES=0

log_run() {
    local tag="$1"; shift
    local logfile="$LOGDIR/${tag}.log"
    printf "[%s] START %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$tag" | tee -a "$SUMMARY"
    if "$@" >"$logfile" 2>&1; then
        printf "[%s] OK    %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$tag" | tee -a "$SUMMARY"
    else
        printf "[%s] FAIL  %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$tag" | tee -a "$SUMMARY"
        FAILURES=$((FAILURES + 1))
    fi
}

printf "Sweep started at %s\nLogs: %s\n\n" "$(date)" "$LOGDIR" | tee -a "$SUMMARY"

# for SPLIT in $(seq 1 10); do
for SPLIT in $(seq 1 1); do
  S=$(printf "%02d" "$SPLIT")

  ## SUPERVISED TECHNIQUES

  # LINEAR DINO
  log_run "skyline_linear_dino_split${S}_frac1.00" \
    python "scripts/DTD/Supervised Baselines/train_skyline.py" --model linear_dino --split $SPLIT --epochs 500 --batch_size 64 --subsample_frac 1.0  --subsample_seed 42 --balance balanced
  log_run "skyline_linear_dino_split${S}_frac0.90" \
    python "scripts/DTD/Supervised Baselines/train_skyline.py" --model linear_dino --split $SPLIT --epochs 450 --batch_size 64 --subsample_frac 0.9  --subsample_seed 42 --balance balanced
  log_run "skyline_linear_dino_split${S}_frac0.75" \
    python "scripts/DTD/Supervised Baselines/train_skyline.py" --model linear_dino --split $SPLIT --epochs 400 --batch_size 64 --subsample_frac 0.75 --subsample_seed 42 --balance balanced
  log_run "skyline_linear_dino_split${S}_frac0.60" \
    python "scripts/DTD/Supervised Baselines/train_skyline.py" --model linear_dino --split $SPLIT --epochs 350 --batch_size 64 --subsample_frac 0.60 --subsample_seed 42 --balance balanced
  log_run "skyline_linear_dino_split${S}_frac0.40" \
    python "scripts/DTD/Supervised Baselines/train_skyline.py" --model linear_dino --split $SPLIT --epochs 300 --batch_size 64 --subsample_frac 0.40 --subsample_seed 42 --balance balanced
  log_run "skyline_linear_dino_split${S}_frac0.20" \
    python "scripts/DTD/Supervised Baselines/train_skyline.py" --model linear_dino --split $SPLIT --epochs 400 --batch_size 64 --subsample_frac 0.20 --subsample_seed 42 --balance balanced
  log_run "skyline_linear_dino_split${S}_frac0.10" \
    python "scripts/DTD/Supervised Baselines/train_skyline.py" --model linear_dino --split $SPLIT --epochs 400 --batch_size 64 --subsample_frac 0.10 --subsample_seed 42 --balance balanced

  # # RESNET-50
  # log_run "skyline_resnet50_split${S}_frac1.00" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model resnet50 --split $SPLIT --subsample_frac 1.0  --subsample_seed 42 --epochs 40 --batch_size 32 --lr 1e-4 --balance balanced
  # log_run "skyline_resnet50_split${S}_frac0.90" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model resnet50 --split $SPLIT --subsample_frac 0.9  --subsample_seed 42 --epochs 40 --batch_size 32 --lr 1e-4 --balance balanced
  # log_run "skyline_resnet50_split${S}_frac0.75" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model resnet50 --split $SPLIT --subsample_frac 0.75 --subsample_seed 42 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced
  # log_run "skyline_resnet50_split${S}_frac0.60" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model resnet50 --split $SPLIT --subsample_frac 0.6  --subsample_seed 42 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced
  # log_run "skyline_resnet50_split${S}_frac0.40" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model resnet50 --split $SPLIT --subsample_frac 0.4  --subsample_seed 42 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced
  # log_run "skyline_resnet50_split${S}_frac0.20" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model resnet50 --split $SPLIT --subsample_frac 0.2  --subsample_seed 42 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced
  # log_run "skyline_resnet50_split${S}_frac0.10" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model resnet50 --split $SPLIT --subsample_frac 0.1  --subsample_seed 42 --epochs 20 --batch_size 32 --lr 1e-4 --balance balanced

  # # DINOV2 (end-to-end fine-tune)
  # log_run "skyline_dinov2_split${S}_frac1.00" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model dinov2 --split $SPLIT --subsample_frac 1.0  --subsample_seed 42 --epochs 20  --batch_size 16 --lr 1e-5 --balance balanced
  # log_run "skyline_dinov2_split${S}_frac0.90" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model dinov2 --split $SPLIT --subsample_frac 0.9  --subsample_seed 42 --epochs 50  --batch_size 16 --lr 1e-5 --balance balanced
  # log_run "skyline_dinov2_split${S}_frac0.75" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model dinov2 --split $SPLIT --subsample_frac 0.75 --subsample_seed 42 --epochs 150 --batch_size 16 --lr 1e-5 --balance balanced
  # log_run "skyline_dinov2_split${S}_frac0.60" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model dinov2 --split $SPLIT --subsample_frac 0.6  --subsample_seed 42 --epochs 50  --batch_size 16 --lr 1e-5 --balance balanced
  # log_run "skyline_dinov2_split${S}_frac0.40" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model dinov2 --split $SPLIT --subsample_frac 0.4  --subsample_seed 42 --epochs 20  --batch_size 16 --lr 1e-5 --balance balanced
  # log_run "skyline_dinov2_split${S}_frac0.20" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model dinov2 --split $SPLIT --subsample_frac 0.2  --subsample_seed 42 --epochs 50  --batch_size 16 --lr 1e-5 --balance balanced
  # log_run "skyline_dinov2_split${S}_frac0.10" \
  #   python "scripts/DTD/Supervised Baselines/train_skyline.py" --model dinov2 --split $SPLIT --subsample_frac 0.1  --subsample_seed 42 --epochs 50  --batch_size 16 --lr 1e-5 --balance balanced

  # ## SEMI-SUPERVISED TECHNIQUES

  # # Self Training (embedding-based, DINOv2)
  # log_run "semisup_split${S}_gold0.10" \
  #   python scripts/DTD/Semi-Supervised/train_semi_sup.py --split $SPLIT --gold_fraction 0.10 --threshold 0.85 --epochs 100 --batch_size 64 --subsample_seed 42 --balance balanced
  # log_run "semisup_split${S}_gold0.20" \
  #   python scripts/DTD/Semi-Supervised/train_semi_sup.py --split $SPLIT --gold_fraction 0.20 --threshold 0.85 --epochs 200 --batch_size 64 --subsample_seed 42 --balance balanced
  # log_run "semisup_split${S}_gold0.40" \
  #   python scripts/DTD/Semi-Supervised/train_semi_sup.py --split $SPLIT --gold_fraction 0.40 --threshold 0.85 --epochs 200 --batch_size 64 --subsample_seed 42 --balance balanced
  # log_run "semisup_split${S}_gold0.60" \
  #   python scripts/DTD/Semi-Supervised/train_semi_sup.py --split $SPLIT --gold_fraction 0.60 --threshold 0.85 --epochs 200 --batch_size 64 --subsample_seed 42 --balance balanced
  # log_run "semisup_split${S}_gold0.75" \
  #   python scripts/DTD/Semi-Supervised/train_semi_sup.py --split $SPLIT --gold_fraction 0.75 --threshold 0.85 --epochs 300 --batch_size 64 --subsample_seed 42 --balance balanced
  # log_run "semisup_split${S}_gold0.90" \
  #   python scripts/DTD/Semi-Supervised/train_semi_sup.py --split $SPLIT --gold_fraction 0.90 --threshold 0.85 --epochs 400 --batch_size 64 --subsample_seed 42 --balance balanced

  # # FixMatch
  # log_run "fixmatch_resnet50_split${S}_gold0.10" \
  #   python scripts/DTD/Semi-Supervised/train_fixmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.10 --threshold 0.95 --epochs 50  --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "fixmatch_resnet50_split${S}_gold0.20" \
  #   python scripts/DTD/Semi-Supervised/train_fixmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.20 --threshold 0.95 --epochs 50  --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "fixmatch_resnet50_split${S}_gold0.40" \
  #   python scripts/DTD/Semi-Supervised/train_fixmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.40 --threshold 0.95 --epochs 50  --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "fixmatch_resnet50_split${S}_gold0.60" \
  #   python scripts/DTD/Semi-Supervised/train_fixmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.60 --threshold 0.95 --epochs 100 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "fixmatch_resnet50_split${S}_gold0.75" \
  #   python scripts/DTD/Semi-Supervised/train_fixmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.75 --threshold 0.95 --epochs 100 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "fixmatch_resnet50_split${S}_gold0.90" \
  #   python scripts/DTD/Semi-Supervised/train_fixmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.90 --threshold 0.95 --epochs 500 --batch_size 4  --subsample_seed 42 --balance balanced

  # # FlexMatch
  # log_run "flexmatch_resnet50_split${S}_gold0.10" \
  #   python scripts/DTD/Semi-Supervised/train_flexmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.10 --threshold 0.95 --epochs 50  --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "flexmatch_resnet50_split${S}_gold0.20" \
  #   python scripts/DTD/Semi-Supervised/train_flexmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.20 --threshold 0.95 --epochs 50  --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "flexmatch_resnet50_split${S}_gold0.40" \
  #   python scripts/DTD/Semi-Supervised/train_flexmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.40 --threshold 0.95 --epochs 100 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "flexmatch_resnet50_split${S}_gold0.60" \
  #   python scripts/DTD/Semi-Supervised/train_flexmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.60 --threshold 0.95 --epochs 100 --batch_size 8  --subsample_seed 42 --balance balanced
  # log_run "flexmatch_resnet50_split${S}_gold0.75" \
  #   python scripts/DTD/Semi-Supervised/train_flexmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.75 --threshold 0.95 --epochs 300 --batch_size 8  --subsample_seed 42 --balance balanced
  # log_run "flexmatch_resnet50_split${S}_gold0.90" \
  #   python scripts/DTD/Semi-Supervised/train_flexmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.90 --threshold 0.95 --epochs 600 --batch_size 4  --subsample_seed 42 --balance balanced

  # # Mean Teacher
  # log_run "meanteacher_resnet50_split${S}_gold0.10" \
  #   python scripts/DTD/Semi-Supervised/train_meanteacher.py --model resnet50 --split $SPLIT --gold_fraction 0.10 --consistency_on_labeled --epochs 100 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "meanteacher_resnet50_split${S}_gold0.20" \
  #   python scripts/DTD/Semi-Supervised/train_meanteacher.py --model resnet50 --split $SPLIT --gold_fraction 0.20 --consistency_on_labeled --epochs 200 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "meanteacher_resnet50_split${S}_gold0.40" \
  #   python scripts/DTD/Semi-Supervised/train_meanteacher.py --model resnet50 --split $SPLIT --gold_fraction 0.40 --consistency_on_labeled --epochs 300 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "meanteacher_resnet50_split${S}_gold0.60" \
  #   python scripts/DTD/Semi-Supervised/train_meanteacher.py --model resnet50 --split $SPLIT --gold_fraction 0.60 --consistency_on_labeled --epochs 500 --batch_size 8  --subsample_seed 42 --balance balanced
  # log_run "meanteacher_resnet50_split${S}_gold0.75" \
  #   python scripts/DTD/Semi-Supervised/train_meanteacher.py --model resnet50 --split $SPLIT --gold_fraction 0.75 --consistency_on_labeled --epochs 500 --batch_size 8  --subsample_seed 42 --balance balanced
  # log_run "meanteacher_resnet50_split${S}_gold0.90" \
  #   python scripts/DTD/Semi-Supervised/train_meanteacher.py --model resnet50 --split $SPLIT --gold_fraction 0.90 --consistency_on_labeled --epochs 800 --batch_size 4  --subsample_seed 42 --balance balanced

  # # FreeMatch
  # log_run "freematch_resnet50_split${S}_gold0.10" \
  #   python scripts/DTD/Semi-Supervised/train_freematch.py --model resnet50 --split $SPLIT --gold_fraction 0.10 --threshold 0.95 --epochs 100 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "freematch_resnet50_split${S}_gold0.20" \
  #   python scripts/DTD/Semi-Supervised/train_freematch.py --model resnet50 --split $SPLIT --gold_fraction 0.20 --threshold 0.95 --epochs 200 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "freematch_resnet50_split${S}_gold0.40" \
  #   python scripts/DTD/Semi-Supervised/train_freematch.py --model resnet50 --split $SPLIT --gold_fraction 0.40 --threshold 0.95 --epochs 200 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "freematch_resnet50_split${S}_gold0.60" \
  #   python scripts/DTD/Semi-Supervised/train_freematch.py --model resnet50 --split $SPLIT --gold_fraction 0.60 --threshold 0.95 --epochs 400 --batch_size 8  --subsample_seed 42 --balance balanced
  # log_run "freematch_resnet50_split${S}_gold0.75" \
  #   python scripts/DTD/Semi-Supervised/train_freematch.py --model resnet50 --split $SPLIT --gold_fraction 0.75 --threshold 0.95 --epochs 500 --batch_size 8  --subsample_seed 42 --balance balanced
  # log_run "freematch_resnet50_split${S}_gold0.90" \
  #   python scripts/DTD/Semi-Supervised/train_freematch.py --model resnet50 --split $SPLIT --gold_fraction 0.90 --threshold 0.95 --epochs 600 --batch_size 4  --subsample_seed 42 --balance balanced

  # # SoftMatch
  # log_run "softmatch_resnet50_split${S}_gold0.10" \
  #   python scripts/DTD/Semi-Supervised/train_softmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.10 --epochs 100 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "softmatch_resnet50_split${S}_gold0.20" \
  #   python scripts/DTD/Semi-Supervised/train_softmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.20 --epochs 100 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "softmatch_resnet50_split${S}_gold0.40" \
  #   python scripts/DTD/Semi-Supervised/train_softmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.40 --epochs 400 --batch_size 16 --subsample_seed 42 --balance balanced
  # log_run "softmatch_resnet50_split${S}_gold0.60" \
  #   python scripts/DTD/Semi-Supervised/train_softmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.60 --epochs 400 --batch_size 8  --subsample_seed 42 --balance balanced
  # log_run "softmatch_resnet50_split${S}_gold0.75" \
  #   python scripts/DTD/Semi-Supervised/train_softmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.75 --epochs 400 --batch_size 8  --subsample_seed 42 --balance balanced
  # log_run "softmatch_resnet50_split${S}_gold0.90" \
  #   python scripts/DTD/Semi-Supervised/train_softmatch.py --model resnet50 --split $SPLIT --gold_fraction 0.90 --epochs 600 --batch_size 4  --subsample_seed 42 --balance balanced

done

printf "\nSweep finished at %s — %d / 780 run(s) failed\n" "$(date)" "$FAILURES" | tee -a "$SUMMARY"
[ "$FAILURES" -eq 0 ]
