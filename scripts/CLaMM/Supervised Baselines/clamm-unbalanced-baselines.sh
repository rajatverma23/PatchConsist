# !/bin/bash
## CLaMM UNBALANCED PIPELINE
## Runs all experiments across split seeds [42, 123, 321] and val-fracs [0.20, 0.80].
## Run from repo root: bash "scripts/CLaMM/Supervised Baselines/clamm-unbalanced-baselines.sh"

# SEEDS=(42 123 321)
# VAL_FRACS=(0.20 0.80)

SEEDS=(42)
VAL_FRACS=(0.50)
MODEL_SEED=42
SUBSAMPLE_SEED=42

# ── Logging setup ────────────────────────────────────────────────────────────
LOG_ROOT="logs/CLaMM/clamm_unbalanced_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_ROOT"
SUMMARY="$LOG_ROOT/summary.log"
FAILED=0

# echo "Log root : $LOG_ROOT" | tee "$SUMMARY"
# echo "Seeds    : ${SEEDS[*]}" | tee -a "$SUMMARY"
# echo "Val-fracs: ${VAL_FRACS[*]}" | tee -a "$SUMMARY"
# echo "" | tee -a "$SUMMARY"

# Usage: run_cmd <log_file> <short_label> <command...>
# Appends stdout+stderr to log_file; writes START/OK/FAIL lines to summary.log
# and stdout so progress is visible without reading the per-run log.
run_cmd() {
    local log="$1"
    local label="$2"
    shift 2
    printf '[%s] START  %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$label" | tee -a "$SUMMARY"
    if "$@" >> "$log" 2>&1; then
        printf '[%s] OK     %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$label" | tee -a "$SUMMARY"
    else
        printf '[%s] FAIL   %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$label" | tee -a "$SUMMARY"
        FAILED=$((FAILED + 1))
    fi
}

# ── Step 1: Create all train/val/test splits ─────────────────────────────────
# Produces one JSON per (seed, val-frac): split_seed{seed}_val{val_pct}.json
# printf '\n=== Creating splits ===\n' | tee -a "$SUMMARY"
# for SEED in "${SEEDS[@]}"; do
#     for VAL_FRAC in "${VAL_FRACS[@]}"; do
#         run_cmd "$LOG_ROOT/splits.log" \
#             "create_splits seed=$SEED val=$VAL_FRAC" \
#             python scripts/CLaMM/create_splits.py --seed $SEED --val-frac $VAL_FRAC
#     done
# done

# ── Step 2: Cache DINOv2 embeddings (one-time) ───────────────────────────────
# printf '\n=== Caching DINOv2 embeddings ===\n' | tee -a "$SUMMARY"
# run_cmd "$LOG_ROOT/setup.log" \
#     "setup_clamm_project" \
#     python scripts/CLaMM/setup_clamm_project.py

# ── Step 3: Training ─────────────────────────────────────────────────────────
# Per-combination log: logs/CLaMM/.../seed42_val0.20.log
# Each line in summary.log identifies the combination, method, and fraction.
for SEED in "${SEEDS[@]}"; do
    for VAL_FRAC in "${VAL_FRACS[@]}"; do

        LOG="$LOG_ROOT/seed${SEED}_val${VAL_FRAC}.log"
        printf '\n=== seed=%s val-frac=%s ===\n' "$SEED" "$VAL_FRAC" | tee -a "$SUMMARY"

        ## SUPERVISED BASELINES

        # Linear DINOv2 probe (skyline)
        run_cmd "$LOG" "skyline:linear_dino frac=1.0" \
            python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model linear_dino --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --epochs 500 --batch_size 64 --subsample_frac 1.0 --subsample_seed $SUBSAMPLE_SEED
        run_cmd "$LOG" "skyline:linear_dino frac=0.9" \
            python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model linear_dino --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --epochs 450 --batch_size 64 --subsample_frac 0.9 --subsample_seed $SUBSAMPLE_SEED
        run_cmd "$LOG" "skyline:linear_dino frac=0.75" \
            python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model linear_dino --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --epochs 400 --batch_size 64 --subsample_frac 0.75 --subsample_seed $SUBSAMPLE_SEED
        run_cmd "$LOG" "skyline:linear_dino frac=0.60" \
            python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model linear_dino --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --epochs 350 --batch_size 64 --subsample_frac 0.60 --subsample_seed $SUBSAMPLE_SEED
        run_cmd "$LOG" "skyline:linear_dino frac=0.40" \
            python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model linear_dino --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --epochs 300 --batch_size 64 --subsample_frac 0.40 --subsample_seed $SUBSAMPLE_SEED
        run_cmd "$LOG" "skyline:linear_dino frac=0.20" \
            python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model linear_dino --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --epochs 400 --batch_size 64 --subsample_frac 0.20 --subsample_seed $SUBSAMPLE_SEED
        run_cmd "$LOG" "skyline:linear_dino frac=0.10" \
            python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model linear_dino --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --epochs 400 --batch_size 64 --subsample_frac 0.10 --subsample_seed $SUBSAMPLE_SEED

        # # ResNet50 fine-tune
        # run_cmd "$LOG" "skyline:resnet50 frac=1.0" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 1.0 --epochs 40 --batch_size 32 --lr 1e-4 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:resnet50 frac=0.9" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.9 --epochs 40 --batch_size 32 --lr 1e-4 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:resnet50 frac=0.75" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.75 --epochs 20 --batch_size 32 --lr 1e-4 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:resnet50 frac=0.6" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.6 --epochs 20 --batch_size 32 --lr 1e-4 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:resnet50 frac=0.4" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.4 --epochs 20 --batch_size 32 --lr 1e-4 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:resnet50 frac=0.2" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.2 --epochs 20 --batch_size 32 --lr 1e-4 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:resnet50 frac=0.1" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.1 --epochs 20 --batch_size 32 --lr 1e-4 --subsample_seed $SUBSAMPLE_SEED

        # # DINOv2 end-to-end fine-tune
        # run_cmd "$LOG" "skyline:dinov2 frac=1.0" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model dinov2 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 1.0 --epochs 20 --batch_size 16 --lr 1e-5 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:dinov2 frac=0.9" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model dinov2 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.9 --epochs 50 --batch_size 16 --lr 1e-5 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:dinov2 frac=0.75" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model dinov2 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.75 --epochs 150 --batch_size 16 --lr 1e-5 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:dinov2 frac=0.6" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model dinov2 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.6 --epochs 50 --batch_size 16 --lr 1e-5 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:dinov2 frac=0.4" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model dinov2 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.4 --epochs 20 --batch_size 16 --lr 1e-5 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:dinov2 frac=0.2" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model dinov2 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.2 --epochs 50 --batch_size 16 --lr 1e-5 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "skyline:dinov2 frac=0.1" \
        #     python "scripts/CLaMM/Supervised Baselines/train_skyline.py" --model dinov2 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --subsample_frac 0.1 --epochs 50 --batch_size 16 --lr 1e-5 --subsample_seed $SUBSAMPLE_SEED

        # ## SEMI-SUPERVISED TECHNIQUES

        # # Self-Training (embedding-based, DINOv2)
        # run_cmd "$LOG" "semi_sup frac=0.10" \
        #     python scripts/CLaMM/Semi-Supervised/train_semi_sup.py --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.10 --threshold 0.85 --epochs 100 --batch_size 64 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "semi_sup frac=0.20" \
        #     python scripts/CLaMM/Semi-Supervised/train_semi_sup.py --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.20 --threshold 0.85 --epochs 200 --batch_size 64 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "semi_sup frac=0.40" \
        #     python scripts/CLaMM/Semi-Supervised/train_semi_sup.py --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.40 --threshold 0.85 --epochs 200 --batch_size 64 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "semi_sup frac=0.60" \
        #     python scripts/CLaMM/Semi-Supervised/train_semi_sup.py --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.60 --threshold 0.85 --epochs 200 --batch_size 64 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "semi_sup frac=0.75" \
        #     python scripts/CLaMM/Semi-Supervised/train_semi_sup.py --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.75 --threshold 0.85 --epochs 300 --batch_size 64 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "semi_sup frac=0.90" \
        #     python scripts/CLaMM/Semi-Supervised/train_semi_sup.py --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.90 --threshold 0.85 --epochs 400 --batch_size 64 --subsample_seed $SUBSAMPLE_SEED

        # # FixMatch
        # run_cmd "$LOG" "fixmatch:resnet50 frac=0.10" \
        #     python scripts/CLaMM/Semi-Supervised/train_fixmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.10 --threshold 0.95 --epochs 50 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "fixmatch:resnet50 frac=0.20" \
        #     python scripts/CLaMM/Semi-Supervised/train_fixmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.20 --threshold 0.95 --epochs 50 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "fixmatch:resnet50 frac=0.40" \
        #     python scripts/CLaMM/Semi-Supervised/train_fixmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.40 --threshold 0.95 --epochs 50 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "fixmatch:resnet50 frac=0.60" \
        #     python scripts/CLaMM/Semi-Supervised/train_fixmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.60 --threshold 0.95 --epochs 100 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "fixmatch:resnet50 frac=0.75" \
        #     python scripts/CLaMM/Semi-Supervised/train_fixmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.75 --threshold 0.95 --epochs 100 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "fixmatch:resnet50 frac=0.90" \
        #     python scripts/CLaMM/Semi-Supervised/train_fixmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.90 --threshold 0.95 --epochs 500 --batch_size 4 --subsample_seed $SUBSAMPLE_SEED

        # # FlexMatch
        # run_cmd "$LOG" "flexmatch:resnet50 frac=0.10" \
        #     python scripts/CLaMM/Semi-Supervised/train_flexmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.10 --threshold 0.95 --epochs 50 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "flexmatch:resnet50 frac=0.20" \
        #     python scripts/CLaMM/Semi-Supervised/train_flexmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.20 --threshold 0.95 --epochs 50 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "flexmatch:resnet50 frac=0.40" \
        #     python scripts/CLaMM/Semi-Supervised/train_flexmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.40 --threshold 0.95 --epochs 100 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "flexmatch:resnet50 frac=0.60" \
        #     python scripts/CLaMM/Semi-Supervised/train_flexmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.60 --threshold 0.95 --epochs 100 --batch_size 8 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "flexmatch:resnet50 frac=0.75" \
        #     python scripts/CLaMM/Semi-Supervised/train_flexmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.75 --threshold 0.95 --epochs 300 --batch_size 8 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "flexmatch:resnet50 frac=0.90" \
        #     python scripts/CLaMM/Semi-Supervised/train_flexmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.90 --threshold 0.95 --epochs 600 --batch_size 4 --subsample_seed $SUBSAMPLE_SEED

        # # Mean Teacher
        # run_cmd "$LOG" "meanteacher:resnet50 frac=0.10" \
        #     python scripts/CLaMM/Semi-Supervised/train_meanteacher.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.10 --consistency_on_labeled --epochs 100 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "meanteacher:resnet50 frac=0.20" \
        #     python scripts/CLaMM/Semi-Supervised/train_meanteacher.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.20 --consistency_on_labeled --epochs 200 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "meanteacher:resnet50 frac=0.40" \
        #     python scripts/CLaMM/Semi-Supervised/train_meanteacher.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.40 --consistency_on_labeled --epochs 300 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "meanteacher:resnet50 frac=0.60" \
        #     python scripts/CLaMM/Semi-Supervised/train_meanteacher.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.60 --consistency_on_labeled --epochs 500 --batch_size 8 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "meanteacher:resnet50 frac=0.75" \
        #     python scripts/CLaMM/Semi-Supervised/train_meanteacher.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.75 --consistency_on_labeled --epochs 500 --batch_size 8 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "meanteacher:resnet50 frac=0.90" \
        #     python scripts/CLaMM/Semi-Supervised/train_meanteacher.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.90 --consistency_on_labeled --epochs 800 --batch_size 4 --subsample_seed $SUBSAMPLE_SEED

        # # FreeMatch
        # run_cmd "$LOG" "freematch:resnet50 frac=0.10" \
        #     python scripts/CLaMM/Semi-Supervised/train_freematch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.10 --threshold 0.95 --epochs 100 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "freematch:resnet50 frac=0.20" \
        #     python scripts/CLaMM/Semi-Supervised/train_freematch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.20 --threshold 0.95 --epochs 200 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "freematch:resnet50 frac=0.40" \
        #     python scripts/CLaMM/Semi-Supervised/train_freematch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.40 --threshold 0.95 --epochs 200 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "freematch:resnet50 frac=0.60" \
        #     python scripts/CLaMM/Semi-Supervised/train_freematch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.60 --threshold 0.95 --epochs 400 --batch_size 8 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "freematch:resnet50 frac=0.75" \
        #     python scripts/CLaMM/Semi-Supervised/train_freematch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.75 --threshold 0.95 --epochs 500 --batch_size 8 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "freematch:resnet50 frac=0.90" \
        #     python scripts/CLaMM/Semi-Supervised/train_freematch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.90 --threshold 0.95 --epochs 600 --batch_size 4 --subsample_seed $SUBSAMPLE_SEED

        # # SoftMatch
        # run_cmd "$LOG" "softmatch:resnet50 frac=0.10" \
        #     python scripts/CLaMM/Semi-Supervised/train_softmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.10 --epochs 100 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "softmatch:resnet50 frac=0.20" \
        #     python scripts/CLaMM/Semi-Supervised/train_softmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.20 --epochs 100 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "softmatch:resnet50 frac=0.40" \
        #     python scripts/CLaMM/Semi-Supervised/train_softmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.40 --epochs 400 --batch_size 16 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "softmatch:resnet50 frac=0.60" \
        #     python scripts/CLaMM/Semi-Supervised/train_softmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.60 --epochs 400 --batch_size 8 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "softmatch:resnet50 frac=0.75" \
        #     python scripts/CLaMM/Semi-Supervised/train_softmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.75 --epochs 400 --batch_size 8 --subsample_seed $SUBSAMPLE_SEED
        # run_cmd "$LOG" "softmatch:resnet50 frac=0.90" \
        #     python scripts/CLaMM/Semi-Supervised/train_softmatch.py --model resnet50 --seed $SEED --val-frac $VAL_FRAC --model_seed $MODEL_SEED --gold_fraction 0.90 --epochs 600 --batch_size 4 --subsample_seed $SUBSAMPLE_SEED

    done
done

# ── Final summary ─────────────────────────────────────────────────────────────
# printf '\n=== Pipeline complete. Failed runs: %d ===\n' "$FAILED" | tee -a "$SUMMARY"
# printf 'Full logs: %s\n' "$LOG_ROOT" | tee -a "$SUMMARY"
# exit $FAILED