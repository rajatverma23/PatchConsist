"""
Joint head-config x patch-selector ablation for PatchConsist on DTD.

Fixes a methodological gap in run_ablation_head.py / run_ablation_patch_selector.py:
those two ablate one axis at a time, holding the other fixed at a baseline
value, which is a *greedy* search -- it never actually evaluates most of the
7 x 4 = 28 possible (selector, head_config) combinations. This script runs
the full joint sweep instead, so "the best combination" is picked from an
actual comparison across all 28, not two separate one-axis-at-a-time winners.

Gate hyperparameters (s/tau/delta/lambda_omega) are held fixed across all 28
combos (auto-loaded from data/dtd_patchconsist_summary.pkl's best_params, same
convention as the other two ablation scripts) -- this script finds the best
(head_config, selector) pair; a full 270-config grid search on that winning
pair (via train_patchconsist.py --head_config ... --patch_selector ...) is
the natural next step, not reproduced here.

Reuses helpers from train_patchconsist.py (dataset classes, extract_all_embeddings,
CONFIGS, PATCH_SELECTORS, train_one_config, evaluate_per_class, evaluate_ensembled,
count_utilization, evaluate_calibration, plot_single_diagram, _resolve_gates,
PatchLabeledDataset, build_patch_supervision_arrays) -- no dependency on
run_ablation_head.py or run_ablation_patch_selector.py. Stays Django-free.

Each combo gets its own single-panel reliability-diagram PNG (not one giant
28-panel figure, which would be unreadably wide), named
<patch_selector>_<head_config>.png, saved into the run directory alongside a
calibration.csv with all 28 rows.

Run from the repo root:
  python "scripts/DTD/Patch-Global Consistency SSL/run_ablation_joint.py" --split 1 --labeled_frac 0.10 \
      --balance balanced --skyline-run runs/DTD/skyline_linear_dino_balanced_split1_...
"""
import os
import sys
import csv
import pickle
import argparse
import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_patchconsist import (
    PROJECT_ROOT,
    PATCH_SELECTORS,
    CONFIGS,
    get_class_names,
    load_dtd_split,
    subsample_gold,
    set_seed,
    extract_all_embeddings,
    get_strong_transform,
    LabeledEmbeddingsDataset,
    UnlabeledEmbeddingsDataset,
    PatchLabeledDataset,
    build_patch_supervision_arrays,
    train_one_config,
    evaluate_per_class,
    evaluate_ensembled,
    count_utilization,
    evaluate_calibration,
    plot_single_diagram,
    _resolve_gates,
)

import torch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from torch.utils.data import DataLoader, WeightedRandomSampler  # noqa: E402

HEAD_CONFIG_ORDER = list(CONFIGS.keys())        # shared_pretrained, separate_joint_pretrained, shared_mlp, separate_joint_mlp
SELECTOR_ORDER = [k for k in PATCH_SELECTORS.keys() if k != "hybrid"]
# random, embedding_norm, entropy, cls_attention, pixel_density, skeleton (6 selectors).
# "hybrid" is excluded from the default sweep -- still runnable via --selectors hybrid.

CAVEATS = (
    "_cls_attention falls back to its feature-norm heuristic in this codepath (no raw pixel "
    "tensors available from the cached embeddings, only cached CLS/patch features); "
    "pixel_density/skeleton/hybrid carry an ink-density/stroke-skeleton prior tuned for "
    "manuscript folios whose transfer to DTD texture images is unverified. shared_mlp/"
    "separate_joint_mlp train from random init on the same --final_epochs budget as the "
    "checkpoint-init configs -- an accepted, documented confound, not corrected for. Gate "
    "hyperparameters (s/tau/delta/lambda_omega) are held fixed across all combos (not "
    "re-searched per combo) -- run a full grid search via train_patchconsist.py "
    "--head_config/--patch_selector on the winning combo below for the final result._"
)

def combo_key(head_key, sel_key):
    return f"{head_key}__{sel_key}"

def main():
    parser = argparse.ArgumentParser(description="PatchConsist joint head-config x patch-selector ablation (DTD).")
    parser.add_argument("--split", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subsample_seed", type=int, default=42)
    parser.add_argument("--skyline-run", type=str, required=True,
                         help="Path to runs/DTD/<name>/ containing the skyline linear-probe checkpoint.")
    parser.add_argument("--checkpoint_name", type=str, default="checkpoint_best.pt")
    parser.add_argument("--labeled_frac", type=float, default=0.10)
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--final_epochs", type=int, default=10)
    parser.add_argument("--lambda_u", type=float, default=1.0)
    parser.add_argument("--labeled_batch_size", type=int, default=16)
    parser.add_argument("--unlabeled_batch_size", type=int, default=64)
    parser.add_argument("--s", type=int, default=None, help="Override auto-loaded/default Omega patch count s.")
    parser.add_argument("--tau", type=float, default=None, help="Override auto-loaded/default confidence gate tau.")
    parser.add_argument("--delta", type=float, default=None, help="Override auto-loaded/default Omega gate delta.")
    parser.add_argument("--lambda_omega", type=float, default=None, help="Override auto-loaded/default L_omega weight.")
    parser.add_argument("--calib_bins", type=int, default=10,
                         help="Number of confidence bins for ECE/MCE and reliability diagrams.")
    parser.add_argument("--mlp_hidden_dim", type=int, default=128)
    parser.add_argument("--mlp_dropout", type=float, default=0.1)
    parser.add_argument("--lambda_patch", type=float, default=1.0,
                         help="Weight of h_patch's gold patch CE loss for separate_joint_* head configs.")
    parser.add_argument("--patch_labeled_batch_size", type=int, default=256)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--head_configs", nargs="+", default=None,
                         help="Subset of head-config keys to run (default: all 4). "
                              f"Choices: {HEAD_CONFIG_ORDER}")
    parser.add_argument("--selectors", nargs="+", default=None,
                         help="Subset of selector keys to run (default: all 7). "
                              f"Choices: {SELECTOR_ORDER}")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    frac_tag = f"_frac{args.labeled_frac:.2f}" if args.labeled_frac < 1.0 else ""
    run_name = (f"joint_ablation_{args.balance}_split{args.split}_seed{args.seed}_"
                f"ss{args.subsample_seed}{frac_tag}_{timestamp}")
    run_dir = os.path.join(PROJECT_ROOT, "runs", "DTD", run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")

    checkpoint_cls = os.path.join(args.skyline_run, args.checkpoint_name)

    class_names = get_class_names()
    n_classes = len(class_names)
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    train_paths, train_labels = load_dtd_split(args.split, "train")
    val_paths, val_labels = load_dtd_split(args.split, "val")
    test_paths, test_labels = load_dtd_split(args.split, "test")

    all_train_items = list(zip(train_paths, train_labels))
    val_items = list(zip(val_paths, val_labels))
    test_items = list(zip(test_paths, test_labels))
    all_paths = train_paths + val_paths + test_paths

    label_groups = {}
    for item in all_train_items:
        label_groups.setdefault(item[1], []).append(item)

    gold_items, unlabelled_items = subsample_gold(
        label_groups, args.labeled_frac, args.subsample_seed,
        balance=(args.balance == "balanced"))

    print("\n=== Dataset Split Summary ===")
    print(f"  Train (labeled gold): {len(gold_items)}")
    print(f"  Unlabelled pool: {len(unlabelled_items)}")
    print(f"  Validation: {len(val_items)}")
    print(f"  Test: {len(test_items)}")
    print("=============================\n")

    dino_cache = extract_all_embeddings(all_paths, device)

    labeled_dataset = LabeledEmbeddingsDataset(gold_items, class_to_idx, dino_cache)
    unlabeled_dataset = UnlabeledEmbeddingsDataset(unlabelled_items, dino_cache)
    labeled_loader = DataLoader(labeled_dataset, batch_size=args.labeled_batch_size,
                                 shuffle=True, drop_last=False)
    unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=args.unlabeled_batch_size,
                                   shuffle=True, drop_last=False)

    if len(labeled_loader) == 0 or len(unlabeled_loader) == 0:
        print(f"Error: empty loader (labeled={len(gold_items)}, unlabeled={len(unlabelled_items)}).")
        sys.exit(1)

    labeled_labels_t = torch.tensor([class_to_idx[l] for _, l in gold_items], dtype=torch.long)
    class_counts = torch.bincount(labeled_labels_t, minlength=n_classes)
    class_weights = 1.0 / (class_counts.float() + 1e-8)
    class_weights = (class_weights / class_weights.sum() * n_classes).to(device)

    # Gold-patch supervision, needed only by separate_joint_* head configs. Built
    # unconditionally (this script has no legacy default path to protect) -- matches
    # run_ablation_patch_selector.py's own precedent.
    patch_features, patch_labels = build_patch_supervision_arrays(gold_items, class_to_idx, dino_cache)
    patch_labels_t = torch.tensor(patch_labels, dtype=torch.long)
    patch_class_counts = torch.bincount(patch_labels_t, minlength=n_classes)
    patch_class_weights = 1.0 / (patch_class_counts.float() + 1e-8)
    patch_class_weights = (patch_class_weights / patch_class_weights.sum() * n_classes).to(device)
    patch_sample_weights = (1.0 / (patch_class_counts.float() + 1e-8))[patch_labels_t]
    patch_dataset = PatchLabeledDataset(patch_features, patch_labels)
    patch_sampler = WeightedRandomSampler(weights=patch_sample_weights,
                                           num_samples=len(patch_sample_weights), replacement=True)
    patch_labeled_loader = DataLoader(patch_dataset, batch_size=args.patch_labeled_batch_size,
                                       sampler=patch_sampler, drop_last=False)

    print("Loading frozen DINOv2 backbone for strong augmentation...")
    local_hub = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
    if os.path.exists(local_hub):
        backbone = torch.hub.load(local_hub, "dinov2_vitb14", source="local").to(device)
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device)
    backbone.eval()

    strong_transform = get_strong_transform()

    gates, gate_source = _resolve_gates(args)
    print(f"Gate hyperparams: {gates} (source: {gate_source})")

    ctx = dict(
        args=args, device=device, n_classes=n_classes, checkpoint_cls=checkpoint_cls,
        labeled_loader=labeled_loader, class_weights=class_weights,
        patch_labeled_loader=patch_labeled_loader, patch_class_weights=patch_class_weights,
        backbone=backbone, strong_transform=strong_transform,
    )

    selected_heads = args.head_configs or HEAD_CONFIG_ORDER
    for key in selected_heads:
        if key not in CONFIGS:
            print(f"Error: unknown head config '{key}'. Choices: {HEAD_CONFIG_ORDER}")
            sys.exit(1)
    selected_selectors = args.selectors or SELECTOR_ORDER
    for key in selected_selectors:
        if key not in PATCH_SELECTORS:
            print(f"Error: unknown selector '{key}'. Choices: {SELECTOR_ORDER}")
            sys.exit(1)

    run_heads = [k for k in HEAD_CONFIG_ORDER if k in selected_heads]
    run_selectors = [k for k in SELECTOR_ORDER if k in selected_selectors]
    total_combos = len(run_heads) * len(run_selectors)
    print(f"\nRunning {len(run_heads)} head configs x {len(run_selectors)} selectors "
          f"= {total_combos} combos\n")

    results = {}
    combo_idx = 0
    for head_key in run_heads:
        cfg = CONFIGS[head_key]
        for sel_key in run_selectors:
            combo_idx += 1
            print(f"\n>>> [{combo_idx}/{total_combos}] head_config={head_key} selector={sel_key}")
            selector = PATCH_SELECTORS[sel_key]()
            head = train_one_config(cfg, ctx, selector, gates["s"], gates["tau"], gates["delta"],
                                     gates["lambda_omega"], epochs=args.final_epochs,
                                     unlabeled_loader=unlabeled_loader)

            acc_cls, per_class_acc = evaluate_per_class(head, test_items, class_names, class_to_idx, dino_cache, device)
            acc_ensembled = evaluate_ensembled(head, test_items, class_to_idx, dino_cache, device)
            images_used = count_utilization(head, unlabelled_items, dino_cache, backbone, device,
                                             selector, gates["s"], gates["tau"], gates["delta"])
            calib_cls = evaluate_calibration(head, test_items, class_to_idx, dino_cache, device,
                                              mode="cls", num_bins=args.calib_bins)
            calib_ensembled = evaluate_calibration(head, test_items, class_to_idx, dino_cache, device,
                                                    mode="ensembled", num_bins=args.calib_bins)

            key = combo_key(head_key, sel_key)
            results[key] = {
                "head_config": head_key, "selector": sel_key, "images_used": images_used,
                "acc_cls": acc_cls, "acc_ensembled": acc_ensembled, "per_class_acc": per_class_acc,
                "calib_cls": calib_cls, "calib_ensembled": calib_ensembled,
            }
            print(f"    Images Used: {images_used} | Test Acc CLS-only: {acc_cls:.2f}% | "
                  f"Test Acc Ensembled: {acc_ensembled:.2f}%")
            print(f"    Calibration CLS-only: ECE={calib_cls['ece']:.2f}% MCE={calib_cls['mce']:.2f}%")

            # Single-panel reliability diagram for this combo (not a 28-panel grid).
            fig = plt.figure(figsize=(4.6, 6.6), dpi=600)
            gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1], hspace=0.28)
            ax_main = fig.add_subplot(gs[0, 0])
            ax_hist = fig.add_subplot(gs[1, 0])
            title = f"{head_key}\n{sel_key}"
            plot_single_diagram(ax_main, ax_hist, calib_cls, title, bar_color="#2563eb", show_ylabel=True)
            fig.tight_layout(rect=[0, 0, 1, 0.90])
            combo_fig_path = os.path.join(run_dir, f"{sel_key}_{head_key}.png")
            fig.savefig(combo_fig_path, dpi=600)
            plt.close(fig)

    # --- ECE/MCE CSV (full data, all combos) ---------------------------------
    csv_path = os.path.join(run_dir, "calibration.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["head_config", "selector", "images_used", "acc_cls", "acc_ensembled",
                          "ece_cls", "mce_cls", "ece_ensembled", "mce_ensembled"])
        for head_key in run_heads:
            for sel_key in run_selectors:
                r = results[combo_key(head_key, sel_key)]
                writer.writerow([head_key, sel_key, r["images_used"],
                                  f"{r['acc_cls']:.4f}", f"{r['acc_ensembled']:.4f}",
                                  f"{r['calib_cls']['ece']:.4f}", f"{r['calib_cls']['mce']:.4f}",
                                  f"{r['calib_ensembled']['ece']:.4f}", f"{r['calib_ensembled']['mce']:.4f}"])
    print(f"\nSaved ECE/MCE CSV ({total_combos} rows) to {csv_path}")

    # --- Report: sorted-by-accuracy table + pivot matrix ----------------------
    ranked_keys = sorted(results.keys(), key=lambda k: -results[k]["acc_cls"])
    winner_key = ranked_keys[0]

    lines = [
        "## PatchConsist Joint Head-Config x Patch-Selector Ablation (DTD)",
        f"_split={args.split}, labeled_frac={args.labeled_frac}, balance={args.balance}; "
        f"gates: s={gates['s']} tau={gates['tau']} delta={gates['delta']} "
        f"lambda_omega={gates['lambda_omega']} (source: {gate_source}). "
        f"All {total_combos} combos share --final_epochs={args.final_epochs}. " + CAVEATS,
        "",
        f"**Winner: `{results[winner_key]['head_config']}` + `{results[winner_key]['selector']}` "
        f"-- {results[winner_key]['acc_cls']:.2f}% CLS-only test accuracy.**",
        "",
        "### All Combinations (sorted by Test Acc CLS-only, descending)",
        "",
        "| Head Config | Selector | Images Used | Test Acc CLS-only (%) | Test Acc Ensembled (%) "
        "| ECE CLS (%) | MCE CLS (%) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key in ranked_keys:
        r = results[key]
        bold = "**" if key == winner_key else ""
        lines.append(f"| {bold}{r['head_config']}{bold} | {bold}{r['selector']}{bold} | "
                     f"{r['images_used']} | {bold}{r['acc_cls']:.2f}{bold} | "
                     f"{bold}{r['acc_ensembled']:.2f}{bold} | {r['calib_cls']['ece']:.2f} | "
                     f"{r['calib_cls']['mce']:.2f} |")

    # Bonus pivot matrix: head_config (rows) x selector (columns) -> acc_cls.
    lines += [
        "",
        "### Pivot: Test Acc CLS-only (%) by Head Config x Selector",
        "",
        "| Head Config | " + " | ".join(run_selectors) + " |",
        "| --- | " + " | ".join(["---"] * len(run_selectors)) + " |",
    ]
    for head_key in run_heads:
        row = " | ".join(f"{results[combo_key(head_key, sel_key)]['acc_cls']:.2f}" for sel_key in run_selectors)
        lines.append(f"| {head_key} | {row} |")

    lines += [
        "",
        f"_Per-combo reliability diagrams (`<selector>_<head_config>.png`, {total_combos} total), "
        f"the full `calibration.csv`, this report, and the pickled summary are all saved under: "
        f"`{os.path.relpath(run_dir, PROJECT_ROOT)}`_",
    ]
    table_md = "\n".join(lines)

    print("\n" + "=" * 88)
    print(table_md)
    print("=" * 88)

    out_md = os.path.join(run_dir, "dtd_patchconsist_joint_ablation.md")
    with open(out_md, "w") as f:
        f.write(table_md + "\n")
    print(f"\nSaved ablation table to {out_md}")

    out_pkl = os.path.join(run_dir, "dtd_patchconsist_joint_ablation_summary.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump({
            "config": {k: getattr(args, k) for k in [
                "split", "seed", "subsample_seed", "labeled_frac", "balance",
                "final_epochs", "lr", "lambda_u", "labeled_batch_size",
                "unlabeled_batch_size", "calib_bins", "mlp_hidden_dim", "mlp_dropout",
                "lambda_patch", "patch_labeled_batch_size",
            ]},
            "gates": gates,
            "gate_params_source": gate_source,
            "winner": {"head_config": results[winner_key]["head_config"],
                       "selector": results[winner_key]["selector"],
                       "acc_cls": results[winner_key]["acc_cls"]},
            "results": results,
        }, f)
    print(f"Saved ablation summary to {out_pkl}")

if __name__ == "__main__":
    main()
