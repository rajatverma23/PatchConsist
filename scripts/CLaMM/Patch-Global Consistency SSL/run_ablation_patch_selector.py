"""
Patch-selector ablation for PatchConsist on CLaMM.

Ablates the patch-sampling strategy used inside compute_omega_batch's Omega
gate (train_patchconsist.py's --patch_selector), holding classification-head
design fixed at --head_config (default: today's baseline, a single
nn.Linear(768, N_CLASSES), checkpoint-init from the skyline run -- no
MLPHead/DualLinearHead/separate-head machinery, that's run_ablation_head.py's
axis, not this one).

Sweeps ALL 8 selectors in PATCH_SELECTORS by default (random, embedding_norm,
entropy, cls_attention, pixel_density, skeleton, hybrid, and CLaMM's own
legacy_random_with_replacement -- not trimmed, mirroring DTD's own
run_ablation_patch_selector.py convention of sweeping everything), evaluates
Test3 and Test4 accuracy (CLS-only + CLS+patch-ensembled), and calibration
(ECE/MCE, reliability diagrams) on Test3 only.

Gate hyperparameters (s/tau/delta/lambda_omega) are auto-loaded from
data/clamm_patchconsist_summary.pkl's best_params (via _resolve_gates) rather
than re-grid-searched per selector.

Reuses helpers from train_patchconsist.py (dataset classes, compute_omega_batch,
extract_all_embeddings, evaluate_per_class, evaluate_ensembled,
count_utilization, evaluate_calibration, plot_single_diagram, _resolve_gates,
PATCH_SELECTORS) so the ablation stays faithful to the full method. Stays
Django-free.

Run from the repo root:
  python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_patch_selector.py" --seed 42 --labeled_frac 0.10 \
      --skyline-run runs/CLaMM/clamm_skyline_linear_dino_...
"""
import os
import sys
import csv
import pickle
import argparse
import textwrap
import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_patchconsist import (  # noqa: E402
    PROJECT_ROOT,
    CLAMM_PATCH_CACHE,
    N_CLASSES,
    CENTURY_NAMES,
    PATCH_SELECTORS,
    CONFIGS,
    load_clamm_split,
    items_from_records,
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
    print_split_summary,
)

import torch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from torch.utils.data import DataLoader, WeightedRandomSampler  # noqa: E402


DISPLAY_ORDER = list(PATCH_SELECTORS.keys())
# random, embedding_norm, entropy, cls_attention, pixel_density, skeleton, hybrid,
# legacy_random_with_replacement (8 selectors, all run by default).
PRIMARY_SELECTOR = "legacy_random_with_replacement"  # today's bug-fixed default baseline; bolded in the report

CAVEATS = (
    "_cls_attention falls back to its feature-norm heuristic in this codepath (no raw pixel "
    "tensors available from the cached embeddings, only cached CLS/patch features); "
    "pixel_density/skeleton/hybrid carry an ink-density/stroke-skeleton prior tuned for "
    "manuscript folios, which may or may not transfer cleanly to CLaMM's own manuscript "
    "images. Gate hyperparameters (s/tau/delta/lambda_omega) are held fixed across all "
    "selectors, matching run_ablation_head.py's convention of not re-searching gates per "
    "config -- a documented confound since clamm_patchconsist_summary.pkl's grid search was "
    "itself run under a single selector. Calibration is computed for Test3 only._"
)


def main():
    parser = argparse.ArgumentParser(description="PatchConsist patch-selector ablation (CLaMM).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Split seed — must match the seed used in create_splits.py.")
    parser.add_argument("--model_seed", type=int, default=42,
                        help="Seed for model weight initialisation and training randomness.")
    parser.add_argument("--subsample_seed", type=int, default=42,
                        help="Seed for dividing the train split into labeled and unlabeled subsets.")
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation. Must match create_splits.py.")
    parser.add_argument("--skyline-run", type=str, required=True,
                         help="Path to runs/CLaMM/<name>/ containing the skyline linear-probe checkpoint.")
    parser.add_argument("--checkpoint_name", type=str, default="checkpoint_best.pt")
    parser.add_argument("--labeled_frac", type=float, default=0.10)
    parser.add_argument("--subsample_balance", choices=["proportional", "balanced"], default="proportional")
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
    parser.add_argument("--head_config", choices=list(CONFIGS.keys()), default="shared_pretrained",
                         help="Classification-head design held fixed while sweeping selectors "
                              "(see run_ablation_head.py). Default matches train_patchconsist.py's "
                              "own default.")
    parser.add_argument("--mlp_hidden_dim", type=int, default=128)
    parser.add_argument("--mlp_dropout", type=float, default=0.1)
    parser.add_argument("--lambda_patch", type=float, default=1.0,
                         help="Weight of h_patch's gold patch CE loss when --head_config is a "
                              "separate_joint_* config.")
    parser.add_argument("--patch_labeled_batch_size", type=int, default=256)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--selectors", nargs="+", default=None,
                         help="Subset of selector keys to run (default: all 8). "
                              f"Choices: {DISPLAY_ORDER}")
    args = parser.parse_args()

    set_seed(args.model_seed)
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    frac_tag = f"_frac{args.labeled_frac:.2f}" if args.labeled_frac < 1.0 else ""
    val_pct = int(round(args.val_frac * 100))
    run_name = (f"patch_selector_ablation_{args.subsample_balance}_seed{args.seed}_mseed{args.model_seed}_"
                f"ss{args.subsample_seed}_val{val_pct}{frac_tag}_{timestamp}")
    run_dir = os.path.join(PROJECT_ROOT, "runs", "CLaMM", run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")

    checkpoint_cls = os.path.join(args.skyline_run, args.checkpoint_name)

    class_names = [CENTURY_NAMES[i + 1] for i in range(N_CLASSES)]

    split_data = load_clamm_split(args.seed, args.val_frac)
    all_train_items = items_from_records(split_data["train"])
    val_items = items_from_records(split_data["val"])
    test3_items = items_from_records(split_data["test3"])
    test4_items = items_from_records(split_data["test4"])

    label_groups = {}
    for item in all_train_items:
        label_groups.setdefault(item[1], []).append(item)

    gold_items, unlabelled_items = subsample_gold(
        label_groups, args.labeled_frac, args.subsample_seed,
        balance=(args.subsample_balance == "balanced"))

    print_split_summary(gold_items, unlabelled_items, val_items, test3_items, test4_items)

    all_paths = [p for p, _ in all_train_items + val_items + test3_items + test4_items]
    dino_cache = extract_all_embeddings(all_paths, device)

    labeled_dataset = LabeledEmbeddingsDataset(gold_items, dino_cache)
    unlabeled_dataset = UnlabeledEmbeddingsDataset(unlabelled_items, dino_cache)
    labeled_loader = DataLoader(labeled_dataset, batch_size=args.labeled_batch_size,
                                 shuffle=True, drop_last=False)
    unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=args.unlabeled_batch_size,
                                   shuffle=True, drop_last=False)

    if len(labeled_loader) == 0 or len(unlabeled_loader) == 0:
        print(f"Error: empty loader (labeled={len(gold_items)}, unlabeled={len(unlabelled_items)}).")
        sys.exit(1)

    class_counts = torch.bincount(labeled_dataset.labels, minlength=N_CLASSES)
    class_weights = 1.0 / (class_counts.float() + 1e-8)
    class_weights = (class_weights / class_weights.sum() * N_CLASSES).to(device)

    cfg = CONFIGS[args.head_config]

    # Gold-patch supervision, needed only by separate_joint_* head configs. Built
    # unconditionally (this script has no legacy default path to protect) -- matches
    # run_ablation_head.py's own precedent.
    patch_features, patch_labels = build_patch_supervision_arrays(gold_items, dino_cache)
    patch_labels_t = torch.tensor(patch_labels, dtype=torch.long)
    patch_class_counts = torch.bincount(patch_labels_t, minlength=N_CLASSES)
    patch_class_weights = 1.0 / (patch_class_counts.float() + 1e-8)
    patch_class_weights = (patch_class_weights / patch_class_weights.sum() * N_CLASSES).to(device)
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
        args=args, device=device, n_classes=N_CLASSES, checkpoint_cls=checkpoint_cls,
        labeled_loader=labeled_loader, class_weights=class_weights,
        patch_labeled_loader=patch_labeled_loader, patch_class_weights=patch_class_weights,
        backbone=backbone, strong_transform=strong_transform,
    )

    selected = args.selectors or DISPLAY_ORDER
    for key in selected:
        if key not in PATCH_SELECTORS:
            print(f"Error: unknown selector '{key}'. Choices: {DISPLAY_ORDER}")
            sys.exit(1)

    results = {}
    for key in [k for k in DISPLAY_ORDER if k in selected]:
        print(f"\n>>> Running selector: {key}")
        selector = PATCH_SELECTORS[key]()
        head = train_one_config(cfg, ctx, selector, gates["s"], gates["tau"], gates["delta"],
                                 gates["lambda_omega"], epochs=args.final_epochs,
                                 unlabeled_loader=unlabeled_loader)

        acc_cls_test3, per_class_acc_test3 = evaluate_per_class(head, test3_items, class_names, dino_cache, device)
        acc_ensembled_test3 = evaluate_ensembled(head, test3_items, dino_cache, device)
        acc_cls_test4, per_class_acc_test4 = evaluate_per_class(head, test4_items, class_names, dino_cache, device)
        acc_ensembled_test4 = evaluate_ensembled(head, test4_items, dino_cache, device)
        images_used = count_utilization(head, unlabelled_items, dino_cache, backbone, device,
                                         selector, gates["s"], gates["tau"], gates["delta"])
        calib_cls_test3 = evaluate_calibration(head, test3_items, dino_cache, device,
                                                mode="cls", num_bins=args.calib_bins)
        calib_ensembled_test3 = evaluate_calibration(head, test3_items, dino_cache, device,
                                                      mode="ensembled", num_bins=args.calib_bins)

        results[key] = {
            "images_used": images_used,
            "acc_cls_test3": acc_cls_test3, "acc_ensembled_test3": acc_ensembled_test3,
            "acc_cls_test4": acc_cls_test4, "acc_ensembled_test4": acc_ensembled_test4,
            "per_class_acc_test3": per_class_acc_test3, "per_class_acc_test4": per_class_acc_test4,
            "calib_cls_test3": calib_cls_test3, "calib_ensembled_test3": calib_ensembled_test3,
        }
        print(f"    Images Used: {images_used} | Test3 Acc CLS: {acc_cls_test3:.2f}% | "
              f"Test3 Acc Ens: {acc_ensembled_test3:.2f}% | Test4 Acc CLS: {acc_cls_test4:.2f}% | "
              f"Test4 Acc Ens: {acc_ensembled_test4:.2f}%")
        print(f"    Test3 Calibration CLS-only: ECE={calib_cls_test3['ece']:.2f}% MCE={calib_cls_test3['mce']:.2f}%")

    # --- Report -------------------------------------------------------------
    present_keys = [k for k in DISPLAY_ORDER if k in results]
    ranked_keys = sorted(present_keys, key=lambda k: -results[k]["acc_cls_test3"])
    winner_key = ranked_keys[0] if ranked_keys else None

    lines = [
        "## PatchConsist Patch-Selector Ablation (CLaMM)",
        f"_seed={args.seed}, model_seed={args.model_seed}, subsample_seed={args.subsample_seed}, "
        f"labeled_frac={args.labeled_frac}, subsample_balance={args.subsample_balance}, "
        f"head_config={args.head_config}; gates: s={gates['s']} tau={gates['tau']} "
        f"delta={gates['delta']} lambda_omega={gates['lambda_omega']} (source: {gate_source}). "
        f"All selectors share --final_epochs={args.final_epochs}. " + CAVEATS,
        "",
    ]
    if winner_key is not None:
        lines += [
            f"**Winner (Test3 CLS-only): `{winner_key}` -- {results[winner_key]['acc_cls_test3']:.2f}%.**",
            "",
        ]
    lines += [
        "### Table 1: Test3 (ranked by CLS-only accuracy, descending)",
        "",
        "| Selector | Images Used | Test3 Acc CLS (%) | Test3 Acc Ens (%) "
        "| ECE CLS (%) | MCE CLS (%) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for key in ranked_keys:
        r = results[key]
        bold = "**" if key == winner_key else ""
        lines.append(f"| {bold}{key}{bold} | {r['images_used']} | "
                     f"{bold}{r['acc_cls_test3']:.2f}{bold} | {bold}{r['acc_ensembled_test3']:.2f}{bold} | "
                     f"{r['calib_cls_test3']['ece']:.2f} | {r['calib_cls_test3']['mce']:.2f} |")

    lines += [
        "",
        "### Table 2: Test4 (same row order as Table 1)",
        "",
        "| Selector | Test4 Acc CLS (%) | Test4 Acc Ens (%) |",
        "| --- | --- | --- |",
    ]
    for key in ranked_keys:
        r = results[key]
        bold = "**" if key == winner_key else ""
        lines.append(f"| {bold}{key}{bold} | {bold}{r['acc_cls_test4']:.2f}{bold} | "
                     f"{bold}{r['acc_ensembled_test4']:.2f}{bold} |")

    # --- Reliability diagrams (Test3, CLS-only) -------------------------------
    n_panels = max(len(present_keys), 1)
    fig = plt.figure(figsize=(3.0 * n_panels, 6.6), dpi=150)
    gs = fig.add_gridspec(2, n_panels, height_ratios=[3.2, 1], hspace=0.28, wspace=0.3)
    cmap = plt.get_cmap("tab10")
    for col, key in enumerate(present_keys):
        ax_main = fig.add_subplot(gs[0, col])
        ax_hist = fig.add_subplot(gs[1, col])
        raw_title = ("★ " if key == PRIMARY_SELECTOR else "") + key
        title = "\n".join(textwrap.wrap(raw_title, width=16))
        plot_single_diagram(ax_main, ax_hist, results[key]["calib_cls_test3"], title,
                             bar_color=cmap(col % 10), show_ylabel=(col == 0))
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig_path = os.path.join(run_dir, "reliability_diagrams.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved reliability diagrams to {fig_path}")

    rel_fig_path = os.path.relpath(fig_path, os.path.join(PROJECT_ROOT, "results"))
    lines += [
        "",
        "### Reliability Diagrams (Test3, CLS-only)",
        "",
        f"![Reliability diagrams]({rel_fig_path})",
        f"_Run directory: `{os.path.relpath(run_dir, PROJECT_ROOT)}`_",
    ]
    table_md = "\n".join(lines)

    # --- calibration.csv (Test3 + Test4 accuracy, Test3 calibration) --------
    csv_path = os.path.join(run_dir, "calibration.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["selector", "images_used",
                          "acc_cls_test3", "acc_ensembled_test3",
                          "acc_cls_test4", "acc_ensembled_test4",
                          "ece_cls_test3", "mce_cls_test3",
                          "ece_ensembled_test3", "mce_ensembled_test3"])
        for key in present_keys:
            r = results[key]
            writer.writerow([key, r["images_used"],
                              f"{r['acc_cls_test3']:.4f}", f"{r['acc_ensembled_test3']:.4f}",
                              f"{r['acc_cls_test4']:.4f}", f"{r['acc_ensembled_test4']:.4f}",
                              f"{r['calib_cls_test3']['ece']:.4f}", f"{r['calib_cls_test3']['mce']:.4f}",
                              f"{r['calib_ensembled_test3']['ece']:.4f}", f"{r['calib_ensembled_test3']['mce']:.4f}"])
    print(f"Saved calibration CSV to {csv_path}")

    print("\n" + "=" * 88)
    print(table_md)
    print("=" * 88)

    out_md = os.path.join(PROJECT_ROOT, "results", "clamm_patchconsist_patch_selector_ablation.md")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w") as f:
        f.write(table_md + "\n")
    print(f"\nSaved ablation table to {out_md}")

    out_pkl = os.path.join(PROJECT_ROOT, "data", "clamm_patchconsist_patch_selector_ablation_summary.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump({
            "config": {k: getattr(args, k) for k in [
                "seed", "model_seed", "subsample_seed", "labeled_frac", "subsample_balance",
                "head_config", "final_epochs", "lr", "lambda_u", "lambda_patch", "mlp_hidden_dim",
                "mlp_dropout", "labeled_batch_size", "unlabeled_batch_size",
                "patch_labeled_batch_size", "calib_bins",
            ]},
            "gates": gates,
            "gate_params_source": gate_source,
            "results": {k: results[k] for k in DISPLAY_ORDER if k in results},
        }, f)
    print(f"Saved ablation summary to {out_pkl}")


if __name__ == "__main__":
    main()
