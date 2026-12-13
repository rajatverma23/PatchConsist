"""
Classification-head ablation for PatchConsist on GBM-9.

Ablates two orthogonal axes of the classification head that gets fine-tuned on
top of frozen DINOv2 features in train_patchconsist.py:

  - head-sharing : one head scores both the CLS token and the sampled patch
                    tokens ("shared", today's actual behavior), vs. two
                    independent heads h_cls/h_patch trained together in the
                    same loop ("separate_joint").
  - architecture  : today's linear probe, initialized from a pretrained
                    skyline checkpoint ("pretrained"), vs. a small new MLP
                    head that cannot reuse that checkpoint (shape mismatch)
                    and is trained fully from scratch ("mlp").

Configurations (CONFIGS, each a `share` x `arch` pair):
  EXP1  shared_pretrained          : today's baseline.
  EXP2  separate_joint_pretrained  : h_cls + h_patch, both checkpoint-init,
                                      jointly fine-tuned.
  EXP3  shared_mlp                 : one MLP head, both roles, random init.
  EXP4  separate_joint_mlp         : h_cls + h_patch, both MLPs, random init,
                                      jointly fine-tuned.

All 4 configs share the same --final_epochs budget even though EXP3/EXP4
train from random init while EXP1/EXP2 start from an already-converged
checkpoint -- an accepted, documented confound (not corrected for), to keep
the ablation simple to run.

Reuses helpers from train_patchconsist.py (dataset classes, compute_omega_batch,
extract_all_embeddings, evaluate_per_class, evaluate_ensembled, count_utilization,
evaluate_calibration, plot_single_diagram, _resolve_gates, MLPHead, DualLinearHead,
PATCH_SELECTORS, load_gbm9_project_splits) so the ablation stays faithful to the
full method. train_patchconsist.py provides the shared experiment helpers.

Run from the repo root:
  python "scripts/GBM-9/Patch-Global Consistency SSL/run_ablation_head.py" --labeled_frac 0.75 \
      --balance proportional --skyline-run runs/GBM-9/old-exps/seed42_ss42/skyline_linear_dino_frac0.90_20260618_200557
"""
import os
import sys
import csv
import pickle
import datetime
import argparse
import textwrap

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_patchconsist import (  # noqa: E402
    PROJECT_ROOT,
    PATCH_SELECTORS,
    CONFIGS,
    load_gbm9_project_splits,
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
    _century_counts,
)

import torch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from torch.utils.data import DataLoader, WeightedRandomSampler  # noqa: E402


DISPLAY_ORDER = ["shared_pretrained", "separate_joint_pretrained", "shared_mlp", "separate_joint_mlp"]
# Primary proposed config (mirrors DTD's run_ablation_head.py convention -- bolded in the report).
PRIMARY_CONFIG = "separate_joint_pretrained"


def main():
    parser = argparse.ArgumentParser(description="PatchConsist classification-head ablation (GBM-9).")
    parser.add_argument("--model_seed", type=int, default=42, help="Random seed for model training.")
    parser.add_argument("--sample_seed", type=int, default=42, help="Seed for gold/unlabelled sub-sampling within the train split.")
    parser.add_argument("--skyline-run", type=str, required=True,
                         help="Path to a skyline run directory containing the pre-trained "
                              "linear-probe checkpoint. Required for all configs; ignored "
                              "(with a log line) by MLP-arch configs, which cannot load it "
                              "(shape mismatch).")
    parser.add_argument("--checkpoint-name", type=str, default="checkpoint_best.pt",
                         help="Checkpoint filename inside the skyline run directory.")
    parser.add_argument("--labeled_frac", type=float, default=0.75,
                         help="Fraction of train split used as labeled gold (GBM-9's established Table-3 protocol default).")
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional",
                         help="Labeled sub-sampling mode within the train split.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for the classification head.")
    parser.add_argument("--final_epochs", type=int, default=10,
                         help="Training epochs -- shared across all 4 configs (matches "
                              "train_patchconsist.py's own main-pipeline default).")
    parser.add_argument("--lambda_u", type=float, default=1.0, help="Weight for the unsupervised consistency loss (L_u).")
    parser.add_argument("--labeled_batch_size", type=int, default=16, help="Batch size for the labeled loader.")
    parser.add_argument("--unlabeled_batch_size", type=int, default=64, help="Batch size for the unlabeled loader.")
    parser.add_argument("--patch_selector", choices=list(PATCH_SELECTORS.keys()), default="legacy_random_with_replacement",
                         help="Patch sampling strategy, held fixed for this ablation (not swept as a third axis).")
    parser.add_argument("--s", type=int, default=None, help="Override auto-loaded/default Omega patch count s.")
    parser.add_argument("--tau", type=float, default=None, help="Override auto-loaded/default confidence gate tau.")
    parser.add_argument("--delta", type=float, default=None, help="Override auto-loaded/default Omega gate delta.")
    parser.add_argument("--lambda_omega", type=float, default=None, help="Override auto-loaded/default L_omega weight.")
    parser.add_argument("--calib_bins", type=int, default=10,
                         help="Number of confidence bins for ECE/MCE and reliability diagrams.")
    parser.add_argument("--mlp_hidden_dim", type=int, default=128)
    parser.add_argument("--mlp_dropout", type=float, default=0.1)
    parser.add_argument("--lambda_patch", type=float, default=1.0,
                         help="Weight of h_patch's gold patch CE loss in separate_joint configs.")
    parser.add_argument("--patch_labeled_batch_size", type=int, default=256)
    parser.add_argument("--gpu", type=int, default=None, help="GPU index to use.")
    parser.add_argument("--configs", nargs="+", default=None,
                         help="Subset of config keys to run (default: all). "
                              f"Choices: {list(CONFIGS.keys())}")
    args = parser.parse_args()

    set_seed(args.model_seed)
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    frac_tag = f"_frac{args.labeled_frac:.2f}" if args.labeled_frac < 1.0 else ""
    run_name = f"head_ablation_{args.balance}_mseed{args.model_seed}_sseed{args.sample_seed}{frac_tag}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "GBM-9", run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")

    checkpoint_cls = os.path.join(args.skyline_run, args.checkpoint_name)

    class_names, class_to_idx, db_images, train_db, val_db, test_db = load_gbm9_project_splits()
    n_classes = len(class_names)

    train_groups = {}
    for img in train_db:
        train_groups.setdefault(img.metadata["true_century"], []).append(img)

    gold_imgs, unlabelled_imgs = subsample_gold(
        train_groups, args.labeled_frac, args.sample_seed,
        balance=(args.balance == "balanced"))

    print("\n=== Dataset Split Summary ===")
    print(f"  Train (labeled gold): {len(gold_imgs)}")
    print(f"  Unlabelled pool: {len(unlabelled_imgs)}")
    print(f"  Validation: {len(val_db)}")
    print(f"  Test: {len(test_db)}")
    print("=============================\n")

    dino_cache = extract_all_embeddings(db_images, device)

    labeled_dataset = LabeledEmbeddingsDataset(gold_imgs, class_to_idx, dino_cache)
    unlabeled_dataset = UnlabeledEmbeddingsDataset(unlabelled_imgs, dino_cache)
    labeled_loader = DataLoader(labeled_dataset, batch_size=args.labeled_batch_size,
                                 shuffle=True, drop_last=False)
    unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=args.unlabeled_batch_size,
                                   shuffle=True, drop_last=False)

    if len(labeled_loader) == 0 or len(unlabeled_loader) == 0:
        print(f"Error: empty loader (labeled={len(gold_imgs)}, unlabeled={len(unlabelled_imgs)}).")
        sys.exit(1)

    labeled_labels_t = torch.tensor([class_to_idx[img.metadata["true_century"]] for img in gold_imgs], dtype=torch.long)
    class_counts = torch.bincount(labeled_labels_t, minlength=n_classes)
    class_weights = 1.0 / (class_counts.float() + 1e-8)
    class_weights = (class_weights / class_weights.sum() * n_classes).to(device)

    # Gold-patch supervision for h_patch in the separate_joint configs.
    patch_features, patch_labels = build_patch_supervision_arrays(gold_imgs, class_to_idx, dino_cache)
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
    selector = PATCH_SELECTORS[args.patch_selector]()
    print(f"Patch selector: {selector.name} (held fixed for this ablation)")

    gates, gate_source = _resolve_gates(args)
    print(f"Gate hyperparams: {gates} (source: {gate_source})")

    ctx = dict(
        args=args, device=device, n_classes=n_classes, checkpoint_cls=checkpoint_cls,
        labeled_loader=labeled_loader, class_weights=class_weights,
        patch_labeled_loader=patch_labeled_loader, patch_class_weights=patch_class_weights,
        backbone=backbone, strong_transform=strong_transform,
    )

    selected = args.configs or DISPLAY_ORDER
    for key in selected:
        if key not in CONFIGS:
            print(f"Error: unknown config '{key}'. Choices: {list(CONFIGS.keys())}")
            sys.exit(1)

    results = {}
    for key in [k for k in DISPLAY_ORDER if k in selected]:
        cfg = CONFIGS[key]
        print(f"\n>>> Running config: {cfg['label']} ({key})")
        head = train_one_config(cfg, ctx, selector, gates["s"], gates["tau"], gates["delta"],
                                 gates["lambda_omega"], epochs=args.final_epochs,
                                 unlabeled_loader=unlabeled_loader)

        acc_cls, per_class_acc = evaluate_per_class(head, test_db, class_names, class_to_idx, dino_cache, device)
        acc_ensembled = evaluate_ensembled(head, test_db, class_to_idx, dino_cache, device)
        images_used = count_utilization(head, unlabelled_imgs, dino_cache, backbone, device,
                                         selector, gates["s"], gates["tau"], gates["delta"])
        calib_cls = evaluate_calibration(head, test_db, class_to_idx, dino_cache, device,
                                          mode="cls", num_bins=args.calib_bins)
        calib_ensembled = evaluate_calibration(head, test_db, class_to_idx, dino_cache, device,
                                                mode="ensembled", num_bins=args.calib_bins)

        results[key] = {"images_used": images_used, "acc_cls": acc_cls, "acc_ensembled": acc_ensembled,
                         "per_class_acc": per_class_acc, "calib_cls": calib_cls, "calib_ensembled": calib_ensembled}
        print(f"    Images Used: {images_used} | Test Acc CLS-only: {acc_cls:.2f}% | "
              f"Test Acc Ensembled: {acc_ensembled:.2f}%")
        print(f"    Calibration CLS-only: ECE={calib_cls['ece']:.2f}% MCE={calib_cls['mce']:.2f}% | "
              f"Calibration Ensembled: ECE={calib_ensembled['ece']:.2f}% MCE={calib_ensembled['mce']:.2f}%")
        print(f"    Per-class Test Accuracy CLS-only ({cfg['label']}):")
        for cls in class_names:
            print(f"      {cls:<25}: {per_class_acc[cls]:.2f}%")

    # --- Report -----------------------------------------------------------
    lines = [
        "## PatchConsist Classification-Head Ablation (GBM-9)",
        f"_labeled_frac={args.labeled_frac}, balance={args.balance}, "
        f"patch_selector={args.patch_selector}; gates: s={gates['s']} tau={gates['tau']} "
        f"delta={gates['delta']} lambda_omega={gates['lambda_omega']} (source: {gate_source}); "
        f"mlp_hidden_dim={args.mlp_hidden_dim}, mlp_dropout={args.mlp_dropout}. "
        f"All configs share --final_epochs={args.final_epochs} despite shared_mlp/"
        f"separate_joint_mlp training from random init (not a converged checkpoint like the "
        f"*_pretrained configs) -- documented confound, not corrected for._",
        "",
        "| Configuration | Images Used | Test Acc CLS-only (%) | Test Acc Ensembled (%) "
        "| ECE CLS (%) | MCE CLS (%) | ECE Ens (%) | MCE Ens (%) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key in DISPLAY_ORDER:
        if key not in results:
            continue
        r = results[key]
        label = CONFIGS[key]["label"]
        bold = "**" if key == PRIMARY_CONFIG else ""
        lines.append(f"| {bold}{label}{bold} | {r['images_used']} | "
                     f"{bold}{r['acc_cls']:.2f}{bold} | {bold}{r['acc_ensembled']:.2f}{bold} | "
                     f"{r['calib_cls']['ece']:.2f} | {r['calib_cls']['mce']:.2f} | "
                     f"{r['calib_ensembled']['ece']:.2f} | {r['calib_ensembled']['mce']:.2f} |")

    present_keys = [k for k in DISPLAY_ORDER if k in results]
    lines += [
        "",
        "### Per-class Test Accuracy (CLS-only, %)",
        "",
        "| Class | " + " | ".join(CONFIGS[k]["label"] for k in present_keys) + " |",
        "| --- | " + " | ".join(["---"] * len(present_keys)) + " |",
    ]
    for cls in class_names:
        row = " | ".join(f"{results[k]['per_class_acc'][cls]:.2f}" for k in present_keys)
        lines.append(f"| {cls} | {row} |")

    # --- Reliability diagrams (CLS-only) -----------------------------------
    palette = {"shared_pretrained": "#2563eb", "separate_joint_pretrained": "#059669",
               "shared_mlp": "#d97706", "separate_joint_mlp": "#7c3aed"}
    n_panels = len(present_keys)
    fig = plt.figure(figsize=(4.6 * n_panels, 6.6), dpi=150)
    gs = fig.add_gridspec(2, n_panels, height_ratios=[3.2, 1], hspace=0.28, wspace=0.28)
    for col, key in enumerate(present_keys):
        ax_main = fig.add_subplot(gs[0, col])
        ax_hist = fig.add_subplot(gs[1, col])
        raw_title = ("★ " if key == PRIMARY_CONFIG else "") + CONFIGS[key]["label"]
        title = "\n".join(textwrap.wrap(raw_title, width=24))
        plot_single_diagram(ax_main, ax_hist, results[key]["calib_cls"], title,
                             bar_color=palette.get(key, "#2563eb"), show_ylabel=(col == 0))
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig_path = os.path.join(run_dir, "reliability_diagrams.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved reliability diagrams to {fig_path}")

    rel_fig_path = os.path.relpath(fig_path, os.path.join(PROJECT_ROOT, "results"))
    lines += [
        "",
        "### Reliability Diagrams (CLS-only)",
        "",
        f"![Reliability diagrams]({rel_fig_path})",
        f"_Run directory: `{os.path.relpath(run_dir, PROJECT_ROOT)}`_",
    ]
    table_md = "\n".join(lines)

    # --- ECE/MCE CSV ---------------------------------------------------------
    csv_path = os.path.join(run_dir, "calibration.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "label", "images_used", "acc_cls", "acc_ensembled",
                          "ece_cls", "mce_cls", "ece_ensembled", "mce_ensembled"])
        for key in present_keys:
            r = results[key]
            writer.writerow([key, CONFIGS[key]["label"], r["images_used"],
                              f"{r['acc_cls']:.4f}", f"{r['acc_ensembled']:.4f}",
                              f"{r['calib_cls']['ece']:.4f}", f"{r['calib_cls']['mce']:.4f}",
                              f"{r['calib_ensembled']['ece']:.4f}", f"{r['calib_ensembled']['mce']:.4f}"])
    print(f"Saved ECE/MCE CSV to {csv_path}")

    print("\n" + "=" * 88)
    print(table_md)
    print("=" * 88)

    out_md = os.path.join(PROJECT_ROOT, "results", "patchconsist_head_ablation.md")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w") as f:
        f.write(table_md + "\n")
    print(f"\nSaved ablation table to {out_md}")

    out_pkl = os.path.join(PROJECT_ROOT, "data", "patchconsist_head_ablation_summary.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump({
            "config": {k: getattr(args, k) for k in [
                "model_seed", "sample_seed", "labeled_frac", "balance", "patch_selector",
                "final_epochs", "lr", "lambda_u", "lambda_patch", "mlp_hidden_dim", "mlp_dropout",
                "labeled_batch_size", "unlabeled_batch_size", "patch_labeled_batch_size", "calib_bins",
            ]},
            "gates": gates,
            "gate_params_source": gate_source,
            "results": {k: results[k] for k in DISPLAY_ORDER if k in results},
        }, f)
    print(f"Saved ablation summary to {out_pkl}")


if __name__ == "__main__":
    main()
