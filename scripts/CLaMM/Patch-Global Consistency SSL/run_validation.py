import os
import sys
import csv
import json
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

CLAMM_ROOT = os.path.join(PROJECT_ROOT, "data", "CLaMM")
CLAMM_SPLITS_DIR = os.path.join(CLAMM_ROOT, "splits")
CLAMM_PATCH_CACHE = os.path.join(PROJECT_ROOT, "data", "clamm_patch_embeddings.pkl")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "results", "plots")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
N_CLASSES = 15

CENTURY_NAMES = {
    1: "7th-8th",  2: "8th-9th",   3: "9th-10th",  4: "10th-11th",
    5: "11th-12th", 6: "12th-13th", 7: "13th",       8: "13th-14th",
    9: "14th",     10: "14th-15th", 11: "15th",      12: "15th-16th",
    13: "16th",    14: "16th-17th", 15: "17th",
}


def _latest_skyline_linear_dino_run():
    runs_dir = os.path.join(PROJECT_ROOT, "runs", "CLaMM")
    if not os.path.isdir(runs_dir):
        return None
    candidates = sorted(
        [d for d in os.listdir(runs_dir) if d.startswith("clamm_skyline_linear_dino")],
        reverse=True
    )
    return os.path.join(runs_dir, candidates[0]) if candidates else None


def load_clamm_split(seed=42, val_frac=0.50):
    val_pct = int(round(val_frac * 100))
    path = os.path.join(CLAMM_SPLITS_DIR, f"split_seed{seed}_val{val_pct}.json")
    if not os.path.exists(path):
        print(f"Error: split file not found at {path}. Run create_splits.py first.")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def items_from_records(records):
    return [(r["image_path"], r["date_type"] - 1) for r in records]


def subsample_gold(label_groups, frac, seed, balance=False):
    rng = random.Random(seed)
    if balance:
        n_total = sum(len(v) for v in label_groups.values())
        n_present = sum(1 for v in label_groups.values() if v)
        target = max(1, int(n_total * frac))
        per_cls = (target // n_present) if n_present else 0
    gold, unlabelled = [], []
    for items in label_groups.values():
        shuffled = list(items)
        rng.shuffle(shuffled)
        take = min(len(shuffled), per_cls) if balance else max(1, int(len(shuffled) * frac))
        gold.extend(shuffled[:take])
        unlabelled.extend(shuffled[take:])
    return gold, unlabelled


def compute_omega(p_global, p_patches, s, T=10, eps=1e-8, seed=42):
    np.random.seed(seed)
    n_patches = p_patches.shape[0]
    omegas = []
    for _ in range(T):
        indices = np.random.choice(n_patches, size=min(s, n_patches), replace=False)
        sampled = p_patches[indices]
        kl = (p_global * (torch.log(p_global + eps) - torch.log(sampled + eps))).sum(dim=-1)
        omegas.append(kl.mean().item())
    return np.mean(omegas)


def print_split_summary(gold_items, unlabelled_items, val_items, test3_items, test4_items):
    from collections import Counter
    def _c(items):
        cnt = Counter(x[1] for x in (items or []))
        return {i: cnt.get(i, 0) for i in range(N_CLASSES)}
    g, u, v, t3, t4 = _c(gold_items), _c(unlabelled_items), _c(val_items), _c(test3_items), _c(test4_items)
    sep = "-" * 58
    print("\n=== Per-Class Sample Counts ===")
    print(f"  {'ID':<4} {'Century':<14} {'Gold':<8} {'Unlbl':<8} {'Val':<8} {'Test3':<8} {'Test4'}")
    print(f"  {sep}")
    for i in range(N_CLASSES):
        print(f"  {i+1:<4} {CENTURY_NAMES[i+1]:<14} {g[i]:<8} {u[i]:<8} {v[i]:<8} {t3[i]:<8} {t4[i]}")
    print(f"  {sep}")
    print(f"  {'TOTAL':<18} {sum(g.values()):<8} {sum(u.values()):<8} {sum(v.values()):<8} {sum(t3.values()):<8} {sum(t4.values())}")
    print("===============================\n")


def main():
    import argparse

    _default_skyline = _latest_skyline_linear_dino_run() or os.path.join(PROJECT_ROOT, "runs", "CLaMM", "clamm_skyline_linear_dino")

    parser = argparse.ArgumentParser(description="Validate patch-global Omega scores on CLaMM gold train split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation (default: 0.50). Must match the value used in create_splits.py.")
    parser.add_argument("--labeled_frac", type=float, default=0.10)
    parser.add_argument("--subsample_seed", type=int, default=42)
    parser.add_argument("--subsample_balance", choices=["proportional", "balanced"], default="proportional")
    parser.add_argument("--skyline_run", type=str, default=_default_skyline)
    parser.add_argument("--checkpoint_name", type=str, default="checkpoint_best.pt")
    parser.add_argument("--s_values", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256])
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args()

    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    split_data = load_clamm_split(args.seed, args.val_frac)
    all_train_items = items_from_records(split_data["train"])

    label_groups = {}
    for item in all_train_items:
        label_groups.setdefault(item[1], []).append(item)

    gold_items, _ = subsample_gold(
        label_groups, args.labeled_frac, args.subsample_seed,
        balance=(args.subsample_balance == "balanced"))

    print_split_summary(gold_items, [], [], [], [])

    if not os.path.exists(CLAMM_PATCH_CACHE):
        print(f"Error: Patch embeddings cache not found at {CLAMM_PATCH_CACHE}.")
        print("Run train_patchconsist.py first (it will extract and cache embeddings).")
        sys.exit(1)

    print(f"Loading cached patch embeddings from {CLAMM_PATCH_CACHE}...")
    with open(CLAMM_PATCH_CACHE, "rb") as f:
        patch_cache = pickle.load(f)

    checkpoint_path = os.path.join(args.skyline_run, args.checkpoint_name)

    # Store outputs directly inside the skyline run directory
    ARTIFACTS_DIR = os.path.abspath(args.skyline_run)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}.")
        sys.exit(1)

    head = nn.Linear(768, N_CLASSES)
    head.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    head.to(device)
    head.eval()
    print(f"Loaded checkpoint from {checkpoint_path}")

    results = []
    for path, lbl in gold_items:
        if path not in patch_cache:
            continue
        emb = patch_cache[path]
        cls_token = torch.tensor(emb["cls_token"], dtype=torch.float32).to(device)
        patch_tokens = torch.tensor(emb["patch_tokens"], dtype=torch.float32).to(device)

        with torch.no_grad():
            p_global = F.softmax(head(cls_token), dim=-1)
            p_patches = F.softmax(head(patch_tokens), dim=-1)

        correct = (p_global.argmax().item() == lbl)

        omega_scores = {s: compute_omega(p_global, p_patches, s, T=10, seed=42) for s in args.s_values}

        results.append({"image_path": path, "true_label": lbl, "correct": correct, "omega_scores": omega_scores})

    print(f"Computed Omega scores for {len(results)} gold images.")
    n_correct = sum(1 for r in results if r["correct"])
    print(f"Accuracy on gold train set: {n_correct}/{len(results)} = {n_correct / len(results) * 100:.2f}%")

    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13,
                          "grid.color": "#e2e8f0", "grid.linewidth": 0.8})

    metrics_summary = {}

    for s in args.s_values:
        correct_omegas = [r["omega_scores"][s] for r in results if r["correct"]]
        incorrect_omegas = [r["omega_scores"][s] for r in results if not r["correct"]]

        mean_correct = np.mean(correct_omegas) if correct_omegas else 0.0
        mean_incorrect = np.mean(incorrect_omegas) if incorrect_omegas else 0.0
        separation = mean_incorrect - mean_correct

        y_true = [1 if not r["correct"] else 0 for r in results]
        scores = [r["omega_scores"][s] for r in results]
        auroc = roc_auc_score(y_true, scores) if len(set(y_true)) > 1 else float("nan")

        metrics_summary[s] = {"auroc": auroc, "mean_correct": mean_correct,
                               "mean_incorrect": mean_incorrect, "separation": separation}

        plt.figure(figsize=(7, 5))
        plt.grid(True, linestyle="--", alpha=0.5)

        if len(correct_omegas) > 1:
            kde_corr = gaussian_kde(correct_omegas)
            x_corr = np.linspace(min(correct_omegas) - 0.2, max(correct_omegas) + 0.2, 200)
            plt.plot(x_corr, kde_corr(x_corr), color="#10b981",
                     label=f"Correct (Mean={mean_correct:.4f})", linewidth=2.5)
            plt.fill_between(x_corr, kde_corr(x_corr), color="#10b981", alpha=0.3)
        else:
            plt.hist(correct_omegas, bins=10, color="#10b981", alpha=0.4,
                     label=f"Correct (Mean={mean_correct:.4f})")

        if len(incorrect_omegas) > 1:
            kde_inc = gaussian_kde(incorrect_omegas)
            x_inc = np.linspace(min(incorrect_omegas) - 0.2, max(incorrect_omegas) + 0.2, 200)
            plt.plot(x_inc, kde_inc(x_inc), color="#f43f5e",
                     label=f"Misclassified (Mean={mean_incorrect:.4f})", linewidth=2.5)
            plt.fill_between(x_inc, kde_inc(x_inc), color="#f43f5e", alpha=0.3)
        else:
            plt.hist(incorrect_omegas, bins=10, color="#f43f5e", alpha=0.4,
                     label=f"Misclassified (Mean={mean_incorrect:.4f})")

        plt.title(f"CLaMM Patch-Global Consistency $\\Omega_{{{s}}}$ Distribution (s={s})")
        plt.xlabel(f"Consistency Score $\\Omega_{{{s}}}$")
        plt.ylabel("Density")
        plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
        plt.tight_layout()
        plt.savefig(os.path.join(ARTIFACTS_DIR, f"clamm_omega_distribution_s{s}.png"), dpi=300)
        plt.close()
        print(f"Saved distribution plot for s={s}")

    aurocs = [metrics_summary[s]["auroc"] for s in args.s_values]
    plt.figure(figsize=(7, 5))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.plot(args.s_values, aurocs, marker="o", color="#3b82f6", linewidth=2.5, markersize=8)
    plt.xscale("log", base=2)
    plt.xticks(args.s_values, [str(s) for s in args.s_values])
    plt.xlabel("Number of sampled patches (s)")
    plt.ylabel("AUROC Score (Predicting Errors)")
    plt.title("CLaMM Error Prediction Performance (AUROC vs. $s$)")
    plt.ylim(0.4, 1.0)
    plt.axhline(0.6, color="#10b981", linestyle="--", alpha=0.7, label="Success Threshold (0.60)")
    plt.axhline(0.55, color="#f43f5e", linestyle="--", alpha=0.7, label="Failure Threshold (0.55)")
    plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, "clamm_auroc_vs_s.png"), dpi=300)
    plt.close()
    print("Saved AUROC vs s curve")

    print("\n" + "=" * 80)
    print("CLaMM VALIDATION SUMMARY")
    print("=" * 80)
    print(f"| {'s':>5} | {'AUROC':>7} | {'Mean Omega Correct':>18} | {'Mean Omega Incorrect':>20} | {'Separation':>12} |")
    print(f"|{'-'*7}|{'-'*9}|{'-'*20}|{'-'*22}|{'-'*14}|")
    for s in args.s_values:
        m = metrics_summary[s]
        print(f"| {s:>5} | {m['auroc']:>7.4f} | {m['mean_correct']:>18.6f} | {m['mean_incorrect']:>20.6f} | {m['separation']:>12.6f} |")

    auroc_table_path = os.path.join(args.skyline_run, "auroc_table.csv")
    with open(auroc_table_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["s", "AUROC", "Omega_Correct", "Omega_Incorrect", "Separation"])
        for s in args.s_values:
            m = metrics_summary[s]
            writer.writerow([s, f"{m['auroc']:.4f}", f"{m['mean_correct']:.3f}", f"{m['mean_incorrect']:.3f}", f"{m['separation']:.3f}"])
    print(f"Saved AUROC table to {auroc_table_path}")

    success = any(
        not np.isnan(metrics_summary[s]["auroc"]) and
        metrics_summary[s]["auroc"] > 0.60 and
        metrics_summary[s]["separation"] > 0
        for s in args.s_values
    )
    print("\nConclusion:")
    if success:
        print("Omega separation observed -- proceed to retrain_and_validate.py")
    else:
        print("No Omega separation -- patch head may need retraining (run retrain_and_validate.py)")
    print("=" * 80)

    summary = {
        "seed": args.seed, "labeled_frac": args.labeled_frac,
        "n_gold": len(results), "gold_accuracy": n_correct / len(results) * 100,
        "metrics_summary": {s: metrics_summary[s] for s in args.s_values},
        "success": success,
    }
    with open(os.path.join(PROJECT_ROOT, "data", "clamm_validation_summary.pkl"), "wb") as f:
        pickle.dump(summary, f)
    print(f"\nSummary saved to data/clamm_validation_summary.pkl")


if __name__ == "__main__":
    main()
