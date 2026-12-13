import os
import sys
import json
import pickle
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


def run_analysis(test_items, patch_cache, h_patch, h_cls, device, s_values, suffix, title_prefix):
    results = []
    for path, lbl in test_items:
        if path not in patch_cache:
            continue
        emb = patch_cache[path]
        cls_tok = torch.tensor(emb["cls_token"], dtype=torch.float32).to(device)
        pat_toks = torch.tensor(emb["patch_tokens"], dtype=torch.float32).to(device)

        with torch.no_grad():
            p_global = F.softmax(h_cls(cls_tok), dim=-1)
            p_patches = F.softmax(h_patch(pat_toks), dim=-1)

        correct = (p_global.argmax().item() == lbl)
        omega_scores = {s: compute_omega(p_global, p_patches, s, T=10, seed=42) for s in s_values}
        results.append({"true_label": lbl, "correct": correct, "omega_scores": omega_scores})

    n_correct = sum(1 for r in results if r["correct"])
    test_acc = n_correct / len(results) * 100 if results else 0.0
    print(f"[{suffix}] Computed Omega for {len(results)} images. Accuracy: {test_acc:.2f}%")

    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13,
                          "grid.color": "#e2e8f0", "grid.linewidth": 0.8})

    metrics_summary = {}
    for s in s_values:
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

        plt.title(f"{title_prefix} Consistency $\\Omega_{{{s}}}$ Distribution (s={s})")
        plt.xlabel(f"Consistency Score $\\Omega_{{{s}}}$")
        plt.ylabel("Density")
        plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
        plt.tight_layout()
        plt.savefig(os.path.join(ARTIFACTS_DIR, f"clamm_omega_distribution_{suffix}_s{s}.png"), dpi=300)
        plt.close()

    aurocs = [metrics_summary[s]["auroc"] for s in s_values]
    plt.figure(figsize=(7, 5))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.plot(s_values, aurocs, marker="o", color="#3b82f6", linewidth=2.5, markersize=8, label="AUROC score")
    plt.xscale("log", base=2)
    plt.xticks(s_values, [str(s) for s in s_values])
    plt.xlabel("Number of sampled patches (s)")
    plt.ylabel("AUROC Score (Predicting Errors)")
    plt.title(f"{title_prefix} Error Prediction (AUROC vs. $s$)")
    plt.ylim(0.4, 1.0)
    plt.axhline(0.6, color="#10b981", linestyle="--", alpha=0.7, label="Success Threshold (0.60)")
    plt.axhline(0.55, color="#f43f5e", linestyle="--", alpha=0.7, label="Failure Threshold (0.55)")
    plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, f"clamm_auroc_vs_s_{suffix}.png"), dpi=300)
    plt.close()

    print(f"\n[{suffix}] OMEGA SUMMARY")
    print(f"| {'s':>5} | {'AUROC':>7} | {'Mean Omega Correct':>18} | {'Mean Omega Incorrect':>20} | {'Separation':>12} |")
    print(f"|{'-'*7}|{'-'*9}|{'-'*20}|{'-'*22}|{'-'*14}|")
    for s in s_values:
        m = metrics_summary[s]
        print(f"| {s:>5} | {m['auroc']:>7.4f} | {m['mean_correct']:>18.6f} | {m['mean_incorrect']:>20.6f} | {m['separation']:>12.6f} |")

    return test_acc, metrics_summary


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

    parser = argparse.ArgumentParser(description="CLaMM test set patch-global consistency analysis (Test3 + Test4).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation (default: 0.50). Must match the value used in create_splits.py.")
    parser.add_argument("--skyline_run", type=str, default=_default_skyline)
    parser.add_argument("--checkpoint_patch", type=str, default="checkpoint_patch.pt")
    parser.add_argument("--checkpoint_cls", type=str, default="checkpoint_cls.pt")
    parser.add_argument("--s_values", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256])
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args()

    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    split_data = load_clamm_split(args.seed, args.val_frac)
    test3_items = items_from_records(split_data["test3"])
    test4_items = items_from_records(split_data["test4"])
    print_split_summary([], [], [], test3_items, test4_items)

    if not os.path.exists(CLAMM_PATCH_CACHE):
        print(f"Error: Patch embeddings cache not found at {CLAMM_PATCH_CACHE}.")
        print("Run train_patchconsist.py first.")
        sys.exit(1)

    print(f"Loading cached patch embeddings from {CLAMM_PATCH_CACHE}...")
    with open(CLAMM_PATCH_CACHE, "rb") as f:
        patch_cache = pickle.load(f)

    checkpoint_patch_path = os.path.join(args.skyline_run, args.checkpoint_patch)
    checkpoint_cls_path = os.path.join(args.skyline_run, args.checkpoint_cls)

    if not os.path.exists(checkpoint_patch_path):
        print(f"Error: checkpoint_patch not found at {checkpoint_patch_path}")
        print("Run retrain_and_validate.py first.")
        sys.exit(1)
    if not os.path.exists(checkpoint_cls_path):
        print(f"Error: checkpoint_cls not found at {checkpoint_cls_path}")
        print("Run retrain_and_validate.py first.")
        sys.exit(1)

    h_patch = nn.Linear(768, N_CLASSES).to(device)
    h_patch.load_state_dict(torch.load(checkpoint_patch_path, map_location=device))
    h_patch.eval()

    h_cls = nn.Linear(768, N_CLASSES).to(device)
    h_cls.load_state_dict(torch.load(checkpoint_cls_path, map_location=device))
    h_cls.eval()
    print("Loaded checkpoint_patch and checkpoint_cls.")

    test3_acc, test3_metrics = run_analysis(
        test3_items, patch_cache, h_patch, h_cls, device, args.s_values,
        suffix="test3", title_prefix="CLaMM Task 3 Test")

    test4_acc, test4_metrics = run_analysis(
        test4_items, patch_cache, h_patch, h_cls, device, args.s_values,
        suffix="test4", title_prefix="CLaMM Task 4 Test")

    print("\n" + "=" * 80)
    print("CLaMM TEST SPLIT OMEGA SUMMARY")
    print("=" * 80)
    print(f"Task 3 Test accuracy: {test3_acc:.2f}%")
    print(f"Task 4 Test accuracy: {test4_acc:.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
