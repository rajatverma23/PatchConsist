import os
import sys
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

DTD_ROOT = os.path.join(PROJECT_ROOT, "data/DTD")
DTD_IMAGES_DIR = os.path.join(DTD_ROOT, "images")
DTD_LABELS_DIR = os.path.join(DTD_ROOT, "labels")
DTD_PATCH_CACHE = os.path.join(PROJECT_ROOT, "data/dtd_patch_embeddings.pkl")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "results/plots")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def _latest_skyline_linear_dino_run():
    runs_dir = os.path.join(PROJECT_ROOT, "runs", "DTD")
    if not os.path.isdir(runs_dir):
        return None
    candidates = sorted(
        [d for d in os.listdir(runs_dir) if d.startswith("dtd_skyline_linear_dino")],
        reverse=True
    )
    return os.path.join(runs_dir, candidates[0]) if candidates else None


def get_class_names():
    return sorted([d for d in os.listdir(DTD_IMAGES_DIR)
                   if os.path.isdir(os.path.join(DTD_IMAGES_DIR, d))])


def load_dtd_split(split_n, partition):
    txt = os.path.join(DTD_LABELS_DIR, f"{partition}{split_n}.txt")
    with open(txt) as f:
        lines = [l.strip() for l in f if l.strip()]
    img_paths = [os.path.join(DTD_IMAGES_DIR, l) for l in lines]
    label_names = [l.split("/")[0] for l in lines]
    return img_paths, label_names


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


def main():
    import argparse

    _default_skyline = _latest_skyline_linear_dino_run() or os.path.join(PROJECT_ROOT, "runs", "DTD", "dtd_skyline_linear_dino")

    parser = argparse.ArgumentParser(description="Validate patch-global Omega scores on DTD gold train split.")
    parser.add_argument("--split", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--labeled_frac", type=float, default=0.10)
    parser.add_argument("--subsample_seed", type=int, default=42)
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional")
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

    class_names = get_class_names()
    n_classes = len(class_names)
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    train_paths, train_labels = load_dtd_split(args.split, "train")
    all_train_items = list(zip(train_paths, train_labels))

    label_groups = {}
    for item in all_train_items:
        label_groups.setdefault(item[1], []).append(item)

    gold_items, _ = subsample_gold(
        label_groups, args.labeled_frac, args.subsample_seed,
        balance=(args.balance == "balanced"))

    print(f"Gold train set size: {len(gold_items)}")

    if not os.path.exists(DTD_PATCH_CACHE):
        print(f"Error: Patch embeddings cache not found at {DTD_PATCH_CACHE}.")
        print("Run train_patchconsist.py first (it will extract and cache embeddings).")
        sys.exit(1)

    print(f"Loading cached patch embeddings from {DTD_PATCH_CACHE}...")
    with open(DTD_PATCH_CACHE, "rb") as f:
        patch_cache = pickle.load(f)

    checkpoint_path = os.path.join(args.skyline_run, args.checkpoint_name)
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}.")
        sys.exit(1)

    head = nn.Linear(768, n_classes)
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

        true_idx = class_to_idx[lbl]
        correct = (p_global.argmax().item() == true_idx)

        omega_scores = {}
        for s in args.s_values:
            omega_scores[s] = compute_omega(p_global, p_patches, s, T=10, seed=42)

        results.append({
            "image_path": path,
            "true_label": lbl,
            "correct": correct,
            "omega_scores": omega_scores,
        })

    print(f"Computed Omega scores for {len(results)} gold images.")
    n_correct = sum(1 for r in results if r["correct"])
    print(f"Accuracy on gold train set: {n_correct}/{len(results)} = {n_correct / len(results) * 100:.2f}%")

    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "figure.titlesize": 14,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.8,
    })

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

        metrics_summary[s] = {
            "auroc": auroc,
            "mean_correct": mean_correct,
            "mean_incorrect": mean_incorrect,
            "separation": separation,
        }

        plt.figure(figsize=(7, 5))
        plt.grid(True, linestyle="--", alpha=0.5)

        if len(correct_omegas) > 1:
            kde_corr = gaussian_kde(correct_omegas)
            x_corr = np.linspace(min(correct_omegas) - 0.2, max(correct_omegas) + 0.2, 200)
            y_corr = kde_corr(x_corr)
            plt.plot(x_corr, y_corr, color="#10b981", label=f"Correct (Mean={mean_correct:.4f})", linewidth=2.5)
            plt.fill_between(x_corr, y_corr, color="#10b981", alpha=0.3)
        else:
            plt.hist(correct_omegas, bins=10, color="#10b981", alpha=0.4, label=f"Correct (Mean={mean_correct:.4f})")

        if len(incorrect_omegas) > 1:
            kde_inc = gaussian_kde(incorrect_omegas)
            x_inc = np.linspace(min(incorrect_omegas) - 0.2, max(incorrect_omegas) + 0.2, 200)
            y_inc = kde_inc(x_inc)
            plt.plot(x_inc, y_inc, color="#f43f5e", label=f"Misclassified (Mean={mean_incorrect:.4f})", linewidth=2.5)
            plt.fill_between(x_inc, y_inc, color="#f43f5e", alpha=0.3)
        else:
            plt.hist(incorrect_omegas, bins=10, color="#f43f5e", alpha=0.4,
                     label=f"Misclassified (Mean={mean_incorrect:.4f})")

        plt.title(f"DTD Patch-Global Consistency $\\Omega_{{{s}}}$ Distribution (s={s})")
        plt.xlabel(f"Consistency Score $\\Omega_{{{s}}}$")
        plt.ylabel("Density")
        plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
        plt.tight_layout()

        plot_path = os.path.join(ARTIFACTS_DIR, f"dtd_omega_distribution_s{s}.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Saved distribution plot for s={s} to {plot_path}")

    aurocs = [metrics_summary[s]["auroc"] for s in args.s_values]
    plt.figure(figsize=(7, 5))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.plot(args.s_values, aurocs, marker="o", color="#3b82f6", linewidth=2.5, markersize=8, label="AUROC score")
    plt.xscale("log", base=2)
    plt.xticks(args.s_values, [str(s) for s in args.s_values])
    plt.xlabel("Number of sampled patches (s)")
    plt.ylabel("AUROC Score (Predicting Errors)")
    plt.title("DTD Error Prediction Performance (AUROC vs. $s$)")
    plt.ylim(0.4, 1.0)
    plt.axhline(0.6, color="#10b981", linestyle="--", alpha=0.7, label="Success Threshold (0.60)")
    plt.axhline(0.55, color="#f43f5e", linestyle="--", alpha=0.7, label="Failure Threshold (0.55)")
    plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    plt.tight_layout()

    auroc_plot_path = os.path.join(ARTIFACTS_DIR, "dtd_auroc_vs_s.png")
    plt.savefig(auroc_plot_path, dpi=300)
    plt.close()
    print(f"Saved AUROC vs s curve to {auroc_plot_path}")

    class_omegas = {cls: [] for cls in class_names}
    for r in results:
        class_omegas[r["true_label"]].append(r["omega_scores"][32])

    plot_data = [(cls, class_omegas[cls]) for cls in class_names if class_omegas[cls]]

    plt.figure(figsize=(20, 6))
    plt.grid(True, axis="y", linestyle="--", alpha=0.5)
    box = plt.boxplot(
        [d for _, d in plot_data],
        patch_artist=True,
        labels=[f"{cls}\n(N={len(d)})" for cls, d in plot_data],
        widths=0.6
    )

    palette = plt.cm.tab20.colors
    for i, (patch,) in enumerate(zip(box["boxes"])):
        patch.set_facecolor(palette[i % len(palette)])
        patch.set_edgecolor("#475569")
        patch.set_linewidth(1.2)
    for median in box["medians"]:
        median.set_color("#1e293b")
        median.set_linewidth(1.8)
    for whisker in box["whiskers"]:
        whisker.set_color("#64748b")
        whisker.set_linewidth(1.2)
    for cap in box["caps"]:
        cap.set_color("#64748b")
        cap.set_linewidth(1.2)

    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.xlabel("Texture Class")
    plt.ylabel("Consistency Score $\\Omega_{32}$")
    plt.title("DTD Distribution of $\\Omega_{32}$ across 47 Texture Classes (Gold Train)")
    plt.tight_layout()

    boxplot_path = os.path.join(ARTIFACTS_DIR, "dtd_per_class_omega_boxplot.png")
    plt.savefig(boxplot_path, dpi=300)
    plt.close()
    print(f"Saved per-class boxplot to {boxplot_path}")

    omega_32s = [r["omega_scores"][32] for r in results]
    median_omega_32 = np.median(omega_32s)
    below_median_correct = sum(1 for r in results if r["omega_scores"][32] <= median_omega_32 and r["correct"])
    fraction = below_median_correct / len(results)

    print("\n" + "=" * 80)
    print("DTD VALIDATION SUMMARY")
    print("=" * 80)
    print(f"| {'s':>5} | {'AUROC':>7} | {'Mean Omega Correct':>18} | {'Mean Omega Incorrect':>20} | {'Separation':>12} |")
    print(f"|{'-'*7}|{'-'*9}|{'-'*20}|{'-'*22}|{'-'*14}|")
    for s in args.s_values:
        m = metrics_summary[s]
        print(f"| {s:>5} | {m['auroc']:>7.4f} | {m['mean_correct']:>18.6f} | {m['mean_incorrect']:>20.6f} | {m['separation']:>12.6f} |")

    print(f"\nFraction of gold images with Omega_32 <= median AND correctly classified:")
    print(f"  {fraction:.4f} ({below_median_correct}/{len(results)})")

    print("\nPer-class mean Omega_32 (alphabetical):")
    for cls in class_names:
        data = class_omegas[cls]
        if data:
            print(f"  {cls:<25}: mean = {np.mean(data):.6f}  (N={len(data)})")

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
        "split": args.split,
        "labeled_frac": args.labeled_frac,
        "n_gold": len(results),
        "gold_accuracy": n_correct / len(results) * 100,
        "metrics_summary": {s: metrics_summary[s] for s in args.s_values},
        "fraction_below_median_correct": float(fraction),
        "success": success,
    }
    with open(os.path.join(PROJECT_ROOT, "data/dtd_validation_summary.pkl"), "wb") as f:
        pickle.dump(summary, f)
    print(f"\nSummary saved to data/dtd_validation_summary.pkl")


if __name__ == "__main__":
    main()
