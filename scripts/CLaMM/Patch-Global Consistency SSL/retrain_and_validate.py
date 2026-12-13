import os
import sys
import json
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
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


class EmbeddingsDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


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


def train_linear_head(train_features, train_labels, n_classes, epochs, batch_size, lr, device):
    dataset = EmbeddingsDataset(train_features, train_labels)
    labels_tensor = torch.tensor(train_labels, dtype=torch.long)
    class_counts = torch.bincount(labels_tensor, minlength=n_classes)
    class_weights = 1.0 / (class_counts.float() + 1e-8)
    sample_weights = class_weights[labels_tensor]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)

    model = nn.Linear(train_features.shape[1], n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = correct = total = 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        epoch_loss = total_loss / total
        epoch_acc = (correct / total) * 100
        if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}%")

    return model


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

    parser = argparse.ArgumentParser(
        description="Retrain h_patch and h_cls for CLaMM and re-validate Omega scores.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation (default: 0.50). Must match the value used in create_splits.py.")
    parser.add_argument("--labeled_frac", type=float, default=0.10)
    parser.add_argument("--subsample_seed", type=int, default=42)
    parser.add_argument("--subsample_balance", choices=["proportional", "balanced"], default="proportional")
    parser.add_argument("--skyline_run", type=str, default=_default_skyline)
    parser.add_argument("--patch_epochs", type=int, default=100)
    parser.add_argument("--cls_epochs", type=int, default=500)
    parser.add_argument("--patch_batch_size", type=int, default=256)
    parser.add_argument("--cls_batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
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
        print("Run train_patchconsist.py first.")
        sys.exit(1)

    print(f"Loading cached patch embeddings from {CLAMM_PATCH_CACHE}...")
    with open(CLAMM_PATCH_CACHE, "rb") as f:
        patch_cache = pickle.load(f)

    cls_features, cls_labels_list = [], []
    patch_features, patch_labels_list = [], []
    valid_items = []

    for path, lbl in gold_items:
        if path not in patch_cache:
            continue
        emb = patch_cache[path]
        cls_features.append(emb["cls_token"])
        cls_labels_list.append(lbl)
        patch_features.append(emb["patch_tokens"])
        n_patches = emb["patch_tokens"].shape[0]
        patch_labels_list.extend([lbl] * n_patches)
        valid_items.append((path, lbl))

    cls_features = np.array(cls_features, dtype=np.float32)
    cls_labels_arr = np.array(cls_labels_list, dtype=np.int64)
    patch_features = np.concatenate(patch_features, axis=0).astype(np.float32)
    patch_labels_arr = np.array(patch_labels_list, dtype=np.int64)

    print(f"CLS training shape: {cls_features.shape}")
    print(f"Patch training shape: {patch_features.shape}")

    print("\nTraining patch head (h_patch)...")
    h_patch = train_linear_head(patch_features, patch_labels_arr, N_CLASSES,
                                args.patch_epochs, args.patch_batch_size, args.lr, device)

    print("\nTraining CLS head (h_cls)...")
    h_cls = train_linear_head(cls_features, cls_labels_arr, N_CLASSES,
                              args.cls_epochs, args.cls_batch_size, args.lr, device)

    h_cls.eval()
    with torch.no_grad():
        cls_preds = h_cls(torch.tensor(cls_features, dtype=torch.float32).to(device)).argmax(dim=-1).cpu().numpy()
    cls_gold_acc = np.mean(cls_preds == cls_labels_arr) * 100

    h_patch.eval()
    patch_features_t = torch.tensor(patch_features, dtype=torch.float32)
    patch_preds = []
    with torch.no_grad():
        for i in range(0, len(patch_features_t), 4096):
            batch = patch_features_t[i:i + 4096].to(device)
            patch_preds.extend(h_patch(batch).argmax(dim=-1).cpu().numpy())
    patch_preds = np.array(patch_preds)
    patch_gold_acc = np.mean(patch_preds == patch_labels_arr) * 100

    print(f"\nBalanced CLS head accuracy on gold split: {cls_gold_acc:.2f}%")
    print(f"Balanced patch head accuracy on gold split (per patch): {patch_gold_acc:.2f}%")

    results = []
    for path, lbl in valid_items:
        emb = patch_cache[path]
        cls_tok = torch.tensor(emb["cls_token"], dtype=torch.float32).to(device)
        pat_toks = torch.tensor(emb["patch_tokens"], dtype=torch.float32).to(device)

        with torch.no_grad():
            p_global = F.softmax(h_cls(cls_tok), dim=-1)
            p_patches = F.softmax(h_patch(pat_toks), dim=-1)

        correct = (p_global.argmax().item() == lbl)
        omega_scores = {s: compute_omega(p_global, p_patches, s, T=10, seed=42) for s in args.s_values}

        results.append({"true_label": lbl, "correct": correct, "omega_scores": omega_scores,
                         "p_patches": p_patches.cpu()})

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

        if len(incorrect_omegas) > 1:
            kde_inc = gaussian_kde(incorrect_omegas)
            x_inc = np.linspace(min(incorrect_omegas) - 0.2, max(incorrect_omegas) + 0.2, 200)
            plt.plot(x_inc, kde_inc(x_inc), color="#f43f5e",
                     label=f"Misclassified (Mean={mean_incorrect:.4f})", linewidth=2.5)
            plt.fill_between(x_inc, kde_inc(x_inc), color="#f43f5e", alpha=0.3)

        plt.title(f"CLaMM Balanced Patch-Global Consistency $\\Omega_{{{s}}}$ (s={s})")
        plt.xlabel(f"Consistency Score $\\Omega_{{{s}}}$")
        plt.ylabel("Density")
        plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
        plt.tight_layout()
        plt.savefig(os.path.join(ARTIFACTS_DIR, f"clamm_omega_distribution_retrained_s{s}.png"), dpi=300)
        plt.close()

    aurocs = [metrics_summary[s]["auroc"] for s in args.s_values]
    plt.figure(figsize=(7, 5))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.plot(args.s_values, aurocs, marker="o", color="#3b82f6", linewidth=2.5, markersize=8)
    plt.xscale("log", base=2)
    plt.xticks(args.s_values, [str(s) for s in args.s_values])
    plt.xlabel("Number of sampled patches (s)")
    plt.ylabel("AUROC Score (Predicting Errors)")
    plt.title("CLaMM Balanced Error Prediction (AUROC vs. $s$)")
    plt.ylim(0.4, 1.0)
    plt.axhline(0.6, color="#10b981", linestyle="--", alpha=0.7, label="Success (0.60)")
    plt.axhline(0.55, color="#f43f5e", linestyle="--", alpha=0.7, label="Failure (0.55)")
    plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, "clamm_auroc_vs_s_retrained.png"), dpi=300)
    plt.close()
    print("Saved AUROC vs s curve")

    failed_retrained = all(
        np.isnan(metrics_summary[s]["auroc"]) or metrics_summary[s]["auroc"] <= 0.55
        for s in args.s_values
    )

    if failed_retrained:
        print("\nRetrained model also shows weak AUROC. Computing per-patch entropy...")
        all_entropies = []
        for r in results:
            p_p = r["p_patches"]
            entropy = -(p_p * torch.log(p_p + 1e-8)).sum(dim=-1).numpy()
            all_entropies.extend(entropy)
        all_entropies = np.array(all_entropies)

        print(f"Per-patch entropy stats:")
        print(f"  Mean: {np.mean(all_entropies):.4f}  Median: {np.median(all_entropies):.4f}")
        print(f"  Std:  {np.std(all_entropies):.4f}  Min: {np.min(all_entropies):.4f}  Max: {np.max(all_entropies):.4f}")

    print("\n" + "=" * 80)
    print("CLaMM BALANCED VALIDATION SUMMARY")
    print("=" * 80)
    print(f"| {'s':>5} | {'AUROC':>7} | {'Mean Omega Correct':>18} | {'Mean Omega Incorrect':>20} | {'Separation':>12} |")
    print(f"|{'-'*7}|{'-'*9}|{'-'*20}|{'-'*22}|{'-'*14}|")
    for s in args.s_values:
        m = metrics_summary[s]
        print(f"| {s:>5} | {m['auroc']:>7.4f} | {m['mean_correct']:>18.6f} | {m['mean_incorrect']:>20.6f} | {m['separation']:>12.6f} |")

    torch.save(h_patch.state_dict(), os.path.join(args.skyline_run, "checkpoint_patch.pt"))
    torch.save(h_cls.state_dict(), os.path.join(args.skyline_run, "checkpoint_cls.pt"))
    print("\nRetrained heads saved to:")
    print(f"  {args.skyline_run}/checkpoint_patch.pt")
    print(f"  {args.skyline_run}/checkpoint_cls.pt")

    summary_data = {
        "seed": args.seed, "labeled_frac": args.labeled_frac,
        "cls_gold_acc": float(cls_gold_acc), "patch_gold_acc": float(patch_gold_acc),
        "metrics_summary": metrics_summary, "success": not failed_retrained,
    }
    with open(os.path.join(PROJECT_ROOT, "data", "clamm_validation_summary_retrained.pkl"), "wb") as f:
        pickle.dump(summary_data, f)
    print("\nValidation summary saved to data/clamm_validation_summary_retrained.pkl")


if __name__ == "__main__":
    main()
