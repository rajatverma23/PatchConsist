"""
Validate the retrained balanced h_patch / h_cls heads on CLaMM's held-out TEST
splits (ICDAR2017 task1/task3 = test3, ~2000 imgs; task2/task4 = test4, ~1000 imgs).

This is the test-split companion to retrain_and_validate.py: it does NOT retrain.
It loads the checkpoint_patch.pt / checkpoint_cls.pt heads that
retrain_and_validate.py produced, recomputes the patch-global consistency score
Omega on every test image, and reports how well Omega separates the model's
correct from incorrect predictions (AUROC, mean Omega, per-class AUROC). Both
test3 and test4 are scored independently.

Run from the repo root (after retrain_and_validate.py):
  python "scripts/CLaMM/Patch-Global Consistency SSL/retrain_and_validate_test.py"
"""
import os
import sys
import json
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

CLAMM_ROOT = os.path.join(PROJECT_ROOT, "data", "CLaMM")
CLAMM_SPLITS_DIR = os.path.join(CLAMM_ROOT, "splits")
CLAMM_PATCH_CACHE = os.path.join(PROJECT_ROOT, "data", "clamm_patch_embeddings.pkl")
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


def load_clamm_split(balance, seed=42):
    path = os.path.join(CLAMM_SPLITS_DIR, f"split_{balance}_seed{seed}.json")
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


def compute_results(items, h_cls, h_patch, patch_cache, s_values, device):
    """Per-image correctness + Omega scores for one split."""
    results = []
    for path, lbl in items:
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
    return results


def summarize(results, s_values):
    """AUROC / mean-Omega separation per s, treating an error as the positive class."""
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
    return metrics_summary


def validate_split(split_name, items, h_cls, h_patch, patch_cache, s_values, device):
    results = compute_results(items, h_cls, h_patch, patch_cache, s_values, device)
    if not results:
        print(f"\n[{split_name}] No cached embeddings found -- skipping.")
        return None, None

    correct_count = sum(1 for r in results if r["correct"])
    test_acc = (correct_count / len(results)) * 100
    print(f"\nBalanced CLS head accuracy on {split_name}: "
          f"{test_acc:.2f}% ({correct_count}/{len(results)})")

    metrics_summary = summarize(results, s_values)

    print("\n" + "=" * 80)
    print(f"{split_name.upper()} BALANCED VALIDATION SUMMARY")
    print("=" * 80)
    print(f"| {'s':>5} | {'AUROC':>7} | {'Mean Omega Correct':>18} | {'Mean Omega Incorrect':>20} | {'Separation':>12} |")
    print(f"|{'-'*7}|{'-'*9}|{'-'*20}|{'-'*22}|{'-'*14}|")
    for s in s_values:
        m = metrics_summary[s]
        print(f"| {s:>5} | {m['auroc']:>7.4f} | {m['mean_correct']:>18.6f} | "
              f"{m['mean_incorrect']:>20.6f} | {m['separation']:>12.6f} |")

    # Per-class AUROC for the s=32 separation (or the nearest available s).
    s_ref = 32 if 32 in s_values else s_values[len(s_values) // 2]
    print(f"\nPer-class AUROC for Omega_{s_ref} separation on {split_name}:")
    for cls_idx in range(N_CLASSES):
        cname = CENTURY_NAMES[cls_idx + 1]
        class_results = [r for r in results if r["true_label"] == cls_idx]
        if not class_results:
            print(f"  {cname:14s}: N/A (No samples)")
            continue
        y_true_c = [1 if not r["correct"] else 0 for r in class_results]
        scores_c = [r["omega_scores"][s_ref] for r in class_results]
        if len(set(y_true_c)) > 1:
            print(f"  {cname:14s}: {roc_auc_score(y_true_c, scores_c):.4f} (N={len(y_true_c)})")
        else:
            n_inc = sum(1 for y in y_true_c if y == 1)
            print(f"  {cname:14s}: N/A (All {'Correct' if n_inc == 0 else 'Incorrect'}, N={len(y_true_c)})")

    return float(test_acc), metrics_summary


def main():
    import argparse

    _default_skyline = _latest_skyline_linear_dino_run() or \
        os.path.join(PROJECT_ROOT, "runs", "CLaMM", "clamm_skyline_linear_dino")

    parser = argparse.ArgumentParser(
        description="Validate retrained balanced CLaMM heads on the test3/test4 splits.")
    parser.add_argument("--balance", choices=["unbalanced", "balanced"], default="unbalanced")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skyline_run", type=str, default=_default_skyline)
    parser.add_argument("--s_values", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256])
    parser.add_argument("--gpu", type=int, default=None)
    args = parser.parse_args()

    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    split_data = load_clamm_split(args.balance, args.seed)
    test3_items = items_from_records(split_data["test3"])
    test4_items = items_from_records(split_data["test4"])
    print(f"Loaded {len(test3_items)} test3 images and {len(test4_items)} test4 images.")

    if not os.path.exists(CLAMM_PATCH_CACHE):
        print(f"Error: Patch embeddings cache not found at {CLAMM_PATCH_CACHE}.")
        print("Run train_patchconsist.py first (it extracts and caches test embeddings).")
        sys.exit(1)

    print(f"Loading cached patch embeddings from {CLAMM_PATCH_CACHE}...")
    with open(CLAMM_PATCH_CACHE, "rb") as f:
        patch_cache = pickle.load(f)

    checkpoint_patch = os.path.join(args.skyline_run, "checkpoint_patch.pt")
    checkpoint_cls = os.path.join(args.skyline_run, "checkpoint_cls.pt")
    for ckpt in (checkpoint_patch, checkpoint_cls):
        if not os.path.exists(ckpt):
            print(f"Error: checkpoint not found at {ckpt}. Run retrain_and_validate.py first.")
            sys.exit(1)

    h_patch = nn.Linear(768, N_CLASSES).to(device)
    h_patch.load_state_dict(torch.load(checkpoint_patch, map_location=device))
    h_patch.eval()

    h_cls = nn.Linear(768, N_CLASSES).to(device)
    h_cls.load_state_dict(torch.load(checkpoint_cls, map_location=device))
    h_cls.eval()
    print(f"Loaded retrained heads from {args.skyline_run}")

    summary_data = {"balance": args.balance, "seed": args.seed}
    for split_name, items in [("test3", test3_items), ("test4", test4_items)]:
        acc, metrics = validate_split(split_name, items, h_cls, h_patch,
                                      patch_cache, args.s_values, device)
        summary_data[split_name] = {"test_acc": acc, "metrics_summary": metrics}

    out_pkl = os.path.join(PROJECT_ROOT, "data", "clamm_balanced_validation_test_summary.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump(summary_data, f)
    print(f"\nValidation summary saved to {out_pkl}")


if __name__ == "__main__":
    main()
