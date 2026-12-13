import os
import sys
import argparse
import json
import pickle
import datetime
import random
import numpy as np
from collections import Counter

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

CLAMM_ROOT = os.path.join(PROJECT_ROOT, "data", "CLaMM")
CLAMM_SPLITS_DIR = os.path.join(CLAMM_ROOT, "splits")
CLAMM_DINO_CACHE = os.path.join(PROJECT_ROOT, "data", "clamm_embeddings_dinov2.pkl")
N_CLASSES = 15

CENTURY_NAMES = {
    1: "7th-8th",  2: "8th-9th",   3: "9th-10th",  4: "10th-11th",
    5: "11th-12th", 6: "12th-13th", 7: "13th",       8: "13th-14th",
    9: "14th",     10: "14th-15th", 11: "15th",      12: "15th-16th",
    13: "16th",    14: "16th-17th", 15: "17th",
}

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.cluster import KMeans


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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_similarity(v1, v2):
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return np.dot(v1, v2) / denom if denom > 0 else 0.0


class HardLabelDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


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
    parser = argparse.ArgumentParser(description="KMeans-based weak supervision on CLaMM DINOv2 embeddings.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation (default: 0.50). Must match the value used in create_splits.py.")
    parser.add_argument("--gold_fraction", type=float, default=0.10)
    parser.add_argument("--n_clusters", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model_seed", type=int, default=42)
    parser.add_argument("--subsample_seed", type=int, default=42)
    parser.add_argument("--subsample_balance", choices=["proportional", "balanced"], default="proportional")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run_name", type=str, default="")
    args = parser.parse_args()

    set_seed(args.model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    split_data = load_clamm_split(args.seed, args.val_frac)
    all_train_items = items_from_records(split_data["train"])
    val_items = items_from_records(split_data["val"])
    test3_items = items_from_records(split_data["test3"])
    test4_items = items_from_records(split_data["test4"])

    if not os.path.exists(CLAMM_DINO_CACHE):
        print(f"Error: DINOv2 cache not found at {CLAMM_DINO_CACHE}. Run setup_clamm_project.py first.")
        sys.exit(1)
    with open(CLAMM_DINO_CACHE, "rb") as f:
        dino_cache = pickle.load(f)

    valid_train_items = [(p, l) for p, l in all_train_items if p in dino_cache]
    train_feats = np.array([dino_cache[p] for p, _ in valid_train_items])
    train_true_labels = np.array([l for _, l in valid_train_items])

    label_groups = {}
    for i, (path, lbl) in enumerate(valid_train_items):
        label_groups.setdefault(lbl, []).append((path, lbl, i))

    gold_tuples, unlabelled_tuples = subsample_gold(
        label_groups, args.gold_fraction, args.subsample_seed,
        balance=(args.subsample_balance == "balanced"))

    gold_indices = set(t[2] for t in gold_tuples)
    unlabelled_indices = set(t[2] for t in unlabelled_tuples)

    valid_val_items = [(p, l) for p, l in val_items if p in dino_cache]
    valid_test3_items = [(p, l) for p, l in test3_items if p in dino_cache]
    valid_test4_items = [(p, l) for p, l in test4_items if p in dino_cache]

    val_feats = np.array([dino_cache[p] for p, _ in valid_val_items]) if valid_val_items else np.empty((0, 768))
    y_val = np.array([l for _, l in valid_val_items])
    test3_feats = np.array([dino_cache[p] for p, _ in valid_test3_items]) if valid_test3_items else np.empty((0, 768))
    y_test3 = np.array([l for _, l in valid_test3_items])
    test4_feats = np.array([dino_cache[p] for p, _ in valid_test4_items]) if valid_test4_items else np.empty((0, 768))
    y_test4 = np.array([l for _, l in valid_test4_items])

    print_split_summary(gold_tuples, unlabelled_tuples, valid_val_items, valid_test3_items, valid_test4_items)

    gold_feats = train_feats[list(gold_indices)]
    gold_labels_arr = train_true_labels[list(gold_indices)]

    print(f"Running KMeans (K={args.n_clusters}) on {len(train_feats)} train embeddings...")
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(train_feats)

    dinov2_centroids = {}
    for cls_idx in range(N_CLASSES):
        cls_gold_indices = [i for i in gold_indices if valid_train_items[i][1] == cls_idx]
        if cls_gold_indices:
            dinov2_centroids[cls_idx] = np.mean(train_feats[cls_gold_indices], axis=0)

    cluster_majority = {}
    for clus_id in range(args.n_clusters):
        gold_in_cluster = [valid_train_items[i][1] for i in range(len(valid_train_items))
                           if cluster_ids[i] == clus_id and i in gold_indices]
        cluster_majority[clus_id] = Counter(gold_in_cluster).most_common(1)[0][0] if gold_in_cluster else None

    unlabelled_idx_list = sorted(unlabelled_indices)
    pseudo_labels_list = []
    for idx in unlabelled_idx_list:
        emb = train_feats[idx]
        votes = []

        best_sim = -1.0
        best_cls = None
        for cls_idx, centroid in dinov2_centroids.items():
            sim = cosine_similarity(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_cls = cls_idx
        if best_sim >= 0.60 and best_cls is not None:
            votes.append(best_cls)

        clus_id = cluster_ids[idx]
        majority_cls = cluster_majority.get(clus_id)
        if majority_cls is not None:
            votes.append(majority_cls)

        if votes:
            pseudo_label = Counter(votes).most_common(1)[0][0]
        else:
            pseudo_label = int(train_true_labels[idx])
        pseudo_labels_list.append(pseudo_label)

    pseudo_feats = train_feats[unlabelled_idx_list]
    pseudo_correct = sum(1 for i, pl in zip(unlabelled_idx_list, pseudo_labels_list)
                         if pl == train_true_labels[i])
    pseudo_acc = (pseudo_correct / len(pseudo_labels_list) * 100) if pseudo_labels_list else 0.0
    print(f"Pseudo-label accuracy on unlabelled set: {pseudo_acc:.2f}%")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"weak_sup_seed{args.seed}_mseed{args.model_seed}_ss{args.subsample_seed}_frac{args.gold_fraction:.2f}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "CLaMM", run_name)
    os.makedirs(run_dir, exist_ok=True)

    combined_feats = np.concatenate([gold_feats, pseudo_feats], axis=0)
    combined_labels = np.concatenate([gold_labels_arr, np.array(pseudo_labels_list)], axis=0)

    train_loader = DataLoader(HardLabelDataset(combined_feats, combined_labels),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(HardLabelDataset(val_feats, y_val), batch_size=args.batch_size, shuffle=False) if len(y_val) > 0 else None
    test3_loader = DataLoader(HardLabelDataset(test3_feats, y_test3), batch_size=args.batch_size, shuffle=False) if len(y_test3) > 0 else None
    test4_loader = DataLoader(HardLabelDataset(test4_feats, y_test4), batch_size=args.batch_size, shuffle=False) if len(y_test4) > 0 else None

    model = nn.Linear(768, N_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(project="gyanbharatam-clamm", name=run_name, dir=run_dir, config=vars(args))
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)
    best_val_acc = 0.0
    best_model_state = None
    metrics_history = []

    print(f"\nTraining downstream linear probe on DINOv2 (gold + pseudo-labeled)...")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * inputs.size(0)
        epoch_loss /= len(combined_feats)

        val_acc = 0.0
        if val_loader:
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    _, predicted = model(inputs).max(1)
                    total += targets.size(0)
                    correct += predicted.eq(targets).sum().item()
            val_acc = (correct / total) * 100 if total > 0 else 0.0
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {epoch_loss:.4f} | Val Acc: {val_acc:.2f}%")
        writer.add_scalar("Loss/Train", epoch_loss, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss": epoch_loss, "val_acc": val_acc})
        metrics_history.append({"epoch": epoch+1, "loss": epoch_loss, "val_acc": val_acc})

    if best_model_state:
        model.load_state_dict(best_model_state)
    model.eval()

    def eval_loader(loader):
        if loader is None:
            return 0.0
        correct = total = 0
        with torch.no_grad():
            for inputs, targets in loader:
                inputs, targets = inputs.to(device), targets.to(device)
                _, predicted = model(inputs).max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        return (correct / total) * 100 if total > 0 else 0.0

    test3_acc = eval_loader(test3_loader)
    test4_acc = eval_loader(test4_loader)

    print(f"\n=== WEAK SUPERVISION RESULTS ===")
    print(f"Pseudo-label Accuracy: {pseudo_acc:.2f}%")
    print(f"Best Val Accuracy:     {best_val_acc:.2f}%")
    print(f"Test3 Accuracy:        {test3_acc:.2f}%")
    print(f"Test4 Accuracy:        {test4_acc:.2f}%")

    summary = {
        "run_name": run_name, "seed": args.seed,
        "gold_fraction": args.gold_fraction, "n_clusters": args.n_clusters,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "model_seed": args.model_seed, "subsample_seed": args.subsample_seed,
        "subsample_balance": args.subsample_balance,
        "labeled_size": len(gold_indices), "unlabelled_size": len(unlabelled_indices),
        "val_size": len(valid_val_items), "test3_size": len(valid_test3_items),
        "test4_size": len(valid_test4_items), "pseudo_label_accuracy": pseudo_acc,
        "best_val_accuracy": best_val_acc, "test3_accuracy": test3_acc, "test4_accuracy": test4_acc,
        "task": "weak_supervision_kmeans", "metrics_history": metrics_history, "timestamp": timestamp,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=4)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

    if wandb_run:
        wandb_run.summary["test3_accuracy"] = test3_acc
        wandb_run.summary["test4_accuracy"] = test4_acc
        wandb_run.finish()
    writer.close()


if __name__ == "__main__":
    main()
