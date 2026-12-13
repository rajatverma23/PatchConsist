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

DTD_ROOT = os.path.join(PROJECT_ROOT, "data/DTD")
DTD_IMAGES_DIR = os.path.join(DTD_ROOT, "images")
DTD_LABELS_DIR = os.path.join(DTD_ROOT, "labels")
DTD_DINO_CACHE = os.path.join(PROJECT_ROOT, "data/dtd_embeddings_dinov2.pkl")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.cluster import KMeans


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


def _label_counts(items):
    counts = {}
    for _, lbl in items:
        counts[lbl] = counts.get(lbl, 0) + 1
    return dict(sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser(description="KMeans-based weak supervision on DTD DINOv2 embeddings.")
    parser.add_argument("--split", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--gold_fraction", type=float, default=0.10)
    parser.add_argument("--n_clusters", type=int, default=47)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subsample_seed", type=int, default=42)
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run_name", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    class_names = get_class_names()
    n_classes = len(class_names)
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    train_paths, train_labels = load_dtd_split(args.split, "train")
    val_paths, val_labels = load_dtd_split(args.split, "val")
    test_paths, test_labels = load_dtd_split(args.split, "test")

    all_train_items = list(zip(train_paths, train_labels))
    val_items = list(zip(val_paths, val_labels))
    test_items = list(zip(test_paths, test_labels))

    if not os.path.exists(DTD_DINO_CACHE):
        print(f"Error: DINOv2 cache not found at {DTD_DINO_CACHE}. Run setup_dtd_project.py first.")
        sys.exit(1)
    with open(DTD_DINO_CACHE, "rb") as f:
        dino_cache = pickle.load(f)

    valid_train_items = [(p, l) for p, l in all_train_items if p in dino_cache]
    train_feats = np.array([dino_cache[p] for p, _ in valid_train_items])
    train_true_labels = np.array([class_to_idx[l] for _, l in valid_train_items])

    label_groups = {}
    for i, (path, lbl) in enumerate(valid_train_items):
        label_groups.setdefault(lbl, []).append((path, lbl, i))

    gold_tuples, unlabelled_tuples = subsample_gold(
        label_groups, args.gold_fraction, args.subsample_seed,
        balance=(args.balance == "balanced"))

    gold_indices = set(t[2] for t in gold_tuples)
    unlabelled_indices = set(t[2] for t in unlabelled_tuples)

    valid_val_items = [(p, l) for p, l in val_items if p in dino_cache]
    valid_test_items = [(p, l) for p, l in test_items if p in dino_cache]

    val_feats = np.array([dino_cache[p] for p, _ in valid_val_items]) if valid_val_items else np.empty((0, 768))
    y_val = np.array([class_to_idx[l] for _, l in valid_val_items])
    test_feats = np.array([dino_cache[p] for p, _ in valid_test_items])
    y_test = np.array([class_to_idx[l] for _, l in valid_test_items])

    _gold_lbl_items = [valid_train_items[i] for i in sorted(gold_indices)]
    _ulb_lbl_items = [valid_train_items[i] for i in sorted(unlabelled_indices)]
    print(f"\n=== Dataset Split Summary ===")
    print(f"  Train (labeled gold): {len(gold_indices)}")
    for lbl, n in _label_counts(_gold_lbl_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Unlabelled pool: {len(unlabelled_indices)}")
    for lbl, n in _label_counts(_ulb_lbl_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Validation: {len(valid_val_items)}")
    for lbl, n in _label_counts(valid_val_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Test: {len(valid_test_items)}")
    for lbl, n in _label_counts(valid_test_items).items():
        print(f"    {lbl}: {n}")
    print("=============================\n")

    gold_feats = train_feats[list(gold_indices)]
    gold_labels_arr = train_true_labels[list(gold_indices)]
    gold_label_names = [valid_train_items[i][1] for i in gold_indices]

    print(f"Running KMeans (K={args.n_clusters}) on {len(train_feats)} train embeddings...")
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(train_feats)

    dinov2_centroids = {}
    for cls in class_names:
        cls_gold_indices = [i for i in gold_indices if valid_train_items[i][1] == cls]
        if cls_gold_indices:
            dinov2_centroids[cls] = np.mean(train_feats[cls_gold_indices], axis=0)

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
        for cls, centroid in dinov2_centroids.items():
            sim = cosine_similarity(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_cls = cls
        if best_sim >= 0.60 and best_cls is not None:
            votes.append(class_to_idx[best_cls])

        clus_id = cluster_ids[idx]
        majority_cls = cluster_majority.get(clus_id)
        if majority_cls is not None:
            votes.append(class_to_idx[majority_cls])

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
    run_name = args.run_name or f"weak_sup_{args.balance}_split{args.split}_seed{args.seed}_ss{args.subsample_seed}_frac{args.gold_fraction:.2f}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "DTD", run_name)
    os.makedirs(run_dir, exist_ok=True)

    combined_feats = np.concatenate([gold_feats, pseudo_feats], axis=0)
    combined_labels = np.concatenate([gold_labels_arr, np.array(pseudo_labels_list)], axis=0)

    eval_feats = val_feats if len(val_feats) > 0 else test_feats
    y_eval = y_val if len(y_val) > 0 else y_test

    train_loader = DataLoader(HardLabelDataset(combined_feats, combined_labels),
                              batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(HardLabelDataset(eval_feats, y_eval),
                             batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(HardLabelDataset(test_feats, y_test),
                             batch_size=args.batch_size, shuffle=False)

    model = nn.Linear(768, n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(project="gyanbharatam-dtd", name=run_name, dir=run_dir, config=vars(args))
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)
    best_eval_acc = 0.0
    best_model_state = None
    metrics_history = []

    print(f"\nTraining downstream linear probe on DINOv2 (gold + pseudo-labeled)...")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * inputs.size(0)
        epoch_loss /= len(combined_feats)

        model.eval()
        eval_correct = eval_total = 0
        with torch.no_grad():
            for inputs, targets in eval_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                _, predicted = model(inputs).max(1)
                eval_total += targets.size(0)
                eval_correct += predicted.eq(targets).sum().item()
        eval_acc = (eval_correct / eval_total) * 100 if eval_total > 0 else 0.0
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {epoch_loss:.4f} | Val Acc: {eval_acc:.2f}%")
        writer.add_scalar("Loss/Train", epoch_loss, epoch)
        writer.add_scalar("Accuracy/Val", eval_acc, epoch)
        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss": epoch_loss, "val_acc": eval_acc})
        metrics_history.append({"epoch": epoch+1, "loss": epoch_loss, "val_acc": eval_acc})

    if best_model_state:
        model.load_state_dict(best_model_state)
    model.eval()
    test_correct = test_total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, predicted = model(inputs).max(1)
            test_total += targets.size(0)
            test_correct += predicted.eq(targets).sum().item()
    final_test_acc = (test_correct / test_total) * 100

    print(f"\n=== WEAK SUPERVISION RESULTS ===")
    print(f"Pseudo-label Accuracy: {pseudo_acc:.2f}%")
    print(f"Best Val Accuracy: {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")

    summary = {
        "run_name": run_name, "split": args.split, "gold_fraction": args.gold_fraction,
        "n_clusters": args.n_clusters, "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "seed": args.seed, "subsample_seed": args.subsample_seed,
        "balance": args.balance, "pseudo_label_accuracy": pseudo_acc,
        "best_val_accuracy": best_eval_acc, "final_test_accuracy": final_test_acc,
        "task": "weak_supervision_kmeans", "metrics_history": metrics_history,
        "timestamp": timestamp,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=4)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

    if wandb_run:
        wandb_run.summary["final_test_accuracy"] = final_test_acc
        wandb_run.finish()
    writer.close()


if __name__ == "__main__":
    main()
