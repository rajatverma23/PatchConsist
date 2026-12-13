import os
import sys
import argparse
import json
import pickle
import time
import datetime
import random
import numpy as np
import tempfile
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import PROJECT_ROOT, load_dataset

# Monkeypatch numpy for spear compatibility
np.int = int
np.float = float

from spear.cage import Cage
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from sklearn.cluster import KMeans

RESNET_CACHE_PATH = os.path.join(PROJECT_ROOT, "data/embeddings.pkl")
DINO_CACHE_PATH = os.path.join(PROJECT_ROOT, "data/embeddings_dinov2.pkl")
K_CLUSTERS = 15

# Helper functions
def cosine_similarity(v1, v2):
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
    return np.dot(v1, v2) / denom if denom > 0 else 0.0

# PyTorch dataset for training on soft/probability targets
class SoftLabelDataset(Dataset):
    def __init__(self, features, soft_labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.soft_labels = torch.tensor(soft_labels, dtype=torch.float32)

    def __len__(self):
        return len(self.soft_labels)

    def __getitem__(self, idx):
        return self.features[idx], self.soft_labels[idx]

class HardLabelDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _century_counts_idx(indices, img_list):
    counts = {}
    for i in indices:
        cent = (img_list[i].metadata or {}).get("true_century", "unknown")
        counts[cent] = counts.get(cent, 0) + 1
    return dict(sorted(counts.items()))


def _century_counts(imgs):
    counts = {}
    for img in imgs:
        cent = (img.metadata or {}).get("true_century", "unknown")
        counts[cent] = counts.get(cent, 0) + 1
    return dict(sorted(counts.items()))


def subsample_gold_indices(train_groups, frac, seed, balance=False):
    """Like subsample_gold but operates on {cent: [index, ...]} dicts."""
    rng = random.Random(seed)
    if balance:
        n_total   = sum(len(v) for v in train_groups.values())
        n_present = sum(1 for v in train_groups.values() if v)
        target    = max(1, int(n_total * frac))
        per_cls   = (target // n_present) if n_present else 0
    gold, unlabelled = set(), set()
    for indices in train_groups.values():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        take = min(len(shuffled), per_cls) if balance else max(1, int(len(shuffled) * frac))
        gold.update(shuffled[:take])
        unlabelled.update(shuffled[take:])
    return gold, unlabelled


def main():
    parser = argparse.ArgumentParser(description="Train Weak Supervision pipeline (SPEAR/CAGE + Downstream model) on manuscript splits.")
    parser.add_argument("--gold_fraction", type=float, required=True, help="Fraction of training images to treat as gold annotated (labeled) data.")
    parser.add_argument("--epochs", type=int, default=50, help="Downstream model training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Downstream model learning rate.")
    parser.add_argument("--model_seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--sample_seed", type=int, default=42, help="Seed for gold/unlabelled sub-sampling within the train split.")
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional",
                        help="Labeled sub-sampling mode: proportional (default) or equal per century (balanced).")
    parser.add_argument("--wandb", action="store_true", help="Sync to Weights & Biases.")
    parser.add_argument("--run_name", type=str, default="", help="Custom run name.")
    parser.add_argument("--run_tag", type=str, default="", help="Optional tag prepended to the auto-generated run name (e.g. to identify which data split was active).")
    args = parser.parse_args()

    set_seed(args.model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    epochs = args.epochs

    project = load_dataset()

    labels = project.labels
    n_classes = len(labels)
    class_map = {lbl.name: idx for idx, lbl in enumerate(labels)}
    class_dict = {idx: lbl.name for idx, lbl in enumerate(labels)}

    db_images = project.images
    train_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "train"]
    val_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "val"]
    test_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "test"]

    if not train_db or not test_db:
        print("Error: No train/test splits found. Complete split configuration first.")
        sys.exit(1)

    # Use val split for per-epoch evaluation when available
    eval_db = val_db if val_db else test_db


    # 2. Load embeddings cache
    if not os.path.exists(RESNET_CACHE_PATH) or not os.path.exists(DINO_CACHE_PATH):
        print("Error: ResNet50 or DINOv2 embeddings pickle caches not found.")
        sys.exit(1)
        
    with open(RESNET_CACHE_PATH, 'rb') as f:
        raw_resnet_cache = pickle.load(f)
    with open(DINO_CACHE_PATH, 'rb') as f:
        raw_dinov2_cache = pickle.load(f)

    # Normalize caches to relative path keys
    resnet_cache = {}
    for k, v in raw_resnet_cache.items():
        idx = k.find("manuscripts/")
        if idx != -1:
            resnet_cache[k[idx:]] = v

    dinov2_cache = {}
    for k, v in raw_dinov2_cache.items():
        idx = k.find("manuscripts/")
        if idx != -1:
            dinov2_cache[k[idx:]] = v

    # Filter train & test to images with both embeddings
    train_imgs = []
    train_resnet = []
    train_dinov2 = []
    for img in train_db:
        p = img.image.name
        if p in resnet_cache and p in dinov2_cache:
            train_imgs.append(img)
            train_resnet.append(resnet_cache[p])
            train_dinov2.append(dinov2_cache[p])
            
    val_imgs = []
    val_dinov2 = []
    for img in eval_db:
        p = img.image.name
        if p in dinov2_cache:
            val_imgs.append(img)
            val_dinov2.append(dinov2_cache[p])

    test_imgs = []
    test_dinov2 = []
    for img in test_db:
        p = img.image.name
        if p in dinov2_cache:
            test_imgs.append(img)
            test_dinov2.append(dinov2_cache[p])

    train_resnet = np.array(train_resnet)
    train_dinov2 = np.array(train_dinov2)
    val_dinov2 = np.array(val_dinov2) if val_dinov2 else np.empty((0, 768))
    test_dinov2 = np.array(test_dinov2)

    n_train = len(train_imgs)

    # 3. Setup gold fraction split in training
    train_groups = {}
    for idx, img in enumerate(train_imgs):
        train_groups.setdefault(img.metadata["true_century"], []).append(idx)

    gold_indices, unlabelled_indices = subsample_gold_indices(
        train_groups, args.gold_fraction, args.sample_seed,
        balance=(args.balance == "balanced"))

    print("\n=== Dataset Split Summary ===")
    print(f"  Train (labeled gold):  {len(gold_indices)}")
    for cent, n in _century_counts_idx(gold_indices, train_imgs).items():
        print(f"    {cent}: {n}")
    print(f"  Unlabelled pool:       {len(unlabelled_indices)}")
    print(f"  Validation:            {len(val_imgs)}")
    for cent, n in _century_counts(val_imgs).items():
        print(f"    {cent}: {n}")
    print(f"  Test:                  {len(test_imgs)}")
    for cent, n in _century_counts(test_imgs).items():
        print(f"    {cent}: {n}")
    print("=============================\n")

    # 4. K-Means clustering (K=15)
    kmeans_resnet = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    resnet_clusters = kmeans_resnet.fit_predict(train_resnet)
    
    kmeans_dinov2 = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    dinov2_clusters = kmeans_dinov2.fit_predict(train_dinov2)

    # Calculate centroids and cluster majorities using the gold set only
    resnet_centroids = {}
    dinov2_centroids = {}
    for cent in train_groups:
        gold_in_cent = [idx for idx in train_groups[cent] if idx in gold_indices]
        if gold_in_cent:
            resnet_centroids[cent] = np.mean(train_resnet[gold_in_cent], axis=0)
            dinov2_centroids[cent] = np.mean(train_dinov2[gold_in_cent], axis=0)

    resnet_cluster_majority = {}
    for clus_id in range(K_CLUSTERS):
        gold_in_cluster = [train_imgs[idx].metadata["true_century"] for idx in range(n_train) if resnet_clusters[idx] == clus_id and idx in gold_indices]
        resnet_cluster_majority[clus_id] = Counter(gold_in_cluster).most_common(1)[0][0] if gold_in_cluster else None

    dinov2_cluster_majority = {}
    for clus_id in range(K_CLUSTERS):
        gold_in_cluster = [train_imgs[idx].metadata["true_century"] for idx in range(n_train) if dinov2_clusters[idx] == clus_id and idx in gold_indices]
        dinov2_cluster_majority[clus_id] = Counter(gold_in_cluster).most_common(1)[0][0] if gold_in_cluster else None

    # 5. Build Labeling Function votes (l), coverage (m), and targets (k)
    n_lfs = 48
    k = np.zeros((n_lfs,), dtype=np.int32)
    
    for c_idx, lbl in enumerate(labels):
        k[c_idx] = c_idx  # ResNet similarity target
        k[24 + c_idx] = c_idx  # DINOv2 similarity target
        
    for clus_id in range(K_CLUSTERS):
        majority = resnet_cluster_majority[clus_id]
        k[9 + clus_id] = class_map[majority] if majority else 0
        
        majority_dino = dinov2_cluster_majority[clus_id]
        k[33 + clus_id] = class_map[majority_dino] if majority_dino else 0

    l = np.empty((n_train, n_lfs), dtype=object)
    m = np.zeros((n_train, n_lfs), dtype=np.int32)

    for idx in range(n_train):
        # ResNet Similarity
        best_cent = None
        best_sim = -1.0
        for cent, centroid in resnet_centroids.items():
            sim = cosine_similarity(train_resnet[idx], centroid)
            if sim > best_sim:
                best_sim = sim
                best_cent = cent
        for c_idx, lbl in enumerate(labels):
            if best_sim >= 0.60 and best_cent == lbl.name:
                l[idx, c_idx] = c_idx
                m[idx, c_idx] = 1
            else:
                l[idx, c_idx] = None
                m[idx, c_idx] = 0

        # ResNet Clusters
        clus_id = resnet_clusters[idx]
        majority = resnet_cluster_majority[clus_id]
        for c_id in range(K_CLUSTERS):
            if clus_id == c_id and majority:
                l[idx, 9 + c_id] = class_map[majority]
                m[idx, 9 + c_id] = 1
            else:
                l[idx, 9 + c_id] = None
                m[idx, 9 + c_id] = 0

        # DINOv2 Similarity
        best_cent_dino = None
        best_sim_dino = -1.0
        for cent, centroid in dinov2_centroids.items():
            sim = cosine_similarity(train_dinov2[idx], centroid)
            if sim > best_sim_dino:
                best_sim_dino = sim
                best_cent_dino = cent
        for c_idx, lbl in enumerate(labels):
            if best_sim_dino >= 0.60 and best_cent_dino == lbl.name:
                l[idx, 24 + c_idx] = c_idx
                m[idx, 24 + c_idx] = 1
            else:
                l[idx, 24 + c_idx] = None
                m[idx, 24 + c_idx] = 0

        # DINOv2 Clusters
        clus_id_dino = dinov2_clusters[idx]
        majority_dino = dinov2_cluster_majority[clus_id_dino]
        for c_id in range(K_CLUSTERS):
            if clus_id_dino == c_id and majority_dino:
                l[idx, 33 + c_id] = class_map[majority_dino]
                m[idx, 33 + c_id] = 1
            else:
                l[idx, 33 + c_id] = None
                m[idx, 33 + c_id] = 0

    # Gold markers matrix
    L = np.empty((n_train, 1), dtype=object)
    d = np.zeros((n_train, 1), dtype=np.int32)
    for idx in range(n_train):
        if idx in gold_indices:
            L[idx, 0] = class_map[train_imgs[idx].metadata["true_century"]]
            d[idx, 0] = 1
        else:
            L[idx, 0] = None
            d[idx, 0] = 0

    # 6. Execute CAGE to generate soft/pseudo-labels
    print("Running CAGE graphical model to aggregate votes and labels...")
    x_dummy = np.zeros((n_train, 0), dtype=np.float32)
    r_dummy = np.zeros((0, 0), dtype=np.int32)
    s_dummy = np.full((n_train, n_lfs), None, dtype=object)
    n_dummy = np.zeros((n_lfs,), dtype=np.int32)

    temp_dir = tempfile.mkdtemp(dir=PROJECT_ROOT)
    pkl_path = os.path.join(temp_dir, 'train_data.pkl')
    test_pkl_path = os.path.join(temp_dir, 'test_data.pkl')
    json_path = os.path.join(temp_dir, 'class_map.json')

    with open(pkl_path, 'wb') as f:
        for val in [x_dummy, l, m, L, d, r_dummy, s_dummy, n_dummy, k, n_classes]:
            pickle.dump(val, f)

    # Dummy test file
    x_test = np.zeros((1, 0), dtype=np.float32)
    l_test = np.full((1, n_lfs), None, dtype=object)
    m_test = np.zeros((1, n_lfs), dtype=np.int32)
    L_test = np.zeros((1, 1), dtype=np.int32)
    d_test = np.ones((1, 1), dtype=np.int32)
    r_test = np.zeros((0, 0), dtype=np.int32)
    s_test = np.full((1, n_lfs), None, dtype=object)
    n_test = np.zeros((n_lfs,), dtype=np.int32)

    with open(test_pkl_path, 'wb') as f:
        for val in [x_test, l_test, m_test, L_test, d_test, r_test, s_test, n_test, k, n_classes]:
            pickle.dump(val, f)

    json_dict = {str(k_id): v_name for k_id, v_name in class_dict.items()}
    with open(json_path, 'w') as f:
        json.dump(json_dict, f)

    cage = Cage(json_path, n_lfs)
    proba = cage.fit_and_predict_proba(pkl_path, path_test=test_pkl_path, n_epochs=epochs, lr=0.01)

    # Normalize proba row-by-row to make them valid probability distributions
    for i in range(proba.shape[0]):
        row_sum = np.sum(proba[i])
        if row_sum > 0:
            proba[i] = proba[i] / row_sum
        else:
            proba[i] = np.ones(n_classes) / n_classes

    # Evaluate CAGE directly on unlabelled train set
    cage_correct = 0
    total_unlabelled = len(unlabelled_indices)
    for idx in unlabelled_indices:
        predicted_idx = np.argmax(proba[idx])
        true_idx = class_map[train_imgs[idx].metadata["true_century"]]
        if predicted_idx == true_idx:
            cage_correct += 1
    cage_unlabelled_acc = (cage_correct / total_unlabelled) * 100 if total_unlabelled > 0 else 0.0
    print(f"CAGE direct pseudo-label accuracy on Unlabelled Train Set: {cage_unlabelled_acc:.2f}%")

    # 7. Setup run logging directories
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_prefix = f"{args.run_tag}_" if args.run_tag else ""
    run_name = args.run_name or f"{tag_prefix}weak_sup_{args.balance}_mseed{args.model_seed}_sseed{args.sample_seed}_frac{args.gold_fraction:.2f}_ep{args.epochs}_bs{args.batch_size}_lr{args.lr:g}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "GBM-9", run_name)
    os.makedirs(run_dir, exist_ok=True)

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()
        def flush(self):
            for s in self.streams:
                s.flush()

    log_file = open(os.path.join(run_dir, "train.log"), "w")
    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)

    # 8. Train Downstream Linear Probe on CAGE soft labels
    print(f"\nTraining downstream Linear Probe on DINOv2 using CAGE soft labels...")
    
    # We construct training datasets: DINO features as inputs, CAGE probability distribution as soft target labels
    train_dataset = SoftLabelDataset(train_dinov2, proba)
    eval_labels = [class_map[img.metadata["true_century"]] for img in val_imgs] if val_imgs else [class_map[img.metadata["true_century"]] for img in test_imgs]
    eval_dataset = HardLabelDataset(val_dinov2 if val_imgs else test_dinov2, eval_labels)
    test_dataset = HardLabelDataset(test_dinov2, [class_map[img.metadata["true_century"]] for img in test_imgs])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = nn.Linear(768, n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Soft Cross Entropy loss function
    def soft_cross_entropy(pred, target):
        return -torch.sum(target * torch.log_softmax(pred, dim=1), dim=1).mean()

    writer = SummaryWriter(log_dir=run_dir)

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(
                project="gyanbharatam-paleography",
                name=run_name,
                dir=run_dir,
                config={
                    "gold_fraction": args.gold_fraction,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "model_seed": args.model_seed,
                    "train_size": len(train_imgs),
                    "test_size": len(test_imgs),
                    "cage_unlabelled_acc": cage_unlabelled_acc,
                    "task": "weak_supervision_cage"
                }
            )
            wandb_run = wandb
        except ImportError:
            pass

    best_eval_acc = 0.0
    best_model_state = None
    metrics_history = []

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = soft_cross_entropy(outputs, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * inputs.size(0)

        epoch_loss = epoch_loss / len(train_dataset)

        # Evaluation on val split (or test if no val)
        model.eval()
        eval_correct = 0
        eval_total = 0
        with torch.no_grad():
            for inputs, targets in eval_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                eval_total += targets.size(0)
                eval_correct += predicted.eq(targets).sum().item()

        epoch_eval_acc = (eval_correct / eval_total) * 100
        if epoch_eval_acc > best_eval_acc:
            best_eval_acc = epoch_eval_acc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {epoch_loss:.4f} | Val Acc: {epoch_eval_acc:.2f}%")

        writer.add_scalar("Loss/Train", epoch_loss, epoch)
        writer.add_scalar("Accuracy/Val", epoch_eval_acc, epoch)

        if wandb_run:
            wandb_run.log({
                "epoch": epoch + 1,
                "loss": epoch_loss,
                "val_acc": epoch_eval_acc
            })

        metrics_history.append({
            "epoch": epoch + 1,
            "loss": epoch_loss,
            "val_acc": epoch_eval_acc
        })

    # Final evaluation on locked-away test split
    if best_model_state:
        model.load_state_dict(best_model_state)
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            test_total += targets.size(0)
            test_correct += predicted.eq(targets).sum().item()
    final_test_acc = (test_correct / test_total) * 100

    print(f"\n=== WEAK SUPERVISION RESULTS ===")
    print(f"CAGE Unlabelled Set Accuracy: {cage_unlabelled_acc:.2f}%")
    print(f"Best Val Accuracy: {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    print(f"=================================")

    summary = {
        "run_name": run_name,
        "gold_fraction": args.gold_fraction,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "model_seed": args.model_seed,
        "train_size": len(train_imgs),
        "val_size": len(val_imgs),
        "test_size": len(test_imgs),
        "sample_seed": args.sample_seed,
        "balance": args.balance,
        "cage_unlabelled_accuracy": cage_unlabelled_acc,
        "best_val_accuracy": best_eval_acc,
        "final_test_accuracy": final_test_acc,
        "task": "weak_supervision_cage",
        "metrics_history": metrics_history,
        "timestamp": timestamp
    }

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=4)

    config = vars(args)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    if wandb_run:
        wandb_run.summary["final_test_accuracy"] = final_test_acc
        wandb_run.finish()
        
    writer.close()

if __name__ == "__main__":
    main()
