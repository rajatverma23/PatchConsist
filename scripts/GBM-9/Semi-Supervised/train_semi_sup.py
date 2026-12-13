import os
import sys
import argparse
import json
import pickle
import time
import datetime
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import PROJECT_ROOT, load_dataset

DINO_CACHE_PATH = os.path.join(PROJECT_ROOT, "data/embeddings_dinov2.pkl")

class FeaturesDataset(Dataset):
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
    gold, unlabelled = [], []
    for indices in train_groups.values():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        take = min(len(shuffled), per_cls) if balance else max(1, int(len(shuffled) * frac))
        gold.extend(shuffled[:take])
        unlabelled.extend(shuffled[take:])
    return gold, unlabelled


def main():
    parser = argparse.ArgumentParser(description="Train Self-Training (Pseudo-Labeling) semi-supervised baseline on manuscript splits.")
    parser.add_argument("--gold_fraction", type=float, required=True, help="Fraction of training images to treat as labeled gold data.")
    parser.add_argument("--threshold", type=float, default=0.85, help="Confidence threshold for pseudo-label selection.")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs for training phases.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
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

    # 1. Load dataset splits from the manifest
    project_name = "Manuscript Dating Project"
    project = load_dataset()

    labels = project.labels
    n_classes = len(labels)
    class_map = {lbl.name: idx for idx, lbl in enumerate(labels)}

    db_images = project.images
    train_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "train"]
    val_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "val"]
    test_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "test"]

    if not train_db or not test_db:
        print("Error: Train/Test splits are missing from the manifest. Run create_splits.py first.")
        sys.exit(1)

    # Use val split for per-epoch evaluation when available
    eval_db = val_db if val_db else test_db

    # 2. Load DINOv2 embeddings
    if not os.path.exists(DINO_CACHE_PATH):
        print(f"Error: Embedding file {DINO_CACHE_PATH} not found.")
        sys.exit(1)
    with open(DINO_CACHE_PATH, "rb") as f:
        raw_dino_cache = pickle.load(f)

    # Normalize cache to relative paths
    dino_cache = {}
    for k, v in raw_dino_cache.items():
        idx = k.find("manuscripts/")
        if idx != -1:
            dino_cache[k[idx:]] = v

    # Clean valid splits
    train_imgs = []
    train_feats = []
    for img in train_db:
        p = img.image.name
        if p in dino_cache:
            train_imgs.append(img)
            train_feats.append(dino_cache[p])
            
    val_imgs = []
    val_feats = []
    for img in eval_db:
        p = img.image.name
        if p in dino_cache:
            val_imgs.append(img)
            val_feats.append(dino_cache[p])

    test_imgs = []
    test_feats = []
    for img in test_db:
        p = img.image.name
        if p in dino_cache:
            test_imgs.append(img)
            test_feats.append(dino_cache[p])

    train_feats = np.array(train_feats)
    val_feats = np.array(val_feats) if val_feats else np.empty((0, 768))
    test_feats = np.array(test_feats)
    y_val = np.array([class_map[img.metadata["true_century"]] for img in val_imgs])
    y_test = np.array([class_map[img.metadata["true_century"]] for img in test_imgs])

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

    gold_feats = train_feats[gold_indices]
    y_gold = np.array([class_map[train_imgs[idx].metadata["true_century"]] for idx in gold_indices])
    
    unlabelled_feats = train_feats[unlabelled_indices]

    # Setup directories
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_prefix = f"{args.run_tag}_" if args.run_tag else ""
    run_name = args.run_name or f"{tag_prefix}self_training_{args.balance}_mseed{args.model_seed}_sseed{args.sample_seed}_frac{args.gold_fraction:.2f}_thr{args.threshold:g}_ep{args.epochs}_bs{args.batch_size}_lr{args.lr:g}_{timestamp}"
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

    # Setup Wandb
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
                    "threshold": args.threshold,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "model_seed": args.model_seed,
                    "train_size": len(train_imgs),
                    "test_size": len(test_imgs),
                    "task": "semi_supervised_self_training"
                }
            )
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)

    # 4. Phase 1: Train model on Labeled Gold set only
    print("\n--- Phase 1: Training initial model on Labeled Gold set ---")
    model = nn.Linear(768, n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    gold_dataset = FeaturesDataset(gold_feats, y_gold)
    gold_loader = DataLoader(gold_dataset, batch_size=args.batch_size, shuffle=True)

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for inputs, targets in gold_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * inputs.size(0)
            
    print("Finished training initial classifier on gold set.")

    # 5. Phase 2: Generate pseudo-labels for unlabelled set
    print("\n--- Phase 2: Generating pseudo-labels for unlabelled set ---")
    model.eval()
    pseudo_feats = []
    pseudo_labels = []
    
    unlabelled_dataset = FeaturesDataset(unlabelled_feats, np.zeros(len(unlabelled_feats)))
    unlabelled_loader = DataLoader(unlabelled_dataset, batch_size=args.batch_size, shuffle=False)
    
    unlabelled_ptr = 0
    with torch.no_grad():
        for inputs, _ in unlabelled_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            max_probs, predicted = probs.max(1)
            
            for i in range(inputs.size(0)):
                prob = max_probs[i].item()
                label = predicted[i].item()
                
                # Check confidence threshold
                if prob >= args.threshold:
                    pseudo_feats.append(unlabelled_feats[unlabelled_ptr])
                    pseudo_labels.append(label)
                unlabelled_ptr += 1

    print(f"Generated {len(pseudo_labels)} pseudo-labels above threshold {args.threshold} (out of {len(unlabelled_feats)} unlabelled images).")

    # Evaluate accuracy of generated pseudo-labels against ground truth (sanity check)
    if len(pseudo_labels) > 0:
        correct_pseudos = 0
        for p_idx, idx in enumerate(unlabelled_indices):
            # Locate items that were selected
            # Note: We find if unlabelled_feats[p_idx] was added. Since order is same:
            pass
        # Easy way: Re-iterate indices
        correct_count = 0
        active_pseudos = 0
        unlabelled_ptr = 0
        with torch.no_grad():
            for inputs, _ in unlabelled_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                probs = torch.softmax(outputs, dim=1)
                max_probs, predicted = probs.max(1)
                
                for i in range(inputs.size(0)):
                    prob = max_probs[i].item()
                    label = predicted[i].item()
                    
                    if prob >= args.threshold:
                        true_label = class_map[train_imgs[unlabelled_indices[unlabelled_ptr]].metadata["true_century"]]
                        if label == true_label:
                            correct_count += 1
                        active_pseudos += 1
                    unlabelled_ptr += 1
        pseudo_label_accuracy = (correct_count / active_pseudos * 100) if active_pseudos > 0 else 0.0
        print(f"Empirical Accuracy of pseudo-labels: {pseudo_label_accuracy:.2f}%")
    else:
        pseudo_label_accuracy = 0.0

    # 6. Phase 3: Train final classifier on combined (Gold + Pseudo-labeled) dataset
    print("\n--- Phase 3: Training final classifier on combined set ---")
    if len(pseudo_labels) > 0:
        combined_feats = np.concatenate([gold_feats, np.array(pseudo_feats)], axis=0)
        combined_labels = np.concatenate([y_gold, np.array(pseudo_labels)], axis=0)
    else:
        combined_feats = gold_feats
        combined_labels = y_gold

    print(f"Combined dataset size: {len(combined_labels)} items ({len(y_gold)} gold, {len(pseudo_labels)} pseudo-labeled).")

    final_model = nn.Linear(768, n_classes).to(device)
    final_optimizer = torch.optim.Adam(final_model.parameters(), lr=args.lr)
    
    combined_dataset = FeaturesDataset(combined_feats, combined_labels)
    combined_loader = DataLoader(combined_dataset, batch_size=args.batch_size, shuffle=True)
    eval_dataset = FeaturesDataset(val_feats, y_val) if len(val_imgs) > 0 else FeaturesDataset(test_feats, y_test)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)
    test_dataset = FeaturesDataset(test_feats, y_test)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    best_eval_acc = 0.0
    best_model_state = None
    metrics_history = []

    for epoch in range(args.epochs):
        final_model.train()
        epoch_loss = 0.0
        for inputs, targets in combined_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            final_optimizer.zero_grad()
            outputs = final_model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            final_optimizer.step()
            epoch_loss += loss.item() * inputs.size(0)

        epoch_loss = epoch_loss / len(combined_dataset)

        # Evaluate on val split (or test if no val)
        final_model.eval()
        eval_correct = 0
        eval_total = 0
        with torch.no_grad():
            for inputs, targets in eval_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = final_model(inputs)
                _, predicted = outputs.max(1)
                eval_total += targets.size(0)
                eval_correct += predicted.eq(targets).sum().item()

        epoch_eval_acc = (eval_correct / eval_total) * 100
        if epoch_eval_acc > best_eval_acc:
            best_eval_acc = epoch_eval_acc
            best_model_state = {k: v.clone() for k, v in final_model.state_dict().items()}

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
        final_model.load_state_dict(best_model_state)
    final_model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = final_model(inputs)
            _, predicted = outputs.max(1)
            test_total += targets.size(0)
            test_correct += predicted.eq(targets).sum().item()
    final_test_acc = (test_correct / test_total) * 100

    print(f"\n=== SELF-TRAINING RESULTS ===")
    print(f"Pseudo-labels Count: {len(pseudo_labels)}")
    print(f"Pseudo-label Accuracy: {pseudo_label_accuracy:.2f}%")
    print(f"Best Val Accuracy: {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    print(f"=============================")

    summary = {
        "run_name": run_name,
        "gold_fraction": args.gold_fraction,
        "threshold": args.threshold,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "model_seed": args.model_seed,
        "train_size": len(train_imgs),
        "val_size": len(val_imgs),
        "test_size": len(test_imgs),
        "sample_seed": args.sample_seed,
        "balance": args.balance,
        "pseudo_labels_count": len(pseudo_labels),
        "pseudo_label_accuracy": pseudo_label_accuracy,
        "best_val_accuracy": best_eval_acc,
        "final_test_accuracy": final_test_acc,
        "task": "semi_supervised_self_training",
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
