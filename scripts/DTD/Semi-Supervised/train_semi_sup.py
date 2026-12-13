import os
import sys
import argparse
import json
import pickle
import datetime
import random
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

DTD_ROOT = os.path.join(PROJECT_ROOT, "data/DTD")
DTD_IMAGES_DIR = os.path.join(DTD_ROOT, "images")
DTD_LABELS_DIR = os.path.join(DTD_ROOT, "labels")
DTD_DINO_CACHE = os.path.join(PROJECT_ROOT, "data/dtd_embeddings_dinov2.pkl")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter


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


class FeaturesDataset(Dataset):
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
    parser = argparse.ArgumentParser(description="Self-Training (pseudo-labeling) on DTD DINOv2 embeddings.")
    parser.add_argument("--split", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--gold_fraction", type=float, default=0.10)
    parser.add_argument("--threshold", type=float, default=0.85)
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

    def items_to_feats_labels(items):
        feats, lbls = [], []
        for path, lbl in items:
            if path in dino_cache:
                feats.append(dino_cache[path])
                lbls.append(class_to_idx[lbl])
        return np.array(feats), np.array(lbls)

    train_feats, _ = items_to_feats_labels(all_train_items)
    train_item_indices = [i for i, (p, _) in enumerate(all_train_items) if p in dino_cache]
    valid_train_items = [all_train_items[i] for i in train_item_indices]

    label_groups = {}
    for i, (path, lbl) in enumerate(valid_train_items):
        label_groups.setdefault(lbl, []).append((path, lbl, i))

    gold_tuples, unlabelled_tuples = subsample_gold(
        label_groups, args.gold_fraction, args.subsample_seed,
        balance=(args.balance == "balanced"))

    gold_indices = [t[2] for t in gold_tuples]
    unlabelled_indices = [t[2] for t in unlabelled_tuples]

    all_feats = np.array([dino_cache[p] for p, _ in valid_train_items if p in dino_cache])
    all_true_labels = np.array([class_to_idx[lbl] for _, lbl in valid_train_items])

    gold_feats = all_feats[gold_indices]
    y_gold = all_true_labels[gold_indices]
    unlabelled_feats = all_feats[unlabelled_indices]

    val_feats, y_val = items_to_feats_labels(val_items)
    test_feats, y_test = items_to_feats_labels(test_items)

    eval_feats = val_feats if len(val_feats) > 0 else test_feats
    y_eval = y_val if len(y_val) > 0 else y_test

    _gold_lbl_items = [valid_train_items[i] for i in gold_indices]
    _ulb_lbl_items = [valid_train_items[i] for i in unlabelled_indices]
    print(f"\n=== Dataset Split Summary ===")
    print(f"  Train (labeled gold): {len(gold_indices)}")
    for lbl, n in _label_counts(_gold_lbl_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Unlabelled pool: {len(unlabelled_indices)}")
    for lbl, n in _label_counts(_ulb_lbl_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Validation: {len(val_feats)}")
    for lbl, n in _label_counts(val_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Test: {len(test_feats)}")
    for lbl, n in _label_counts(test_items).items():
        print(f"    {lbl}: {n}")
    print("=============================\n")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"self_training_{args.balance}_split{args.split}_seed{args.seed}_ss{args.subsample_seed}_frac{args.gold_fraction:.2f}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "DTD", run_name)
    os.makedirs(run_dir, exist_ok=True)

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(project="gyanbharatam-dtd", name=run_name, dir=run_dir, config={
                "split": args.split, "gold_fraction": args.gold_fraction,
                "threshold": args.threshold, "epochs": args.epochs,
                "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed,
                "task": "semi_supervised_self_training",
            })
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)
    criterion = nn.CrossEntropyLoss()

    print("\n--- Phase 1: Training initial model on Labeled Gold set ---")
    model = nn.Linear(768, n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    gold_dataset = FeaturesDataset(gold_feats, y_gold)
    gold_loader = DataLoader(gold_dataset, batch_size=args.batch_size, shuffle=True)

    for epoch in range(args.epochs):
        model.train()
        for inputs, targets in gold_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
    print("Finished Phase 1.")

    print("\n--- Phase 2: Generating pseudo-labels for unlabelled set ---")
    model.eval()
    pseudo_feats, pseudo_labels = [], []
    unlabelled_dataset = FeaturesDataset(unlabelled_feats, np.zeros(len(unlabelled_feats), dtype=np.int64))
    unlabelled_loader = DataLoader(unlabelled_dataset, batch_size=args.batch_size, shuffle=False)

    ulb_ptr = 0
    correct_count, active_pseudos = 0, 0
    with torch.no_grad():
        for inputs, _ in unlabelled_loader:
            inputs = inputs.to(device)
            probs = torch.softmax(model(inputs), dim=1)
            max_probs, predicted = probs.max(1)
            for i in range(inputs.size(0)):
                if max_probs[i].item() >= args.threshold:
                    pseudo_feats.append(unlabelled_feats[ulb_ptr])
                    pseudo_labels.append(predicted[i].item())
                    if predicted[i].item() == all_true_labels[unlabelled_indices[ulb_ptr]]:
                        correct_count += 1
                    active_pseudos += 1
                ulb_ptr += 1

    pseudo_label_accuracy = (correct_count / active_pseudos * 100) if active_pseudos > 0 else 0.0
    print(f"Generated {len(pseudo_labels)} pseudo-labels (threshold={args.threshold}). "
          f"Empirical accuracy: {pseudo_label_accuracy:.2f}%")

    print("\n--- Phase 3: Training final classifier on combined set ---")
    if pseudo_labels:
        combined_feats = np.concatenate([gold_feats, np.array(pseudo_feats)], axis=0)
        combined_labels = np.concatenate([y_gold, np.array(pseudo_labels)], axis=0)
    else:
        combined_feats = gold_feats
        combined_labels = y_gold

    print(f"Combined: {len(combined_labels)} items ({len(y_gold)} gold, {len(pseudo_labels)} pseudo).")

    final_model = nn.Linear(768, n_classes).to(device)
    final_optimizer = torch.optim.Adam(final_model.parameters(), lr=args.lr)
    combined_loader = DataLoader(FeaturesDataset(combined_feats, combined_labels),
                                 batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(FeaturesDataset(eval_feats, y_eval),
                             batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(FeaturesDataset(test_feats, y_test),
                             batch_size=args.batch_size, shuffle=False)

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
        epoch_loss /= len(combined_feats)

        final_model.eval()
        eval_correct = eval_total = 0
        with torch.no_grad():
            for inputs, targets in eval_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                _, predicted = final_model(inputs).max(1)
                eval_total += targets.size(0)
                eval_correct += predicted.eq(targets).sum().item()
        eval_acc = (eval_correct / eval_total) * 100
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            best_model_state = {k: v.clone() for k, v in final_model.state_dict().items()}

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {epoch_loss:.4f} | Val Acc: {eval_acc:.2f}%")
        writer.add_scalar("Loss/Train", epoch_loss, epoch)
        writer.add_scalar("Accuracy/Val", eval_acc, epoch)
        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss": epoch_loss, "val_acc": eval_acc})
        metrics_history.append({"epoch": epoch+1, "loss": epoch_loss, "val_acc": eval_acc})

    if best_model_state:
        final_model.load_state_dict(best_model_state)
    final_model.eval()
    test_correct = test_total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, predicted = final_model(inputs).max(1)
            test_total += targets.size(0)
            test_correct += predicted.eq(targets).sum().item()
    final_test_acc = (test_correct / test_total) * 100

    print(f"\n=== SELF-TRAINING RESULTS ===")
    print(f"Pseudo-labels Count: {len(pseudo_labels)}")
    print(f"Pseudo-label Accuracy: {pseudo_label_accuracy:.2f}%")
    print(f"Best Val Accuracy: {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")

    summary = {
        "run_name": run_name, "split": args.split, "gold_fraction": args.gold_fraction,
        "threshold": args.threshold, "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "seed": args.seed, "subsample_seed": args.subsample_seed,
        "balance": args.balance, "pseudo_labels_count": len(pseudo_labels),
        "pseudo_label_accuracy": pseudo_label_accuracy, "best_val_accuracy": best_eval_acc,
        "final_test_accuracy": final_test_acc, "task": "semi_supervised_self_training",
        "metrics_history": metrics_history, "timestamp": timestamp,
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
