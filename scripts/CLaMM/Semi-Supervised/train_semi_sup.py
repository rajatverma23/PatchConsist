import os
import sys
import argparse
import json
import pickle
import datetime
import random
import numpy as np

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


def load_clamm_split(seed=42, val_frac=0.50):
    val_pct = int(round(val_frac * 100))
    path = os.path.join(CLAMM_SPLITS_DIR, f"split_seed{seed}_val{val_pct}.json")
    if not os.path.exists(path):
        print(f"Error: split file not found at {path}. Run create_splits.py first.")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def items_from_records(records):
    items = [(r["image_path"], r["date_type"] - 1) for r in records if os.path.exists(r["image_path"])]
    missing = len(records) - len(items)
    if missing:
        print(f"Warning: {missing} image file(s) listed in CSV are missing from disk and will be skipped.")
    return items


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


def evaluate_features(model, feats, labels, batch_size, device):
    dataset = FeaturesDataset(feats, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, predicted = model(inputs).max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return (correct / total) * 100 if total > 0 else 0.0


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
    parser = argparse.ArgumentParser(description="Self-Training (pseudo-labeling) on CLaMM DINOv2 embeddings.")
    parser.add_argument("--seed", type=int, default=42, help="Split seed.")
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation (default: 0.50). Must match the value used in create_splits.py.")
    parser.add_argument("--gold_fraction", type=float, default=0.10)
    parser.add_argument("--threshold", type=float, default=0.85)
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

    valid_train = [(p, l) for p, l in all_train_items if p in dino_cache]
    label_groups = {}
    for i, (path, lbl) in enumerate(valid_train):
        label_groups.setdefault(lbl, []).append((path, lbl, i))

    gold_tuples, unlabelled_tuples = subsample_gold(
        label_groups, args.gold_fraction, args.subsample_seed,
        balance=(args.subsample_balance == "balanced"))

    gold_indices = [t[2] for t in gold_tuples]
    unlabelled_indices = [t[2] for t in unlabelled_tuples]

    all_feats = np.array([dino_cache[p] for p, _ in valid_train])
    all_true_labels = np.array([l for _, l in valid_train])

    gold_feats = all_feats[gold_indices]
    y_gold = all_true_labels[gold_indices]
    unlabelled_feats = all_feats[unlabelled_indices]

    def get_feats_labels(items):
        feats = np.array([dino_cache[p] for p, _ in items if p in dino_cache])
        lbls = np.array([l for p, l in items if p in dino_cache])
        return feats, lbls

    val_feats, y_val = get_feats_labels(val_items)
    test3_feats, y_test3 = get_feats_labels(test3_items)
    test4_feats, y_test4 = get_feats_labels(test4_items)

    print_split_summary(gold_tuples, unlabelled_tuples, val_items, test3_items, test4_items)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"self_training_seed{args.seed}_mseed{args.model_seed}_ss{args.subsample_seed}_frac{args.gold_fraction:.2f}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "CLaMM", run_name)
    os.makedirs(run_dir, exist_ok=True)

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(project="gyanbharatam-clamm", name=run_name, dir=run_dir, config={
                "gold_fraction": args.gold_fraction,
                "threshold": args.threshold, "epochs": args.epochs,
                "batch_size": args.batch_size, "lr": args.lr, "task": "semi_supervised_self_training",
            })
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)
    criterion = nn.CrossEntropyLoss()

    print("\n--- Phase 1: Training initial model on Labeled Gold set ---")
    model = nn.Linear(768, N_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    gold_loader = DataLoader(FeaturesDataset(gold_feats, y_gold), batch_size=args.batch_size, shuffle=True)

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
    ulb_loader = DataLoader(FeaturesDataset(unlabelled_feats, np.zeros(len(unlabelled_feats), dtype=np.int64)),
                            batch_size=args.batch_size, shuffle=False)

    ulb_ptr = 0
    correct_count, active_pseudos = 0, 0
    with torch.no_grad():
        for inputs, _ in ulb_loader:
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

    final_model = nn.Linear(768, N_CLASSES).to(device)
    final_optimizer = torch.optim.Adam(final_model.parameters(), lr=args.lr)
    combined_loader = DataLoader(FeaturesDataset(combined_feats, combined_labels),
                                 batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(FeaturesDataset(val_feats, y_val), batch_size=args.batch_size, shuffle=False)

    best_val_acc = 0.0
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

        val_acc = evaluate_features(final_model, val_feats, y_val, args.batch_size, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.clone() for k, v in final_model.state_dict().items()}

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {epoch_loss:.4f} | Val Acc: {val_acc:.2f}%")
        writer.add_scalar("Loss/Train", epoch_loss, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss": epoch_loss, "val_acc": val_acc})
        metrics_history.append({"epoch": epoch+1, "loss": epoch_loss, "val_acc": val_acc})

    if best_model_state:
        final_model.load_state_dict(best_model_state)
    test3_acc = evaluate_features(final_model, test3_feats, y_test3, args.batch_size, device)
    test4_acc = evaluate_features(final_model, test4_feats, y_test4, args.batch_size, device)

    print(f"\n=== SELF-TRAINING RESULTS ===")
    print(f"Pseudo-labels Count: {len(pseudo_labels)}")
    print(f"Pseudo-label Accuracy: {pseudo_label_accuracy:.2f}%")
    print(f"Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"Final Test3 Accuracy: {test3_acc:.2f}%")
    print(f"Final Test4 Accuracy: {test4_acc:.2f}%")

    summary = {
        "run_name": run_name, "seed": args.seed,
        "gold_fraction": args.gold_fraction, "threshold": args.threshold,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "model_seed": args.model_seed, "subsample_seed": args.subsample_seed,
        "subsample_balance": args.subsample_balance, "pseudo_labels_count": len(pseudo_labels),
        "pseudo_label_accuracy": pseudo_label_accuracy, "best_val_accuracy": best_val_acc,
        "test3_accuracy": test3_acc, "test4_accuracy": test4_acc,
        "task": "semi_supervised_self_training", "metrics_history": metrics_history,
        "timestamp": timestamp,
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
