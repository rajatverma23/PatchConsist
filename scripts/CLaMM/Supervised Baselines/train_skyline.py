import os
import sys
import argparse
import json
import pickle
import datetime
import random
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # CLaMM TIFs exceed PIL's default decompression-bomb limit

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
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.tensorboard import SummaryWriter

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False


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


def get_transforms():
    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, val_transform


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return total_loss / total, (correct / total) * 100


class CLaMMDataset(Dataset):
    def __init__(self, items, transform=None):
        self.img_paths = [i[0] for i in items]
        self.labels = [i[1] for i in items]
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


class CLaMMFeaturesDataset(Dataset):
    def __init__(self, items, dino_cache):
        self.features = []
        self.labels = []
        for path, lbl in items:
            if path in dino_cache:
                self.features.append(dino_cache[path])
                self.labels.append(lbl)
        self.features = torch.tensor(np.array(self.features), dtype=torch.float32)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def _label_counts(items):
    counts = {}
    for _, lbl in items:
        counts[lbl] = counts.get(lbl, 0) + 1
    return dict(sorted(counts.items()))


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
    parser = argparse.ArgumentParser(description="Train fully supervised Skyline baselines for CLaMM.")
    parser.add_argument("--model", type=str, choices=["linear_dino", "resnet50", "dinov2"],
                        default="linear_dino")
    parser.add_argument("--seed", type=int, default=42, help="Split seed (must match create_splits.py seed).")
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation (default: 0.50). Must match the value used in create_splits.py.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--model_seed", type=int, default=42, help="Seed for model init and training.")
    parser.add_argument("--subsample_frac", type=float, default=1.0,
                        help="Fraction of train set to use (0.0-1.0].")
    parser.add_argument("--subsample_seed", type=int, default=None)
    parser.add_argument("--subsample_balance", choices=["proportional", "balanced"], default="proportional",
                        help="Subsampling mode within the train split.")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run_name", type=str, default="")
    args = parser.parse_args()

    subsample_seed = args.subsample_seed if args.subsample_seed is not None else args.model_seed
    set_seed(args.model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    split_data = load_clamm_split(args.seed, args.val_frac)
    n_classes = N_CLASSES

    all_train_items = items_from_records(split_data["train"])
    val_items = items_from_records(split_data["val"])
    test3_items = items_from_records(split_data["test3"])
    test4_items = items_from_records(split_data["test4"])

    if args.subsample_frac < 1.0:
        label_groups = {}
        for item in all_train_items:
            label_groups.setdefault(item[1], []).append(item)
        labeled_items, _ = subsample_gold(
            label_groups, args.subsample_frac, subsample_seed,
            balance=(args.subsample_balance == "balanced"))
    else:
        labeled_items = all_train_items

    print_split_summary(labeled_items, [], val_items, test3_items, test4_items)
    print(f"  Train fraction: {args.subsample_frac*100:.1f}% of {len(all_train_items)} | In-dist classes: {n_classes}\n")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    frac_tag = f"_frac{args.subsample_frac:.2f}" if args.subsample_frac < 1.0 else ""
    run_name = args.run_name or f"skyline_{args.model}_seed{args.seed}_mseed{args.model_seed}_ss{subsample_seed}{frac_tag}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "CLaMM", run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")

    num_workers = 2 if args.model != "linear_dino" else 0

    if args.model == "linear_dino":
        if not os.path.exists(CLAMM_DINO_CACHE):
            print(f"Error: DINOv2 cache not found at {CLAMM_DINO_CACHE}. Run setup_clamm_project.py first.")
            sys.exit(1)
        with open(CLAMM_DINO_CACHE, "rb") as f:
            dino_cache = pickle.load(f)

        train_dataset = CLaMMFeaturesDataset(labeled_items, dino_cache)
        val_dataset = CLaMMFeaturesDataset(val_items, dino_cache)
        test3_dataset = CLaMMFeaturesDataset(test3_items, dino_cache)
        test4_dataset = CLaMMFeaturesDataset(test4_items, dino_cache)
        model = nn.Linear(768, N_CLASSES).to(device)

    else:
        train_transform, val_transform = get_transforms()
        train_dataset = CLaMMDataset(labeled_items, train_transform)
        val_dataset = CLaMMDataset(val_items, val_transform)
        test3_dataset = CLaMMDataset(test3_items, val_transform)
        test4_dataset = CLaMMDataset(test4_items, val_transform)

        if args.model == "resnet50":
            model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
            model = model.to(device)
        elif args.model == "dinov2":
            print("Loading DINOv2 model from PyTorch Hub...")
            dino_backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")

            class DINOv2FineTune(nn.Module):
                def __init__(self, backbone, num_classes):
                    super().__init__()
                    self.backbone = backbone
                    self.classifier = nn.Linear(768, num_classes)

                def forward(self, x):
                    return self.classifier(self.backbone(x))

            model = DINOv2FineTune(dino_backbone, N_CLASSES).to(device)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=num_workers)
    test3_loader = DataLoader(test3_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=num_workers)
    test4_loader = DataLoader(test4_dataset, batch_size=args.batch_size, shuffle=False,
                              num_workers=num_workers)

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(project="gyanbharatam-clamm", name=run_name, dir=run_dir, config={
                "model": args.model, "seed": args.seed,
                "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                "model_seed": args.model_seed, "subsample_frac": args.subsample_frac,
                "subsample_balance": args.subsample_balance, "labeled_size": len(labeled_items),
                "val_size": len(val_items), "test3_size": len(test3_items),
                "test4_size": len(test4_items), "task": "skyline_supervised",
            })
            wandb_run = wandb
            print("Weights & Biases initialised successfully.")
        except ImportError:
            print("Warning: 'wandb' not found. Logging locally.")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    writer = SummaryWriter(log_dir=run_dir)

    best_val_acc = 0.0
    metrics_history = []

    print(f"\nStarting supervised training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for inputs, targets in train_loader:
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
        epoch_train_loss = total_loss / total
        epoch_train_acc = (correct / total) * 100

        epoch_val_loss, epoch_val_acc = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}%")

        writer.add_scalar("Loss/Train", epoch_train_loss, epoch)
        writer.add_scalar("Accuracy/Train", epoch_train_acc, epoch)
        writer.add_scalar("Loss/Val", epoch_val_loss, epoch)
        writer.add_scalar("Accuracy/Val", epoch_val_acc, epoch)

        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "train_loss": epoch_train_loss,
                           "train_acc": epoch_train_acc, "val_loss": epoch_val_loss,
                           "val_acc": epoch_val_acc})

        metrics_history.append({"epoch": epoch+1, "train_loss": epoch_train_loss,
                                 "train_acc": epoch_train_acc, "val_loss": epoch_val_loss,
                                 "val_acc": epoch_val_acc})

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

    print("\nLoading best checkpoint for test evaluation...")
    model.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))
    _, test3_acc = evaluate(model, test3_loader, criterion, device)
    _, test4_acc = evaluate(model, test4_loader, criterion, device)
    print(f"=== FINAL TEST3 (closed-set) ACCURACY: {test3_acc:.2f}% ===")
    print(f"=== FINAL TEST4 (open-set) ACCURACY:   {test4_acc:.2f}% ===")

    summary = {
        "run_name": run_name, "model": args.model, "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "model_seed": args.model_seed, "subsample_frac": args.subsample_frac,
        "subsample_seed": subsample_seed, "subsample_balance": args.subsample_balance,
        "labeled_size": len(labeled_items), "val_size": len(val_items),
        "test3_size": len(test3_items), "test4_size": len(test4_items),
        "best_val_accuracy": best_val_acc, "test3_accuracy": test3_acc,
        "test4_accuracy": test4_acc, "task": "skyline_supervised",
        "metrics_history": metrics_history, "timestamp": timestamp,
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
