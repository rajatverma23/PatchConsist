import os
import sys
import argparse
import json
import pickle
import datetime
import random
import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

DTD_ROOT = os.path.join(PROJECT_ROOT, "data/DTD")
DTD_IMAGES_DIR = os.path.join(DTD_ROOT, "images")
DTD_LABELS_DIR = os.path.join(DTD_ROOT, "labels")
DTD_DINO_CACHE = os.path.join(PROJECT_ROOT, "data/dtd_embeddings_dinov2.pkl")

import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.tensorboard import SummaryWriter

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False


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


class DTDDataset(Dataset):
    def __init__(self, items, class_to_idx, transform=None):
        self.img_paths = [i[0] for i in items]
        self.labels = [class_to_idx[i[1]] for i in items]
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


class DTDFeaturesDataset(Dataset):
    def __init__(self, items, class_to_idx, dino_cache):
        self.features = []
        self.labels = []
        for path, lbl in items:
            if path in dino_cache:
                self.features.append(dino_cache[path])
                self.labels.append(class_to_idx[lbl])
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


def main():
    parser = argparse.ArgumentParser(description="Train fully supervised Skyline baselines for DTD.")
    parser.add_argument("--model", type=str, choices=["linear_dino", "resnet50", "dinov2"],
                        default="linear_dino")
    parser.add_argument("--split", type=int, default=1, choices=range(1, 11),
                        help="Official DTD split index (1-10).")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subsample_frac", type=float, default=1.0,
                        help="Fraction of train set to use (0.0-1.0].")
    parser.add_argument("--subsample_seed", type=int, default=None)
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run_name", type=str, default="")
    args = parser.parse_args()

    subsample_seed = args.subsample_seed if args.subsample_seed is not None else args.seed
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    class_names = get_class_names()
    n_classes = len(class_names)
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
    print(f"Classes ({n_classes}): {class_names}")

    train_paths, train_labels = load_dtd_split(args.split, "train")
    val_paths, val_labels = load_dtd_split(args.split, "val")
    test_paths, test_labels = load_dtd_split(args.split, "test")

    all_train_items = list(zip(train_paths, train_labels))
    val_items = list(zip(val_paths, val_labels))
    test_items = list(zip(test_paths, test_labels))

    if args.subsample_frac < 1.0:
        label_groups = {}
        for item in all_train_items:
            label_groups.setdefault(item[1], []).append(item)
        labeled_items, _ = subsample_gold(
            label_groups, args.subsample_frac, subsample_seed,
            balance=(args.balance == "balanced"))
    else:
        labeled_items = all_train_items

    print(f"\n=== Dataset Split Summary ===")
    print(f"  Train (labeled): {len(labeled_items)}  ({args.subsample_frac*100:.1f}% of {len(all_train_items)})")
    for lbl, n in _label_counts(labeled_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Validation: {len(val_items)}")
    for lbl, n in _label_counts(val_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Test: {len(test_items)}")
    for lbl, n in _label_counts(test_items).items():
        print(f"    {lbl}: {n}")
    print("=============================\n")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    frac_tag = f"_frac{args.subsample_frac:.2f}" if args.subsample_frac < 1.0 else ""
    run_name = args.run_name or f"skyline_{args.model}_{args.balance}_split{args.split}_seed{args.seed}_ss{subsample_seed}{frac_tag}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "DTD", run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")

    num_workers = 2 if args.model != "linear_dino" else 0

    if args.model == "linear_dino":
        if not os.path.exists(DTD_DINO_CACHE):
            print(f"Error: DINOv2 cache not found at {DTD_DINO_CACHE}. Run setup_dtd_project.py first.")
            sys.exit(1)
        with open(DTD_DINO_CACHE, "rb") as f:
            dino_cache = pickle.load(f)

        train_dataset = DTDFeaturesDataset(labeled_items, class_to_idx, dino_cache)
        val_dataset = DTDFeaturesDataset(val_items, class_to_idx, dino_cache)
        test_dataset = DTDFeaturesDataset(test_items, class_to_idx, dino_cache)
        model = nn.Linear(768, n_classes).to(device)

    else:
        train_transform, val_transform = get_transforms()
        train_dataset = DTDDataset(labeled_items, class_to_idx, train_transform)
        val_dataset = DTDDataset(val_items, class_to_idx, val_transform)
        test_dataset = DTDDataset(test_items, class_to_idx, val_transform)

        if args.model == "resnet50":
            model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            model.fc = nn.Linear(model.fc.in_features, n_classes)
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

            model = DINOv2FineTune(dino_backbone, n_classes).to(device)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=num_workers)

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(project="gyanbharatam-dtd", name=run_name, dir=run_dir, config={
                "model": args.model, "split": args.split, "epochs": args.epochs,
                "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed,
                "subsample_frac": args.subsample_frac, "balance": args.balance,
                "labeled_size": len(labeled_items), "val_size": len(val_items),
                "test_size": len(test_items), "task": "skyline_supervised",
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
    _, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"=== FINAL TEST ACCURACY: {test_acc:.2f}% ===")

    summary = {
        "run_name": run_name, "model": args.model, "split": args.split,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "seed": args.seed, "subsample_frac": args.subsample_frac,
        "subsample_seed": subsample_seed, "balance": args.balance,
        "labeled_size": len(labeled_items), "val_size": len(val_items),
        "test_size": len(test_items), "best_val_accuracy": best_val_acc,
        "final_test_accuracy": test_acc, "task": "skyline_supervised",
        "metrics_history": metrics_history, "timestamp": timestamp,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=4)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=4)

    if wandb_run:
        wandb_run.summary["final_test_accuracy"] = test_acc
        wandb_run.finish()
    writer.close()


if __name__ == "__main__":
    main()
