import os
import sys
import argparse
import json
import pickle
import time
import datetime
import random
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import PROJECT_ROOT, load_dataset

import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.tensorboard import SummaryWriter


DINO_CACHE_PATH = os.path.join(PROJECT_ROOT, "data/embeddings_dinov2.pkl")

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False


class ManuscriptDataset(Dataset):
    def __init__(self, db_images, class_to_idx, transform=None):
        self.images = db_images
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_obj = self.images[idx]
        image = Image.open(img_obj.image.path).convert("RGB")
        label_name = img_obj.metadata.get("true_century") if img_obj.metadata else "Unknown"
        label = self.class_to_idx.get(label_name, 0)
        if self.transform:
            image = self.transform(image)
        return image, label


class UnlabeledManuscriptDataset(Dataset):
    """Returns only images (no labels) for semi-supervised unlabeled pool."""
    def __init__(self, db_images, transform=None):
        self.images = db_images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_obj = self.images[idx]
        image = Image.open(img_obj.image.path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image


class DINOFeaturesDataset(Dataset):
    def __init__(self, db_images, class_to_idx, dino_cache):
        self.features = []
        self.labels = []
        for img in db_images:
            rel_path = img.image.name
            if rel_path in dino_cache:
                self.features.append(dino_cache[rel_path])
                label_name = img.metadata.get("true_century") if img.metadata else "Unknown"
                self.labels.append(class_to_idx.get(label_name, 0))

        self.features = torch.tensor(np.array(self.features), dtype=torch.float32)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _century_counts(imgs):
    counts = {}
    for img in imgs:
        cent = (img.metadata or {}).get("true_century", "unknown")
        counts[cent] = counts.get(cent, 0) + 1
    return dict(sorted(counts.items()))


def subsample_gold(train_groups, frac, seed, balance=False):
    rng = random.Random(seed)
    if balance:
        n_total   = sum(len(v) for v in train_groups.values())
        n_present = sum(1 for v in train_groups.values() if v)
        target    = max(1, int(n_total * frac))
        per_cls   = (target // n_present) if n_present else 0
    gold, unlabelled = [], []
    for imgs in train_groups.values():
        shuffled = list(imgs)
        rng.shuffle(shuffled)
        take = min(len(shuffled), per_cls) if balance else max(1, int(len(shuffled) * frac))
        gold.extend(shuffled[:take])
        unlabelled.extend(shuffled[take:])
    return gold, unlabelled


def subsample_train(train_imgs, frac, seed, balance=False):
    """Split train_imgs into (labeled, unlabeled), stratified by century."""
    if frac >= 1.0:
        return list(train_imgs), []
    groups = {}
    for img in train_imgs:
        cent = (img.metadata or {}).get("true_century", "__unknown__")
        groups.setdefault(cent, []).append(img)
    return subsample_gold(groups, frac, seed, balance)


def train_supervised(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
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
    return total_loss / total, (correct / total) * 100


def train_semisup(model, labeled_loader, unlabeled_loader, criterion, optimizer,
                  device, pseudo_threshold, pseudo_lambda):
    """One epoch of pseudo-label semi-supervised training for DINOv2 fine-tune."""
    model.train()
    total_loss, sup_correct, sup_total = 0.0, 0, 0
    pseudo_used = 0

    unlabeled_iter = iter(unlabeled_loader)

    for inputs_l, targets_l in labeled_loader:
        inputs_l, targets_l = inputs_l.to(device), targets_l.to(device)
        optimizer.zero_grad()

        # Supervised loss on labeled batch
        outputs_l = model(inputs_l)
        sup_loss = criterion(outputs_l, targets_l)

        # Pseudo-label loss on unlabeled batch
        pseudo_loss = torch.tensor(0.0, device=device)
        try:
            inputs_u = next(unlabeled_iter)
        except StopIteration:
            unlabeled_iter = iter(unlabeled_loader)
            inputs_u = next(unlabeled_iter)

        inputs_u = inputs_u.to(device)
        with torch.no_grad():
            probs_u = torch.softmax(model(inputs_u), dim=1)
            max_probs, pseudo_targets = probs_u.max(dim=1)
            mask = max_probs >= pseudo_threshold

        if mask.sum() > 0:
            outputs_u = model(inputs_u[mask])
            pseudo_loss = criterion(outputs_u, pseudo_targets[mask])
            pseudo_used += mask.sum().item()

        loss = sup_loss + pseudo_lambda * pseudo_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs_l.size(0)
        _, predicted = outputs_l.max(1)
        sup_total += targets_l.size(0)
        sup_correct += predicted.eq(targets_l).sum().item()

    return total_loss / sup_total, (sup_correct / sup_total) * 100, pseudo_used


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


def main():
    parser = argparse.ArgumentParser(description="Train fully supervised Skyline baselines for manuscript dating.")
    parser.add_argument("--model", type=str, choices=["linear_dino", "resnet50", "dinov2"], default="linear_dino",
                        help="Model type to train.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--model_seed", type=int, default=42, help="Random seed for model initialization.")
    # Subsampling
    parser.add_argument("--subsample_frac", type=float, required=True,
                        help="Fraction of train set to use as labeled data (0.0–1.0]. "
                             "All models train fully supervised on this subset; remainder is discarded.")
    parser.add_argument("--sample_seed", type=int, default=None,
                        help="Seed for subsampling labeled/unlabeled split (defaults to --model_seed).")
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional",
                        help="Labeled sub-sampling mode: proportional (default) or equal per century (balanced).")
    # Semi-supervised (dinov2 only)
    parser.add_argument("--pseudo_threshold", type=float, default=0.8,
                        help="Confidence threshold for accepting a pseudo-label (dinov2 semi-sup only).")
    parser.add_argument("--pseudo_lambda", type=float, default=1.0,
                        help="Weight for pseudo-label loss term (dinov2 semi-sup only).")
    parser.add_argument("--wandb", action="store_true", help="Sync results to Weights & Biases.")
    parser.add_argument("--run_name", type=str, default="", help="Custom name for this run.")
    parser.add_argument("--run_tag", type=str, default="", help="Optional tag prepended to the auto-generated run name (e.g. to identify which data split was active).")
    args = parser.parse_args()

    sample_seed = args.sample_seed if args.sample_seed is not None else args.model_seed

    set_seed(args.model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    project = load_dataset()

    labels = project.labels
    n_classes = len(labels)
    class_to_idx = {lbl.name: idx for idx, lbl in enumerate(labels)}
    print(f"Classes: {class_to_idx}")

    images = project.images
    all_train_imgs = [img for img in images if img.metadata and img.metadata.get("split") == "train"]
    val_imgs   = [img for img in images if img.metadata and img.metadata.get("split") == "val"]
    test_imgs  = [img for img in images if img.metadata and img.metadata.get("split") == "test"]

    if not all_train_imgs or not test_imgs:
        print("Error: No train/test splits found in the manifest.")
        sys.exit(1)

    # Subsample labeled / unlabeled split
    labeled_imgs, unlabeled_imgs = subsample_train(
        all_train_imgs, args.subsample_frac, sample_seed,
        balance=(args.balance == "balanced"))
    is_semisup = False  # dinov2 fine-tune is always fully supervised

    print("\n=== Dataset Split Summary ===")
    print(f"  Train (labeled):       {len(labeled_imgs)}  ({args.subsample_frac*100:.1f}% of {len(all_train_imgs)} train images)")
    for cent, n in _century_counts(labeled_imgs).items():
        print(f"    {cent}: {n}")
    if unlabeled_imgs:
        print(f"  Unlabeled (discarded): {len(unlabeled_imgs)}")
    print(f"  Validation:            {len(val_imgs)}")
    for cent, n in _century_counts(val_imgs).items():
        print(f"    {cent}: {n}")
    print(f"  Test:                  {len(test_imgs)}")
    for cent, n in _century_counts(test_imgs).items():
        print(f"    {cent}: {n}")
    print("=============================\n")

    # 2. Setup run directories & naming
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    frac_tag = f"_frac{args.subsample_frac:.2f}" if args.subsample_frac < 1.0 else ""
    tag_prefix = f"{args.run_tag}_" if args.run_tag else ""
    run_name = args.run_name or f"{tag_prefix}skyline_{args.model}_{args.balance}_mseed{args.model_seed}_sseed{sample_seed}{frac_tag}_ep{args.epochs}_bs{args.batch_size}_lr{args.lr:g}_{timestamp}"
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
    print(f"Saving run files locally to {run_dir}")

    # 3. Setup Dataset & Dataloaders
    num_workers = 2 if args.model != "linear_dino" else 0

    if args.model == "linear_dino":
        if not os.path.exists(DINO_CACHE_PATH):
            print(f"Error: Precomputed DINOv2 embeddings cache not found at {DINO_CACHE_PATH}.")
            sys.exit(1)
        with open(DINO_CACHE_PATH, "rb") as f:
            raw_dino_cache = pickle.load(f)
        dino_cache = {}
        for k, v in raw_dino_cache.items():
            idx = k.find("manuscripts/")
            if idx != -1:
                dino_cache[k[idx:]] = v

        train_dataset = DINOFeaturesDataset(labeled_imgs, class_to_idx, dino_cache)
        val_dataset   = DINOFeaturesDataset(val_imgs,     class_to_idx, dino_cache)
        test_dataset  = DINOFeaturesDataset(test_imgs,    class_to_idx, dino_cache)
        model = nn.Linear(768, n_classes).to(device)

    else:
        train_transform, val_transform = get_transforms()

        train_dataset = ManuscriptDataset(labeled_imgs, class_to_idx, train_transform)
        val_dataset   = ManuscriptDataset(val_imgs,     class_to_idx, val_transform)
        test_dataset  = ManuscriptDataset(test_imgs,    class_to_idx, val_transform)

        if args.model == "resnet50":
            # Supervised fine-tune on labeled subset
            model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            model.fc = nn.Linear(model.fc.in_features, n_classes)
            model = model.to(device)

        elif args.model == "dinov2":
            print("Loading DINOv2 model from PyTorch Hub...")
            dino_backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
            class DINOv2FineTune(nn.Module):
                def __init__(self, backbone, num_classes):
                    super().__init__()
                    self.backbone = backbone
                    self.classifier = nn.Linear(768, num_classes)
                def forward(self, x):
                    return self.classifier(self.backbone(x))
            model = DINOv2FineTune(dino_backbone, n_classes).to(device)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_dataset,  batch_size=args.batch_size, shuffle=False, num_workers=num_workers)

    unlabeled_loader = None
    if is_semisup:
        unlabeled_dataset = UnlabeledManuscriptDataset(unlabeled_imgs, train_transform)
        unlabeled_loader  = DataLoader(unlabeled_dataset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers)

    # 4. Setup Wandb Logging
    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(
                project="gyanbharatam-paleography",
                name=run_name,
                dir=run_dir,
                config={
                    "model": args.model,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "model_seed": args.model_seed,
                    "subsample_frac": args.subsample_frac,
                    "sample_seed": sample_seed,
                    "pseudo_threshold": args.pseudo_threshold if is_semisup else None,
                    "pseudo_lambda": args.pseudo_lambda if is_semisup else None,
                    "labeled_size": len(labeled_imgs),
                    "unlabeled_size": len(unlabeled_imgs),
                    "val_size": len(val_imgs),
                    "test_size": len(test_imgs),
                    "task": "skyline_semisup" if is_semisup else "skyline_supervised",
                }
            )
            wandb_run = wandb
            print("Weights & Biases initialised successfully.")
        except ImportError:
            print("Warning: 'wandb' package not found. Logging locally instead.")

    # 5. Training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    writer = SummaryWriter(log_dir=run_dir)

    best_val_acc = 0.0
    metrics_history = []

    mode_str = f"semi-supervised (pseudo_threshold={args.pseudo_threshold}, lambda={args.pseudo_lambda})" \
               if is_semisup else "supervised"
    print(f"\nStarting {mode_str} training for {args.epochs} epochs...")

    for epoch in range(args.epochs):
        if is_semisup:
            epoch_train_loss, epoch_train_acc, pseudo_used = train_semisup(
                model, train_loader, unlabeled_loader, criterion, optimizer,
                device, args.pseudo_threshold, args.pseudo_lambda
            )
        else:
            epoch_train_loss, epoch_train_acc = train_supervised(
                model, train_loader, criterion, optimizer, device
            )
            pseudo_used = 0

        epoch_val_loss, epoch_val_acc = evaluate(model, val_loader, criterion, device)

        pseudo_str = f" | Pseudo used: {pseudo_used}" if is_semisup else ""
        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}%{pseudo_str}")

        writer.add_scalar("Loss/Train",    epoch_train_loss, epoch)
        writer.add_scalar("Accuracy/Train", epoch_train_acc, epoch)
        writer.add_scalar("Loss/Val",      epoch_val_loss,   epoch)
        writer.add_scalar("Accuracy/Val",   epoch_val_acc,   epoch)
        if is_semisup:
            writer.add_scalar("PseudoLabels/Used", pseudo_used, epoch)

        if wandb_run:
            log_dict = {
                "epoch": epoch + 1,
                "train_loss": epoch_train_loss,
                "train_acc": epoch_train_acc,
                "val_loss": epoch_val_loss,
                "val_acc": epoch_val_acc,
            }
            if is_semisup:
                log_dict["pseudo_labels_used"] = pseudo_used
            wandb_run.log(log_dict)

        metrics_history.append({
            "epoch": epoch + 1,
            "train_loss": epoch_train_loss,
            "train_acc": epoch_train_acc,
            "val_loss": epoch_val_loss,
            "val_acc": epoch_val_acc,
            **({"pseudo_used": pseudo_used} if is_semisup else {}),
        })

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

    print("\nTraining completed. Loading best model for final evaluation on locked-away test split...")
    model.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))

    # 6. Test evaluation
    _, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"=== FINAL TEST EVALUATION ===")
    print(f"Test Set Accuracy: {test_acc:.2f}%")
    print(f"=============================")

    # 7. Save configs and metrics
    summary = {
        "run_name": run_name,
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "model_seed": args.model_seed,
        "subsample_frac": args.subsample_frac,
        "sample_seed": sample_seed,
        "balance": args.balance,
        "labeled_size": len(labeled_imgs),
        "unlabeled_size": len(unlabeled_imgs),
        "val_size": len(val_imgs),
        "test_size": len(test_imgs),
        "pseudo_threshold": args.pseudo_threshold if is_semisup else None,
        "pseudo_lambda": args.pseudo_lambda if is_semisup else None,
        "best_val_accuracy": best_val_acc,
        "final_test_accuracy": test_acc,
        "task": "skyline_semisup" if is_semisup else "skyline_supervised",
        "metrics_history": metrics_history,
        "timestamp": timestamp,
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
