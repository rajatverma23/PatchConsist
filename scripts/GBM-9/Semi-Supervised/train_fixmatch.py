import os
import sys
import argparse
import json
import time
import datetime
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import PROJECT_ROOT, load_dataset

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False

# Setup RandAugment with a manual fallback if imports fail
try:
    from torchvision.transforms import RandAugment
    HAS_RANDAUG = True
except ImportError:
    HAS_RANDAUG = False

# Labeled dataset class
class LabeledDataset(Dataset):
    def __init__(self, db_images, class_to_idx, transform=None):
        self.images = db_images
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_obj = self.images[idx]
        img_path = img_obj.image.path
        image = Image.open(img_path).convert("RGB")
        
        label_name = img_obj.metadata.get("true_century") if img_obj.metadata else "Unknown"
        label = self.class_to_idx.get(label_name, 0)
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

# Unlabelled dataset class returning both weak and strong augmented versions
class UnlabelledDataset(Dataset):
    def __init__(self, db_images, weak_transform, strong_transform):
        self.images = db_images
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_obj = self.images[idx]
        img_path = img_obj.image.path
        image = Image.open(img_path).convert("RGB")
        
        weak_img = self.weak_transform(image)
        strong_img = self.strong_transform(image)
        
        return weak_img, strong_img

def get_transforms():
    # Weak transformations
    weak_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Strong transformations (leveraging RandAugment)
    if HAS_RANDAUG:
        strong_transform = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            RandAugment(num_ops=2, magnitude=9),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        strong_transform = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(30),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
    # Evaluation/Validation transform
    eval_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    return weak_transform, strong_transform, eval_transform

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


def main():
    parser = argparse.ArgumentParser(description="Train FixMatch semi-supervised baseline on manuscript splits.")
    parser.add_argument("--model", type=str, choices=["resnet50", "dinov2"], default="resnet50", help="Backbone model type.")
    parser.add_argument("--gold_fraction", type=float, required=True, help="Fraction of training images to treat as labeled gold data.")
    parser.add_argument("--threshold", type=float, default=0.95, help="Confidence threshold (tau) for pseudo-labeling.")
    parser.add_argument("--lambda_u", type=float, default=1.0, help="Weight factor for unlabelled consistency loss.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=16, help="Labeled batch size.")
    parser.add_argument("--mu", type=int, default=4, help="Coefficient for unlabelled batch size multiplier (unlabelled_batch_size = mu * batch_size).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Optimizer learning rate.")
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

    # 1. Load project classes and splits from the manifest
    project_name = "Manuscript Dating Project"
    project = load_dataset()

    labels = project.labels
    n_classes = len(labels)
    class_to_idx = {lbl.name: idx for idx, lbl in enumerate(labels)}

    db_images = project.images
    train_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "train"]
    val_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "val"]
    test_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "test"]

    if not train_db or not test_db:
        print("Error: Train/Test splits are missing from the manifest. Run create_splits.py first.")
        sys.exit(1)

    # Use val split for in-training evaluation when available, otherwise fall back to test
    eval_db = val_db if val_db else test_db

    # 2. Split train into Labeled (Gold) and Unlabelled subsets
    train_groups = {}
    for img in train_db:
        train_groups.setdefault(img.metadata["true_century"], []).append(img)

    gold_imgs, unlabelled_imgs = subsample_gold(
        train_groups, args.gold_fraction, args.sample_seed,
        balance=(args.balance == "balanced"))
        
    print("\n=== Dataset Split Summary ===")
    print(f"  Train (labeled gold):  {len(gold_imgs)}")
    for cent, n in _century_counts(gold_imgs).items():
        print(f"    {cent}: {n}")
    print(f"  Unlabelled pool:       {len(unlabelled_imgs)}")
    print(f"  Validation:            {len(val_db)}")
    for cent, n in _century_counts(val_db).items():
        print(f"    {cent}: {n}")
    print(f"  Test:                  {len(test_db)}")
    for cent, n in _century_counts(test_db).items():
        print(f"    {cent}: {n}")
    print("=============================\n")

    # 3. Create Datasets and Dataloaders
    weak_transform, strong_transform, eval_transform = get_transforms()

    labeled_dataset = LabeledDataset(gold_imgs, class_to_idx, weak_transform)
    unlabelled_dataset = UnlabelledDataset(unlabelled_imgs, weak_transform, strong_transform)
    eval_dataset = LabeledDataset(eval_db, class_to_idx, eval_transform)
    test_dataset = LabeledDataset(test_db, class_to_idx, eval_transform)

    labeled_loader = DataLoader(labeled_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=False)
    unlabelled_loader = DataLoader(unlabelled_dataset, batch_size=args.batch_size * args.mu, shuffle=True, num_workers=2, drop_last=False)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    if len(labeled_loader) == 0:
        print(f"Error: no labeled batches available. Got {len(gold_imgs)} labeled images with batch_size={args.batch_size}.")
        sys.exit(1)
    if len(unlabelled_loader) == 0:
        print(f"Error: no unlabeled batches available. Got {len(unlabelled_imgs)} unlabeled images with batch_size={args.batch_size * args.mu}.")
        sys.exit(1)

    # 4. Instantiate Model
    if args.model == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    elif args.model == "dinov2":
        print("Loading DINOv2 backbone from PyTorch Hub...")
        dino_backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        class DINOv2FineTune(nn.Module):
            def __init__(self, backbone, num_classes):
                super().__init__()
                self.backbone = backbone
                self.classifier = nn.Linear(768, num_classes)
            def forward(self, x):
                features = self.backbone(x)
                return self.classifier(features)
        model = DINOv2FineTune(dino_backbone, n_classes)
    model = model.to(device)

    # 5. Setup directories & Wandb
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_prefix = f"{args.run_tag}_" if args.run_tag else ""
    run_name = args.run_name or f"{tag_prefix}fixmatch_{args.model}_{args.balance}_mseed{args.model_seed}_sseed{args.sample_seed}_frac{args.gold_fraction:.2f}_thr{args.threshold:g}_lu{args.lambda_u:g}_ep{args.epochs}_bs{args.batch_size}_mu{args.mu}_lr{args.lr:g}_{timestamp}"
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
                    "gold_fraction": args.gold_fraction,
                    "threshold": args.threshold,
                    "lambda_u": args.lambda_u,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "mu": args.mu,
                    "lr": args.lr,
                    "model_seed": args.model_seed,
                    "labeled_size": len(gold_imgs),
                    "unlabelled_size": len(unlabelled_imgs),
                    "test_size": len(test_db),
                    "task": "semi_supervised_fixmatch"
                }
            )
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_eval_acc = 0.0
    metrics_history = []

    print(f"\nStarting FixMatch training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        
        labeled_iter = iter(labeled_loader)
        
        # Track training metrics
        train_loss_total = 0.0
        train_loss_x = 0.0
        train_loss_u = 0.0
        n_pseudo_labeled = 0
        n_pseudo_correct = 0
        total_steps = len(unlabelled_loader)
        
        for batch_idx, (inputs_u_w, inputs_u_s) in enumerate(unlabelled_loader):
            # Load matching batch of labeled data
            try:
                inputs_x, targets_x = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                inputs_x, targets_x = next(labeled_iter)
                
            inputs_x, targets_x = inputs_x.to(device), targets_x.to(device)
            inputs_u_w, inputs_u_s = inputs_u_w.to(device), inputs_u_s.to(device)
            
            # Combine batch for faster forward pass
            n_x = inputs_x.size(0)
            n_u = inputs_u_w.size(0)
            
            # Labeled prediction
            logits_x = model(inputs_x)
            loss_x = criterion(logits_x, targets_x)
            
            # Unlabelled prediction & pseudo-labeling
            logits_u_w = model(inputs_u_w)
            with torch.no_grad():
                probs_u_w = torch.softmax(logits_u_w, dim=1)
                max_probs, targets_u = probs_u_w.max(1)
                # Keep pseudo-labels above confidence threshold
                mask = max_probs.ge(args.threshold).float()
                
            logits_u_s = model(inputs_u_s)
            # Consistency loss on strong augmentations
            loss_u = (nn.functional.cross_entropy(logits_u_s, targets_u, reduction='none') * mask).mean()
            
            # Total Loss
            loss = loss_x + args.lambda_u * loss_u
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Logging
            train_loss_total += loss.item() * n_x
            train_loss_x += loss_x.item() * n_x
            train_loss_u += loss_u.item() * n_x
            n_pseudo_labeled += mask.sum().item()
            
        avg_train_loss = train_loss_total / (total_steps * args.batch_size)
        avg_loss_x = train_loss_x / (total_steps * args.batch_size)
        avg_loss_u = train_loss_u / (total_steps * args.batch_size)
        
        # Per-epoch evaluation on val split (or test if no val split)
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

        eval_acc = (eval_correct / eval_total) * 100
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_train_loss:.4f} (X: {avg_loss_x:.4f}, U: {avg_loss_u:.4f}) | Pseudos Kept: {int(n_pseudo_labeled)} | Val Acc: {eval_acc:.2f}%")

        writer.add_scalar("Loss/Total", avg_train_loss, epoch)
        writer.add_scalar("Loss/Labeled", avg_loss_x, epoch)
        writer.add_scalar("Loss/Unlabelled", avg_loss_u, epoch)
        writer.add_scalar("Accuracy/Val", eval_acc, epoch)
        writer.add_scalar("Stats/Pseudo_Labels_Count", n_pseudo_labeled, epoch)

        if wandb_run:
            wandb_run.log({
                "epoch": epoch + 1,
                "loss_total": avg_train_loss,
                "loss_labeled": avg_loss_x,
                "loss_unlabelled": avg_loss_u,
                "pseudo_labels_count": n_pseudo_labeled,
                "val_acc": eval_acc
            })

        metrics_history.append({
            "epoch": epoch + 1,
            "loss_total": avg_train_loss,
            "loss_labeled": avg_loss_x,
            "loss_unlabelled": avg_loss_u,
            "pseudo_labels_count": n_pseudo_labeled,
            "val_acc": eval_acc
        })

    # Final evaluation on locked-away test split using best checkpoint
    model.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))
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

    print(f"\n=== FIXMATCH TRAINING COMPLETE ===")
    print(f"Best Val Accuracy: {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    print(f"==================================")

    summary = {
        "run_name": run_name,
        "model": args.model,
        "gold_fraction": args.gold_fraction,
        "threshold": args.threshold,
        "lambda_u": args.lambda_u,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "mu": args.mu,
        "lr": args.lr,
        "model_seed": args.model_seed,
        "labeled_size": len(gold_imgs),
        "unlabelled_size": len(unlabelled_imgs),
        "val_size": len(eval_db),
        "test_size": len(test_db),
        "sample_seed": args.sample_seed,
        "balance": args.balance,
        "best_val_accuracy": best_eval_acc,
        "final_test_accuracy": final_test_acc,
        "metrics_history": metrics_history,
        "task": "semi_supervised_fixmatch",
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
