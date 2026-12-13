import os
import sys
import argparse
import json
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

try:
    from torchvision.transforms import RandAugment
    HAS_RANDAUG = True
except ImportError:
    HAS_RANDAUG = False


class LabeledDataset(Dataset):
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


class UnlabelledDataset(Dataset):
    def __init__(self, db_images, weak_transform, strong_transform):
        self.images = db_images
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx].image.path).convert("RGB")
        return self.weak_transform(image), self.strong_transform(image)


def get_transforms():
    weak = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    if HAS_RANDAUG:
        strong = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            RandAugment(num_ops=2, magnitude=9),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        strong = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(30),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    eval_tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return weak, strong, eval_tf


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


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, predicted = model(inputs).max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return (correct / total) * 100


def compute_class_thresholds(classwise_acc, global_tau, n_classes, device):
    """FlexMatch curriculum threshold: tau_c = global_tau * beta_c.

    beta_c = sigma_c / max(sigma_c), where sigma_c is the fraction of unlabelled
    samples confidently pseudo-labelled as class c.  The nonlinear remap
    beta_c / (2 - beta_c) compresses the range so hard classes (low sigma)
    receive disproportionately lower thresholds, including more samples early.
    """
    if classwise_acc.max() < 1e-8:
        # Cold start: equal thresholds, same as FixMatch
        return torch.full((n_classes,), global_tau, device=device)
    beta = classwise_acc / (classwise_acc.max() + 1e-8)
    beta = beta / (2.0 - beta)   # nonlinear curriculum map [0,1] -> [0,1]
    return (global_tau * beta).clamp(min=0.0, max=1.0)


def main():
    parser = argparse.ArgumentParser(description="FlexMatch semi-supervised training on manuscript splits.")
    parser.add_argument("--model", type=str, choices=["resnet50", "dinov2"], default="resnet50")
    parser.add_argument("--gold_fraction", type=float, required=True)
    parser.add_argument("--threshold", type=float, default=0.95, help="Global base confidence threshold.")
    parser.add_argument("--lambda_u", type=float, default=1.0, help="Weight for unlabelled consistency loss.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--mu", type=int, default=7, help="Unlabelled batch size multiplier (paper default: 7).")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--model_seed", type=int, default=42)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional",
                        help="Labeled sub-sampling mode: proportional (default) or equal per century (balanced).")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--run_tag", type=str, default="", help="Optional tag prepended to the auto-generated run name (e.g. to identify which data split was active).")
    args = parser.parse_args()

    set_seed(args.model_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    project = load_dataset()

    labels = project.labels
    n_classes = len(labels)
    class_to_idx = {lbl.name: idx for idx, lbl in enumerate(labels)}

    db_images = project.images
    train_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "train"]
    val_db   = [img for img in db_images if img.metadata and img.metadata.get("split") == "val"]
    test_db  = [img for img in db_images if img.metadata and img.metadata.get("split") == "test"]

    if not train_db or not test_db:
        print("Error: Train/Test splits not configured.")
        sys.exit(1)

    eval_db = val_db if val_db else test_db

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

    weak_tf, strong_tf, eval_tf = get_transforms()
    labeled_loader    = DataLoader(LabeledDataset(gold_imgs, class_to_idx, weak_tf),
                                   batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=False)
    unlabelled_loader = DataLoader(UnlabelledDataset(unlabelled_imgs, weak_tf, strong_tf),
                                   batch_size=args.batch_size * args.mu, shuffle=True, num_workers=2, drop_last=False)
    eval_loader  = DataLoader(LabeledDataset(eval_db, class_to_idx, eval_tf),
                              batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader  = DataLoader(LabeledDataset(test_db, class_to_idx, eval_tf),
                              batch_size=args.batch_size, shuffle=False, num_workers=2)

    if len(labeled_loader) == 0:
        print(f"Error: no labeled batches available. Got {len(gold_imgs)} labeled images with batch_size={args.batch_size}.")
        sys.exit(1)
    if len(unlabelled_loader) == 0:
        print(f"Error: no unlabeled batches available. Got {len(unlabelled_imgs)} unlabeled images with batch_size={args.batch_size * args.mu}.")
        sys.exit(1)

    if args.model == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    else:
        print("Loading DINOv2 backbone...")
        backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        class DINOv2FineTune(nn.Module):
            def __init__(self, backbone, num_classes):
                super().__init__()
                self.backbone = backbone
                self.classifier = nn.Linear(768, num_classes)
            def forward(self, x):
                return self.classifier(self.backbone(x))
        model = DINOv2FineTune(backbone, n_classes)
    model = model.to(device)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_prefix = f"{args.run_tag}_" if args.run_tag else ""
    run_name = args.run_name or f"{tag_prefix}flexmatch_{args.model}_{args.balance}_mseed{args.model_seed}_sseed{args.sample_seed}_frac{args.gold_fraction:.2f}_thr{args.threshold:g}_lu{args.lambda_u:g}_ep{args.epochs}_bs{args.batch_size}_mu{args.mu}_lr{args.lr:g}_{timestamp}"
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
            wandb.init(project="gyanbharatam-paleography", name=run_name, dir=run_dir, config=vars(args))
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # FlexMatch curriculum state:
    # classwise_acc[c] = fraction of unlabelled examples predicted as class c above global threshold.
    # Thresholds are updated once per epoch and used in the following epoch.
    # Epoch 0 uses equal thresholds (cold start = FixMatch behaviour).
    classwise_acc    = torch.zeros(n_classes, device=device)
    class_thresholds = compute_class_thresholds(classwise_acc, args.threshold, n_classes, device)

    best_eval_acc = 0.0
    metrics_history = []

    print(f"\nStarting FlexMatch training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        labeled_iter = iter(labeled_loader)

        total_loss = loss_x_sum = loss_u_sum = 0.0
        n_pseudo = 0
        # Accumulators for updating classwise_acc at end of epoch
        epoch_class_counts = torch.zeros(n_classes, device=device)
        epoch_total_ulb    = 0
        steps = len(unlabelled_loader)

        for inputs_u_w, inputs_u_s in unlabelled_loader:
            try:
                inputs_x, targets_x = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                inputs_x, targets_x = next(labeled_iter)

            inputs_x, targets_x = inputs_x.to(device), targets_x.to(device)
            inputs_u_w = inputs_u_w.to(device)
            inputs_u_s = inputs_u_s.to(device)

            loss_x = nn.functional.cross_entropy(model(inputs_x), targets_x)

            with torch.no_grad():
                probs_u_w = torch.softmax(model(inputs_u_w), dim=1)
                max_probs, pseudo_labels = probs_u_w.max(1)

                # Apply per-class curriculum thresholds from previous epoch
                sample_thresholds = class_thresholds[pseudo_labels]
                mask = (max_probs >= sample_thresholds).float()

                # Accumulate class-level pseudo-label counts for next epoch's threshold update.
                # Only count samples that exceed the global base threshold to avoid inflating
                # counts for easy classes that dominate with low per-class thresholds.
                above_global = max_probs >= args.threshold
                for c in range(n_classes):
                    epoch_class_counts[c] += ((pseudo_labels == c) & above_global).sum().float()
                epoch_total_ulb += inputs_u_w.size(0)

            logits_u_s = model(inputs_u_s)
            loss_u = (nn.functional.cross_entropy(logits_u_s, pseudo_labels, reduction='none') * mask).mean()

            loss = loss_x + args.lambda_u * loss_u

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loss_x_sum += loss_x.item()
            loss_u_sum += loss_u.item()
            n_pseudo   += mask.sum().item()

        # Update classwise_acc and recompute thresholds for next epoch
        classwise_acc    = epoch_class_counts / (epoch_total_ulb + 1e-8)
        class_thresholds = compute_class_thresholds(classwise_acc, args.threshold, n_classes, device)

        avg_loss   = total_loss / steps
        avg_loss_x = loss_x_sum / steps
        avg_loss_u = loss_u_sum / steps
        mean_tau   = class_thresholds.mean().item()
        min_tau    = class_thresholds.min().item()
        max_tau    = class_thresholds.max().item()

        eval_acc = evaluate(model, eval_loader, device)
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f} "
              f"(X: {avg_loss_x:.4f}, U: {avg_loss_u:.4f}) | "
              f"Pseudos: {int(n_pseudo)} | τ [min/mean/max]: "
              f"[{min_tau:.3f}/{mean_tau:.3f}/{max_tau:.3f}] | Val Acc: {eval_acc:.2f}%")

        writer.add_scalar("Loss/Total", avg_loss, epoch)
        writer.add_scalar("Loss/Labeled", avg_loss_x, epoch)
        writer.add_scalar("Loss/Unlabelled", avg_loss_u, epoch)
        writer.add_scalar("Accuracy/Val", eval_acc, epoch)
        writer.add_scalar("Stats/Pseudo_Labels_Count", n_pseudo, epoch)
        writer.add_scalar("Stats/Mean_Class_Threshold", mean_tau, epoch)
        writer.add_scalar("Stats/Min_Class_Threshold", min_tau, epoch)
        writer.add_scalar("Stats/Max_Class_Threshold", max_tau, epoch)

        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                           "loss_unlabelled": avg_loss_u, "pseudo_labels_count": n_pseudo,
                           "mean_class_threshold": mean_tau, "min_class_threshold": min_tau,
                           "max_class_threshold": max_tau, "val_acc": eval_acc})

        metrics_history.append({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                                 "loss_unlabelled": avg_loss_u, "pseudo_labels_count": n_pseudo,
                                 "mean_class_threshold": mean_tau, "min_class_threshold": min_tau,
                                 "max_class_threshold": max_tau, "val_acc": eval_acc})

    model.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))
    final_test_acc = evaluate(model, test_loader, device)

    print(f"\n=== FLEXMATCH TRAINING COMPLETE ===")
    print(f"Best Val Accuracy:   {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    print(f"===================================")

    summary = {
        "run_name": run_name, "model": args.model, "gold_fraction": args.gold_fraction,
        "threshold": args.threshold, "lambda_u": args.lambda_u,
        "epochs": args.epochs, "batch_size": args.batch_size, "mu": args.mu,
        "lr": args.lr, "model_seed": args.model_seed, "sample_seed": args.sample_seed,
        "labeled_size": len(gold_imgs), "unlabelled_size": len(unlabelled_imgs),
        "val_size": len(eval_db), "test_size": len(test_db),
        "balance": args.balance,
        "best_val_accuracy": best_eval_acc, "final_test_accuracy": final_test_acc,
        "metrics_history": metrics_history, "task": "semi_supervised_flexmatch",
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
