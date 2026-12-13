import os
import sys
import argparse
import json
import datetime
import random
import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

DTD_ROOT = os.path.join(PROJECT_ROOT, "data/DTD")
DTD_IMAGES_DIR = os.path.join(DTD_ROOT, "images")
DTD_LABELS_DIR = os.path.join(DTD_ROOT, "labels")

import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.tensorboard import SummaryWriter

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False

try:
    from torchvision.transforms import RandAugment
    HAS_RANDAUG = True
except ImportError:
    HAS_RANDAUG = False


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
    if classwise_acc.max() < 1e-8:
        return torch.full((n_classes,), global_tau, device=device)
    beta = classwise_acc / (classwise_acc.max() + 1e-8)
    beta = beta / (2.0 - beta)
    return (global_tau * beta).clamp(min=0.0, max=1.0)


class DTDLabeledDataset(Dataset):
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


class DTDUnlabelledDataset(Dataset):
    def __init__(self, items, weak_transform, strong_transform):
        self.img_paths = [i[0] for i in items]
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        return self.weak_transform(img), self.strong_transform(img)


def _label_counts(items):
    counts = {}
    for _, lbl in items:
        counts[lbl] = counts.get(lbl, 0) + 1
    return dict(sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser(description="FlexMatch semi-supervised training on DTD.")
    parser.add_argument("--model", type=str, choices=["resnet50", "dinov2"], default="resnet50")
    parser.add_argument("--split", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--gold_fraction", type=float, default=0.10)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--lambda_u", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--mu", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-4)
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

    label_groups = {}
    for item in all_train_items:
        label_groups.setdefault(item[1], []).append(item)

    gold_items, unlabelled_items = subsample_gold(
        label_groups, args.gold_fraction, args.subsample_seed,
        balance=(args.balance == "balanced"))

    eval_items = val_items if val_items else test_items

    print(f"\n=== Dataset Split Summary ===")
    print(f"  Train (labeled gold): {len(gold_items)}")
    for lbl, n in _label_counts(gold_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Unlabelled pool: {len(unlabelled_items)}")
    for lbl, n in _label_counts(unlabelled_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Validation: {len(val_items)}")
    for lbl, n in _label_counts(val_items).items():
        print(f"    {lbl}: {n}")
    print(f"  Test: {len(test_items)}")
    for lbl, n in _label_counts(test_items).items():
        print(f"    {lbl}: {n}")
    print("=============================\n")

    weak_tf, strong_tf, eval_tf = get_transforms()
    labeled_loader = DataLoader(DTDLabeledDataset(gold_items, class_to_idx, weak_tf),
                                batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=False)
    unlabelled_loader = DataLoader(DTDUnlabelledDataset(unlabelled_items, weak_tf, strong_tf),
                                   batch_size=args.batch_size * args.mu, shuffle=True,
                                   num_workers=2, drop_last=False)
    eval_loader = DataLoader(DTDLabeledDataset(eval_items, class_to_idx, eval_tf),
                             batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(DTDLabeledDataset(test_items, class_to_idx, eval_tf),
                             batch_size=args.batch_size, shuffle=False, num_workers=2)

    if len(labeled_loader) == 0 or len(unlabelled_loader) == 0:
        print("Error: not enough data for training.")
        sys.exit(1)

    if args.model == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    else:
        print("Loading DINOv2 backbone...")
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")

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
    run_name = args.run_name or f"flexmatch_{args.model}_{args.balance}_split{args.split}_seed{args.seed}_ss{args.subsample_seed}_frac{args.gold_fraction:.2f}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "DTD", run_name)
    os.makedirs(run_dir, exist_ok=True)

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(project="gyanbharatam-dtd", name=run_name, dir=run_dir, config=vars(args))
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    classwise_acc = torch.zeros(n_classes, device=device)
    class_thresholds = compute_class_thresholds(classwise_acc, args.threshold, n_classes, device)

    best_eval_acc = 0.0
    metrics_history = []

    print(f"\nStarting FlexMatch training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        labeled_iter = iter(labeled_loader)
        total_loss = loss_x_sum = loss_u_sum = 0.0
        n_pseudo = 0
        epoch_class_counts = torch.zeros(n_classes, device=device)
        epoch_total_ulb = 0
        steps = len(unlabelled_loader)

        for inputs_u_w, inputs_u_s in unlabelled_loader:
            try:
                inputs_x, targets_x = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                inputs_x, targets_x = next(labeled_iter)

            inputs_x, targets_x = inputs_x.to(device), targets_x.to(device)
            inputs_u_w, inputs_u_s = inputs_u_w.to(device), inputs_u_s.to(device)

            loss_x = nn.functional.cross_entropy(model(inputs_x), targets_x)

            with torch.no_grad():
                probs_u_w = torch.softmax(model(inputs_u_w), dim=1)
                max_probs, pseudo_labels = probs_u_w.max(1)
                sample_thresholds = class_thresholds[pseudo_labels]
                mask = (max_probs >= sample_thresholds).float()
                above_global = max_probs >= args.threshold
                for c in range(n_classes):
                    epoch_class_counts[c] += ((pseudo_labels == c) & above_global).sum().float()
                epoch_total_ulb += inputs_u_w.size(0)

            logits_u_s = model(inputs_u_s)
            loss_u = (nn.functional.cross_entropy(logits_u_s, pseudo_labels, reduction="none") * mask).mean()

            loss = loss_x + args.lambda_u * loss_u
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loss_x_sum += loss_x.item()
            loss_u_sum += loss_u.item()
            n_pseudo += mask.sum().item()

        classwise_acc = epoch_class_counts / (epoch_total_ulb + 1e-8)
        class_thresholds = compute_class_thresholds(classwise_acc, args.threshold, n_classes, device)

        avg_loss = total_loss / steps
        avg_loss_x = loss_x_sum / steps
        avg_loss_u = loss_u_sum / steps
        mean_tau = class_thresholds.mean().item()
        min_tau = class_thresholds.min().item()
        max_tau = class_thresholds.max().item()

        eval_acc = evaluate(model, eval_loader, device)
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f} "
              f"(X: {avg_loss_x:.4f}, U: {avg_loss_u:.4f}) | "
              f"Pseudos: {int(n_pseudo)} | tau [min/mean/max]: "
              f"[{min_tau:.3f}/{mean_tau:.3f}/{max_tau:.3f}] | Val Acc: {eval_acc:.2f}%")

        writer.add_scalar("Loss/Total", avg_loss, epoch)
        writer.add_scalar("Loss/Labeled", avg_loss_x, epoch)
        writer.add_scalar("Loss/Unlabelled", avg_loss_u, epoch)
        writer.add_scalar("Accuracy/Val", eval_acc, epoch)
        writer.add_scalar("Stats/Pseudo_Labels_Count", n_pseudo, epoch)
        writer.add_scalar("Stats/Mean_Class_Threshold", mean_tau, epoch)

        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                           "loss_unlabelled": avg_loss_u, "pseudo_labels_count": n_pseudo,
                           "mean_class_threshold": mean_tau, "val_acc": eval_acc})

        metrics_history.append({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                                 "loss_unlabelled": avg_loss_u, "pseudo_labels_count": n_pseudo,
                                 "mean_class_threshold": mean_tau, "min_class_threshold": min_tau,
                                 "max_class_threshold": max_tau, "val_acc": eval_acc})

    model.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))
    final_test_acc = evaluate(model, test_loader, device)

    print(f"\n=== FLEXMATCH TRAINING COMPLETE ===")
    print(f"Best Val Accuracy:   {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")

    summary = {
        "run_name": run_name, "model": args.model, "split": args.split,
        "gold_fraction": args.gold_fraction, "threshold": args.threshold,
        "lambda_u": args.lambda_u, "epochs": args.epochs, "batch_size": args.batch_size,
        "mu": args.mu, "lr": args.lr, "seed": args.seed, "subsample_seed": args.subsample_seed,
        "labeled_size": len(gold_items), "unlabelled_size": len(unlabelled_items),
        "val_size": len(eval_items), "test_size": len(test_items), "balance": args.balance,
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
