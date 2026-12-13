import os
import sys
import argparse
import json
import datetime
import random
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # CLaMM TIFs exceed PIL's default decompression-bomb limit

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

CLAMM_ROOT = os.path.join(PROJECT_ROOT, "data", "CLaMM")
CLAMM_SPLITS_DIR = os.path.join(CLAMM_ROOT, "splits")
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

try:
    from torchvision.transforms import RandAugment
    HAS_RANDAUG = True
except ImportError:
    HAS_RANDAUG = False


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
    weak = T.Compose([
        T.Resize((224, 224)), T.RandomHorizontalFlip(),
        T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    if HAS_RANDAUG:
        strong = T.Compose([
            T.Resize((224, 224)), T.RandomHorizontalFlip(),
            RandAugment(num_ops=2, magnitude=9),
            T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        strong = T.Compose([
            T.Resize((224, 224)), T.RandomHorizontalFlip(),
            T.RandomRotation(30), T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    eval_tf = T.Compose([
        T.Resize((224, 224)), T.ToTensor(),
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


class CLaMMUnlabelledDataset(Dataset):
    def __init__(self, items, weak_transform, strong_transform):
        self.img_paths = [i[0] for i in items]
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        return self.weak_transform(img), self.strong_transform(img)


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
    parser = argparse.ArgumentParser(description="FreeMatch semi-supervised training on CLaMM.")
    parser.add_argument("--model", type=str, choices=["resnet50", "dinov2"], default="resnet50")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation (default: 0.50). Must match the value used in create_splits.py.")
    parser.add_argument("--gold_fraction", type=float, default=0.10)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--lambda_u", type=float, default=1.0)
    parser.add_argument("--sat_lambda", type=float, default=1.0)
    parser.add_argument("--ema_momentum", type=float, default=0.999)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--mu", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-4)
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

    label_groups = {}
    for item in all_train_items:
        label_groups.setdefault(item[1], []).append(item)
    gold_items, unlabelled_items = subsample_gold(
        label_groups, args.gold_fraction, args.subsample_seed,
        balance=(args.subsample_balance == "balanced"))

    print_split_summary(gold_items, unlabelled_items, val_items, test3_items, test4_items)

    weak_tf, strong_tf, eval_tf = get_transforms()
    labeled_loader = DataLoader(CLaMMDataset(gold_items, weak_tf),
                                batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=False)
    unlabelled_loader = DataLoader(CLaMMUnlabelledDataset(unlabelled_items, weak_tf, strong_tf),
                                   batch_size=args.batch_size * args.mu, shuffle=True,
                                   num_workers=2, drop_last=False)
    val_loader = DataLoader(CLaMMDataset(val_items, eval_tf),
                            batch_size=args.batch_size, shuffle=False, num_workers=2)
    test3_loader = DataLoader(CLaMMDataset(test3_items, eval_tf),
                              batch_size=args.batch_size, shuffle=False, num_workers=2)
    test4_loader = DataLoader(CLaMMDataset(test4_items, eval_tf),
                              batch_size=args.batch_size, shuffle=False, num_workers=2)

    if len(labeled_loader) == 0 or len(unlabelled_loader) == 0:
        print("Error: not enough data for training.")
        sys.exit(1)

    if args.model == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")

        class DINOv2FineTune(nn.Module):
            def __init__(self, backbone, num_classes):
                super().__init__()
                self.backbone = backbone
                self.classifier = nn.Linear(768, num_classes)

            def forward(self, x):
                return self.classifier(self.backbone(x))

        model = DINOv2FineTune(backbone, N_CLASSES)
    model = model.to(device)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"freematch_{args.model}_seed{args.seed}_mseed{args.model_seed}_ss{args.subsample_seed}_frac{args.gold_fraction:.2f}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "CLaMM", run_name)
    os.makedirs(run_dir, exist_ok=True)

    wandb_run = None
    if args.wandb:
        try:
            import wandb
            wandb.init(project="gyanbharatam-clamm", name=run_name, dir=run_dir, config=vars(args))
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    e_t = torch.ones(N_CLASSES, device=device) / N_CLASSES
    class_thresholds = torch.full((N_CLASSES,), args.threshold, device=device)

    best_val_acc = 0.0
    metrics_history = []

    print(f"\nStarting FreeMatch training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        labeled_iter = iter(labeled_loader)
        total_loss = loss_x_sum = loss_u_sum = loss_sat_sum = 0.0
        n_pseudo = 0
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
                for c in range(N_CLASSES):
                    class_mask = (pseudo_labels == c)
                    if class_mask.any():
                        e_t[c] = args.ema_momentum * e_t[c] + (1 - args.ema_momentum) * max_probs[class_mask].mean()
                class_thresholds = args.threshold * e_t / (e_t.mean() + 1e-8)
                class_thresholds = class_thresholds.clamp(0.0, 1.0)
                sample_thresholds = class_thresholds[pseudo_labels]
                mask = (max_probs >= sample_thresholds).float()

            loss_u = (nn.functional.cross_entropy(model(inputs_u_s), pseudo_labels, reduction="none") * mask).mean()

            with torch.no_grad():
                p_marginal = probs_u_w.mean(0)
            loss_sat = -(torch.log(p_marginal + 1e-8).mean())

            loss = loss_x + args.lambda_u * loss_u + args.sat_lambda * loss_sat
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loss_x_sum += loss_x.item()
            loss_u_sum += loss_u.item()
            loss_sat_sum += loss_sat.item()
            n_pseudo += mask.sum().item()

        avg_loss = total_loss / steps
        avg_loss_x = loss_x_sum / steps
        avg_loss_u = loss_u_sum / steps
        avg_loss_sat = loss_sat_sum / steps
        mean_tau = class_thresholds.mean().item()

        val_acc = evaluate(model, val_loader, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f} "
              f"(X: {avg_loss_x:.4f}, U: {avg_loss_u:.4f}, SAT: {avg_loss_sat:.4f}) | "
              f"Pseudos: {int(n_pseudo)} | Mean tau: {mean_tau:.3f} | Val Acc: {val_acc:.2f}%")

        writer.add_scalar("Loss/Total", avg_loss, epoch)
        writer.add_scalar("Loss/Labeled", avg_loss_x, epoch)
        writer.add_scalar("Loss/Unlabelled", avg_loss_u, epoch)
        writer.add_scalar("Loss/SAT", avg_loss_sat, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        writer.add_scalar("Stats/Pseudo_Labels_Count", n_pseudo, epoch)
        writer.add_scalar("Stats/Mean_Class_Threshold", mean_tau, epoch)

        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                           "loss_unlabelled": avg_loss_u, "loss_sat": avg_loss_sat,
                           "pseudo_labels_count": n_pseudo, "mean_class_threshold": mean_tau,
                           "val_acc": val_acc})

        metrics_history.append({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                                 "loss_unlabelled": avg_loss_u, "loss_sat": avg_loss_sat,
                                 "pseudo_labels_count": int(n_pseudo), "mean_class_threshold": mean_tau,
                                 "val_acc": val_acc})

    model.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))
    test3_acc = evaluate(model, test3_loader, device)
    test4_acc = evaluate(model, test4_loader, device)

    print(f"\n=== FREEMATCH TRAINING COMPLETE ===")
    print(f"Best Val Accuracy:   {best_val_acc:.2f}%")
    print(f"Final Test3 Accuracy: {test3_acc:.2f}%")
    print(f"Final Test4 Accuracy: {test4_acc:.2f}%")

    summary = {
        "run_name": run_name, "model": args.model, "seed": args.seed,
        "gold_fraction": args.gold_fraction, "threshold": args.threshold,
        "lambda_u": args.lambda_u, "sat_lambda": args.sat_lambda, "ema_momentum": args.ema_momentum,
        "epochs": args.epochs, "batch_size": args.batch_size, "mu": args.mu, "lr": args.lr,
        "model_seed": args.model_seed, "subsample_seed": args.subsample_seed,
        "subsample_balance": args.subsample_balance,
        "labeled_size": len(gold_items), "unlabelled_size": len(unlabelled_items),
        "val_size": len(val_items), "test3_size": len(test3_items), "test4_size": len(test4_items),
        "best_val_accuracy": best_val_acc, "test3_accuracy": test3_acc, "test4_accuracy": test4_acc,
        "metrics_history": metrics_history, "task": "semi_supervised_freematch", "timestamp": timestamp,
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
