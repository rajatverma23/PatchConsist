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
    parser = argparse.ArgumentParser(description="SoftMatch semi-supervised training on DTD.")
    parser.add_argument("--model", type=str, choices=["resnet50", "dinov2"], default="resnet50")
    parser.add_argument("--split", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--gold_fraction", type=float, default=0.10)
    parser.add_argument("--lambda_u", type=float, default=1.0)
    parser.add_argument("--ema_momentum", type=float, default=0.999)
    parser.add_argument("--n_sigma", type=float, default=2.0)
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
    run_name = args.run_name or f"softmatch_{args.model}_{args.balance}_split{args.split}_seed{args.seed}_ss{args.subsample_seed}_frac{args.gold_fraction:.2f}_{timestamp}"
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

    mu_t = torch.tensor(0.5, device=device)
    var_t = torch.tensor(0.1, device=device)
    p_t = torch.ones(n_classes, device=device) / n_classes

    best_eval_acc = 0.0
    metrics_history = []

    print(f"\nStarting SoftMatch training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        labeled_iter = iter(labeled_loader)
        total_loss = loss_x_sum = loss_u_sum = 0.0
        sum_weights = 0.0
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

                batch_mu = max_probs.mean()
                batch_var = max_probs.var()
                mu_t = args.ema_momentum * mu_t + (1 - args.ema_momentum) * batch_mu
                var_t = args.ema_momentum * var_t + (1 - args.ema_momentum) * batch_var.clamp(min=1e-4)
                p_t = args.ema_momentum * p_t + (1 - args.ema_momentum) * probs_u_w.mean(0)

                sigma2 = (var_t / (args.n_sigma ** 2)).clamp(min=1e-4)
                gauss_w = torch.exp(-((max_probs - 1.0) ** 2) / (2 * sigma2))

                uniform = torch.ones(n_classes, device=device) / n_classes
                ua_weight = uniform / (p_t + 1e-8)
                ua_weight = ua_weight / ua_weight.sum()
                per_sample_ua = ua_weight[pseudo_labels]

                w = gauss_w * per_sample_ua
                w = w / (w.max() + 1e-8)

            logits_u_s = model(inputs_u_s)
            loss_u = (nn.functional.cross_entropy(logits_u_s, pseudo_labels, reduction="none") * w).mean()

            loss = loss_x + args.lambda_u * loss_u
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loss_x_sum += loss_x.item()
            loss_u_sum += loss_u.item()
            sum_weights += w.sum().item()

        avg_loss = total_loss / steps
        avg_loss_x = loss_x_sum / steps
        avg_loss_u = loss_u_sum / steps
        avg_eff_pseudo = sum_weights / steps

        eval_acc = evaluate(model, eval_loader, device)
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f} "
              f"(X: {avg_loss_x:.4f}, U: {avg_loss_u:.4f}) | "
              f"Eff Pseudos: {avg_eff_pseudo:.1f} | "
              f"mu_conf: {mu_t.item():.3f} | sigma_conf: {var_t.item()**0.5:.3f} | "
              f"Val Acc: {eval_acc:.2f}%")

        writer.add_scalar("Loss/Total", avg_loss, epoch)
        writer.add_scalar("Loss/Labeled", avg_loss_x, epoch)
        writer.add_scalar("Loss/Unlabelled", avg_loss_u, epoch)
        writer.add_scalar("Accuracy/Val", eval_acc, epoch)
        writer.add_scalar("Stats/Effective_Pseudo_Count", avg_eff_pseudo, epoch)
        writer.add_scalar("Stats/Mean_Confidence", mu_t.item(), epoch)
        writer.add_scalar("Stats/Confidence_Std", var_t.item() ** 0.5, epoch)

        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                           "loss_unlabelled": avg_loss_u, "eff_pseudo_count": avg_eff_pseudo,
                           "mean_confidence": mu_t.item(), "confidence_std": var_t.item()**0.5,
                           "val_acc": eval_acc})

        metrics_history.append({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                                 "loss_unlabelled": avg_loss_u, "eff_pseudo_count": avg_eff_pseudo,
                                 "mean_confidence": mu_t.item(), "confidence_std": var_t.item()**0.5,
                                 "val_acc": eval_acc})

    model.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))
    final_test_acc = evaluate(model, test_loader, device)

    print(f"\n=== SOFTMATCH TRAINING COMPLETE ===")
    print(f"Best Val Accuracy:   {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")

    summary = {
        "run_name": run_name, "model": args.model, "split": args.split,
        "gold_fraction": args.gold_fraction, "lambda_u": args.lambda_u,
        "ema_momentum": args.ema_momentum, "n_sigma": args.n_sigma,
        "epochs": args.epochs, "batch_size": args.batch_size, "mu": args.mu,
        "lr": args.lr, "seed": args.seed, "subsample_seed": args.subsample_seed,
        "labeled_size": len(gold_items), "unlabelled_size": len(unlabelled_items),
        "val_size": len(eval_items), "test_size": len(test_items), "balance": args.balance,
        "best_val_accuracy": best_eval_acc, "final_test_accuracy": final_test_acc,
        "metrics_history": metrics_history, "task": "semi_supervised_softmatch",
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
