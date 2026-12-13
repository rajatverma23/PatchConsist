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


def evaluate_per_class(model, loader, device, idx_to_class):
    model.eval()
    class_correct = {}
    class_total = {}
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, predicted = model(inputs).max(1)
            for t, p in zip(targets.cpu(), predicted.cpu()):
                cls = idx_to_class[t.item()]
                class_correct[cls] = class_correct.get(cls, 0) + (1 if p.item() == t.item() else 0)
                class_total[cls] = class_total.get(cls, 0) + 1
    return {cls: (class_correct[cls] / class_total[cls]) * 100 for cls in sorted(class_total)}


def main():
    parser = argparse.ArgumentParser(description="SoftMatch semi-supervised training on manuscript splits.")
    parser.add_argument("--model", type=str, choices=["resnet50", "dinov2"], default="resnet50")
    parser.add_argument("--gold_fraction", type=float, required=True)
    parser.add_argument("--lambda_u", type=float, default=1.0, help="Weight for unlabelled consistency loss.")
    parser.add_argument("--ema_momentum", type=float, default=0.999, help="EMA momentum for confidence statistics.")
    parser.add_argument("--n_sigma", type=float, default=2.0,
                        help="Truncated Gaussian width in std-dev units (higher = softer threshold).")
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
    idx_to_class = {idx: lbl.name for idx, lbl in enumerate(labels)}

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
    run_name = args.run_name or f"{tag_prefix}softmatch_{args.model}_{args.balance}_mseed{args.model_seed}_sseed{args.sample_seed}_frac{args.gold_fraction:.2f}_lu{args.lambda_u:g}_ema{args.ema_momentum:g}_nsig{args.n_sigma:g}_ep{args.epochs}_bs{args.batch_size}_mu{args.mu}_lr{args.lr:g}_{timestamp}"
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

    # SoftMatch running statistics:
    # - mu_t: EMA of mean max-confidence (tracks average confidence level)
    # - var_t: EMA of variance of max-confidence (tracks confidence spread)
    # - p_t: EMA of marginal prediction distribution (for uniform alignment)
    # Truncated Gaussian weight W(p) = exp(-(p-1)^2 / (2*(var_t/n_sigma^2)))
    # peaks at p=1 and decays, allowing low-confidence samples to contribute softly.
    mu_t  = torch.tensor(0.5, device=device)
    var_t = torch.tensor(0.1, device=device)
    p_t   = torch.ones(n_classes, device=device) / n_classes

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
            inputs_u_w = inputs_u_w.to(device)
            inputs_u_s = inputs_u_s.to(device)

            loss_x = nn.functional.cross_entropy(model(inputs_x), targets_x)

            with torch.no_grad():
                probs_u_w = torch.softmax(model(inputs_u_w), dim=1)
                max_probs, pseudo_labels = probs_u_w.max(1)

                # Update EMA confidence statistics
                batch_mu  = max_probs.mean()
                batch_var = max_probs.var()
                mu_t  = args.ema_momentum * mu_t  + (1 - args.ema_momentum) * batch_mu
                var_t = args.ema_momentum * var_t + (1 - args.ema_momentum) * batch_var.clamp(min=1e-4)

                # Update marginal distribution EMA for uniform alignment
                p_t = args.ema_momentum * p_t + (1 - args.ema_momentum) * probs_u_w.mean(0)

                # Soft Gaussian weight: peaks at confidence=1, width controlled by var_t/n_sigma^2.
                # Lower variance (more peaked distribution) → sharper effective threshold.
                sigma2 = (var_t / (args.n_sigma ** 2)).clamp(min=1e-4)
                gauss_w = torch.exp(-((max_probs - 1.0) ** 2) / (2 * sigma2))

                # Uniform alignment: upweight under-predicted classes, downweight dominant ones.
                uniform = torch.ones(n_classes, device=device) / n_classes
                ua_weight = uniform / (p_t + 1e-8)
                ua_weight = ua_weight / ua_weight.sum()   # renormalise to sum to 1
                per_sample_ua = ua_weight[pseudo_labels]

                # Final combined soft weight
                w = gauss_w * per_sample_ua
                w = w / (w.max() + 1e-8)   # scale to [0,1]

            logits_u_s = model(inputs_u_s)
            loss_u = (nn.functional.cross_entropy(logits_u_s, pseudo_labels, reduction='none') * w).mean()

            loss = loss_x + args.lambda_u * loss_u

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss  += loss.item()
            loss_x_sum  += loss_x.item()
            loss_u_sum  += loss_u.item()
            sum_weights += w.sum().item()

        avg_loss   = total_loss  / steps
        avg_loss_x = loss_x_sum  / steps
        avg_loss_u = loss_u_sum  / steps
        avg_eff_pseudo = sum_weights / steps   # effective pseudo-label count (soft sum)

        eval_acc = evaluate(model, eval_loader, device)
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f} "
              f"(X: {avg_loss_x:.4f}, U: {avg_loss_u:.4f}) | "
              f"Eff Pseudos: {avg_eff_pseudo:.1f} | "
              f"μ_conf: {mu_t.item():.3f} | σ_conf: {var_t.item()**0.5:.3f} | "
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
    per_class_test_acc = evaluate_per_class(model, test_loader, device, idx_to_class)

    print(f"\n=== SOFTMATCH TRAINING COMPLETE ===")
    print(f"Best Val Accuracy:   {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    print(f"\n--- Per-Category Test Accuracy ---")
    for cls, acc in per_class_test_acc.items():
        print(f"  {cls}: {acc:.2f}%")
    print(f"===================================")

    for cls, acc in per_class_test_acc.items():
        writer.add_scalar(f"Accuracy/Test_{cls}", acc, args.epochs)

    summary = {
        "run_name": run_name, "model": args.model, "gold_fraction": args.gold_fraction,
        "lambda_u": args.lambda_u, "ema_momentum": args.ema_momentum, "n_sigma": args.n_sigma,
        "epochs": args.epochs, "batch_size": args.batch_size, "mu": args.mu,
        "lr": args.lr, "model_seed": args.model_seed, "sample_seed": args.sample_seed,
        "labeled_size": len(gold_imgs), "unlabelled_size": len(unlabelled_imgs),
        "val_size": len(eval_db), "test_size": len(test_db),
        "balance": args.balance,
        "best_val_accuracy": best_eval_acc, "final_test_accuracy": final_test_acc,
        "per_class_test_accuracy": per_class_test_acc,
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
