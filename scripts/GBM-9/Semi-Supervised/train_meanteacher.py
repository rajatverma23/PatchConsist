import copy
import os
import sys
import argparse
import json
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


torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

class TransformTwice:
    """Applies the same transform independently twice to produce two views."""
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        return self.transform(img), self.transform(img)


def get_weak_transform():
    return T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transform():
    return T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class LabeledDataset(Dataset):
    """Returns (student_view, teacher_view, label) for labeled images."""
    def __init__(self, db_images, class_to_idx, transform_twice):
        self.images = db_images
        self.class_to_idx = class_to_idx
        self.transform_twice = transform_twice

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_obj = self.images[idx]
        image = Image.open(img_obj.image.path).convert("RGB")
        label_name = img_obj.metadata.get("true_century") if img_obj.metadata else "Unknown"
        label = self.class_to_idx.get(label_name, 0)
        student_view, teacher_view = self.transform_twice(image)
        return student_view, teacher_view, label


class UnlabelledDataset(Dataset):
    """Returns (student_view, teacher_view) for unlabeled images."""
    def __init__(self, db_images, transform_twice):
        self.images = db_images
        self.transform_twice = transform_twice

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx].image.path).convert("RGB")
        return self.transform_twice(image)


class EvalDataset(Dataset):
    def __init__(self, db_images, class_to_idx, transform):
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
        return self.transform(image), label


# ---------------------------------------------------------------------------
# Mean Teacher core functions
# ---------------------------------------------------------------------------

def sigmoid_rampup(current_epoch, rampup_epochs):
    """Smooth sigmoid ramp-up for the consistency loss weight.

    Returns 0 at epoch 0 and approaches 1 at rampup_epochs.
    Formula from Laine & Aila (2017): exp(-5 * (1 - t)^2).
    """
    if rampup_epochs == 0:
        return 1.0
    t = float(current_epoch) / float(rampup_epochs)
    t = min(t, 1.0)
    return float(np.exp(-5.0 * (1.0 - t) ** 2))


def softmax_mse_loss(student_logits, teacher_logits, n_classes):
    """Consistency loss: MSE between softmax outputs, normalised by n_classes.

    Teacher logits must be detached before calling this function.
    """
    student_probs = torch.softmax(student_logits, dim=1)
    teacher_probs = torch.softmax(teacher_logits, dim=1)
    return nn.functional.mse_loss(student_probs, teacher_probs, reduction='mean') / n_classes


def create_ema_model(model):
    """Deep-copy the student to create the teacher; freeze all parameters."""
    ema = copy.deepcopy(model)
    for param in ema.parameters():
        param.requires_grad_(False)
    ema.eval()
    return ema


def update_ema_variables(student, teacher, ema_decay, global_step):
    """EMA update: theta_t <- alpha * theta_t + (1-alpha) * theta_s.

    Uses an adaptive alpha that starts near 0 and saturates to ema_decay,
    ensuring early batches don't over-weight a poorly initialised teacher.
    """
    alpha = min(1.0 - 1.0 / (global_step + 1), ema_decay)
    with torch.no_grad():
        for ema_param, param in zip(teacher.parameters(), student.parameters()):
            ema_param.data.mul_(alpha).add_(param.data, alpha=(1.0 - alpha))
        # Also update batch-norm running stats
        for ema_buf, buf in zip(teacher.buffers(), student.buffers()):
            ema_buf.data.copy_(buf.data)
    return alpha


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Mean Teacher semi-supervised training on manuscript splits.")
    parser.add_argument("--model", type=str, choices=["resnet50", "dinov2"], default="resnet50")
    parser.add_argument("--gold_fraction", type=float, required=True)
    parser.add_argument("--ema_decay", type=float, default=0.999,
                        help="EMA decay for teacher weight averaging.")
    parser.add_argument("--consistency_lambda", type=float, default=1.0,
                        help="Maximum consistency loss weight (reached after ramp-up).")
    parser.add_argument("--rampup_epochs", type=int, default=5,
                        help="Epochs over which the consistency weight ramps up.")
    parser.add_argument("--consistency_on_labeled", action="store_true",
                        help="Also apply consistency loss to the labeled batch.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16, help="Labeled batch size.")
    parser.add_argument("--mu", type=int, default=7, help="Unlabeled batch size multiplier (paper default: 7).")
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

    # ------------------------------------------------------------------
    # 1. Load standalone dataset records
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 2. Stratified gold/unlabelled split
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 3. Datasets and loaders
    # ------------------------------------------------------------------
    transform_twice = TransformTwice(get_weak_transform())
    eval_tf = get_eval_transform()

    labeled_loader    = DataLoader(
        LabeledDataset(gold_imgs, class_to_idx, transform_twice),
        batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=False)
    unlabelled_loader = DataLoader(
        UnlabelledDataset(unlabelled_imgs, transform_twice),
        batch_size=args.batch_size * args.mu, shuffle=True, num_workers=2, drop_last=False)
    eval_loader  = DataLoader(
        EvalDataset(eval_db,  class_to_idx, eval_tf),
        batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader  = DataLoader(
        EvalDataset(test_db,  class_to_idx, eval_tf),
        batch_size=args.batch_size, shuffle=False, num_workers=2)

    if len(labeled_loader) == 0:
        print(f"Error: no labeled batches available. Got {len(gold_imgs)} labeled images with batch_size={args.batch_size}.")
        sys.exit(1)
    if len(unlabelled_loader) == 0:
        print(f"Error: no unlabeled batches available. Got {len(unlabelled_imgs)} unlabeled images with batch_size={args.batch_size * args.mu}.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 4. Student model + EMA teacher
    # ------------------------------------------------------------------
    if args.model == "resnet50":
        student = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        student.fc = nn.Linear(student.fc.in_features, n_classes)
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
        student = DINOv2FineTune(backbone, n_classes)

    student = student.to(device)
    teacher = create_ema_model(student)   # teacher = frozen EMA copy

    # ------------------------------------------------------------------
    # 5. Run directory and logging
    # ------------------------------------------------------------------
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_prefix = f"{args.run_tag}_" if args.run_tag else ""
    run_name = args.run_name or f"{tag_prefix}meanteacher_{args.model}_{args.balance}_mseed{args.model_seed}_sseed{args.sample_seed}_frac{args.gold_fraction:.2f}_emad{args.ema_decay:g}_cl{args.consistency_lambda:g}_ru{args.rampup_epochs}_cwl{int(args.consistency_on_labeled)}_ep{args.epochs}_bs{args.batch_size}_mu{args.mu}_lr{args.lr:g}_{timestamp}"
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
            wandb.init(project="gyanbharatam-paleography", name=run_name,
                       dir=run_dir, config=vars(args))
            wandb_run = wandb
        except ImportError:
            pass

    writer = SummaryWriter(log_dir=run_dir)
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)

    global_step = 0
    best_eval_acc = 0.0
    metrics_history = []

    print(f"\nStarting Mean Teacher training for {args.epochs} epochs...")
    print(f"Consistency ramp-up over {args.rampup_epochs} epochs, "
          f"max weight = {args.consistency_lambda}")

    for epoch in range(args.epochs):
        student.train()
        # Teacher always stays in eval mode — BN running stats updated via buffer copy
        teacher.eval()

        labeled_iter = iter(labeled_loader)

        total_loss = loss_x_sum = loss_cons_sum = 0.0
        current_alpha = args.ema_decay
        steps = len(unlabelled_loader)

        consistency_weight = args.consistency_lambda * sigmoid_rampup(epoch, args.rampup_epochs)

        for inputs_u_s, inputs_u_t in unlabelled_loader:
            try:
                inputs_x_s, inputs_x_t, targets_x = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(labeled_loader)
                inputs_x_s, inputs_x_t, targets_x = next(labeled_iter)

            inputs_x_s = inputs_x_s.to(device)
            inputs_x_t = inputs_x_t.to(device)
            targets_x  = targets_x.to(device)
            inputs_u_s = inputs_u_s.to(device)
            inputs_u_t = inputs_u_t.to(device)

            # Supervised loss: student on labeled data
            loss_x = nn.functional.cross_entropy(student(inputs_x_s), targets_x)

            # Consistency loss: student vs teacher on unlabeled data
            student_logits_u = student(inputs_u_s)
            with torch.no_grad():
                teacher_logits_u = teacher(inputs_u_t)

            loss_cons = softmax_mse_loss(student_logits_u, teacher_logits_u, n_classes)

            # Optionally also apply consistency to the labeled batch
            if args.consistency_on_labeled:
                student_logits_x = student(inputs_x_s)
                with torch.no_grad():
                    teacher_logits_x = teacher(inputs_x_t)
                loss_cons = (loss_cons + softmax_mse_loss(
                    student_logits_x, teacher_logits_x, n_classes)) / 2.0

            loss = loss_x + consistency_weight * loss_cons

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # EMA update: teacher absorbs student weights
            current_alpha = update_ema_variables(student, teacher, args.ema_decay, global_step)
            global_step += 1

            total_loss   += loss.item()
            loss_x_sum   += loss_x.item()
            loss_cons_sum += loss_cons.item()

        avg_loss      = total_loss   / steps
        avg_loss_x    = loss_x_sum   / steps
        avg_loss_cons = loss_cons_sum / steps

        # Evaluate both student and teacher on the val split
        student_acc = evaluate(student, eval_loader, device)
        teacher_acc = evaluate(teacher, eval_loader, device)
        # Save best checkpoint based on teacher accuracy (teacher is more stable)
        if teacher_acc > best_eval_acc:
            best_eval_acc = teacher_acc
            torch.save(teacher.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Loss: {avg_loss:.4f} (X: {avg_loss_x:.4f}, Cons: {avg_loss_cons:.4f}) | "
              f"Cons weight: {consistency_weight:.3f} | EMA α: {current_alpha:.5f} | "
              f"Val — Student: {student_acc:.2f}% Teacher: {teacher_acc:.2f}%")

        writer.add_scalar("Loss/Total", avg_loss, epoch)
        writer.add_scalar("Loss/Labeled", avg_loss_x, epoch)
        writer.add_scalar("Loss/Consistency", avg_loss_cons, epoch)
        writer.add_scalar("Accuracy/Val_Student", student_acc, epoch)
        writer.add_scalar("Accuracy/Val_Teacher", teacher_acc, epoch)
        writer.add_scalar("Stats/Consistency_Weight", consistency_weight, epoch)
        writer.add_scalar("Stats/EMA_Alpha", current_alpha, epoch)

        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                           "loss_consistency": avg_loss_cons, "consistency_weight": consistency_weight,
                           "ema_alpha": current_alpha, "val_acc_student": student_acc,
                           "val_acc_teacher": teacher_acc})

        metrics_history.append({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                                 "loss_consistency": avg_loss_cons, "consistency_weight": consistency_weight,
                                 "ema_alpha": current_alpha, "val_acc_student": student_acc,
                                 "val_acc_teacher": teacher_acc})

    # ------------------------------------------------------------------
    # Final test evaluation (teacher model from best checkpoint)
    # ------------------------------------------------------------------
    teacher.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))
    final_test_acc = evaluate(teacher, test_loader, device)
    # Also report student's final test accuracy for reference
    student_test_acc = evaluate(student, test_loader, device)

    teacher_per_class = evaluate_per_class(teacher, test_loader, device, idx_to_class)
    student_per_class = evaluate_per_class(student, test_loader, device, idx_to_class)

    print(f"\n=== MEAN TEACHER TRAINING COMPLETE ===")
    print(f"Best Val Accuracy (teacher): {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy (teacher): {final_test_acc:.2f}%")
    print(f"Final Test Accuracy (student): {student_test_acc:.2f}%")
    print(f"\n--- Per-Category Test Accuracy (Teacher) ---")
    for cls, acc in teacher_per_class.items():
        print(f"  {cls}: {acc:.2f}%")
    print(f"\n--- Per-Category Test Accuracy (Student) ---")
    for cls, acc in student_per_class.items():
        print(f"  {cls}: {acc:.2f}%")
    print(f"=======================================")

    for cls, acc in teacher_per_class.items():
        writer.add_scalar(f"Accuracy/Test_Teacher_{cls}", acc, args.epochs)
    for cls, acc in student_per_class.items():
        writer.add_scalar(f"Accuracy/Test_Student_{cls}", acc, args.epochs)

    summary = {
        "run_name": run_name, "model": args.model, "gold_fraction": args.gold_fraction,
        "ema_decay": args.ema_decay, "consistency_lambda": args.consistency_lambda,
        "rampup_epochs": args.rampup_epochs, "consistency_on_labeled": args.consistency_on_labeled,
        "epochs": args.epochs, "batch_size": args.batch_size, "mu": args.mu,
        "lr": args.lr, "model_seed": args.model_seed, "sample_seed": args.sample_seed,
        "labeled_size": len(gold_imgs), "unlabelled_size": len(unlabelled_imgs),
        "val_size": len(eval_db), "test_size": len(test_db),
        "balance": args.balance,
        "best_val_accuracy": best_eval_acc,
        "final_test_accuracy": final_test_acc,
        "final_test_accuracy_student": student_test_acc,
        "per_class_test_accuracy_teacher": teacher_per_class,
        "per_class_test_accuracy_student": student_per_class,
        "metrics_history": metrics_history,
        "task": "semi_supervised_meanteacher",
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
