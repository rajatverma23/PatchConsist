import copy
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


class TransformTwice:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        return self.transform(img), self.transform(img)


def get_weak_transform():
    return T.Compose([
        T.Resize((224, 224)), T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_eval_transform():
    return T.Compose([
        T.Resize((224, 224)), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def sigmoid_rampup(current_epoch, rampup_epochs):
    if rampup_epochs == 0:
        return 1.0
    t = min(float(current_epoch) / float(rampup_epochs), 1.0)
    return float(np.exp(-5.0 * (1.0 - t) ** 2))


def softmax_mse_loss(student_logits, teacher_logits, n_classes):
    student_probs = torch.softmax(student_logits, dim=1)
    teacher_probs = torch.softmax(teacher_logits, dim=1)
    return nn.functional.mse_loss(student_probs, teacher_probs, reduction="mean") / n_classes


def create_ema_model(model):
    ema = copy.deepcopy(model)
    for param in ema.parameters():
        param.requires_grad_(False)
    ema.eval()
    return ema


def update_ema_variables(student, teacher, ema_decay, global_step):
    alpha = min(1.0 - 1.0 / (global_step + 1), ema_decay)
    with torch.no_grad():
        for ema_param, param in zip(teacher.parameters(), student.parameters()):
            ema_param.data.mul_(alpha).add_(param.data, alpha=(1.0 - alpha))
        for ema_buf, buf in zip(teacher.buffers(), student.buffers()):
            ema_buf.data.copy_(buf.data)
    return alpha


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
    def __init__(self, items, transform_twice):
        self.img_paths = [i[0] for i in items]
        self.labels = [i[1] for i in items]
        self.transform_twice = transform_twice

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        student_view, teacher_view = self.transform_twice(img)
        return student_view, teacher_view, self.labels[idx]


class CLaMMUnlabelledDataset(Dataset):
    def __init__(self, items, transform_twice):
        self.img_paths = [i[0] for i in items]
        self.transform_twice = transform_twice

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        return self.transform_twice(img)


class CLaMMEvalDataset(Dataset):
    def __init__(self, items, transform):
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
    parser = argparse.ArgumentParser(description="Mean Teacher semi-supervised training on CLaMM.")
    parser.add_argument("--model", type=str, choices=["resnet50", "dinov2"], default="resnet50")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation (default: 0.50). Must match the value used in create_splits.py.")
    parser.add_argument("--gold_fraction", type=float, default=0.10)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--consistency_lambda", type=float, default=1.0)
    parser.add_argument("--rampup_epochs", type=int, default=5)
    parser.add_argument("--consistency_on_labeled", action="store_true")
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

    transform_twice = TransformTwice(get_weak_transform())
    eval_tf = get_eval_transform()

    labeled_loader = DataLoader(CLaMMDataset(gold_items, transform_twice),
                                batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=False)
    unlabelled_loader = DataLoader(CLaMMUnlabelledDataset(unlabelled_items, transform_twice),
                                   batch_size=args.batch_size * args.mu, shuffle=True,
                                   num_workers=2, drop_last=False)
    val_loader = DataLoader(CLaMMEvalDataset(val_items, eval_tf),
                            batch_size=args.batch_size, shuffle=False, num_workers=2)
    test3_loader = DataLoader(CLaMMEvalDataset(test3_items, eval_tf),
                              batch_size=args.batch_size, shuffle=False, num_workers=2)
    test4_loader = DataLoader(CLaMMEvalDataset(test4_items, eval_tf),
                              batch_size=args.batch_size, shuffle=False, num_workers=2)

    if len(labeled_loader) == 0 or len(unlabelled_loader) == 0:
        print("Error: not enough data for training.")
        sys.exit(1)

    if args.model == "resnet50":
        student = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        student.fc = nn.Linear(student.fc.in_features, N_CLASSES)
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")

        class DINOv2FineTune(nn.Module):
            def __init__(self, backbone, num_classes):
                super().__init__()
                self.backbone = backbone
                self.classifier = nn.Linear(768, num_classes)

            def forward(self, x):
                return self.classifier(self.backbone(x))

        student = DINOv2FineTune(backbone, N_CLASSES)

    student = student.to(device)
    teacher = create_ema_model(student)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"meanteacher_{args.model}_seed{args.seed}_mseed{args.model_seed}_ss{args.subsample_seed}_frac{args.gold_fraction:.2f}_{timestamp}"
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
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)

    global_step = 0
    best_val_acc = 0.0
    metrics_history = []

    print(f"\nStarting Mean Teacher training for {args.epochs} epochs...")
    print(f"Consistency ramp-up over {args.rampup_epochs} epochs, max weight = {args.consistency_lambda}")

    for epoch in range(args.epochs):
        student.train()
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
            targets_x = targets_x.to(device)
            inputs_u_s = inputs_u_s.to(device)
            inputs_u_t = inputs_u_t.to(device)

            loss_x = nn.functional.cross_entropy(student(inputs_x_s), targets_x)

            student_logits_u = student(inputs_u_s)
            with torch.no_grad():
                teacher_logits_u = teacher(inputs_u_t)
            loss_cons = softmax_mse_loss(student_logits_u, teacher_logits_u, N_CLASSES)

            if args.consistency_on_labeled:
                student_logits_x = student(inputs_x_s)
                with torch.no_grad():
                    teacher_logits_x = teacher(inputs_x_t)
                loss_cons = (loss_cons + softmax_mse_loss(student_logits_x, teacher_logits_x, N_CLASSES)) / 2.0

            loss = loss_x + consistency_weight * loss_cons
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            current_alpha = update_ema_variables(student, teacher, args.ema_decay, global_step)
            global_step += 1

            total_loss += loss.item()
            loss_x_sum += loss_x.item()
            loss_cons_sum += loss_cons.item()

        avg_loss = total_loss / steps
        avg_loss_x = loss_x_sum / steps
        avg_loss_cons = loss_cons_sum / steps

        student_acc = evaluate(student, val_loader, device)
        teacher_acc = evaluate(teacher, val_loader, device)

        if teacher_acc > best_val_acc:
            best_val_acc = teacher_acc
            torch.save(teacher.state_dict(), os.path.join(run_dir, "checkpoint_best.pt"))

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Loss: {avg_loss:.4f} (X: {avg_loss_x:.4f}, Cons: {avg_loss_cons:.4f}) | "
              f"Cons weight: {consistency_weight:.3f} | EMA alpha: {current_alpha:.5f} | "
              f"Val — Student: {student_acc:.2f}% Teacher: {teacher_acc:.2f}%")

        writer.add_scalar("Loss/Total", avg_loss, epoch)
        writer.add_scalar("Loss/Labeled", avg_loss_x, epoch)
        writer.add_scalar("Loss/Consistency", avg_loss_cons, epoch)
        writer.add_scalar("Accuracy/Val_Student", student_acc, epoch)
        writer.add_scalar("Accuracy/Val_Teacher", teacher_acc, epoch)
        writer.add_scalar("Stats/Consistency_Weight", consistency_weight, epoch)

        if wandb_run:
            wandb_run.log({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                           "loss_consistency": avg_loss_cons, "consistency_weight": consistency_weight,
                           "val_acc_student": student_acc, "val_acc_teacher": teacher_acc})

        metrics_history.append({"epoch": epoch+1, "loss_total": avg_loss, "loss_labeled": avg_loss_x,
                                 "loss_consistency": avg_loss_cons, "consistency_weight": consistency_weight,
                                 "val_acc_student": student_acc, "val_acc_teacher": teacher_acc})

    teacher.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))
    test3_acc = evaluate(teacher, test3_loader, device)
    test4_acc = evaluate(teacher, test4_loader, device)
    student_test3_acc = evaluate(student, test3_loader, device)
    student_test4_acc = evaluate(student, test4_loader, device)

    print(f"\n=== MEAN TEACHER TRAINING COMPLETE ===")
    print(f"Best Val Accuracy (teacher): {best_val_acc:.2f}%")
    print(f"Final Test3 Accuracy (teacher): {test3_acc:.2f}%")
    print(f"Final Test4 Accuracy (teacher): {test4_acc:.2f}%")

    summary = {
        "run_name": run_name, "model": args.model, "seed": args.seed,
        "gold_fraction": args.gold_fraction, "ema_decay": args.ema_decay,
        "consistency_lambda": args.consistency_lambda, "rampup_epochs": args.rampup_epochs,
        "consistency_on_labeled": args.consistency_on_labeled,
        "epochs": args.epochs, "batch_size": args.batch_size, "mu": args.mu,
        "lr": args.lr, "model_seed": args.model_seed, "subsample_seed": args.subsample_seed,
        "subsample_balance": args.subsample_balance,
        "labeled_size": len(gold_items), "unlabelled_size": len(unlabelled_items),
        "val_size": len(val_items), "test3_size": len(test3_items), "test4_size": len(test4_items),
        "best_val_accuracy": best_val_acc, "test3_accuracy": test3_acc, "test4_accuracy": test4_acc,
        "test3_accuracy_student": student_test3_acc, "test4_accuracy_student": student_test4_acc,
        "metrics_history": metrics_history, "task": "semi_supervised_meanteacher", "timestamp": timestamp,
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
