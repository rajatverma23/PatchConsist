import copy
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


class TransformTwice:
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
    def __init__(self, items, class_to_idx, transform_twice):
        self.img_paths = [i[0] for i in items]
        self.labels = [class_to_idx[i[1]] for i in items]
        self.transform_twice = transform_twice

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        student_view, teacher_view = self.transform_twice(img)
        return student_view, teacher_view, self.labels[idx]


class DTDUnlabelledDataset(Dataset):
    def __init__(self, items, transform_twice):
        self.img_paths = [i[0] for i in items]
        self.transform_twice = transform_twice

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        return self.transform_twice(img)


class EvalDataset(Dataset):
    def __init__(self, items, class_to_idx, transform):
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


def _label_counts(items):
    counts = {}
    for _, lbl in items:
        counts[lbl] = counts.get(lbl, 0) + 1
    return dict(sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser(description="Mean Teacher semi-supervised training on DTD.")
    parser.add_argument("--model", type=str, choices=["resnet50", "dinov2"], default="resnet50")
    parser.add_argument("--split", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--gold_fraction", type=float, default=0.10)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--consistency_lambda", type=float, default=1.0)
    parser.add_argument("--rampup_epochs", type=int, default=5)
    parser.add_argument("--consistency_on_labeled", action="store_true")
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

    transform_twice = TransformTwice(get_weak_transform())
    eval_tf = get_eval_transform()

    labeled_loader = DataLoader(DTDLabeledDataset(gold_items, class_to_idx, transform_twice),
                                batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=False)
    unlabelled_loader = DataLoader(DTDUnlabelledDataset(unlabelled_items, transform_twice),
                                   batch_size=args.batch_size * args.mu, shuffle=True,
                                   num_workers=2, drop_last=False)
    eval_loader = DataLoader(EvalDataset(eval_items, class_to_idx, eval_tf),
                             batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(EvalDataset(test_items, class_to_idx, eval_tf),
                             batch_size=args.batch_size, shuffle=False, num_workers=2)

    if len(labeled_loader) == 0 or len(unlabelled_loader) == 0:
        print("Error: not enough data for training.")
        sys.exit(1)

    if args.model == "resnet50":
        student = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        student.fc = nn.Linear(student.fc.in_features, n_classes)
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

        student = DINOv2FineTune(backbone, n_classes)

    student = student.to(device)
    teacher = create_ema_model(student)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"meanteacher_{args.model}_{args.balance}_split{args.split}_seed{args.seed}_ss{args.subsample_seed}_frac{args.gold_fraction:.2f}_{timestamp}"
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
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)

    global_step = 0
    best_eval_acc = 0.0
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
            loss_cons = softmax_mse_loss(student_logits_u, teacher_logits_u, n_classes)

            if args.consistency_on_labeled:
                student_logits_x = student(inputs_x_s)
                with torch.no_grad():
                    teacher_logits_x = teacher(inputs_x_t)
                loss_cons = (loss_cons + softmax_mse_loss(student_logits_x, teacher_logits_x, n_classes)) / 2.0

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

        student_acc = evaluate(student, eval_loader, device)
        teacher_acc = evaluate(teacher, eval_loader, device)

        if teacher_acc > best_eval_acc:
            best_eval_acc = teacher_acc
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

    teacher.load_state_dict(torch.load(os.path.join(run_dir, "checkpoint_best.pt")))
    final_test_acc = evaluate(teacher, test_loader, device)
    student_test_acc = evaluate(student, test_loader, device)

    print(f"\n=== MEAN TEACHER TRAINING COMPLETE ===")
    print(f"Best Val Accuracy (teacher): {best_eval_acc:.2f}%")
    print(f"Final Test Accuracy (teacher): {final_test_acc:.2f}%")
    print(f"Final Test Accuracy (student): {student_test_acc:.2f}%")

    summary = {
        "run_name": run_name, "model": args.model, "split": args.split,
        "gold_fraction": args.gold_fraction, "ema_decay": args.ema_decay,
        "consistency_lambda": args.consistency_lambda, "rampup_epochs": args.rampup_epochs,
        "consistency_on_labeled": args.consistency_on_labeled,
        "epochs": args.epochs, "batch_size": args.batch_size, "mu": args.mu,
        "lr": args.lr, "seed": args.seed, "subsample_seed": args.subsample_seed,
        "labeled_size": len(gold_items), "unlabelled_size": len(unlabelled_items),
        "val_size": len(eval_items), "test_size": len(test_items), "balance": args.balance,
        "best_val_accuracy": best_eval_acc, "final_test_accuracy": final_test_acc,
        "final_test_accuracy_student": student_test_acc,
        "metrics_history": metrics_history, "task": "semi_supervised_meanteacher",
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
