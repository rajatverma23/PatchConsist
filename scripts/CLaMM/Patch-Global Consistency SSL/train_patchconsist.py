import os
import sys
import json
import pickle
import random
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

torch.set_num_threads(8)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

CLAMM_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.join(CLAMM_SCRIPTS_DIR, "Patch-Selection"))
from patch_selectors import (
    RandomPatchSelector,
    EmbeddingNormSelector,
    EntropyFilteringSelector,
    CLSAttentionSelector,
    PixelDensitySelector,
    SkeletonizationSelector,
    DensityEntropyHybridSelector,
    LegacyRandomWithReplacementSelector,
)

PATCH_SELECTORS = {
    "random": RandomPatchSelector,
    "embedding_norm": EmbeddingNormSelector,
    "entropy": EntropyFilteringSelector,
    "cls_attention": CLSAttentionSelector,
    "pixel_density": PixelDensitySelector,
    "skeleton": SkeletonizationSelector,
    "hybrid": DensityEntropyHybridSelector,
    "legacy_random_with_replacement": LegacyRandomWithReplacementSelector,
}

sys.path.insert(0, os.path.join(CLAMM_SCRIPTS_DIR, "Reliability-Diagrams"))
from calibration_utils import (
    compute_calibration_metrics,
    plot_single_diagram,
    collect_predictions,
    evaluate_calibration,
)

CLAMM_ROOT = os.path.join(PROJECT_ROOT, "data", "CLaMM")
CLAMM_SPLITS_DIR = os.path.join(CLAMM_ROOT, "splits")
CLAMM_PATCH_CACHE = os.path.join(PROJECT_ROOT, "data", "clamm_patch_embeddings.pkl")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "results", "plots")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
N_CLASSES = 15

CENTURY_NAMES = {
    1: "7th-8th",  2: "8th-9th",   3: "9th-10th",  4: "10th-11th",
    5: "11th-12th", 6: "12th-13th", 7: "13th",       8: "13th-14th",
    9: "14th",     10: "14th-15th", 11: "15th",      12: "15th-16th",
    13: "16th",    14: "16th-17th", 15: "17th",
}

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False


def load_clamm_split(seed=42, val_frac=0.50):
    val_pct = int(round(val_frac * 100))
    path = os.path.join(CLAMM_SPLITS_DIR, f"split_seed{seed}_val{val_pct}.json")
    if not os.path.exists(path):
        print(f"Error: split file not found at {path}. Run create_splits.py first.")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def items_from_records(records):
    return [(r["image_path"], r["date_type"] - 1) for r in records]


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


def _latest_skyline_linear_dino_run():
    runs_dir = os.path.join(PROJECT_ROOT, "runs", "CLaMM")
    if not os.path.isdir(runs_dir):
        return None
    candidates = sorted(
        [d for d in os.listdir(runs_dir) if d.startswith("clamm_skyline_linear_dino")],
        reverse=True
    )
    return os.path.join(runs_dir, candidates[0]) if candidates else None


def extract_all_embeddings(all_image_paths, device):
    if os.path.exists(CLAMM_PATCH_CACHE):
        print(f"Loading cached embeddings from {CLAMM_PATCH_CACHE}...")
        with open(CLAMM_PATCH_CACHE, "rb") as f:
            cache = pickle.load(f)
    else:
        cache = {}

    needed = [p for p in all_image_paths if p not in cache]
    if needed:
        print(f"Extracting DINOv2 CLS+patch features for {len(needed)} images on {device}...")
        local_hub = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
        if os.path.exists(local_hub):
            dino = torch.hub.load(local_hub, "dinov2_vitb14", source="local").to(device)
        else:
            dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device)
        dino.eval()

        transform = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(needed), batch_size):
                batch_paths = needed[i:i + batch_size]
                batch_tensors, valid_paths = [], []
                for p in batch_paths:
                    try:
                        img = Image.open(p).convert("RGB")
                        batch_tensors.append(transform(img))
                        valid_paths.append(p)
                    except Exception as e:
                        print(f"Error loading {p}: {e}")
                if batch_tensors:
                    batch_x = torch.stack(batch_tensors).to(device)
                    outputs = dino.forward_features(batch_x)
                    cls_tokens = outputs["x_norm_clstoken"].cpu().numpy()
                    patch_tokens = outputs["x_norm_patchtokens"].cpu().numpy()
                    for path, cls_tok, pat_tok in zip(valid_paths, cls_tokens, patch_tokens):
                        cache[path] = {
                            "cls_token": cls_tok.astype(np.float16),
                            "patch_tokens": pat_tok.astype(np.float16),
                        }
                if (i // batch_size) % 20 == 0:
                    print(f"  Processed {min(i + batch_size, len(needed))}/{len(needed)}")

        with open(CLAMM_PATCH_CACHE, "wb") as f:
            pickle.dump(cache, f)
        print("Embeddings saved to cache.")
        del dino
        torch.cuda.empty_cache()

    return cache


def compute_omega_batch(p_global, patch_tokens, head, selector=None, s=32, eps=1e-8,
                         image_paths=None, dino_model=None, raw_tensors=None):
    B, n_patches, D = patch_tokens.shape
    n_classes = p_global.shape[1]
    if selector is None:
        indices = torch.randint(0, n_patches, (s,)).to(patch_tokens.device)
        sampled_patches = patch_tokens[:, indices, :]
        s_actual = s
    else:
        sampled_patches, _ = selector.select_patches(
            p_global, patch_tokens, image_paths=image_paths, head=head, s=s,
            dino_model=dino_model, raw_tensors=raw_tensors)
        s_actual = sampled_patches.shape[1]
    flat = sampled_patches.reshape(B * s_actual, -1)
    patch_logits = head.forward_patch(flat) if hasattr(head, "forward_patch") else head(flat)
    p_patches = F.softmax(patch_logits, dim=-1).reshape(B, s_actual, n_classes)
    p_global_exp = p_global.unsqueeze(1).expand_as(p_patches)
    kl = (p_global_exp * (torch.log(p_global_exp + eps) - torch.log(p_patches + eps))).sum(dim=-1)
    return kl.mean(dim=-1)


def get_strong_transform():
    try:
        from torchvision.transforms import RandAugment
        return T.Compose([
            T.Resize((224, 224)), T.RandomHorizontalFlip(),
            RandAugment(num_ops=2, magnitude=9),
            T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    except ImportError:
        return T.Compose([
            T.Resize((224, 224)), T.RandomHorizontalFlip(),
            T.RandomRotation(30), T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


class LabeledEmbeddingsDataset(Dataset):
    def __init__(self, items, dino_cache):
        self.features, self.labels = [], []
        for path, lbl in items:
            if path in dino_cache:
                self.features.append(dino_cache[path]["cls_token"])
                self.labels.append(lbl)
        self.features = torch.tensor(np.array(self.features), dtype=torch.float32)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class UnlabeledEmbeddingsDataset(Dataset):
    def __init__(self, items, dino_cache):
        self.valid_items = [(p, l) for p, l in items if p in dino_cache]
        self.dino_cache = dino_cache

    def __len__(self):
        return len(self.valid_items)

    def __getitem__(self, idx):
        path, _ = self.valid_items[idx]
        cache_item = self.dino_cache[path]
        cls_weak = torch.tensor(cache_item["cls_token"], dtype=torch.float32)
        patch_weak = torch.tensor(cache_item["patch_tokens"], dtype=torch.float32)
        return cls_weak, patch_weak, path


class MLPHead(nn.Module):
    """Small from-scratch head: one hidden layer, no BatchNorm (this module is
    called on both CLS-token batches and much larger flattened patch-token
    batches -- BatchNorm's running stats would be trained on two very different
    population sizes/distributions depending on call site). Dropout guards
    against overfitting the small gold set when training fully from scratch."""
    def __init__(self, in_dim=768, hidden_dim=128, n_classes=15, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class DualLinearHead(nn.Module):
    """Routes CLS-token calls to h_cls and patch-token calls to h_patch.
    h_cls/h_patch can be any 768->n_classes module (nn.Linear or MLPHead)."""
    def __init__(self, h_cls, h_patch):
        super().__init__()
        self.h_cls = h_cls
        self.h_patch = h_patch

    def forward(self, x):
        return self.h_cls(x)

    def forward_patch(self, x):
        return self.h_patch(x)


# --- Classification-head configurations --------------------------------------
# `share`: "shared" (one head, both roles) or "separate_joint" (h_cls + h_patch,
#          trained together in the same loop).
# `arch` : "pretrained" (nn.Linear, checkpoint-init) or "mlp" (MLPHead, random-init).
CONFIGS = {
    "shared_pretrained": dict(
        label="EXP1: Shared (pretrained linear)",
        share="shared", arch="pretrained"),
    "separate_joint_pretrained": dict(
        label="EXP2: Separate h_cls/h_patch (pretrained linear)",
        share="separate_joint", arch="pretrained"),
    "shared_mlp": dict(
        label="EXP3: Shared (new MLP)",
        share="shared", arch="mlp"),
    "separate_joint_mlp": dict(
        label="EXP4: Separate h_cls/h_patch (new MLP)",
        share="separate_joint", arch="mlp"),
}


class PatchLabeledDataset(Dataset):
    """Per-patch (feature, label) pairs -- each gold image's patch tokens
    inherit that image's label, exactly as retrain_and_validate.py does."""
    def __init__(self, patch_features, patch_labels):
        self.features = torch.tensor(patch_features, dtype=torch.float32)
        self.labels = torch.tensor(patch_labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def build_patch_supervision_arrays(gold_items, dino_cache):
    """CLaMM's items are already (path, int_label) -- no class_to_idx lookup
    needed (unlike DTD's (path, label_name) convention)."""
    feats, labels = [], []
    for path, lbl in gold_items:
        if path not in dino_cache:
            continue
        emb = dino_cache[path]
        feats.append(emb["patch_tokens"])
        labels.extend([lbl] * emb["patch_tokens"].shape[0])
    return (np.concatenate(feats, axis=0).astype(np.float32),
            np.array(labels, dtype=np.int64))


def make_arch(arch, n_classes, device, args):
    if arch == "pretrained":
        return nn.Linear(768, n_classes).to(device)
    return MLPHead(768, args.mlp_hidden_dim, n_classes, args.mlp_dropout).to(device)


def maybe_load_checkpoint(module, arch, checkpoint_cls, device):
    if arch == "pretrained" and os.path.exists(checkpoint_cls):
        module.load_state_dict(torch.load(checkpoint_cls, map_location=device))
    elif arch == "mlp":
        print("    architecture=mlp: skyline checkpoint ignored (shape mismatch, random init used)")
    return module


def build_head(cfg, n_classes, device, checkpoint_cls, args):
    h_cls = maybe_load_checkpoint(
        make_arch(cfg["arch"], n_classes, device, args), cfg["arch"], checkpoint_cls, device)
    if cfg["share"] == "shared":
        return h_cls
    h_patch = maybe_load_checkpoint(
        make_arch(cfg["arch"], n_classes, device, args), cfg["arch"], checkpoint_cls, device)
    return DualLinearHead(h_cls, h_patch)


def train_one_config(cfg, ctx, selector, s, tau, delta, lambda_omega, epochs, unlabeled_loader, verbose=True):
    """Single shared L_s/L_u/L_omega(+L_patch) training loop used by the grid
    search, final training, and all ablation scripts. Swept quantities are
    explicit arguments (not mutated into ctx) to avoid staleness across the
    grid loop."""
    args = ctx["args"]
    device = ctx["device"]
    n_classes = ctx["n_classes"]

    head = build_head(cfg, n_classes, device, ctx["checkpoint_cls"], args)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)

    train_patch_head = cfg["share"] == "separate_joint"
    patch_iter = iter(ctx["patch_labeled_loader"]) if train_patch_head else None

    for epoch in range(epochs):
        head.train()
        labeled_iter = iter(ctx["labeled_loader"])
        total_loss = 0.0
        for cls_weak, patch_weak, paths in unlabeled_loader:
            try:
                cls_labeled, labels_labeled = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(ctx["labeled_loader"])
                cls_labeled, labels_labeled = next(labeled_iter)

            cls_labeled, labels_labeled = cls_labeled.to(device), labels_labeled.to(device)
            cls_weak, patch_weak = cls_weak.to(device), patch_weak.to(device)

            p_global = F.softmax(head(cls_weak), dim=-1)
            pseudo_labels = p_global.argmax(dim=-1)
            confidence = p_global.max(dim=-1).values
            omega = compute_omega_batch(p_global, patch_weak, head, selector=selector, s=s,
                                         image_paths=paths, dino_model=ctx["backbone"])
            mask = (confidence >= tau) & (omega <= delta)

            L_s = F.cross_entropy(head(cls_labeled), labels_labeled, weight=ctx["class_weights"])

            if mask.sum() > 0:
                passing_paths = [paths[i] for i in range(len(paths)) if mask[i]]
                passing_imgs = [ctx["strong_transform"](Image.open(p).convert("RGB")) for p in passing_paths]
                passing_t = torch.stack(passing_imgs).to(device)
                with torch.no_grad():
                    cls_s = ctx["backbone"].forward_features(passing_t)["x_norm_clstoken"]
                L_u = F.cross_entropy(head(cls_s), pseudo_labels[mask])
            else:
                L_u = torch.tensor(0.0, device=device)

            L_omega = compute_omega_batch(p_global, patch_weak, head, selector=selector, s=s,
                                           image_paths=paths, dino_model=ctx["backbone"]).mean()

            L = L_s + args.lambda_u * L_u + lambda_omega * L_omega

            if train_patch_head:
                try:
                    px, py = next(patch_iter)
                except StopIteration:
                    patch_iter = iter(ctx["patch_labeled_loader"])
                    px, py = next(patch_iter)
                px, py = px.to(device), py.to(device)
                L_patch = F.cross_entropy(head.forward_patch(px), py, weight=ctx["patch_class_weights"])
                L = L + args.lambda_patch * L_patch

            optimizer.zero_grad()
            L.backward()
            optimizer.step()
            total_loss += L.item()

        if verbose:
            print(f"    [{cfg['label']}] epoch {epoch + 1:2d}/{epochs} | "
                  f"loss {total_loss / max(1, len(unlabeled_loader)):.4f}")

    return head


def evaluate_model(head, items, dino_cache, device):
    head.eval()
    correct = total = 0
    with torch.no_grad():
        for path, lbl in items:
            if path in dino_cache:
                cls_tok = torch.tensor(dino_cache[path]["cls_token"], dtype=torch.float32).to(device)
                if head(cls_tok).argmax().item() == lbl:
                    correct += 1
                total += 1
    return (correct / total) * 100 if total > 0 else 0.0


def evaluate_per_class(head, items, class_names, dino_cache, device):
    """CLS-only overall + per-class test accuracy, via a confusion matrix.
    `class_names` is a list indexed by 0-based class id (caller builds it as
    [CENTURY_NAMES[i+1] for i in range(N_CLASSES)])."""
    head.eval()
    n_classes = len(class_names)
    preds, trues = [], []
    with torch.no_grad():
        for path, lbl in items:
            if path not in dino_cache:
                continue
            cls_tok = torch.tensor(dino_cache[path]["cls_token"], dtype=torch.float32).to(device)
            preds.append(head(cls_tok).argmax().item())
            trues.append(lbl)

    overall_acc = (sum(p == t for p, t in zip(preds, trues)) / len(trues) * 100) if trues else 0.0
    cm = confusion_matrix(trues, preds, labels=list(range(n_classes)))
    per_class_acc = {}
    for i, cls in enumerate(class_names):
        total_cls = cm[i, :].sum()
        per_class_acc[cls] = (cm[i, i] / total_cls * 100) if total_cls > 0 else 0.0
    return overall_acc, per_class_acc


def evaluate_ensembled(head, items, dino_cache, device):
    """CLS+patch ensembled accuracy. Uses head.forward_patch when available
    (DualLinearHead) so patches route through h_patch, not h_cls."""
    head.eval()
    patch_fn = head.forward_patch if hasattr(head, "forward_patch") else head
    correct = total = 0
    with torch.no_grad():
        for path, lbl in items:
            if path not in dino_cache:
                continue
            cls_tok = torch.tensor(dino_cache[path]["cls_token"], dtype=torch.float32).to(device)
            patch_toks = torch.tensor(dino_cache[path]["patch_tokens"], dtype=torch.float32).to(device)
            p_cls = F.softmax(head(cls_tok), dim=-1)
            p_patch = F.softmax(patch_fn(patch_toks), dim=-1).mean(dim=0)
            pred = ((p_cls + p_patch) / 2.0).argmax().item()
            if pred == lbl:
                correct += 1
            total += 1
    return (correct / total) * 100 if total > 0 else 0.0


def count_utilization(head, unlabelled_items, dino_cache, backbone, device, selector, s, tau, delta):
    head.eval()
    loader = DataLoader(UnlabeledEmbeddingsDataset(unlabelled_items, dino_cache),
                         batch_size=128, shuffle=False)
    count = 0
    with torch.no_grad():
        for cls_weak, patch_weak, paths in loader:
            cls_weak, patch_weak = cls_weak.to(device), patch_weak.to(device)
            p_global = F.softmax(head(cls_weak), dim=-1)
            confidence = p_global.max(dim=-1).values
            omega = compute_omega_batch(p_global, patch_weak, head, selector=selector, s=s,
                                         image_paths=paths, dino_model=backbone)
            mask = (confidence >= tau) & (omega <= delta)
            count += int(mask.sum().item())
    return count


def _load_gate_defaults(seed):
    path = os.path.join(PROJECT_ROOT, "data", "clamm_patchconsist_summary.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        summary = pickle.load(f)
    if summary.get("seed") != seed:
        print(f"Warning: clamm_patchconsist_summary.pkl was written for seed "
              f"{summary.get('seed')}, not requested seed {seed}; ignoring auto-loaded gates.")
        return None
    return summary.get("best_params")


def _resolve_gates(args):
    defaults = _load_gate_defaults(args.seed)
    fallback = {"s": 64, "tau": 0.90, "delta": 0.80, "lambda_omega": 0.1}
    resolved, source = {}, {}
    for key, cli_val in [("s", args.s), ("tau", args.tau), ("delta", args.delta), ("lambda_omega", args.lambda_omega)]:
        if cli_val is not None:
            resolved[key], source[key] = cli_val, "cli"
        elif defaults is not None and key in defaults:
            resolved[key], source[key] = defaults[key], "auto"
        else:
            resolved[key], source[key] = fallback[key], "default"
    return resolved, source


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
    import argparse
    _default_skyline = _latest_skyline_linear_dino_run() or os.path.join(PROJECT_ROOT, "runs", "CLaMM", "clamm_skyline_linear_dino")

    parser = argparse.ArgumentParser(description="Patch-global consistency SSL for CLaMM.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Split seed — must match the seed used in create_splits.py.")
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples used for validation (default: 0.50). Must match the value used in create_splits.py.")
    parser.add_argument("--model_seed", type=int, default=42,
                        help="Seed for model weight initialisation and training randomness.")
    parser.add_argument("--subsample_seed", type=int, default=42,
                        help="Seed for dividing the train split into labeled and unlabeled subsets.")
    parser.add_argument("--skyline-run", type=str, default=_default_skyline)
    parser.add_argument("--checkpoint_name", type=str, default="checkpoint_best.pt")
    parser.add_argument("--labeled_frac", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grid_epochs", type=int, default=3)
    parser.add_argument("--final_epochs", type=int, default=10)
    parser.add_argument("--lambda_u", type=float, default=1.0)
    parser.add_argument("--labeled_batch_size", type=int, default=16)
    parser.add_argument("--unlabeled_batch_size", type=int, default=64)
    parser.add_argument("--grid_unlabeled_size", type=int, default=400)
    parser.add_argument("--s_grid", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256])
    parser.add_argument("--delta_grid", type=float, nargs="+", default=[0.5, 0.8, 1.2])
    parser.add_argument("--tau_grid", type=float, nargs="+", default=[0.50, 0.70, 0.80, 0.90, 0.95])
    parser.add_argument("--lambda_omega_grid", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--subsample_balance", choices=["proportional", "balanced"], default="proportional")
    parser.add_argument("--patch_selector", choices=list(PATCH_SELECTORS.keys()),
                         default="legacy_random_with_replacement",
                         help="Patch sampling strategy for Omega computation "
                              "(see patch-selection/patch_selectors.py). Default "
                              "'legacy_random_with_replacement' reproduces this script's "
                              "original inline sampling exactly (with-replacement, shared "
                              "across the batch).")
    parser.add_argument("--head_config", choices=list(CONFIGS.keys()), default="shared_pretrained",
                         help="Classification-head design for both grid search and final "
                              "training (see run_ablation_head.py's CONFIGS). Default reproduces "
                              "this script's original behavior exactly.")
    parser.add_argument("--mlp_hidden_dim", type=int, default=128)
    parser.add_argument("--mlp_dropout", type=float, default=0.1)
    parser.add_argument("--lambda_patch", type=float, default=1.0,
                         help="Weight of h_patch's gold patch CE loss when --head_config is "
                              "separate_joint_pretrained/separate_joint_mlp.")
    parser.add_argument("--patch_labeled_batch_size", type=int, default=256)
    args = parser.parse_args()

    set_seed(args.model_seed)
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    checkpoint_cls = os.path.join(args.skyline_run, args.checkpoint_name)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    frac_tag = f"_frac{args.labeled_frac:.2f}" if args.labeled_frac < 1.0 else ""
    val_pct = int(round(args.val_frac * 100))
    run_name = (f"patchconsist_{args.subsample_balance}_seed{args.seed}_mseed{args.model_seed}_"
                f"ss{args.subsample_seed}_val{val_pct}{frac_tag}_{timestamp}")
    run_dir = os.path.join(PROJECT_ROOT, "runs", "CLaMM", run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")

    split_data = load_clamm_split(args.seed, args.val_frac)
    all_train_items = items_from_records(split_data["train"])
    val_items = items_from_records(split_data["val"])
    test3_items = items_from_records(split_data["test3"])
    test4_items = items_from_records(split_data["test4"])

    label_groups = {}
    for item in all_train_items:
        label_groups.setdefault(item[1], []).append(item)

    gold_items, unlabelled_items = subsample_gold(
        label_groups, args.labeled_frac, args.subsample_seed,
        balance=(args.subsample_balance == "balanced"))

    print_split_summary(gold_items, unlabelled_items, val_items, test3_items, test4_items)

    all_paths = [p for p, _ in all_train_items + val_items + test3_items + test4_items]
    dino_cache = extract_all_embeddings(all_paths, device)

    labeled_dataset = LabeledEmbeddingsDataset(gold_items, dino_cache)
    unlabeled_dataset = UnlabeledEmbeddingsDataset(unlabelled_items, dino_cache)

    labeled_loader = DataLoader(labeled_dataset, batch_size=args.labeled_batch_size,
                                shuffle=True, drop_last=False)
    unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=args.unlabeled_batch_size,
                                  shuffle=True, drop_last=False)

    labeled_labels_t = labeled_dataset.labels
    class_counts = torch.bincount(labeled_labels_t, minlength=N_CLASSES)
    class_weights = 1.0 / (class_counts.float() + 1e-8)
    class_weights = (class_weights / class_weights.sum() * N_CLASSES).to(device)

    cfg = CONFIGS[args.head_config]

    # Gold-patch supervision (h_patch) is only needed by separate_joint_* head
    # configs. Built conditionally, gated on cfg["share"] -- makes this code
    # lexically unreachable for the shared_pretrained default, not merely
    # empirically unused.
    patch_labeled_loader = None
    patch_class_weights = None
    if cfg["share"] == "separate_joint":
        patch_features, patch_labels = build_patch_supervision_arrays(gold_items, dino_cache)
        patch_labels_t = torch.tensor(patch_labels, dtype=torch.long)
        patch_class_counts = torch.bincount(patch_labels_t, minlength=N_CLASSES)
        patch_class_weights = 1.0 / (patch_class_counts.float() + 1e-8)
        patch_class_weights = (patch_class_weights / patch_class_weights.sum() * N_CLASSES).to(device)
        patch_sample_weights = (1.0 / (patch_class_counts.float() + 1e-8))[patch_labels_t]
        patch_dataset = PatchLabeledDataset(patch_features, patch_labels)
        patch_sampler = WeightedRandomSampler(weights=patch_sample_weights,
                                               num_samples=len(patch_sample_weights), replacement=True)
        patch_labeled_loader = DataLoader(patch_dataset, batch_size=args.patch_labeled_batch_size,
                                           sampler=patch_sampler, drop_last=False)

    print("Loading frozen DINOv2 backbone for strong augmentation...")
    local_hub = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
    if os.path.exists(local_hub):
        backbone = torch.hub.load(local_hub, "dinov2_vitb14", source="local").to(device)
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device)
    backbone.eval()

    strong_transform = get_strong_transform()

    selector = PATCH_SELECTORS[args.patch_selector]()
    print(f"Patch selector: {selector.name}")
    print(f"Head config: {cfg['label']} ({args.head_config})")

    ctx = dict(
        args=args, device=device, n_classes=N_CLASSES, checkpoint_cls=checkpoint_cls,
        labeled_loader=labeled_loader, class_weights=class_weights,
        patch_labeled_loader=patch_labeled_loader, patch_class_weights=patch_class_weights,
        backbone=backbone, strong_transform=strong_transform,
    )

    random.seed(args.subsample_seed)
    grid_unlabelled = random.sample(unlabelled_items, min(args.grid_unlabeled_size, len(unlabelled_items)))
    grid_unlabeled_dataset = UnlabeledEmbeddingsDataset(grid_unlabelled, dino_cache)
    grid_unlabeled_loader = DataLoader(grid_unlabeled_dataset, batch_size=args.unlabeled_batch_size,
                                       shuffle=True, drop_last=False)

    best_val_acc = 0.0
    best_params = {}
    total_grids = len(args.s_grid) * len(args.delta_grid) * len(args.tau_grid) * len(args.lambda_omega_grid)
    grid_idx = 0

    print(f"\nStarting hyperparameter grid search ({total_grids} configs, {args.grid_epochs} epochs each)...")
    for s in args.s_grid:
        for delta in args.delta_grid:
            for tau in args.tau_grid:
                for lambda_omega in args.lambda_omega_grid:
                    grid_idx += 1
                    head = train_one_config(cfg, ctx, selector, s, tau, delta, lambda_omega,
                                             epochs=args.grid_epochs, unlabeled_loader=grid_unlabeled_loader,
                                             verbose=False)

                    val_acc = evaluate_model(head, val_items, dino_cache, device)
                    print(f"Grid {grid_idx:3d}/{total_grids} | s={s:3d}, delta={delta:.1f}, "
                          f"tau={tau:.2f}, L_omega={lambda_omega:.2f} => Val Acc: {val_acc:.2f}%")

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_params = {"s": s, "delta": delta, "tau": tau, "lambda_omega": lambda_omega}

    print(f"\nBest Val Accuracy: {best_val_acc:.2f}% | Best params: {best_params}")

    s = best_params.get("s", 32)
    delta = best_params.get("delta", 0.8)
    tau = best_params.get("tau", 0.80)
    lambda_omega = best_params.get("lambda_omega", 0.1)

    print("\nTraining final model with best parameters on full dataset...")
    head = train_one_config(cfg, ctx, selector, s, tau, delta, lambda_omega,
                             epochs=args.final_epochs, unlabeled_loader=unlabeled_loader,
                             verbose=True)

    print("\nRunning final evaluation on test3 and test4...")
    head.eval()
    test3_preds, test3_true = [], []
    test3_correct = test3_total = 0
    with torch.no_grad():
        for path, lbl in test3_items:
            if path in dino_cache:
                cls_tok = torch.tensor(dino_cache[path]["cls_token"], dtype=torch.float32).to(device)
                pred = head(cls_tok).argmax().item()
                test3_preds.append(pred)
                test3_true.append(lbl)
                if pred == lbl:
                    test3_correct += 1
                test3_total += 1

    test3_acc = (test3_correct / test3_total) * 100 if test3_total > 0 else 0.0

    test4_correct = test4_total = 0
    with torch.no_grad():
        for path, lbl in test4_items:
            if path in dino_cache:
                cls_tok = torch.tensor(dino_cache[path]["cls_token"], dtype=torch.float32).to(device)
                if head(cls_tok).argmax().item() == lbl:
                    test4_correct += 1
                test4_total += 1
    test4_acc = (test4_correct / test4_total) * 100 if test4_total > 0 else 0.0

    print(f"\nFinal Test3 Accuracy: {test3_acc:.2f}%")
    print(f"Final Test4 Accuracy: {test4_acc:.2f}%")

    print("\nComputing Pseudo-Label Utilization Rates on Unlabeled training split...")
    head.eval()
    n_total_unlabeled = 0
    n_passing_confidence = 0
    n_passing_dual = 0
    with torch.no_grad():
        for path, lbl in unlabelled_items:
            if path in dino_cache:
                cache_item = dino_cache[path]
                cls_weak = torch.tensor(cache_item["cls_token"], dtype=torch.float32).unsqueeze(0).to(device)
                patch_weak = torch.tensor(cache_item["patch_tokens"], dtype=torch.float32).unsqueeze(0).to(device)

                p_global = F.softmax(head(cls_weak), dim=-1)
                confidence = p_global.max(dim=-1).values.item()

                omega = compute_omega_batch(p_global, patch_weak, head, selector=selector, s=s).item()

                n_total_unlabeled += 1
                if confidence >= tau:
                    n_passing_confidence += 1
                if confidence >= tau and omega <= delta:
                    n_passing_dual += 1

    pct_confidence = (n_passing_confidence / n_total_unlabeled) * 100 if n_total_unlabeled > 0 else 0.0
    pct_dual = (n_passing_dual / n_total_unlabeled) * 100 if n_total_unlabeled > 0 else 0.0
    pct_diff = pct_confidence - pct_dual

    print(f"Total Unlabeled images evaluated: {n_total_unlabeled}")
    print(f"Passing confidence gate only (FixMatch): {n_passing_confidence} ({pct_confidence:.2f}%)")
    print(f"Passing dual gate (PatchConsist):        {n_passing_dual} ({pct_dual:.2f}%)")
    print(f"Difference (FixMatch-used but rejected):   {n_passing_confidence - n_passing_dual} ({pct_diff:.2f}%)")

    utilization = {
        "total": n_total_unlabeled,
        "confidence_only": n_passing_confidence,
        "pct_confidence": pct_confidence,
        "dual": n_passing_dual,
        "pct_dual": pct_dual,
        "diff": n_passing_confidence - n_passing_dual,
        "pct_diff": pct_diff,
    }

    print("\nComputing CLS+patch ensembled accuracy and calibration (test3/test4)...")
    acc_ensembled_test3 = evaluate_ensembled(head, test3_items, dino_cache, device)
    acc_ensembled_test4 = evaluate_ensembled(head, test4_items, dino_cache, device)
    calib_cls_test3 = evaluate_calibration(head, test3_items, dino_cache, device, mode="cls")
    calib_ensembled_test3 = evaluate_calibration(head, test3_items, dino_cache, device, mode="ensembled")
    print(f"  Test3 Ensembled Acc: {acc_ensembled_test3:.2f}% | Test4 Ensembled Acc: {acc_ensembled_test4:.2f}%")
    print(f"  Test3 Calibration CLS-only: ECE={calib_cls_test3['ece']:.2f}% MCE={calib_cls_test3['mce']:.2f}%")
    print(f"  Test3 Calibration Ensembled: ECE={calib_ensembled_test3['ece']:.2f}% MCE={calib_ensembled_test3['mce']:.2f}%")

    cm = confusion_matrix(test3_true, test3_preds, labels=list(range(N_CLASSES)))

    def _save_confusion_matrix(path):
        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(N_CLASSES))
        ax.set_yticks(range(N_CLASSES))
        ax.set_xticklabels([str(i) for i in range(1, N_CLASSES + 1)], rotation=90, fontsize=8)
        ax.set_yticklabels([str(i) for i in range(1, N_CLASSES + 1)], fontsize=8)
        ax.set_ylabel("True DATE_TYPE")
        ax.set_xlabel("Predicted DATE_TYPE")
        ax.set_title("Confusion Matrix — CLaMM PatchConsist SSL (Test3)")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved confusion matrix to {path}")

    # Fixed-path copy (unconditional, pre-existing convention -- other scripts
    # such as gate_utilization_table.py may expect this exact path to exist).
    _save_confusion_matrix(os.path.join(ARTIFACTS_DIR, "clamm_patchconsist_confusion_matrix.png"))
    # Per-run-dir copy.
    _save_confusion_matrix(os.path.join(run_dir, "clamm_patchconsist_confusion_matrix.png"))

    os.makedirs(args.skyline_run, exist_ok=True)
    torch.save(head.state_dict(), os.path.join(args.skyline_run, "checkpoint_patchconsist_clamm.pt"))
    print("PatchConsist head checkpoint saved.")

    summary = {
        "seed": args.seed, "labeled_frac": args.labeled_frac,
        "best_params": best_params, "test3_accuracy": float(test3_acc), "test4_accuracy": float(test4_acc),
        "task": "patch_consistency_ssl", "cm": cm.tolist(), "utilization": utilization,
        "acc_ensembled_test3": float(acc_ensembled_test3), "acc_ensembled_test4": float(acc_ensembled_test4),
        "calib_cls_test3": calib_cls_test3, "calib_ensembled_test3": calib_ensembled_test3,
    }
    # Fixed-path copy (unconditional, pre-existing convention -- _load_gate_defaults()
    # and gate_utilization_table.py always read this exact path).
    with open(os.path.join(PROJECT_ROOT, "data", "clamm_patchconsist_summary.pkl"), "wb") as f:
        pickle.dump(summary, f)
    # Per-run-dir copy.
    with open(os.path.join(run_dir, "clamm_patchconsist_summary.pkl"), "wb") as f:
        pickle.dump(summary, f)
    print(f"Saved summary to data/clamm_patchconsist_summary.pkl and {run_dir}/clamm_patchconsist_summary.pkl")


if __name__ == "__main__":
    main()
