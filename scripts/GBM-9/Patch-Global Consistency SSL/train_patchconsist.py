import os
import sys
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

GBM9_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GBM9_SCRIPTS_DIR)
from dataset import PROJECT_ROOT, load_dataset

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False

# Pluggable patch-selection strategies for compute_omega_batch (ported from DTD's
# patch-selection/patch_selectors.py, dataset-agnostic) plus a GBM-9-only legacy
# selector that reproduces this script's pre-refactor inline sampling byte-identically.
sys.path.insert(0, os.path.join(GBM9_SCRIPTS_DIR, "patch-selection"))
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

# Calibration analysis (ECE/MCE + reliability diagrams), ported from DTD's
# reliability-diagrams/calibration_utils.py with collect_predictions/evaluate_calibration
# adapted to standalone dataset-record iteration (see that file's docstring).
sys.path.insert(0, os.path.join(GBM9_SCRIPTS_DIR, "reliability-diagrams"))
from calibration_utils import (
    compute_calibration_metrics,
    plot_single_diagram,
    collect_predictions,
    evaluate_calibration,
)

def _latest_skyline_linear_dino_run():
    runs_dir = os.path.join(PROJECT_ROOT, "runs")
    if not os.path.isdir(runs_dir):
        return None
    candidates = sorted(
        [d for d in os.listdir(runs_dir) if d.startswith("skyline_linear_dino")],
        reverse=True
    )
    return os.path.join(runs_dir, candidates[0]) if candidates else None

_DEFAULT_SKYLINE_RUN = _latest_skyline_linear_dino_run() or os.path.join(PROJECT_ROOT, "runs/skyline_linear_dino_frac0.10_20260617_180514")
ALL_EMB_CACHE_PATH = os.path.join(PROJECT_ROOT, "data/all_dinov2_embeddings.pkl")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "results/plots")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def load_gbm9_project_splits(project_name="Manuscript Dating Project"):
    """Shared dataset-glue for the PatchConsist ablation script family (run_ablation_head.py /
    run_ablation_patch_selector.py / run_ablation_joint.py). Returns
    (class_names, class_to_idx, db_images, train_db, val_db, test_db). Images are standalone
    records loaded from the experiment manifest."""
    project = load_dataset()
    if project.name != project_name:
        raise ValueError(f"Expected project {project_name!r}, found {project.name!r}")
    labels = project.labels
    class_to_idx = {lbl.name: idx for idx, lbl in enumerate(labels)}
    class_names = [lbl.name for lbl in labels]
    db_images = project.images
    train_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "train"]
    val_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "val"]
    test_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "test"]
    return class_names, class_to_idx, db_images, train_db, val_db, test_db


class LabeledEmbeddingsDataset(Dataset):
    def __init__(self, db_images, class_to_idx, dino_cache):
        self.features = []
        self.labels = []
        for img in db_images:
            path = img.image.path
            if path in dino_cache:
                self.features.append(dino_cache[path]['cls_token'])
                self.labels.append(class_to_idx[img.metadata["true_century"]])
        self.features = torch.tensor(np.array(self.features), dtype=torch.float32)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class UnlabeledEmbeddingsDataset(Dataset):
    def __init__(self, db_images, dino_cache):
        self.images = db_images
        self.dino_cache = dino_cache

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        path = img.image.path
        cache_item = self.dino_cache[path]
        cls_weak = torch.tensor(cache_item['cls_token'], dtype=torch.float32)
        patch_weak = torch.tensor(cache_item['patch_tokens'], dtype=torch.float32)
        return cls_weak, patch_weak, path

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def extract_all_embeddings(all_images, device):
    """Extract CLS and patch tokens for all images in half precision and cache them."""
    if os.path.exists(ALL_EMB_CACHE_PATH):
        print(f"Loading cached embeddings from {ALL_EMB_CACHE_PATH}...")
        with open(ALL_EMB_CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
    else:
        cache = {}

    needed_imgs = [img for img in all_images if img.image.path not in cache]

    if needed_imgs:
        print(f"Extracting DINOv2 features for {len(needed_imgs)} images on {device}...")
        dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(device)
        dino.eval()

        transform = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(needed_imgs), batch_size):
                batch = needed_imgs[i:i+batch_size]
                batch_tensors = []
                valid_paths = []
                for img in batch:
                    p = img.image.path
                    try:
                        pil_img = Image.open(p).convert("RGB")
                        t = transform(pil_img)
                        batch_tensors.append(t)
                        valid_paths.append(p)
                    except Exception as e:
                        print(f"Error loading image {p}: {e}")

                if batch_tensors:
                    batch_x = torch.stack(batch_tensors).to(device)
                    outputs = dino.forward_features(batch_x)
                    cls_tokens = outputs['x_norm_clstoken'].cpu().numpy()
                    patch_tokens = outputs['x_norm_patchtokens'].cpu().numpy()

                    for path, cls_tok, pat_tok in zip(valid_paths, cls_tokens, patch_tokens):
                        # Store in float16 to save space
                        cache[path] = {
                            'cls_token': cls_tok.astype(np.float16),
                            'patch_tokens': pat_tok.astype(np.float16)
                        }

        with open(ALL_EMB_CACHE_PATH, "wb") as f:
            pickle.dump(cache, f)
        print("All embeddings saved to cache.")
        del dino
        torch.cuda.empty_cache()

    return cache

def compute_omega_batch(p_global, patch_tokens, head, selector=None, s=32, eps=1e-8,
                         image_paths=None, dino_model=None, raw_tensors=None):
    """Compute Omega consistency scores for a batch of images.

    `selector` is an optional pluggable BasePatchSelector instance (see
    patch-selection/patch_selectors.py). When None (the default -- and the only
    way every pre-existing call site in this file's grid-search/final-training
    loops behaved before this parameter existed), sampling falls back to the
    ORIGINAL inline logic: one shared set of s indices, drawn WITH replacement,
    for the whole batch -- CPU-generate then .to(device), NOT
    torch.randint(..., device=device), which draws from a different RNG stream
    under a fixed seed and would silently change every downstream number. This
    keeps run_ablation_patchconsist.py's existing `compute_omega_batch(p_global,
    patch_weak, head, s=s)` call sites byte-identical to their pre-refactor
    output.
    """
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
        strong_transform = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            RandAugment(num_ops=2, magnitude=9),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    except ImportError:
        strong_transform = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(30),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return strong_transform

def evaluate_model(head, eval_db, class_to_idx, dino_cache, device):
    """Evaluate accuracy of the classification head."""
    head.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for img in eval_db:
            path = img.image.path
            if path in dino_cache:
                cls_tok = torch.tensor(dino_cache[path]['cls_token'], dtype=torch.float32).to(device)
                logits = head(cls_tok)
                pred = logits.argmax().item()
                true_label_idx = class_to_idx[img.metadata["true_century"]]
                if pred == true_label_idx:
                    correct += 1
                total += 1
    return (correct / total) * 100 if total > 0 else 0.0


def evaluate_per_class(head, eval_db, class_names, class_to_idx, dino_cache, device):
    """CLS-only overall + per-class test accuracy, via a confusion matrix (same
    approach used by main()'s own final test evaluation below)."""
    head.eval()
    n_classes = len(class_names)
    preds, trues = [], []
    with torch.no_grad():
        for img in eval_db:
            path = img.image.path
            if path not in dino_cache:
                continue
            cls_tok = torch.tensor(dino_cache[path]["cls_token"], dtype=torch.float32).to(device)
            preds.append(head(cls_tok).argmax().item())
            trues.append(class_to_idx[img.metadata["true_century"]])

    overall_acc = (sum(p == t for p, t in zip(preds, trues)) / len(trues) * 100) if trues else 0.0
    cm = confusion_matrix(trues, preds, labels=list(range(n_classes)))
    per_class_acc = {}
    for i, cls in enumerate(class_names):
        total_cls = cm[i, :].sum()
        per_class_acc[cls] = (cm[i, i] / total_cls * 100) if total_cls > 0 else 0.0
    return overall_acc, per_class_acc


def evaluate_ensembled(head, eval_db, class_to_idx, dino_cache, device):
    """CLS+patch ensembled accuracy. Uses head.forward_patch when available
    (DualLinearHead) so patches route through h_patch, not h_cls."""
    head.eval()
    patch_fn = head.forward_patch if hasattr(head, "forward_patch") else head
    correct = total = 0
    with torch.no_grad():
        for img in eval_db:
            path = img.image.path
            if path not in dino_cache:
                continue
            cls_tok = torch.tensor(dino_cache[path]["cls_token"], dtype=torch.float32).to(device)
            patch_toks = torch.tensor(dino_cache[path]["patch_tokens"], dtype=torch.float32).to(device)
            p_cls = F.softmax(head(cls_tok), dim=-1)
            p_patch = F.softmax(patch_fn(patch_toks), dim=-1).mean(dim=0)
            pred = ((p_cls + p_patch) / 2.0).argmax().item()
            if pred == class_to_idx[img.metadata["true_century"]]:
                correct += 1
            total += 1
    return (correct / total) * 100 if total > 0 else 0.0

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


class MLPHead(nn.Module):
    """Small from-scratch head: one hidden layer, no BatchNorm (this module is
    called on both CLS-token batches and much larger flattened patch-token
    batches -- BatchNorm's running stats would be trained on two very different
    population sizes/distributions depending on call site). Dropout guards
    against overfitting the small gold set when training fully from scratch."""
    def __init__(self, in_dim=768, hidden_dim=128, n_classes=9, dropout=0.1):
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


def build_patch_supervision_arrays(gold_imgs, class_to_idx, dino_cache):
    feats, labels = [], []
    for img in gold_imgs:
        path = img.image.path
        if path not in dino_cache:
            continue
        emb = dino_cache[path]
        idx = class_to_idx[img.metadata["true_century"]]
        feats.append(emb["patch_tokens"])
        labels.extend([idx] * emb["patch_tokens"].shape[0])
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
            omega = compute_omega_batch(p_global, patch_weak, head, selector, s=s,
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

            L_omega = compute_omega_batch(p_global, patch_weak, head, selector, s=s,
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


def count_utilization(head, unlabelled_items, dino_cache, backbone, device, selector, s, tau, delta):
    """Post-hoc count of unlabeled images passing the dual (confidence, Omega) gate.
    Ported verbatim from DTD -- UnlabeledEmbeddingsDataset(items, dino_cache) accepts
    the same (list-of-items, dino_cache) call pattern on GBM-9 (items are standalone
    dataset image records rather than (path, label) tuples, but the dataset
    class only ever calls .image.path on them internally, so this function needs no
    changes)."""
    head.eval()
    loader = DataLoader(UnlabeledEmbeddingsDataset(unlabelled_items, dino_cache),
                         batch_size=128, shuffle=False)
    count = 0
    with torch.no_grad():
        for cls_weak, patch_weak, paths in loader:
            cls_weak, patch_weak = cls_weak.to(device), patch_weak.to(device)
            p_global = F.softmax(head(cls_weak), dim=-1)
            confidence = p_global.max(dim=-1).values
            omega = compute_omega_batch(p_global, patch_weak, head, selector, s=s,
                                         image_paths=paths, dino_model=backbone)
            mask = (confidence >= tau) & (omega <= delta)
            count += int(mask.sum().item())
    return count


def _load_gate_defaults():
    path = os.path.join(PROJECT_ROOT, "data", "patchconsist_summary.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f).get("best_params")


def _resolve_gates(args):
    defaults = _load_gate_defaults()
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


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train PatchConsist patch-global consistency SSL model.")
    parser.add_argument("--model_seed", type=int, default=42, help="Random seed for model training.")
    parser.add_argument("--sample_seed", type=int, default=42, help="Seed for gold/unlabelled sub-sampling within the train split.")
    parser.add_argument("--skyline-run", type=str, default=_DEFAULT_SKYLINE_RUN, help="Path to skyline run directory.")
    parser.add_argument("--checkpoint-name", type=str, default="checkpoint_best.pt", help="Checkpoint filename inside the skyline run directory.")
    parser.add_argument("--labeled_frac", type=float, required=True, help="Fraction of train split to use as labeled gold data.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for the classification head.")
    parser.add_argument("--grid_epochs", type=int, default=3, help="Training epochs per grid-search configuration.")
    parser.add_argument("--final_epochs", type=int, default=10, help="Training epochs for the final model after grid search.")
    parser.add_argument("--lambda_u", type=float, default=1.0, help="Weight for the unsupervised consistency loss (L_u).")
    parser.add_argument("--labeled_batch_size", type=int, default=16, help="Batch size for the labeled loader.")
    parser.add_argument("--unlabeled_batch_size", type=int, default=64, help="Batch size for the unlabeled loader.")
    parser.add_argument("--grid_unlabeled_size", type=int, default=400, help="Number of unlabeled images subsampled for grid search.")
    parser.add_argument("--s_grid", type=int, nargs="+", default=[16, 32, 64], help="Patch sample counts to search over.")
    parser.add_argument("--delta_grid", type=float, nargs="+", default=[0.5, 0.8, 1.2], help="Omega threshold values to search over.")
    parser.add_argument("--tau_grid", type=float, nargs="+", default=[0.50, 0.70, 0.80, 0.90, 0.95], help="Confidence threshold values to search over.")
    parser.add_argument("--lambda_omega_grid", type=float, nargs="+", default=[0.05, 0.1, 0.2], help="Consistency loss weight values to search over.")
    parser.add_argument("--gpu", type=int, default=None, help="GPU index to use (e.g. 0, 1, 2). Defaults to the first available CUDA device.")
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional",
                        help="Labeled sub-sampling mode: proportional (default) or equal per century (balanced).")
    parser.add_argument("--patch_selector", choices=list(PATCH_SELECTORS.keys()), default="legacy_random_with_replacement",
                        help="Patch sampling strategy for Omega computation (see "
                             "patch-selection/patch_selectors.py). Default "
                             "'legacy_random_with_replacement' reproduces this script's "
                             "original inline sampling byte-identically; DTD's real selectors "
                             "('random', 'embedding_norm', ...) are opt-in.")
    parser.add_argument("--head_config", choices=list(CONFIGS.keys()), default="shared_pretrained",
                        help="Classification-head design for both grid search and final "
                             "training (see CONFIGS above). Default reproduces this script's "
                             "original behavior exactly (one nn.Linear head, checkpoint-init).")
    parser.add_argument("--mlp_hidden_dim", type=int, default=128, help="Hidden layer size for *_mlp head configs.")
    parser.add_argument("--mlp_dropout", type=float, default=0.1, help="Dropout inside the MLP head.")
    parser.add_argument("--lambda_patch", type=float, default=1.0,
                        help="Weight of h_patch's gold patch CE loss when --head_config is "
                             "separate_joint_pretrained/separate_joint_mlp.")
    parser.add_argument("--patch_labeled_batch_size", type=int, default=256,
                        help="Batch size for h_patch's per-step gold-patch supervision loader "
                             "(only built when --head_config is a separate_joint_* config).")
    args = parser.parse_args()

    global _SKYLINE_RUN, CHECKPOINT_CLS
    _SKYLINE_RUN = args.skyline_run
    CHECKPOINT_CLS = os.path.join(_SKYLINE_RUN, args.checkpoint_name)

    set_seed(args.model_seed)
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Per-run output directory: calibration/ensembled-eval artifacts and a copy of the
    # confusion matrix + summary pickle land here in addition to the existing fixed paths
    # (results/plots/patchconsist_confusion_matrix.png, data/patchconsist_summary.pkl),
    # which keep being written unconditionally for backward compatibility with
    # gate_utilization_table.py and any other consumer of the fixed paths.
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    frac_tag = f"_frac{args.labeled_frac:.2f}" if args.labeled_frac < 1.0 else ""
    run_name = f"patchconsist_{args.balance}_mseed{args.model_seed}_sseed{args.sample_seed}{frac_tag}_{timestamp}"
    run_dir = os.path.join(PROJECT_ROOT, "runs", "GBM-9", run_name)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")

    project = load_dataset()

    labels = project.labels
    class_to_idx = {lbl.name: idx for idx, lbl in enumerate(labels)}
    class_names = [lbl.name for lbl in labels]
    n_classes = len(labels)

    # Load manifest splits
    db_images = project.images
    train_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "train"]
    val_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "val"]
    test_db = [img for img in db_images if img.metadata and img.metadata.get("split") == "test"]

    # Gold/unlabelled split within the train set
    train_groups = {}
    for img in train_db:
        train_groups.setdefault(img.metadata["true_century"], []).append(img)

    gold_imgs, unlabelled_imgs = subsample_gold(
        train_groups, args.labeled_frac, args.sample_seed,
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

    # 3. Pre-extract DINOv2 features for all images
    dino_cache = extract_all_embeddings(db_images, device)

    # Create PyTorch datasets and loaders
    labeled_dataset = LabeledEmbeddingsDataset(gold_imgs, class_to_idx, dino_cache)
    unlabeled_dataset = UnlabeledEmbeddingsDataset(unlabelled_imgs, dino_cache)

    labeled_loader = DataLoader(labeled_dataset, batch_size=args.labeled_batch_size, shuffle=True, drop_last=False)
    unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=args.unlabeled_batch_size, shuffle=True, drop_last=False)

    if len(labeled_loader) == 0:
        print(f"Error: no labeled batches available. Got {len(gold_imgs)} labeled examples with labeled_batch_size={args.labeled_batch_size}.")
        sys.exit(1)
    if len(unlabeled_loader) == 0:
        print(f"Error: no unlabeled batches available. Got {len(unlabelled_imgs)} unlabeled examples with unlabeled_batch_size={args.unlabeled_batch_size}.")
        sys.exit(1)

    # For optimized grid search: subsample unlabeled images
    random.seed(args.sample_seed)
    grid_unlabelled_imgs = random.sample(unlabelled_imgs, min(args.grid_unlabeled_size, len(unlabelled_imgs)))
    grid_unlabeled_dataset = UnlabeledEmbeddingsDataset(grid_unlabelled_imgs, dino_cache)
    grid_unlabeled_loader = DataLoader(grid_unlabeled_dataset, batch_size=args.unlabeled_batch_size, shuffle=True, drop_last=False)

    # Calculate class weights inversely proportional to frequency on the labeled training set
    labeled_labels = torch.tensor([class_to_idx[img.metadata["true_century"]] for img in gold_imgs], dtype=torch.long)
    class_counts = torch.bincount(labeled_labels, minlength=n_classes)
    class_weights = 1.0 / (class_counts.float() + 1e-8)
    class_weights = class_weights / class_weights.sum() * n_classes
    class_weights = class_weights.to(device)

    # Load frozen DINOv2 backbone for strong augmentation passes
    print("Loading pre-trained DINOv2 backbone for strong augmentation...")
    local_hub_path = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
    if os.path.exists(local_hub_path):
        print("Using local PyTorch Hub cache directory...")
        backbone = torch.hub.load(local_hub_path, 'dinov2_vitb14', source='local').to(device)
    else:
        backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(device)
    backbone.eval()

    strong_transform = get_strong_transform()

    cfg = CONFIGS[args.head_config]
    selector = PATCH_SELECTORS[args.patch_selector]()
    print(f"Patch selector: {selector.name}")
    print(f"Head config: {cfg['label']} ({args.head_config})")

    # Gold-patch supervision (h_patch) is only needed by separate_joint_* head
    # configs. Built conditionally, gated on cfg["share"] -- makes this code
    # lexically unreachable for the shared_pretrained default, not merely
    # empirically unused.
    patch_labeled_loader = None
    patch_class_weights = None
    if cfg["share"] == "separate_joint":
        patch_features, patch_labels = build_patch_supervision_arrays(gold_imgs, class_to_idx, dino_cache)
        patch_labels_t = torch.tensor(patch_labels, dtype=torch.long)
        patch_class_counts = torch.bincount(patch_labels_t, minlength=n_classes)
        patch_class_weights = 1.0 / (patch_class_counts.float() + 1e-8)
        patch_class_weights = (patch_class_weights / patch_class_weights.sum() * n_classes).to(device)
        patch_sample_weights = (1.0 / (patch_class_counts.float() + 1e-8))[patch_labels_t]
        patch_dataset = PatchLabeledDataset(patch_features, patch_labels)
        patch_sampler = WeightedRandomSampler(weights=patch_sample_weights,
                                               num_samples=len(patch_sample_weights), replacement=True)
        patch_labeled_loader = DataLoader(patch_dataset, batch_size=args.patch_labeled_batch_size,
                                           sampler=patch_sampler, drop_last=False)

    ctx = dict(
        args=args, device=device, n_classes=n_classes, checkpoint_cls=CHECKPOINT_CLS,
        labeled_loader=labeled_loader, class_weights=class_weights,
        patch_labeled_loader=patch_labeled_loader, patch_class_weights=patch_class_weights,
        backbone=backbone, strong_transform=strong_transform,
    )

    # Hyperparameter search grid
    s_grid = args.s_grid
    delta_grid = args.delta_grid
    tau_grid = args.tau_grid
    lambda_omega_grid = args.lambda_omega_grid

    best_val_acc = 0.0
    best_params = {}

    print(f"\nStarting Hyperparameter Search Grid (Optimized: {args.grid_epochs} epochs, 400 subsampled unlabeled images)...")
    grid_idx = 0
    total_grids = len(s_grid) * len(delta_grid) * len(tau_grid) * len(lambda_omega_grid)

    for s in s_grid:
        for delta in delta_grid:
            for tau in tau_grid:
                for lambda_omega in lambda_omega_grid:
                    grid_idx += 1

                    head = train_one_config(cfg, ctx, selector, s, tau, delta, lambda_omega,
                                             epochs=args.grid_epochs, unlabeled_loader=grid_unlabeled_loader,
                                             verbose=False)

                    # Evaluate on validation split
                    val_acc = evaluate_model(head, val_db, class_to_idx, dino_cache, device)

                    print(f"Grid {grid_idx:2d}/{total_grids} | s={s:2d}, delta={delta:.1f}, tau={tau:.2f}, L_omega={lambda_omega:.2f} => Val Acc: {val_acc:.2f}%")

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_params = {
                            's': s,
                            'delta': delta,
                            'tau': tau,
                            'lambda_omega': lambda_omega
                        }

    print(f"\nBest Validation Accuracy: {best_val_acc:.2f}% with params: {best_params}")

    # Train the final model with best parameters for 10 epochs on the FULL dataset
    print("\nTraining final PatchConsist model on FULL dataset...")
    s = best_params['s']
    delta = best_params['delta']
    tau = best_params['tau']
    lambda_omega = best_params['lambda_omega']

    head = train_one_config(cfg, ctx, selector, s, tau, delta, lambda_omega,
                             epochs=args.final_epochs, unlabeled_loader=unlabeled_loader,
                             verbose=True)

    # Evaluate final model on test split
    print("\nRunning final evaluation on locked-away test split...")
    head.eval()

    test_preds = []
    test_labels = []
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for img in test_db:
            path = img.image.path
            if path in dino_cache:
                cls_tok = torch.tensor(dino_cache[path]['cls_token'], dtype=torch.float32).to(device)
                logits = head(cls_tok)
                pred = logits.argmax().item()
                true_label_idx = class_to_idx[img.metadata["true_century"]]

                test_preds.append(pred)
                test_labels.append(true_label_idx)

                if pred == true_label_idx:
                    test_correct += 1
                test_total += 1

    test_acc = (test_correct / test_total) * 100
    print(f"\nFinal Test Set Accuracy: {test_acc:.2f}%")

    # Compute per-class accuracy
    cm = confusion_matrix(test_labels, test_preds, labels=list(range(n_classes)))
    per_class_acc = {}
    for i, name in enumerate(class_names):
        total_class = cm[i, :].sum()
        correct_class = cm[i, i]
        per_class_acc[name] = (correct_class / total_class) * 100 if total_class > 0 else 0.0

    print("\nPer-class Test Accuracy:")
    for name in class_names:
        print(f"  {name:15s}: {per_class_acc[name]:.2f}%")

    # Additive: CLS+patch ensembled test accuracy and calibration analysis (CLS-only +
    # ensembled). These do not replace or restructure any of the CLS-only accuracy/
    # confusion-matrix computation above -- they add new summary keys alongside it.
    print("\nComputing CLS+patch ensembled test accuracy and calibration metrics...")
    acc_ensembled = evaluate_ensembled(head, test_db, class_to_idx, dino_cache, device)
    calib_cls = evaluate_calibration(head, test_db, class_to_idx, dino_cache, device, mode="cls", num_bins=10)
    calib_ensembled = evaluate_calibration(head, test_db, class_to_idx, dino_cache, device, mode="ensembled", num_bins=10)
    print(f"  Test Acc Ensembled: {acc_ensembled:.2f}%")
    print(f"  Calibration CLS-only: ECE={calib_cls['ece']:.2f}% MCE={calib_cls['mce']:.2f}%")
    print(f"  Calibration Ensembled: ECE={calib_ensembled['ece']:.2f}% MCE={calib_ensembled['mce']:.2f}%")

    # Compute pseudo-label utilization rate on unlabeled train set
    print("\nComputing Pseudo-Label Utilization Rates on Unlabeled training split...")
    head.eval()

    n_total_unlabeled = 0
    n_passing_confidence = 0
    n_passing_dual = 0

    with torch.no_grad():
        for img in unlabelled_imgs:
            path = img.image.path
            if path in dino_cache:
                cache_item = dino_cache[path]
                cls_weak = torch.tensor(cache_item['cls_token'], dtype=torch.float32).unsqueeze(0).to(device)
                patch_weak = torch.tensor(cache_item['patch_tokens'], dtype=torch.float32).unsqueeze(0).to(device)

                p_global = F.softmax(head(cls_weak), dim=-1)
                confidence = p_global.max(dim=-1).values.item()

                omega = compute_omega_batch(p_global, patch_weak, head, selector, s=s).item()

                n_total_unlabeled += 1
                if confidence >= tau:
                    n_passing_confidence += 1
                if confidence >= tau and omega <= delta:
                    n_passing_dual += 1

    pct_confidence = (n_passing_confidence / n_total_unlabeled) * 100
    pct_dual = (n_passing_dual / n_total_unlabeled) * 100
    pct_diff = pct_confidence - pct_dual

    print(f"Total Unlabeled images evaluated: {n_total_unlabeled}")
    print(f"Passing confidence gate only (FixMatch): {n_passing_confidence} ({pct_confidence:.2f}%)")
    print(f"Passing dual gate (PatchConsist):        {n_passing_dual} ({pct_dual:.2f}%)")
    print(f"Difference (FixMatch-used but rejected):   {n_passing_confidence - n_passing_dual} ({pct_diff:.2f}%)")

    # Plot and save confusion matrix
    cm_path = os.path.join(ARTIFACTS_DIR, "patchconsist_confusion_matrix.png")

    plt.figure(figsize=(9, 7))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix — PatchConsist SSL Model')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha='right')
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True Century')
    plt.xlabel('Predicted Century')
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    # Additive per-run-dir copy of the same figure (fixed-path copy above is unchanged).
    run_cm_path = os.path.join(run_dir, "patchconsist_confusion_matrix.png")
    plt.savefig(run_cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")
    print(f"Saved confusion matrix (per-run copy) to {run_cm_path}")

    # Save checkpoints & summary
    torch.save(head.state_dict(), os.path.join(_SKYLINE_RUN, "checkpoint_patchconsist.pt"))
    print("PatchConsist head saved successfully.")

    summary = {
        'best_params': best_params,
        'test_acc': float(test_acc),
        'per_class_acc': per_class_acc,
        'cm': cm.tolist(),
        'utilization': {
            'total': n_total_unlabeled,
            'confidence_only': n_passing_confidence,
            'pct_confidence': pct_confidence,
            'dual': n_passing_dual,
            'pct_dual': pct_dual,
            'diff': n_passing_confidence - n_passing_dual,
            'pct_diff': pct_diff
        },
        # Additive keys -- every key above is unchanged in name/meaning from before
        # this refactor (gate_utilization_table.py relies on that).
        'acc_ensembled': float(acc_ensembled),
        'calib_cls': calib_cls,
        'calib_ensembled': calib_ensembled,
    }
    with open(os.path.join(PROJECT_ROOT, "data/patchconsist_summary.pkl"), "wb") as f:
        pickle.dump(summary, f)
    # Additive per-run-dir copy of the same summary dict (fixed-path copy above is unchanged).
    run_summary_path = os.path.join(run_dir, "patchconsist_summary.pkl")
    with open(run_summary_path, "wb") as f:
        pickle.dump(summary, f)
    print(f"Saved summary (per-run copy) to {run_summary_path}")

if __name__ == "__main__":
    main()
