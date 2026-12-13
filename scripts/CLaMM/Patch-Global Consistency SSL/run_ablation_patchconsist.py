"""
Ablation study for the PatchConsist algorithm (WACV Table 3) on CLaMM.

Runs each ablation configuration under one fixed protocol and fills in the
`Images Used` and `Acc. (%)` columns of Table 3. All heavy lifting (DINOv2
feature extraction, Omega computation, gold subsampling, evaluation) is reused
from train_patchconsist.py so the ablation stays faithful to the full method.
CLaMM ships two held-out ICDAR2017 test sets (task1/task3 = test3, ~2000 imgs;
task2/task4 = test4, ~1000 imgs), so each configuration is scored on both.

Protocol (matches the table caption):
  - CLaMM train/val/test3/test4 splits, created beforehand via create_splits.py.
  - A fraction of the train split used as labeled gold (--labeled_frac 0.10).
  - Proportional gold subsampling within train (--subsample_balance proportional).
  - Fixed gates tau=0.90 (confidence), delta=0.80 (Omega).
  - Classification head (--head_config) and patch-sampling strategy
    (--patch_selector) are held fixed across every row -- defaults reproduce
    this script's original baseline (nn.Linear head, checkpoint-init;
    legacy_random_with_replacement sampling). Point both at the winning
    (head_config, patch_selector) pair from run_ablation_joint.py so this
    table's "PatchConsist (full)" row reconciles with the headline number
    reported for the actually-trained model.

Configurations (each is an editable flag dict in CONFIGS):
  - No gate (all unlabeled)   : mask all-True, keep L_u + L_Omega.
  - Conf-only (tau=0.90)      : confidence gate only (= balanced FixMatch), no L_Omega.
  - Conf-only matched-N       : confidence gate tuned to accept exactly N images,
                                where N = PatchConsist (full) utilization.
  - Omega-only (delta=0.80)   : Omega gate only, keep L_Omega.
  - PatchConsist w/o L_Omega  : full dual gate, drop the consistency regularizer.
  - Patch averaging (no SSL)  : no training; at inference average CLS + patch preds.
  - PatchConsist (full)       : dual gate + L_u + L_Omega.

Run from the repo root:
  python "scripts/CLaMM/Patch-Global Consistency SSL/run_ablation_patchconsist.py"
"""
import os
import sys
import pickle
import random
import argparse

import numpy as np

# train_patchconsist.py lives in this directory; pull its reusable helpers from
# there so the ablation matches the full method exactly.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_patchconsist import (  # noqa: E402
    PROJECT_ROOT,
    CLAMM_PATCH_CACHE,
    N_CLASSES,
    CENTURY_NAMES,
    load_clamm_split,
    items_from_records,
    subsample_gold,
    set_seed,
    _latest_skyline_linear_dino_run,
    extract_all_embeddings,
    compute_omega_batch,
    get_strong_transform,
    LabeledEmbeddingsDataset,
    UnlabeledEmbeddingsDataset,
    PatchLabeledDataset,
    evaluate_model,
    print_split_summary,
    build_patch_supervision_arrays,
    build_head,
    PATCH_SELECTORS,
    CONFIGS as HEAD_CONFIGS,
)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, WeightedRandomSampler  # noqa: E402


# --- Ablation configurations -------------------------------------------------
# Each flag dict toggles one component of PatchConsist. Edit freely.
#   conf_gate     : apply confidence >= tau when selecting unlabeled samples
#   omega_gate    : apply omega <= delta when selecting unlabeled samples
#   use_ssl       : compute the FixMatch L_u loss on the gated samples
#   use_omega_loss: add the lambda_omega * L_Omega consistency regularizer
#   matched_n     : confidence threshold is tuned each epoch to accept exactly N
#   train         : whether the head is SSL-trained at all
#   patch_avg     : at inference, average CLS prediction with the patch preds
CONFIGS = {
    "no_gate": dict(
        label="No gate (all unlabeled)",
        conf_gate=False, omega_gate=False, use_ssl=True, use_omega_loss=True,
        matched_n=False, train=True, patch_avg=False),
    "conf_only": dict(
        label="Conf-only (tau=0.90)",
        conf_gate=True, omega_gate=False, use_ssl=True, use_omega_loss=False,
        matched_n=False, train=True, patch_avg=False),
    "conf_matched_n": dict(
        label="Conf-only matched-N",
        conf_gate=True, omega_gate=False, use_ssl=True, use_omega_loss=False,
        matched_n=True, train=True, patch_avg=False),
    "omega_only": dict(
        label="Omega-only (delta=0.80)",
        conf_gate=False, omega_gate=True, use_ssl=True, use_omega_loss=True,
        matched_n=False, train=True, patch_avg=False),
    "wo_lomega": dict(
        label="PatchConsist w/o L_Omega",
        conf_gate=True, omega_gate=True, use_ssl=True, use_omega_loss=False,
        matched_n=False, train=True, patch_avg=False),
    "patch_avg": dict(
        label="Patch averaging (no SSL)",
        conf_gate=False, omega_gate=False, use_ssl=False, use_omega_loss=False,
        matched_n=False, train=False, patch_avg=True),
    "full": dict(
        label="PatchConsist (full)",
        conf_gate=True, omega_gate=True, use_ssl=True, use_omega_loss=True,
        matched_n=False, train=True, patch_avg=False),
}
# Order rows are printed in Table 3.
DISPLAY_ORDER = ["no_gate", "conf_only", "conf_matched_n", "omega_only",
                 "wo_lomega", "patch_avg", "full"]


def avg_omega(p_global, patch, head, selector, s, backbone=None, path=None, T=10):
    """Deterministic Omega for one image, averaged over T patch samplings."""
    omegas = []
    for t in range(T):
        torch.manual_seed(1234 + t)
        omegas.append(compute_omega_batch(
            p_global, patch, head, selector, s=s,
            image_paths=[path] if path is not None else None,
            dino_model=backbone).item())
    return float(np.mean(omegas))


def confidence_threshold_for_n(head, pool_items, dino_cache, device, N):
    """Return a confidence threshold that admits exactly N images from the pool."""
    head.eval()
    confs = []
    with torch.no_grad():
        for path, _ in pool_items:
            if path not in dino_cache:
                continue
            cls = torch.tensor(dino_cache[path]['cls_token'], dtype=torch.float32).unsqueeze(0).to(device)
            confs.append(F.softmax(head(cls), dim=-1).max().item())
    confs.sort(reverse=True)
    if N <= 0:
        return 1.01           # admit nothing
    if N >= len(confs):
        return 0.0            # admit everything
    return confs[N - 1] - 1e-6


def count_utilization(head, pool_items, dino_cache, device, backbone, selector, cfg, s, tau, delta, T=10):
    """Post-hoc count of unlabeled images passing this config's gate."""
    head.eval()
    count = 0
    with torch.no_grad():
        for path, _ in pool_items:
            if path not in dino_cache:
                continue
            cls = torch.tensor(dino_cache[path]['cls_token'], dtype=torch.float32).unsqueeze(0).to(device)
            patch = torch.tensor(dino_cache[path]['patch_tokens'], dtype=torch.float32).unsqueeze(0).to(device)
            p_global = F.softmax(head(cls), dim=-1)
            passes = True
            if cfg['conf_gate'] and p_global.max().item() < tau:
                passes = False
            if passes and cfg['omega_gate']:
                if avg_omega(p_global, patch, head, selector, s, backbone=backbone, path=path, T=T) > delta:
                    passes = False
            if passes:
                count += 1
    return count


def ssl_loss(paths, mask, pseudo_labels, backbone, strong_transform, head, device):
    """FixMatch consistency loss on the strongly-augmented gated images."""
    passing_paths = [paths[i] for i in range(len(paths)) if mask[i]]
    passing_images = [strong_transform(Image.open(p).convert("RGB")) for p in passing_paths]
    passing_images_t = torch.stack(passing_images).to(device)
    with torch.no_grad():
        cls_tokens_s = backbone.forward_features(passing_images_t)['x_norm_clstoken']
    return F.cross_entropy(head(cls_tokens_s), pseudo_labels[mask])


def evaluate_patch_avg(head, items, dino_cache, device):
    """Inference predictor averaging CLS softmax with the mean of patch softmaxes."""
    head.eval()
    correct = total = 0
    with torch.no_grad():
        for path, lbl in items:
            if path not in dino_cache:
                continue
            cls = torch.tensor(dino_cache[path]['cls_token'], dtype=torch.float32).to(device)
            patch = torch.tensor(dino_cache[path]['patch_tokens'], dtype=torch.float32).to(device)  # (256, 768)
            p_cls = F.softmax(head(cls), dim=-1)
            patch_logits = head.forward_patch(patch) if hasattr(head, "forward_patch") else head(patch)
            p_patch = F.softmax(patch_logits, dim=-1).mean(dim=0)
            pred = ((p_cls + p_patch) / 2.0).argmax().item()
            if pred == lbl:
                correct += 1
            total += 1
    return (correct / total) * 100 if total > 0 else 0.0


def train_one_config(cfg, ctx, matched_N=None):
    """Train (or skip) a head for one ablation config and return it."""
    args = ctx['args']
    device = ctx['device']
    checkpoint_cls = ctx['checkpoint_cls']

    head = build_head(ctx['head_cfg'], N_CLASSES, device, checkpoint_cls, args)

    if not cfg['train']:
        return head  # Patch averaging: use the skyline head as-is.

    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)
    s, tau, delta = args.s, args.tau, args.delta
    selector = ctx['selector']

    train_patch_head = ctx['head_cfg']['share'] == 'separate_joint'
    patch_iter = iter(ctx['patch_labeled_loader']) if train_patch_head else None

    for epoch in range(args.final_epochs):
        head.train()
        # matched-N: pick the per-epoch confidence threshold that admits N images.
        epoch_tau = tau
        if cfg['matched_n']:
            epoch_tau = confidence_threshold_for_n(
                head, ctx['unlabelled_items'], ctx['dino_cache'], device, matched_N)
            head.train()

        labeled_iter = iter(ctx['labeled_loader'])
        total_loss = 0.0
        for cls_weak, patch_weak, paths in ctx['unlabeled_loader']:
            try:
                cls_labeled, labels_labeled = next(labeled_iter)
            except StopIteration:
                labeled_iter = iter(ctx['labeled_loader'])
                cls_labeled, labels_labeled = next(labeled_iter)

            cls_labeled, labels_labeled = cls_labeled.to(device), labels_labeled.to(device)
            cls_weak, patch_weak = cls_weak.to(device), patch_weak.to(device)

            p_global = F.softmax(head(cls_weak), dim=-1)
            pseudo_labels = p_global.argmax(dim=-1)
            confidence = p_global.max(dim=-1).values

            # Build the selection mask from the active gates.
            mask = torch.ones(cls_weak.shape[0], dtype=torch.bool, device=device)
            if cfg['conf_gate']:
                mask &= confidence >= epoch_tau
            if cfg['omega_gate']:
                omega = compute_omega_batch(p_global, patch_weak, head, selector, s=s,
                                             image_paths=paths, dino_model=ctx['backbone'])
                mask &= omega <= delta

            # A. Supervised loss (always on).
            L = F.cross_entropy(head(cls_labeled), labels_labeled, weight=ctx['class_weights'])

            # B. FixMatch consistency loss on gated samples.
            if cfg['use_ssl'] and mask.sum() > 0:
                L = L + args.lambda_u * ssl_loss(
                    paths, mask, pseudo_labels, ctx['backbone'],
                    ctx['strong_transform'], head, device)

            # C. Omega consistency regularizer over the unlabeled batch.
            if cfg['use_omega_loss']:
                L = L + args.lambda_omega * compute_omega_batch(
                    p_global, patch_weak, head, selector, s=s,
                    image_paths=paths, dino_model=ctx['backbone']).mean()

            # D. Gold per-patch supervision for h_patch (separate_joint head configs only).
            if train_patch_head:
                try:
                    px, py = next(patch_iter)
                except StopIteration:
                    patch_iter = iter(ctx['patch_labeled_loader'])
                    px, py = next(patch_iter)
                px, py = px.to(device), py.to(device)
                L_patch = F.cross_entropy(head.forward_patch(px), py, weight=ctx['patch_class_weights'])
                L = L + args.lambda_patch * L_patch

            optimizer.zero_grad()
            L.backward()
            optimizer.step()
            total_loss += L.item()

        print(f"    epoch {epoch + 1:2d}/{args.final_epochs} | "
              f"loss {total_loss / max(1, len(ctx['unlabeled_loader'])):.4f}"
              + (f" | matched-N tau={epoch_tau:.4f}" if cfg['matched_n'] else ""))
    return head


def main():
    parser = argparse.ArgumentParser(description="PatchConsist component ablation (Table 3) on CLaMM.")
    parser.add_argument("--balance", choices=["unbalanced", "balanced"], default="unbalanced",
                        help="CLaMM split file variant (train/val balancing).")
    parser.add_argument("--seed", type=int, default=42, help="Split seed -- must match the seed used in create_splits.py.")
    parser.add_argument("--model_seed", type=int, default=42,
                        help="Seed for model weight initialisation and training randomness "
                             "(independent of --seed, which only selects the split file).")
    parser.add_argument("--subsample_seed", type=int, default=42, help="Seed for gold/unlabelled sub-sampling.")
    parser.add_argument("--subsample_balance", choices=["proportional", "balanced"], default="proportional",
                        help="Gold sub-sampling mode within the train split.")
    parser.add_argument("--skyline-run", type=str, default=None, help="Path to skyline run directory.")
    parser.add_argument("--checkpoint-name", type=str, default="checkpoint_best.pt", help="Skyline checkpoint filename.")
    parser.add_argument("--labeled_frac", type=float, default=0.10, help="Fraction of train split used as labeled gold.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for the head.")
    parser.add_argument("--final_epochs", type=int, default=500, help="Training epochs per config.")
    parser.add_argument("--lambda_u", type=float, default=1.0, help="Weight for L_u (FixMatch).")
    parser.add_argument("--lambda_omega", type=float, default=0.1, help="Weight for L_Omega regularizer.")
    parser.add_argument("--tau", type=float, default=0.90, help="Confidence gate threshold.")
    parser.add_argument("--delta", type=float, default=0.80, help="Omega gate threshold.")
    parser.add_argument("--s", type=int, default=64, help="Patch sample count for Omega.")
    parser.add_argument("--labeled_batch_size", type=int, default=16, help="Labeled loader batch size.")
    parser.add_argument("--unlabeled_batch_size", type=int, default=64, help="Unlabeled loader batch size.")
    parser.add_argument("--gpu", type=int, default=None, help="GPU index (default: first CUDA device).")
    parser.add_argument("--head_config", choices=list(HEAD_CONFIGS.keys()), default="shared_pretrained",
                        help="Classification-head design to hold fixed for every gate/loss ablation row "
                             "(see run_ablation_head.py's CONFIGS). Default reproduces this script's "
                             "original behavior: one nn.Linear head, checkpoint-init.")
    parser.add_argument("--patch_selector", choices=list(PATCH_SELECTORS.keys()), default="legacy_random_with_replacement",
                        help="Patch-sampling strategy to hold fixed for every gate/loss ablation row "
                             "(see patch-selection/patch_selectors.py). Default reproduces this script's "
                             "original inline sampling byte-identically.")
    parser.add_argument("--mlp_hidden_dim", type=int, default=128, help="Hidden layer size for *_mlp head configs.")
    parser.add_argument("--mlp_dropout", type=float, default=0.1, help="Dropout inside the MLP head.")
    parser.add_argument("--lambda_patch", type=float, default=1.0,
                        help="Weight of h_patch's gold per-patch CE loss for separate_joint_* head configs.")
    parser.add_argument("--patch_labeled_batch_size", type=int, default=256,
                        help="Batch size for h_patch's per-step gold-patch supervision loader "
                             "(only used when --head_config is a separate_joint_* config).")
    parser.add_argument("--configs", nargs="+", default=None,
                        help="Subset of config keys to run (default: all). "
                             f"Choices: {list(CONFIGS.keys())}")
    args = parser.parse_args()

    set_seed(args.model_seed)
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    skyline_run = args.skyline_run or _latest_skyline_linear_dino_run() or \
        os.path.join(PROJECT_ROOT, "runs", "CLaMM", "clamm_skyline_linear_dino")
    checkpoint_cls = os.path.join(skyline_run, args.checkpoint_name)
    head_cfg = HEAD_CONFIGS[args.head_config]
    if head_cfg['arch'] == 'pretrained' and not os.path.exists(checkpoint_cls):
        print(f"Error: skyline checkpoint not found at {checkpoint_cls} "
              f"(required by --head_config {args.head_config}).")
        sys.exit(1)
    elif head_cfg['arch'] != 'pretrained' and not os.path.exists(checkpoint_cls):
        print(f"Note: skyline checkpoint not found at {checkpoint_cls}, but "
              f"--head_config {args.head_config} trains from random init and doesn't need it.")
    else:
        print(f"Using skyline checkpoint: {checkpoint_cls}")

    split_data = load_clamm_split(args.seed)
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
    labeled_loader = DataLoader(labeled_dataset, batch_size=args.labeled_batch_size, shuffle=True, drop_last=False)
    unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=args.unlabeled_batch_size, shuffle=True, drop_last=False)

    if len(labeled_loader) == 0 or len(unlabeled_loader) == 0:
        print(f"Error: empty loader (labeled={len(gold_items)}, unlabeled={len(unlabelled_items)}).")
        sys.exit(1)

    # Class weights inversely proportional to gold frequency.
    class_counts = torch.bincount(labeled_dataset.labels, minlength=N_CLASSES)
    class_weights = 1.0 / (class_counts.float() + 1e-8)
    class_weights = (class_weights / class_weights.sum() * N_CLASSES).to(device)

    selector = PATCH_SELECTORS[args.patch_selector]()
    print(f"Head config: {head_cfg['label']} ({args.head_config})")
    print(f"Patch selector: {selector.name} ({args.patch_selector})")

    # Gold per-patch supervision for h_patch, needed only by separate_joint_* head
    # configs (built unconditionally -- cheap -- so switching --head_config doesn't
    # require touching this code path).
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

    # Frozen DINOv2 backbone for the strong-augmentation SSL passes.
    print("Loading DINOv2 backbone for strong augmentation...")
    local_hub_path = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
    if os.path.exists(local_hub_path):
        backbone = torch.hub.load(local_hub_path, 'dinov2_vitb14', source='local').to(device)
    else:
        backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(device)
    backbone.eval()

    ctx = dict(
        args=args, device=device, checkpoint_cls=checkpoint_cls,
        labeled_loader=labeled_loader, unlabeled_loader=unlabeled_loader,
        unlabelled_items=unlabelled_items, dino_cache=dino_cache,
        class_weights=class_weights, backbone=backbone,
        strong_transform=get_strong_transform(),
        head_cfg=head_cfg, selector=selector,
        patch_labeled_loader=patch_labeled_loader, patch_class_weights=patch_class_weights,
    )

    selected = args.configs or DISPLAY_ORDER
    for key in selected:
        if key not in CONFIGS:
            print(f"Error: unknown config '{key}'. Choices: {list(CONFIGS.keys())}")
            sys.exit(1)

    # "full" must run before "conf_matched_n" so we know N. Run full first when needed.
    run_order = list(selected)
    if "conf_matched_n" in run_order and "full" in run_order:
        run_order.remove("full")
        run_order.insert(0, "full")

    def eval_both(head):
        return (evaluate_model(head, test3_items, dino_cache, device),
                evaluate_model(head, test4_items, dino_cache, device))

    results = {}        # key -> {images_used, test3_acc, test4_acc}
    matched_N = None
    for key in run_order:
        cfg = CONFIGS[key]
        print(f"\n>>> Running config: {cfg['label']} ({key})")

        if cfg['matched_n'] and matched_N is None:
            # Fall back: derive N from a fresh full run if user skipped "full".
            print("    (matched-N needs PatchConsist-full utilization; running full first)")
            full_head = train_one_config(CONFIGS['full'], ctx)
            matched_N = count_utilization(full_head, unlabelled_items, dino_cache, device,
                                          backbone, selector, CONFIGS['full'], args.s, args.tau, args.delta)
            t3, t4 = eval_both(full_head)
            results['full'] = {'images_used': matched_N, 'test3_acc': t3, 'test4_acc': t4}
            print(f"    derived matched-N = {matched_N}")

        head = train_one_config(cfg, ctx, matched_N=matched_N)

        if cfg['patch_avg']:
            t3 = evaluate_patch_avg(head, test3_items, dino_cache, device)
            t4 = evaluate_patch_avg(head, test4_items, dino_cache, device)
            images_used = None
        else:
            t3, t4 = eval_both(head)
            if cfg['matched_n']:
                images_used = matched_N
            else:
                images_used = count_utilization(head, unlabelled_items, dino_cache, device,
                                                backbone, selector, cfg, args.s, args.tau, args.delta)

        results[key] = {'images_used': images_used, 'test3_acc': t3, 'test4_acc': t4}
        if key == 'full' and matched_N is None:
            matched_N = images_used
        print(f"    Images Used: {images_used if images_used is not None else '-'} | "
              f"Test3 Acc: {t3:.2f}% | Test4 Acc: {t4:.2f}%")

    # --- Report Table 3 ------------------------------------------------------
    def fmt_used(v):
        return "-" if v is None else str(v)

    lines = [
        "## Table 3. Ablation of PatchConsist components on CLaMM",
        f"_{int(args.labeled_frac * 100)}% gold labels, {args.subsample_balance} train subsampling, "
        f"{args.balance} split; tau={args.tau}, delta={args.delta}, "
        f"lambda_omega={args.lambda_omega}, s={args.s}; "
        f"head_config={args.head_config}, patch_selector={args.patch_selector}._",
        "",
        "| Configuration | Images Used | Test3 Acc. (%) | Test4 Acc. (%) |",
        "| --- | --- | --- | --- |",
    ]
    for key in DISPLAY_ORDER:
        if key not in results:
            continue
        r = results[key]
        label = CONFIGS[key]['label']
        bold = "**" if key == "full" else ""
        lines.append(f"| {bold}{label}{bold} | {fmt_used(r['images_used'])} | "
                     f"{bold}{r['test3_acc']:.2f}{bold} | {bold}{r['test4_acc']:.2f}{bold} |")
    table_md = "\n".join(lines)

    print("\n" + "=" * 64)
    print(table_md)
    print("=" * 64)

    ablation_dir = os.path.join(skyline_run, "ablation")
    os.makedirs(ablation_dir, exist_ok=True)

    out_md = os.path.join(ablation_dir, "patchconsist_ablation.md")
    with open(out_md, "w") as f:
        f.write(table_md + "\n")
    print(f"\nSaved ablation table to {out_md}")

    out_pkl = os.path.join(ablation_dir, "patchconsist_ablation_summary.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump({
            'config': {k: getattr(args, k) for k in
                       ['tau', 'delta', 'lambda_omega', 's', 'lambda_u',
                        'labeled_frac', 'balance', 'subsample_balance',
                        'final_epochs', 'lr', 'seed', 'model_seed', 'subsample_seed',
                        'head_config', 'patch_selector', 'mlp_hidden_dim', 'mlp_dropout',
                        'lambda_patch', 'patch_labeled_batch_size']},
            'matched_N': matched_N,
            'results': {k: results[k] for k in DISPLAY_ORDER if k in results},
        }, f)
    print(f"Saved ablation summary to {out_pkl}")


if __name__ == "__main__":
    main()
