import os
import argparse
import random
import math
from datetime import datetime
import json
import csv

from dataset import PROJECT_ROOT, load_dataset, save_dataset


def stratified_split(images, train_frac, val_frac, test_frac, seed=42):
    # Group images by true_century
    groups = {}
    for img in images:
        meta = img.metadata or {}
        cent = meta.get("true_century")
        if not cent:
            cent = "__unknown__"
        groups.setdefault(cent, []).append(img)

    train_set, val_set, test_set = [], [], []
    rng = random.Random(seed)

    for cent, imgs in groups.items():
        imgs_copy = imgs[:]
        rng.shuffle(imgs_copy)
        n = len(imgs_copy)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        # ensure sums do not exceed n
        if n_train + n_val > n:
            n_val = max(0, n - n_train)

        train_set.extend(imgs_copy[:n_train])
        val_set.extend(imgs_copy[n_train:n_train + n_val])
        test_set.extend(imgs_copy[n_train + n_val:])

    return train_set, val_set, test_set


# Helper to allocate exact counts using either proportional or balanced mode,
# with optional favoritism for a particular century via weight multiplier.
def allocate_counts(groups, target_count, mode='proportional'):
    counts = {}
    # determine base weights: proportional -> base = group size, balanced -> base = 1
    bases = {}
    for k, v in groups.items():
        bases[k] = len(v) if mode == 'proportional' else 1

    weights = {}
    for k, base in bases.items():
        w = float(base)
        weights[k] = w

    total_weight = sum(weights.values())
    # initial allocation using weighted shares
    remainders = []
    assigned = 0
    for k, w in weights.items():
        exact = (w * target_count) / total_weight if total_weight > 0 else 0
        a = int(exact)
        counts[k] = a
        assigned += a
        remainders.append((exact - a, k))

    # distribute remaining by largest remainders
    remaining = target_count - assigned
    remainders.sort(reverse=True)
    idx = 0
    while remaining > 0 and idx < len(remainders):
        _, k = remainders[idx]
        counts[k] += 1
        remaining -= 1
        idx += 1

    return counts


def split_balanced(groups, train_ratio, val_ratio, min_threshold, rng):
    """Per-category, bottom-up balanced split.

    For each category (grouped by true_century), independently:
      - if the category has fewer than `min_threshold` total images, all of
        its images go to test (out-of-distribution).
      - otherwise, ceil(N * train_ratio) / ceil(N * val_ratio) of that
        category's own images go to train/val (clipped so train+val never
        exceeds N, train takes priority), remainder to test.
    No cross-category redistribution: each category's split is computed
    first, then all categories' results are merged into the final sets.
    """
    gold_set, val_set, test_set = [], [], []
    per_class_decisions = {}
    for cent, imgs in groups.items():
        n = len(imgs)
        if n >= min_threshold:
            imgs_copy = imgs[:]
            rng.shuffle(imgs_copy)
            train_n = math.ceil(n * train_ratio)
            val_n = math.ceil(n * val_ratio)
            if train_n + val_n > n:
                val_n = max(0, n - train_n)  # train gets priority on the clip
            cls_train = imgs_copy[:train_n]
            cls_val = imgs_copy[train_n:train_n + val_n]
            cls_test = imgs_copy[train_n + val_n:]
            gold_set.extend(cls_train)
            val_set.extend(cls_val)
            test_set.extend(cls_test)
            per_class_decisions[cent] = {
                'total_count': n,
                'threshold_met': True,
                'action': 'included',
                'train_count': len(cls_train),
                'val_count': len(cls_val),
                'test_count': len(cls_test),
            }
        else:
            test_set.extend(imgs)
            per_class_decisions[cent] = {
                'total_count': n,
                'threshold_met': False,
                'action': 'all_to_test',
                'train_count': 0,
                'val_count': 0,
                'test_count': n,
            }
    return gold_set, val_set, test_set, per_class_decisions


def split_proportional(images, groups, gold_count, val_count, rng):
    """Global-target split: gold_count/val_count are apportioned across
    categories proportionally to category size (allocate_counts), then
    picked out via per-category shuffles."""
    gold_alloc = allocate_counts(groups, gold_count, mode='proportional')
    gold_set = []
    remaining_groups = {}
    for cent, imgs in groups.items():
        imgs_copy = imgs[:]
        rng.shuffle(imgs_copy)
        take = min(len(imgs_copy), gold_alloc.get(cent, 0))
        gold_set.extend(imgs_copy[:take])
        if imgs_copy[take:]:
            remaining_groups[cent] = imgs_copy[take:]

    val_alloc = allocate_counts(remaining_groups, val_count)
    val_set = []
    for cent, imgs in remaining_groups.items():
        imgs_copy = imgs[:]
        rng.shuffle(imgs_copy)
        take = min(len(imgs_copy), val_alloc.get(cent, 0))
        val_set.extend(imgs_copy[:take])

    test_set = [i for i in images if i not in gold_set and i not in val_set]
    return gold_set, val_set, test_set, gold_alloc


def main():
    parser = argparse.ArgumentParser(description="Create stratified train/val/test splits in the GBM-9 manifest.")
    parser.add_argument("--project", type=str, default="Manuscript Dating Project")
    parser.add_argument("--manifest", type=str, default=None, help="Dataset manifest (defaults to GBM9_MANIFEST or data/gbm9_manifest.json).")
    parser.add_argument("--image-root", type=str, default=None, help="Root directory for relative image paths (defaults to GBM9_IMAGE_ROOT or media/).")
    parser.add_argument("--train-ratio", type=float, required=True,
                        help="Fraction of total images allocated to train/gold.")
    parser.add_argument("--val-ratio", type=float, required=True,
                        help="Fraction of total images allocated to validation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified data splitting.")
    parser.add_argument("--balance", choices=["proportional", "balanced"], default="proportional",
                        help="Whether training (gold) allocation is proportional to class sizes or balanced across classes")
    parser.add_argument("--min-threshold", type=int, default=None,
                        help="Required when --balance balanced is used. Minimum raw sample count a category "
                             "must have to be considered in-distribution (viable for train/val); categories "
                             "below this threshold have all their images routed to test.")

    args = parser.parse_args()
    seed = args.seed

    if args.balance == 'balanced' and args.min_threshold is None:
        print("Error: --min-threshold is required when --balance balanced is used")
        return

    project = load_dataset(args.manifest, args.image_root)
    if project.name != args.project:
        parser.error(f"Manifest project is {project.name!r}, not {args.project!r}")

    images = project.images
    # ensure deterministic ordering independent of DB default ordering
    images.sort(key=lambda x: getattr(x, 'pk', None))
    total_images = len(images)
    print(f"Found {total_images} images for project '{project.name}'")

    # Determine counts
    # Both modes derive --train-ratio/--val-ratio against the actual dataset size.
    # In proportional mode these become the global gold/val allocation *target*.
    # In balanced mode, per-category train/val counts are instead computed
    # independently per category in split_balanced(); gold_count/val_count below
    # are retained only as rough dataset-level estimates for the audit log, not
    # as an allocation target.
    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1.0:
        print("Error: --train-ratio and --val-ratio must each be > 0 and sum to < 1.0")
        return
    gold_count = int(round(total_images * args.train_ratio))
    val_count = int(round(total_images * args.val_ratio))

    # Stratified allocation by true_century
    groups = {}
    for img in images:
        meta = img.metadata or {}
        cent = meta.get("true_century") or "__unknown__"
        groups.setdefault(cent, []).append(img)

    rng = random.Random(seed)

    if args.balance == 'balanced':
        gold_set, val_set, test_set, per_class_decisions = split_balanced(
            groups, args.train_ratio, args.val_ratio, args.min_threshold, rng)
        gold_alloc = {cent: d['train_count'] for cent, d in per_class_decisions.items()}
    else:
        gold_set, val_set, test_set, gold_alloc = split_proportional(
            images, groups, gold_count, val_count, rng)
        per_class_decisions = None

    # Assign splits and canonical gold labels in the standalone manifest.
    updated = 0
    # map label names case-insensitively to avoid simple mismatches
    label_map = {lbl.name.strip().lower(): lbl for lbl in project.labels}

    # Prepare audit info and log path
    safe_project = ''.join(c if c.isalnum() else '_' for c in project.name)
    logs_dir = os.path.join(PROJECT_ROOT, 'logs-results')
    os.makedirs(logs_dir, exist_ok=True)
    timestamp = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
    log_path = os.path.join(logs_dir, f"splits_{safe_project}_{timestamp}.json")

    audit = {
        'timestamp_utc': timestamp,
        'project': project.name,
        'seed': seed,
        'total_images': total_images,
        'gold_count_requested': gold_count,
        'val_count_requested': val_count,
        'groups_counts': {k: len(v) for k, v in groups.items()},
        'gold_allocation': gold_alloc,
        'balance_mode': args.balance,
        'train_ratio_requested': args.train_ratio,
        'val_ratio_requested': args.val_ratio,
    }

    for img in images:
        meta = img.metadata or {}
        if img in gold_set:
            new = "train"
        elif img in val_set:
            new = "val"
        else:
            new = "test"

        true_cent = meta.get("true_century")
        label_obj = label_map.get(str(true_cent).strip().lower()) if true_cent else None
        is_gold = new == "train" and label_obj is not None
        gold_label = label_obj.name if is_gold else None
        if (meta.get("split") != new or img.is_gold != is_gold or img.gold_label != gold_label):
            meta["split"] = new
            img.metadata = meta
            img.is_gold = is_gold
            img.gold_label = gold_label
            updated += 1

    save_dataset(project)

    # finalize audit with actual assigned ids and counts
    audit.update({
        'train_count': len(gold_set),
        'val_count': len(val_set),
        'test_count': len(test_set),
        'train_ids': [int(getattr(i, 'pk')) for i in gold_set],
        'val_ids': [int(getattr(i, 'pk')) for i in val_set],
        'test_ids': [int(getattr(i, 'pk')) for i in test_set],
        'updated_metadata_count': updated,
    })

    if per_class_decisions is not None:
        audit['per_class_decisions'] = per_class_decisions
        audit['min_threshold'] = int(args.min_threshold)

    # compute per-group assigned counts for human-readable summary and audit
    per_group_assigned = {}
    for k in groups.keys():
        per_group_assigned[k] = {
            'train': sum(1 for i in gold_set if getattr(i, 'metadata', {}) and (getattr(i, 'metadata') or {}).get('true_century') == k),
            'val': sum(1 for i in val_set if getattr(i, 'metadata', {}) and (getattr(i, 'metadata') or {}).get('true_century') == k),
            'test': sum(1 for i in test_set if getattr(i, 'metadata', {}) and (getattr(i, 'metadata') or {}).get('true_century') == k),
        }

    audit['per_group_assigned'] = per_group_assigned

    # print a readable per-century summary
    print("Per-century assignment summary:")
    for k, v in sorted(per_group_assigned.items(), key=lambda x: x[0]):
        print(f"  {k}: train={v['train']}, val={v['val']}, test={v['test']}")

    try:
        # write detailed JSON audit
        with open(log_path, 'w') as fh:
            json.dump(audit, fh, indent=2)

        # write a concise human-readable CSV summary
        csv_path = os.path.join(logs_dir, f"splits_{safe_project}_{timestamp}.csv")
        csv_fields = [
            'timestamp_utc', 'project', 'seed', 'total_images',
            'gold_count_requested', 'val_count_requested',
            'train_count', 'val_count', 'test_count', 'updated_metadata_count', 'per_group_summary'
        ]
        # prepare a compact per-group summary string: "century:train=X,val=Y,test=Z;..."
        per_group_summary = ';'.join(
            f"{k}:train={v['train']},val={v['val']},test={v['test']}" for k, v in sorted(per_group_assigned.items(), key=lambda x: x[0])
        )
        with open(csv_path, 'w', newline='') as cf:
            writer = csv.DictWriter(cf, fieldnames=csv_fields)
            writer.writeheader()
            row = {k: audit.get(k, '') for k in csv_fields}
            row['per_group_summary'] = per_group_summary
            writer.writerow(row)

        print(f"Random seed: {seed}. Updated manifest: {project.manifest_path}")
        print(f"Audit log written to {log_path} and summary CSV {csv_path}")
    except Exception as e:
        print(f"Warning: failed to write audit log to {log_path} or CSV: {e}")

    print(f"Assigned splits: train(gold)={len(gold_set)}, val={len(val_set)}, test={len(test_set)}; updated metadata on {updated} images.")

if __name__ == "__main__":
    main()
