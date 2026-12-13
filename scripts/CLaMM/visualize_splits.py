import os
import sys
import csv
import json
import argparse
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CLAMM_ROOT = os.path.join(PROJECT_ROOT, "data", "CLaMM")
CLAMM_SPLITS_DIR = os.path.join(CLAMM_ROOT, "splits")

CENTURY_NAMES = {
    1: "7th-8th century",
    2: "8th-9th century",
    3: "9th-10th century",
    4: "10th-11th century",
    5: "11th-12th century",
    6: "12th-13th century",
    7: "13th century",
    8: "13th-14th century",
    9: "14th century",
    10: "14th-15th century",
    11: "15th century",
    12: "15th-16th century",
    13: "16th century",
    14: "16th-17th century",
    15: "17th century",
}


def load_split(seed, val_frac=0.50, splits_dir=CLAMM_SPLITS_DIR):
    val_pct = int(round(val_frac * 100))
    path = os.path.join(splits_dir, f"split_seed{seed}_val{val_pct}.json")
    if not os.path.exists(path):
        print(f"Error: split file not found at {path}. Run create_splits.py first.")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Visualize CLaMM split counts per class.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Val fraction used when creating the split (default: 0.50). Must match create_splits.py --val-frac.")
    parser.add_argument("--output", type=str, default=None, help="Path to save the plot PNG.")
    parser.add_argument("--show", action="store_true", help="Show the plot interactively.")
    args = parser.parse_args()

    split_data = load_split(args.seed, args.val_frac)
    stats = split_data["stats"]
    all_classes = sorted(set(range(1, 16)))

    partitions = ["train", "val", "test3", "test4"]
    counts = {dt: {} for dt in all_classes}
    for p in partitions:
        key = f"{p}_per_class"
        for dt in all_classes:
            counts[dt][p] = stats.get(key, {}).get(str(dt), 0)

    logs_dir = os.path.join(PROJECT_ROOT, "logs-results")
    os.makedirs(logs_dir, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    csv_path = os.path.join(logs_dir, f"clamm_split_vis_seed{args.seed}_{timestamp}.csv")
    with open(csv_path, "w", newline="") as cf:
        fieldnames = ["date_type", "century_name"] + partitions
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for dt in all_classes:
            row = {
                "date_type": dt,
                "century_name": CENTURY_NAMES.get(dt, f"DATE_{dt}"),
            }
            for p in partitions:
                row[p] = counts[dt].get(p, 0)
            writer.writerow(row)
    print(f"Wrote CSV summary to {csv_path}")

    print(f"\n=== CLaMM Split seed={args.seed} ===")
    header = f"  {'ID':<4} {'Century':<25} " + " ".join(f"{p:>7}" for p in partitions)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for dt in all_classes:
        name = CENTURY_NAMES.get(dt, f"DATE_{dt}")
        row_str = f"  {dt:<4} {name:<25} " + " ".join(f"{counts[dt].get(p, 0):>7}" for p in partitions)
        print(row_str)
    print("  " + "-" * (len(header) - 2))
    total_str = f"  {'TOTAL':<34} " + " ".join(f"{sum(counts[dt].get(p, 0) for dt in all_classes):>7}" for p in partitions)
    print(total_str)

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib or numpy not available; skipping plot.")
        return

    x = np.arange(len(all_classes))
    width = 0.8 / len(partitions)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(max(16, len(all_classes) * 0.8), 6))
    for i, p in enumerate(partitions):
        vals = [counts[dt].get(p, 0) for dt in all_classes]
        bars = ax.bar(x + i * width, vals, width, label=p, color=colors[i], alpha=0.85)

    tick_labels = [f"DATE_{dt}\n{CENTURY_NAMES.get(dt, '')}" for dt in all_classes]
    ax.set_xlabel("Date Class")
    ax.set_ylabel("Count")
    ax.set_title(f"CLaMM Split seed={args.seed} — Per-class counts")
    ax.set_xticks(x + width * (len(partitions) - 1) / 2)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)
    ax.legend()
    fig.tight_layout()

    out_path = args.output or os.path.join(logs_dir, f"clamm_splits_seed{args.seed}_{timestamp}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
