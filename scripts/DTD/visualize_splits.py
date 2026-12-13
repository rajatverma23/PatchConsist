import os
import sys
import argparse
import csv
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DTD_ROOT = os.path.join(PROJECT_ROOT, "data/DTD")
DTD_IMAGES_DIR = os.path.join(DTD_ROOT, "images")
DTD_LABELS_DIR = os.path.join(DTD_ROOT, "labels")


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


def parse_args():
    p = argparse.ArgumentParser(description="Visualize DTD split counts per class.")
    p.add_argument("--split", type=int, default=1, choices=range(1, 11),
                   help="Official DTD split index (1-10).")
    p.add_argument("--output", type=str, default=None,
                   help="Path to save the plot PNG.")
    p.add_argument("--show", action="store_true",
                   help="Show the plot interactively.")
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.isdir(DTD_IMAGES_DIR):
        print(f"Error: DTD images directory not found at {DTD_IMAGES_DIR}")
        sys.exit(1)

    class_names = get_class_names()
    partitions = ["train", "val", "test"]

    counts = {cls: {} for cls in class_names}
    for partition in partitions:
        _, label_names = load_dtd_split(args.split, partition)
        for lbl in label_names:
            counts[lbl][partition] = counts[lbl].get(partition, 0) + 1

    logs_dir = os.path.join(PROJECT_ROOT, "logs-results")
    os.makedirs(logs_dir, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

    csv_path = os.path.join(logs_dir, f"dtd_split_summary_split{args.split}_{timestamp}.csv")
    with open(csv_path, "w", newline="") as cf:
        fieldnames = ["class"] + partitions
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for cls in class_names:
            row = {"class": cls}
            for p in partitions:
                row[p] = counts[cls].get(p, 0)
            writer.writerow(row)
    print(f"Wrote CSV summary to {csv_path}")

    print(f"\n=== DTD Split {args.split} Summary ===")
    header = f"{'Class':<25} " + " ".join(f"{p:>6}" for p in partitions)
    print(header)
    print("-" * len(header))
    for cls in class_names:
        row_str = f"{cls:<25} " + " ".join(f"{counts[cls].get(p, 0):>6}" for p in partitions)
        print(row_str)
    total_row = f"{'TOTAL':<25} "
    for p in partitions:
        total_row += f"{sum(counts[cls].get(p, 0) for cls in class_names):>6} "
    print("-" * len(header))
    print(total_row)

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib or numpy not available; skipping plot.")
        return

    data = {p: [counts[cls].get(p, 0) for cls in class_names] for p in partitions}

    x = np.arange(len(class_names))
    width = 0.8 / len(partitions)

    fig, ax = plt.subplots(figsize=(max(14, len(class_names) * 0.5), 6))
    for i, p in enumerate(partitions):
        ax.bar(x + i * width, data[p], width, label=p)

    ax.set_xlabel("Texture Class")
    ax.set_ylabel("Count")
    ax.set_title(f"DTD Split {args.split} — Per-class counts (train/val/test)")
    ax.set_xticks(x + width * (len(partitions) - 1) / 2)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.legend()
    fig.tight_layout()

    out_path = args.output or os.path.join(logs_dir, f"dtd_splits_split{args.split}_{timestamp}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
