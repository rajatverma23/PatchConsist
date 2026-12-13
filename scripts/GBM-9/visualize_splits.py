#!/usr/bin/env python3
"""
Visualize train/val/test split counts per century for a project.

Writes a CSV summary to `logs-results/` and saves a grouped bar chart PNG.

Usage:
  python scripts/GBM-9/visualize_splits.py --project "Manuscript Dating Project" --output plots/splits.png --show

"""
import os
import argparse
import json
from datetime import datetime
import csv
import re

from dataset import PROJECT_ROOT, load_dataset


def parse_args():
    p = argparse.ArgumentParser(description="Visualize split counts per century for a project.")
    p.add_argument("--project", type=str, default="Manuscript Dating Project")
    p.add_argument("--output", type=str, default=None, help="Path to save plot PNG (default under logs-results)")
    p.add_argument("--csv", type=str, default=None, help="Path to save summary CSV (default under logs-results)")
    p.add_argument("--show", action="store_true", help="If set, show the plot interactively (requires GUI)")
    return p.parse_args()


def _extract_sort_key(century_label):
    # Try to extract a leading integer (e.g., '13th Century' -> 13) for numeric sort
    m = re.search(r"(\d+)", str(century_label))
    if m:
        return int(m.group(1))
    return century_label


def main():
    args = parse_args()

    project = load_dataset()
    if project.name != args.project:
        print(f"Project '{args.project}' not found")
        return

    images = project.images
    if not images:
        print(f"No images found for project '{project.name}'")
        return

    counts = {}
    splits = set()
    for img in images:
        meta = img.metadata or {}
        cent = meta.get("true_century") or "__unknown__"
        split = meta.get("split") or "unspecified"
        splits.add(split)
        counts.setdefault(cent, {})
        counts[cent][split] = counts[cent].get(split, 0) + 1

    splits = sorted(list(splits))
    centuries = sorted(counts.keys(), key=_extract_sort_key)

    # Prepare CSV summary
    safe_project = ''.join(c if c.isalnum() else '_' for c in project.name)
    logs_dir = os.path.join(PROJECT_ROOT, 'logs-results')
    os.makedirs(logs_dir, exist_ok=True)
    timestamp = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')

    csv_path = args.csv or os.path.join(logs_dir, f"split_summary_{safe_project}_{timestamp}.csv")
    with open(csv_path, 'w', newline='') as cf:
        fieldnames = ['century'] + splits
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for c in centuries:
            row = {'century': c}
            for s in splits:
                row[s] = counts.get(c, {}).get(s, 0)
            writer.writerow(row)

    print(f"Wrote CSV summary to {csv_path}")

    # Try to import matplotlib and render grouped bar chart
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        print("matplotlib or numpy not available; cannot draw plot. Install them with 'pip install matplotlib numpy'")
        return

    # Build data matrix
    data = []
    for s in splits:
        data.append([counts.get(c, {}).get(s, 0) for c in centuries])

    x = np.arange(len(centuries))
    width = 0.8 / max(1, len(splits))

    fig, ax = plt.subplots(figsize=(max(8, len(centuries) * 0.6), 6))
    for i, s in enumerate(splits):
        ax.bar(x + i * width, data[i], width, label=s)

    ax.set_xlabel('Century')
    ax.set_ylabel('Count')
    ax.set_title(f"Split counts per century — {project.name}")
    ax.set_xticks(x + width * (len(splits) - 1) / 2)
    ax.set_xticklabels(centuries, rotation=45, ha='right')
    ax.legend()
    fig.tight_layout()

    out_path = args.output or os.path.join(logs_dir, f"splits_{safe_project}_{timestamp}.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path)
    print(f"Saved plot to {out_path}")

    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
