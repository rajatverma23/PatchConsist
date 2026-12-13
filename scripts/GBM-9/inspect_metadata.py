"""
Inspect label/split metadata in the GBM-9 experiment manifest.

Prints:
  - Total image count and per-field coverage
  - Value distributions for true_century and split
  - Cross-tab: true_century x split

Run from repo root:
  python scripts/GBM-9/inspect_metadata.py [--project "Manuscript Dating Project"]
"""
import os
import re
import argparse
from collections import Counter, defaultdict

from dataset import load_dataset


ALL_FIELDS = [
    "true_century",
    "split",
]


def parse_args():
    p = argparse.ArgumentParser(description="Inspect the GBM-9 experiment manifest.")
    p.add_argument("--project", default="Manuscript Dating Project")
    p.add_argument("--sample", type=int, default=5, help="Number of raw metadata samples to print")
    return p.parse_args()


def value_dist(values: list, top_n: int = 20) -> list[tuple]:
    c = Counter(v for v in values if v is not None)
    return c.most_common(top_n)


def print_section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def main():
    args = parse_args()

    project = load_dataset()
    if project.name != args.project:
        print(f"Project '{args.project}' not found.")
        return

    images = project.images
    total = len(images)

    print_section(f"Project: {project.name}  |  Total images: {total}")

    # --- Field coverage ---
    print_section("Field Coverage (% of images with non-null value)")
    for field in ALL_FIELDS:
        filled = sum(1 for img in images if (img.metadata or {}).get(field) is not None)
        pct = 100 * filled / total if total else 0
        print(f"  {field:<30}  {filled:>5} / {total}  ({pct:.1f}%)")

    # --- Value distributions ---
    print_section("Value Distributions")
    for field in ALL_FIELDS:
        vals = [(img.metadata or {}).get(field) for img in images]
        dist = value_dist(vals, top_n=25)
        null_count = sum(1 for v in vals if v is None)
        print(f"\n  [{field}]  (null={null_count})")
        for val, cnt in dist:
            bar = "#" * min(40, int(40 * cnt / total))
            print(f"    {str(val):<35} {cnt:>5}  {bar}")

    # --- Cross-tab: true_century x split ---
    print_section("Cross-tab: true_century × split")
    splits_seen = sorted({(img.metadata or {}).get("split") or "unset" for img in images})
    cross: dict[str, Counter] = defaultdict(Counter)
    for img in images:
        meta = img.metadata or {}
        cent = meta.get("true_century") or "__unknown__"
        split = meta.get("split") or "unset"
        cross[cent][split] += 1

    # header
    col_w = 10
    header = f"  {'century':<30}" + "".join(f"{s:>{col_w}}" for s in splits_seen) + f"{'total':>{col_w}}"
    print(header)
    print("  " + "-" * (30 + col_w * (len(splits_seen) + 1)))
    for cent in sorted(cross.keys(), key=lambda x: (int(m.group(1)) if (m := re.search(r"(\d+)", x)) else 9999, x)):
        row = f"  {cent:<30}"
        row_total = 0
        for s in splits_seen:
            cnt = cross[cent][s]
            row_total += cnt
            row += f"{cnt:>{col_w}}"
        row += f"{row_total:>{col_w}}"
        print(row)
    # totals row
    row = f"  {'TOTAL':<30}"
    grand = 0
    for s in splits_seen:
        col_sum = sum(cross[c][s] for c in cross)
        grand += col_sum
        row += f"{col_sum:>{col_w}}"
    row += f"{grand:>{col_w}}"
    print("  " + "-" * (30 + col_w * (len(splits_seen) + 1)))
    print(row)

    # --- Raw samples ---
    if args.sample > 0:
        print_section(f"Raw metadata samples (first {args.sample})")
        for img in images[:args.sample]:
            print(f"\n  Image pk={img.pk}  manuscript_id={img.manuscript.id}")
            for k, v in (img.metadata or {}).items():
                print(f"    {k:<35}: {v}")


if __name__ == "__main__":
    main()
