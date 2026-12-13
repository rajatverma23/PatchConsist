#!/usr/bin/env python
"""Render a DTD confusion_matrix.txt (as written by run_validation.py /
train_patchconsist.py) into publication-quality heatmap figures.

Usage:
    python plot_confusion_matrix.py <run_dir>/confusion_matrix.txt [out_dir]

If out_dir is omitted, figures are written next to the input file.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if len(sys.argv) < 2:
    sys.exit("usage: python plot_confusion_matrix.py <confusion_matrix.txt> [out_dir]")

IN_PATH = sys.argv[1]
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else str(__import__("pathlib").Path(IN_PATH).parent)

with open(IN_PATH) as f:
    lines = [l.rstrip("\n") for l in f if l.strip()]

rows = []
class_names = []
for line in lines[1:]:  # skip the abbreviated-header line
    tokens = line.split()
    class_names.append(tokens[0])
    rows.append([int(x) for x in tokens[1:]])

cm = np.array(rows, dtype=int)
n_classes = len(class_names)
assert cm.shape == (n_classes, n_classes), cm.shape

row_sums = cm.sum(axis=1, keepdims=True)
cm_norm = cm / row_sums
acc = np.trace(cm) / cm.sum()
n = len(class_names)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.linewidth": 0.6,
})

def render(matrix, cmap, vmin, vmax, cbar_label, title, out_stem, annotate_thresh=None, fmt="{:.0f}"):
    fig, ax = plt.subplots(figsize=(13, 11.5))
    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")

    ax.set_xticks(range(n)); ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted label", fontsize=11, labelpad=8)
    ax.set_ylabel("True label", fontsize=11, labelpad=8)
    ax.set_title(title, fontsize=12, pad=10)

    # thin cell-separating gridlines instead of dense per-cell numbers
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.4)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=2)

    if annotate_thresh is not None:
        for i in range(n):
            for j in range(n):
                v = matrix[i, j]
                if v >= annotate_thresh:
                    frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0
                    color = "white" if frac > 0.55 else "black"
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=4.6, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cbar.set_label(cbar_label, fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    for ext, dpi in (("pdf", None), ("png", 600)):
        kwargs = {} if dpi is None else {"dpi": dpi}
        fig.savefig(f"{OUT_DIR}/{out_stem}.{ext}", **kwargs)
    plt.close(fig)
    print(f"Saved: {OUT_DIR}/{out_stem}.pdf")
    print(f"Saved: {OUT_DIR}/{out_stem}.png")

# ---- Row-normalized heatmap (primary paper figure): color only, no clutter ----
render(
    cm_norm, cmap="Blues", vmin=0, vmax=1,
    cbar_label="Recall (fraction of true-class row)",
    title=f"DTD PatchConsist confusion matrix — overall accuracy {acc:.1%}",
    out_stem="confusion_matrix_paper_normalized",
)

# ---- Same, but with numeric annotations on the diagonal + notable off-diagonal confusions ----
render(
    cm_norm, cmap="Blues", vmin=0, vmax=1,
    cbar_label="Recall (fraction of true-class row)",
    # title=f"DTD PatchConsist confusion matrix — overall accuracy {acc:.1%}",
    title=None,
    out_stem="confusion_matrix_paper_normalized_annotated",
    annotate_thresh=0.10, fmt="{:.2f}",
)

# ---- Raw counts heatmap ----
render(
    cm, cmap="Blues", vmin=0, vmax=cm.max(),
    cbar_label="count",
    # title=f"DTD PatchConsist confusion matrix (counts) — overall accuracy {acc:.1%}",
    title=None,
    out_stem="confusion_matrix_paper_counts",
)

# ---- Per-class accuracy summary ----
per_class_acc = np.diag(cm) / row_sums.squeeze()
summary = pd.DataFrame({
    "class": class_names,
    "support": row_sums.squeeze(),
    "correct": np.diag(cm),
    "accuracy": per_class_acc,
}).sort_values("accuracy")
summary_path = f"{OUT_DIR}/per_class_accuracy.csv"
summary.to_csv(summary_path, index=False)

print("Overall accuracy:", round(acc, 4))
print("Saved:", summary_path)
print("\nWorst 10 classes by accuracy:")
print(summary.head(10).to_string(index=False))
