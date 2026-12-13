"""
Reusable calibration analysis: ECE/MCE binning + reliability-diagram plotting.

`compute_calibration_metrics` and `plot_single_diagram` are ported verbatim from
DTD's `reliability-diagrams/calibration_utils.py` (itself ported from
`generate_reliability_diagrams.py`, non-functional here -- depends on a
nonexistent `experiments/` package and hardcodes paths from a different
machine/collaborator) -- these two functions are pure numpy/matplotlib with no
such dependency and are safe to reuse directly.

`collect_predictions` and `evaluate_calibration` are adapted for GBM-9: unlike
DTD's `items=[(path, label_name), ...]` tuple iteration, GBM-9's dataset access
iterates standalone GBM-9 image records (`img.image.path` for the file path,
`img.metadata["true_century"]` for the label), matching the style used
throughout `train_patchconsist.py` (`evaluate_model`, `evaluate_per_class`,
`evaluate_ensembled`).
"""
import numpy as np
import torch
import torch.nn.functional as F


def compute_calibration_metrics(confidences, predictions, targets, num_bins=10):
    """
    Computes bin-wise accuracy, confidence, sample proportions, ECE and MCE.
    """
    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    accuracies = (predictions == targets)

    ece = 0.0
    mce = 0.0
    bin_accs, bin_confs, bin_sizes = [], [], []

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if np.sum(in_bin) > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])

            error = np.abs(avg_confidence_in_bin - accuracy_in_bin)
            ece += error * prop_in_bin
            mce = max(mce, error)

            bin_accs.append(accuracy_in_bin)
            bin_confs.append(avg_confidence_in_bin)
            bin_sizes.append(prop_in_bin)
        else:
            bin_accs.append(0.0)
            bin_confs.append((bin_lower + bin_upper) / 2)
            bin_sizes.append(0.0)

    return {
        "ece": float(ece * 100),
        "mce": float(mce * 100),
        "bin_accs": np.array(bin_accs),
        "bin_confs": np.array(bin_confs),
        "bin_sizes": np.array(bin_sizes),
        "bin_edges": bin_boundaries
    }


def plot_single_diagram(ax_main, ax_hist, metrics, title, bar_color="#2563eb", show_ylabel=True):
    bin_edges = metrics["bin_edges"]
    bin_accs = metrics["bin_accs"]
    bin_confs = metrics["bin_confs"]
    bin_sizes = metrics["bin_sizes"]
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    width = (bin_edges[1] - bin_edges[0]) * 0.88

    # 1. Main Reliability Diagram
    ax_main.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.5, label="Perfect Calibration")

    # Outputs actual accuracy
    ax_main.bar(centers, bin_accs, width=width, edgecolor="#1e293b", color=bar_color, alpha=0.85, label="Observed Accuracy")

    # Outputs calibration gap (Overconfidence / Underconfidence)
    gap = bin_confs - bin_accs
    for c, acc, g in zip(centers, bin_accs, gap):
        if g > 0.001:  # Overconfidence gap
            ax_main.bar(c, g, bottom=acc, width=width, color="#ef4444", alpha=0.40, hatch="//", edgecolor="#dc2626")
        elif g < -0.001:  # Underconfidence gap
            ax_main.bar(c, -g, bottom=acc + g, width=width, color="#10b981", alpha=0.40, hatch="\\\\", edgecolor="#059669")

    if show_ylabel:
        ax_main.set_ylabel("Observed Accuracy", fontsize=11, fontweight="600")
    ax_main.set_title(f"{title}\nECE: {metrics['ece']:.2f}% | MCE: {metrics['mce']:.2f}%", fontsize=11, fontweight="bold", pad=8)
    ax_main.set_xlim([0, 1])
    ax_main.set_ylim([0, 1.02])
    ax_main.grid(True, linestyle=":", alpha=0.6)
    ax_main.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    # 2. Confidence Distribution Histogram (Bottom Sub-panel)
    ax_hist.bar(centers, bin_sizes * 100, width=width, color="#475569", edgecolor="#1e293b", alpha=0.85)
    ax_hist.set_xlabel("Confidence", fontsize=11, fontweight="600")
    if show_ylabel:
        ax_hist.set_ylabel("% Samples", fontsize=10)
    ax_hist.set_xlim([0, 1])
    ax_hist.set_ylim([0, max(50, int(np.max(bin_sizes * 100) * 1.25))])
    ax_hist.grid(True, linestyle=":", alpha=0.6)


def collect_predictions(head, eval_db, class_to_idx, dino_cache, device, mode="cls"):
    """
    Runs `head` over eval_db (a list of standalone dataset image records) using
    cached DINOv2 features in dino_cache, collecting per-image max-softmax
    confidence, hard prediction, and true class index.

    mode:
      "cls"       -- CLS-only: p = softmax(head(cls_tok)).
      "ensembled" -- CLS+patch ensembled, same averaging as
                     evaluate_ensembled: routes patch tokens through
                     head.forward_patch when present (e.g. DualLinearHead),
                     else through head itself (plain nn.Linear / MLPHead).

    Returns
    -------
    confidences, predictions, targets : np.ndarray, shape (N,), aligned by index.
    """
    assert mode in ("cls", "ensembled")
    head.eval()
    patch_fn = getattr(head, "forward_patch", head)
    confidences, predictions, targets = [], [], []
    with torch.no_grad():
        for img in eval_db:
            path = img.image.path
            if path not in dino_cache:
                continue
            cls_tok = torch.tensor(dino_cache[path]["cls_token"], dtype=torch.float32).to(device)
            p = F.softmax(head(cls_tok), dim=-1)
            if mode == "ensembled":
                patch_toks = torch.tensor(dino_cache[path]["patch_tokens"], dtype=torch.float32).to(device)
                p_patch = F.softmax(patch_fn(patch_toks), dim=-1).mean(dim=0)
                p = (p + p_patch) / 2.0
            confidences.append(p.max().item())
            predictions.append(p.argmax().item())
            targets.append(class_to_idx[img.metadata["true_century"]])
    return (np.array(confidences), np.array(predictions, dtype=np.int64), np.array(targets, dtype=np.int64))


def evaluate_calibration(head, eval_db, class_to_idx, dino_cache, device, mode="cls", num_bins=10):
    """collect_predictions(...) -> compute_calibration_metrics(...), plus
    'accuracy' (%) and 'n' merged in as a cross-check against evaluate_per_class
    / evaluate_ensembled's own accuracy numbers."""
    confidences, predictions, targets = collect_predictions(
        head, eval_db, class_to_idx, dino_cache, device, mode=mode)
    metrics = compute_calibration_metrics(confidences, predictions, targets, num_bins=num_bins)
    metrics["accuracy"] = float((predictions == targets).mean() * 100) if len(targets) else 0.0
    metrics["n"] = int(len(targets))
    return metrics
