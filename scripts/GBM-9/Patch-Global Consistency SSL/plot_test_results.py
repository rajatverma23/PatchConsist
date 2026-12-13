import os
import sys
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import PROJECT_ROOT, load_dataset

def _latest_skyline_linear_dino_run():
    runs_dir = os.path.join(PROJECT_ROOT, "runs")
    if not os.path.isdir(runs_dir):
        return None
    candidates = sorted(
        [d for d in os.listdir(runs_dir) if d.startswith("skyline_linear_dino")],
        reverse=True
    )
    return os.path.join(runs_dir, candidates[0]) if candidates else None

_SKYLINE_RUN = _latest_skyline_linear_dino_run() or os.path.join(PROJECT_ROOT, "runs/skyline_linear_dino_20260530_101708")

# Constants
CACHE_PATH_TEST = os.path.join(PROJECT_ROOT, "data/test_patch_embeddings.pkl")
CHECKPOINT_PATCH = os.path.join(_SKYLINE_RUN, "checkpoint_patch.pt")
CHECKPOINT_CLS = os.path.join(_SKYLINE_RUN, "checkpoint_cls.pt")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "results/plots")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def compute_omega(p_global, p_patches, s, T=10, eps=1e-8, seed=42):
    np.random.seed(seed)
    omegas = []
    for _ in range(T):
        indices = np.random.choice(256, size=s, replace=False)
        sampled = p_patches[indices]
        kl = (p_global * (torch.log(p_global + eps) - torch.log(sampled + eps))).sum(dim=-1)
        omegas.append(kl.mean().item())
    return np.mean(omegas)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    project_name = "Manuscript Dating Project"
    project = load_dataset()
    if project.name != project_name:
        raise ValueError(f"Expected project {project_name!r}, found {project.name!r}")

    all_imgs = project.images
    test_imgs = [img for img in all_imgs if img.metadata and img.metadata.get("split") == "test"]
    
    labels = project.labels
    class_to_idx = {lbl.name: idx for idx, lbl in enumerate(labels)}
    n_classes = len(labels)
    
    with open(CACHE_PATH_TEST, "rb") as f:
        test_cache = pickle.load(f)
        
    h_patch = nn.Linear(768, n_classes).to(device)
    h_patch.load_state_dict(torch.load(CHECKPOINT_PATCH))
    h_patch.eval()
    
    h_cls = nn.Linear(768, n_classes).to(device)
    h_cls.load_state_dict(torch.load(CHECKPOINT_CLS))
    h_cls.eval()
    
    results = []
    s_values = [8, 16, 32, 64, 128, 256]
    
    for img in test_imgs:
        path = img.image.path
        if path not in test_cache:
            continue
            
        emb = test_cache[path]
        cls_tok = torch.tensor(emb['cls_token'], dtype=torch.float32).to(device)
        pat_toks = torch.tensor(emb['patch_tokens'], dtype=torch.float32).to(device)
        
        with torch.no_grad():
            p_global = F.softmax(h_cls(cls_tok), dim=-1)
            p_patches = F.softmax(h_patch(pat_toks), dim=-1)
            
        true_label_name = img.metadata["true_century"]
        true_label_idx = class_to_idx[true_label_name]
        correct = (p_global.argmax().item() == true_label_idx)
        
        omega_scores = {}
        for s in s_values:
            omega_scores[s] = compute_omega(p_global, p_patches, s, T=10, seed=42)
            
        results.append({
            'true_label': true_label_name,
            'correct': correct,
            'omega_scores': omega_scores
        })
        
    metrics_summary = {}
    
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'figure.titlesize': 14,
        'grid.color': '#e2e8f0',
        'grid.linewidth': 0.8
    })
    
    # 1. Plot KDE curves
    for s in s_values:
        correct_omegas = [r['omega_scores'][s] for r in results if r['correct']]
        incorrect_omegas = [r['omega_scores'][s] for r in results if not r['correct']]
        
        mean_correct = np.mean(correct_omegas)
        mean_incorrect = np.mean(incorrect_omegas)
        separation = mean_incorrect - mean_correct
        
        y_true = [1 if not r['correct'] else 0 for r in results]
        scores = [r['omega_scores'][s] for r in results]
        auroc = roc_auc_score(y_true, scores) if len(set(y_true)) > 1 else float('nan')
        
        metrics_summary[s] = {
            'auroc': auroc,
            'mean_correct': mean_correct,
            'mean_incorrect': mean_incorrect,
            'separation': separation
        }
        
        plt.figure(figsize=(7, 5))
        plt.grid(True, linestyle='--', alpha=0.5)

        # Correctly classified (green)
        if len(correct_omegas) > 1:
            kde_corr = gaussian_kde(correct_omegas)
            x_corr = np.linspace(min(correct_omegas) - 0.2, max(correct_omegas) + 0.2, 200)
            y_corr = kde_corr(x_corr)
            plt.plot(x_corr, y_corr, color="#10b981", label=f"Correct (Mean={mean_correct:.4f})", linewidth=2.5)
            plt.fill_between(x_corr, y_corr, color="#10b981", alpha=0.3)
        else:
            plt.hist(correct_omegas, bins=10, color="#10b981", alpha=0.4, label=f"Correct (Mean={mean_correct:.4f})")

        # Misclassified (red)
        if len(incorrect_omegas) > 1:
            kde_inc = gaussian_kde(incorrect_omegas)
            x_inc = np.linspace(min(incorrect_omegas) - 0.2, max(incorrect_omegas) + 0.2, 200)
            y_inc = kde_inc(x_inc)
            plt.plot(x_inc, y_inc, color="#f43f5e", label=f"Misclassified (Mean={mean_incorrect:.4f})", linewidth=2.5)
            plt.fill_between(x_inc, y_inc, color="#f43f5e", alpha=0.3)
        else:
            plt.hist(incorrect_omegas, bins=10, color="#f43f5e", alpha=0.4, label=f"Misclassified (Mean={mean_incorrect:.4f})")
        
        plt.title(f"Test Split Consistency $\\Omega_{{{s}}}$ Distribution (s={s})")
        plt.xlabel(f"Consistency Score $\\Omega_{{{s}}}$")
        plt.ylabel("Density")
        plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
        plt.tight_layout()
        
        plot_path = os.path.join(ARTIFACTS_DIR, f"omega_distribution_test_s{s}.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Saved test split plot for s={s} to {plot_path}")
        
    # 2. AUROC vs s curve
    aurocs = [metrics_summary[s]['auroc'] for s in s_values]
    plt.figure(figsize=(7, 5))
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.plot(s_values, aurocs, marker='o', color='#3b82f6', linewidth=2.5, markersize=8, label="AUROC score")
    plt.xscale('log', base=2)
    plt.xticks(s_values, [str(s) for s in s_values])
    plt.xlabel("Number of sampled patches (s)")
    plt.ylabel("AUROC Score (Predicting Errors)")
    plt.title("Test Split Error Prediction (AUROC vs. $s$)")
    plt.ylim(0.4, 1.0)
    plt.axhline(0.6, color='#10b981', linestyle='--', alpha=0.7, label='Success Threshold (0.60)')
    plt.axhline(0.55, color='#f43f5e', linestyle='--', alpha=0.7, label='Failure Threshold (0.55)')
    plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    plt.tight_layout()
    
    auroc_plot_path = os.path.join(ARTIFACTS_DIR, "auroc_vs_s_test.png")
    plt.savefig(auroc_plot_path, dpi=300)
    plt.close()
    print(f"Saved test split AUROC vs s curve to {auroc_plot_path}")
    
    # 3. Boxplot
    chronological_classes = ['2nd Century', '7th Century', '13th Century', '14th Century', '15th Century', '16th Century', '17th Century', '18th Century', '19th Century']
    class_omegas = {c: [] for c in chronological_classes}
    for r in results:
        lbl = r['true_label']
        if lbl in class_omegas:
            class_omegas[lbl].append(r['omega_scores'][32])
            
    plot_data = []
    plot_labels = []
    for c in chronological_classes:
        if class_omegas[c]:
            plot_data.append(class_omegas[c])
            plot_labels.append(f"{c}\n(N={len(class_omegas[c])})")
            
    plt.figure(figsize=(10, 6))
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    box = plt.boxplot(plot_data, patch_artist=True, tick_labels=plot_labels, widths=0.6)
    
    box_colors = ['#d1faf0', '#cffafe', '#dbeafe', '#e0f2fe', '#e0e7ff', '#f3e8ff', '#fae8ff', '#fce7f3', '#ffe4e6']
    for patch, color in zip(box['boxes'], box_colors[:len(plot_data)]):
        patch.set_facecolor(color)
        patch.set_edgecolor('#475569')
        patch.set_linewidth(1.2)
    for median in box['medians']:
        median.set_color('#1e293b')
        median.set_linewidth(1.8)
    for whisker in box['whiskers']:
        whisker.set_color('#64748b')
        whisker.set_linewidth(1.2)
    for cap in box['caps']:
        cap.set_color('#64748b')
        cap.set_linewidth(1.2)
        
    plt.xticks(rotation=30, ha='right')
    plt.xlabel("Century Classes")
    plt.ylabel("Consistency Score $\\Omega_{32}$")
    plt.title("Distribution of Consistency Score $\\Omega_{32}$ across Century Classes (Test Split)")
    plt.tight_layout()
    
    boxplot_path = os.path.join(ARTIFACTS_DIR, "per_class_omega_boxplot_test.png")
    plt.savefig(boxplot_path, dpi=300)
    plt.close()
    print(f"Saved test split boxplot to {boxplot_path}")

if __name__ == "__main__":
    main()
