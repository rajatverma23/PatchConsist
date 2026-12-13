import os
import sys
import csv
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import PROJECT_ROOT, load_dataset

def _latest_skyline_linear_dino_run():
    """Return the most recent skyline_linear_dino_* run directory, or None."""
    runs_dir = os.path.join(PROJECT_ROOT, "runs")
    if not os.path.isdir(runs_dir):
        return None
    candidates = sorted(
        [d for d in os.listdir(runs_dir) if d.startswith("skyline_linear_dino")],
        reverse=True
    )
    return os.path.join(runs_dir, candidates[0]) if candidates else None

# Constants — resolve checkpoint path dynamically from the latest skyline_linear_dino run
_SKYLINE_RUN = _latest_skyline_linear_dino_run() or os.path.join(PROJECT_ROOT, "runs/skyline_linear_dino_20260530_101708")
CACHE_PATH = os.path.join(PROJECT_ROOT, "data/gold_patch_embeddings.pkl")

def extract_and_cache_embeddings(gold_annos, device):
    """Extract CLS and patch tokens for the given annotations and cache them."""
    if os.path.exists(CACHE_PATH):
        print(f"Loading cached embeddings from {CACHE_PATH}...")
        with open(CACHE_PATH, "rb") as f:
            cache = pickle.load(f)
    else:
        cache = {}

    # Identify which images need extraction
    needed_annos = [anno for anno in gold_annos if anno.image.image.path not in cache]
    
    if needed_annos:
        print(f"Extracting DINOv2 features for {len(needed_annos)} images on {device}...")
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
            for i in range(0, len(needed_annos), batch_size):
                batch = needed_annos[i:i+batch_size]
                batch_tensors = []
                valid_paths = []
                for anno in batch:
                    p = anno.image.image.path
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
                        cache[path] = {
                            'cls_token': cls_tok,
                            'patch_tokens': pat_tok
                        }
        
        with open(CACHE_PATH, "wb") as f:
            pickle.dump(cache, f)
        print(f"Embeddings saved to cache.")
        
        # Free GPU memory
        del dino
        torch.cuda.empty_cache()

    return cache

def compute_omega(p_global, p_patches, s, T=10, eps=1e-8, seed=42):
    """Compute Omega_s for an image."""
    # Ensure reproducible patch sampling for validation consistency
    np.random.seed(seed)
    omegas = []
    for _ in range(T):
        indices = np.random.choice(256, size=s, replace=False)
        sampled = p_patches[indices]  # (s, 9)
        
        # KL divergence: sum over classes, mean over patches
        kl = (p_global * (torch.log(p_global + eps) - torch.log(sampled + eps))).sum(dim=-1) # (s,)
        omegas.append(kl.mean().item())
    return np.mean(omegas)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Validate patch-global Omega scores on GBM-9 gold train split.")
    parser.add_argument("--skyline_run", type=str, default=_SKYLINE_RUN)
    parser.add_argument("--checkpoint_name", type=str, default="checkpoint_best.pt")
    args = parser.parse_args()
    checkpoint_path = os.path.join(args.skyline_run, args.checkpoint_name)

    # Store outputs directly inside the skyline run directory
    ARTIFACTS_DIR = os.path.abspath(args.skyline_run)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Fetch Project and gold annotations at minute 58
    project_name = "Manuscript Dating Project"
    project = load_dataset()
    if project.name != project_name:
        raise ValueError(f"Expected project {project_name!r}, found {project.name!r}")

    gold_annos = project.gold_annotations(split="train")
    print(f"Loaded {len(gold_annos)} gold annotations from the train split.")
        
    labels = project.labels
    class_to_idx = {lbl.name: idx for idx, lbl in enumerate(labels)}
    print("Classes:", class_to_idx)
    
    # 3. Extract CLS & patch token embeddings
    embeddings_cache = extract_and_cache_embeddings(gold_annos, device)
    
    # 4. Load linear classification head
    n_classes = len(labels)
    head = nn.Linear(768, n_classes)
    head.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    print(f"Loaded checkpoint from {checkpoint_path}")
    head.to(device)
    head.eval()
    
    # 5. Evaluate predictions and compute Omega scores
    results = []
    
    for anno in gold_annos:
        img_path = anno.image.image.path
        if img_path not in embeddings_cache:
            continue
        
        emb = embeddings_cache[img_path]
        cls_token = torch.tensor(emb['cls_token'], dtype=torch.float32).to(device)
        patch_tokens = torch.tensor(emb['patch_tokens'], dtype=torch.float32).to(device)
        
        # Get predictions
        with torch.no_grad():
            p_global = F.softmax(head(cls_token), dim=-1)        # (9,)
            p_patches = F.softmax(head(patch_tokens), dim=-1)    # (256, 9)
            
        true_label_name = anno.label.name
        true_label_idx = class_to_idx[true_label_name]
        
        # Correctness label
        correct = (p_global.argmax().item() == true_label_idx)
        
        # Compute Omega for multiple s values
        omega_scores = {}
        for s in [8, 16, 32, 64, 128, 256]:
            omega_scores[s] = compute_omega(p_global, p_patches, s, T=10, seed=42)
            
        results.append({
            'image_path': img_path,
            'true_label': true_label_name,
            'correct': correct,
            'omega_scores': omega_scores
        })

    print(f"Computed Omega scores for {len(results)} images.")
    
    # 6. Analyze and plot results
    s_values = [8, 16, 32, 64, 128, 256]
    metrics_summary = {}
    
    # Setup styling for professional looking plots
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'figure.titlesize': 14,
        'grid.color': '#e2e8f0',
        'grid.linewidth': 0.8
    })
    
    # Plot 1: Overlapping histograms / KDE curves for each s
    for s in s_values:
        correct_omegas = [r['omega_scores'][s] for r in results if r['correct']]
        incorrect_omegas = [r['omega_scores'][s] for r in results if not r['correct']]
        
        mean_correct = np.mean(correct_omegas) if correct_omegas else 0
        mean_incorrect = np.mean(incorrect_omegas) if incorrect_omegas else 0
        separation = mean_incorrect - mean_correct
        
        # Compute AUROC for this s
        y_true = [1 if not r['correct'] else 0 for r in results] # 1 if misclassified (error)
        scores = [r['omega_scores'][s] for r in results]
        auroc = roc_auc_score(y_true, scores)
        
        metrics_summary[s] = {
            'auroc': auroc,
            'mean_correct': mean_correct,
            'mean_incorrect': mean_incorrect,
            'separation': separation
        }
        
        # Draw distribution plot using matplotlib + scipy gaussian_kde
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
            
        plt.title(f"Patch-Global Consistency $\\Omega_{{{s}}}$ Distribution (s={s})")
        plt.xlabel(f"Consistency Score $\\Omega_{{{s}}}$")
        plt.ylabel("Density")
        plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
        plt.tight_layout()
        
        plot_path = os.path.join(ARTIFACTS_DIR, f"omega_distribution_s{s}.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Saved distribution plot for s={s} to {plot_path}")
        
    # Plot 2: AUROC vs s curve
    aurocs = [metrics_summary[s]['auroc'] for s in s_values]
    plt.figure(figsize=(7, 5))
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.plot(s_values, aurocs, marker='o', color='#3b82f6', linewidth=2.5, markersize=8, label="AUROC score")
    plt.xscale('log', base=2)
    plt.xticks(s_values, [str(s) for s in s_values])
    plt.xlabel("Number of sampled patches (s)")
    plt.ylabel("AUROC Score (Predicting Errors)")
    plt.title("Error Prediction Performance (AUROC vs. $s$)")
    plt.ylim(0.4, 1.0)
    plt.axhline(0.6, color='#10b981', linestyle='--', alpha=0.7, label='Success Threshold (0.60)')
    plt.axhline(0.55, color='#f43f5e', linestyle='--', alpha=0.7, label='Failure Threshold (0.55)')
    plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    plt.tight_layout()
    
    auroc_plot_path = os.path.join(ARTIFACTS_DIR, "auroc_vs_s.png")
    plt.savefig(auroc_plot_path, dpi=300)
    plt.close()
    print(f"Saved AUROC vs s curve to {auroc_plot_path}")
    
    # Plot 3: Per class Omega boxplot (s=32)
    # We will sort classes chronologically
    chronological_classes = ['2nd Century', '7th Century', '13th Century', '14th Century', '15th Century', '16th Century', '17th Century', '18th Century', '19th Century']
    
    class_omegas = {c: [] for c in chronological_classes}
    for r in results:
        lbl = r['true_label']
        if lbl in class_omegas:
            class_omegas[lbl].append(r['omega_scores'][32])
            
    # Prepare data for plotting
    plot_data = []
    plot_labels = []
    for c in chronological_classes:
        if class_omegas[c]:
            plot_data.append(class_omegas[c])
            plot_labels.append(f"{c}\n(N={len(class_omegas[c])})")
            
    plt.figure(figsize=(10, 6))
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    
    box = plt.boxplot(plot_data, patch_artist=True, labels=plot_labels, widths=0.6)
    
    # Elegant color palette for century progression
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
    plt.title("Distribution of Consistency Score $\\Omega_{32}$ across Century Classes")
    plt.tight_layout()
    
    boxplot_path = os.path.join(ARTIFACTS_DIR, "per_class_omega_boxplot.png")
    plt.savefig(boxplot_path, dpi=300)
    plt.close()
    print(f"Saved per-class boxplot to {boxplot_path}")
    
    # Compute other required metrics
    # Fraction of images with Omega_32 <= median and correctly classified
    omega_32s = [r['omega_scores'][32] for r in results]
    median_omega_32 = np.median(omega_32s)
    
    below_median_correct = 0
    total_images = len(results)
    for r in results:
        if r['omega_scores'][32] <= median_omega_32 and r['correct']:
            below_median_correct += 1
            
    fraction_below_median_correct = below_median_correct / total_images
    
    # Per-class breakdown of mean Omega_32
    per_class_breakdown = {}
    for c in chronological_classes:
        if class_omegas[c]:
            per_class_breakdown[c] = {
                'mean_omega': np.mean(class_omegas[c]),
                'count': len(class_omegas[c])
            }
            
    # Print Table and Results
    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80)
    print(f"| s   | AUROC  | Mean \u03a9 Correct | Mean \u03a9 Incorrect | Separation |")
    print(f"|-----|--------|----------------|------------------|------------|")
    for s in s_values:
        m = metrics_summary[s]
        print(f"| {s:3d} | {m['auroc']:.4f} | {m['mean_correct']:.6f}       | {m['mean_incorrect']:.6f}         | {m['separation']:.6f}   |")

    auroc_table_path = os.path.join(args.skyline_run, "auroc_table.csv")
    with open(auroc_table_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["s", "AUROC", "Omega_Correct", "Omega_Incorrect", "Separation"])
        for s in s_values:
            m = metrics_summary[s]
            writer.writerow([s, f"{m['auroc']:.4f}", f"{m['mean_correct']:.3f}", f"{m['mean_incorrect']:.3f}", f"{m['separation']:.3f}"])
    print(f"Saved AUROC table to {auroc_table_path}")

    print("\nFraction of images with \u03a9_32 <= median \u03a9_32 AND are correctly classified:")
    print(f"  {fraction_below_median_correct:.4f} ({below_median_correct}/{total_images})")
    
    print("\nPer-class breakdown of mean \u03a9_32:")
    for c in chronological_classes:
        if c in per_class_breakdown:
            print(f"  {c:15s} (N={per_class_breakdown[c]['count']:3d}): mean \u03a9 = {per_class_breakdown[c]['mean_omega']:.6f}")
            
    # Determine Success/Failure
    success = False
    for s in s_values:
        if metrics_summary[s]['auroc'] > 0.60 and metrics_summary[s]['separation'] > 0:
            success = True
            break
            
    # Output expected conclusion
    print("\nConclusion:")
    if success:
        print("Separation observed \u2014 proceed")
    else:
        print("No separation \u2014 patch head needs retraining")
    print("="*80)

if __name__ == "__main__":
    main()
