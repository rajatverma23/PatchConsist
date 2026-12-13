import os
import sys
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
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
CACHE_PATH = os.path.join(PROJECT_ROOT, "data/gold_patch_embeddings.pkl")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "results/plots")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

class EmbeddingsDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def compute_omega(p_global, p_patches, s, T=10, eps=1e-8, seed=42):
    """Compute Omega_s for an image."""
    np.random.seed(seed)
    omegas = []
    for _ in range(T):
        indices = np.random.choice(256, size=s, replace=False)
        sampled = p_patches[indices]  # (s, 9)
        
        # KL divergence: sum over classes, mean over patches
        kl = (p_global * (torch.log(p_global + eps) - torch.log(sampled + eps))).sum(dim=-1) # (s,)
        omegas.append(kl.mean().item())
    return np.mean(omegas)

def train_linear_head(train_features, train_labels, n_classes, epochs, batch_size, lr, device):
    """Train a linear head with class-balanced WeightedRandomSampler."""
    dataset = EmbeddingsDataset(train_features, train_labels)
    
    # Compute class weights inversely proportional to frequency
    labels_tensor = torch.tensor(train_labels, dtype=torch.long)
    class_counts = torch.bincount(labels_tensor, minlength=n_classes)
    class_weights = 1.0 / (class_counts.float() + 1e-8)
    sample_weights = class_weights[labels_tensor]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    
    model = nn.Linear(train_features.shape[1], n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
        epoch_loss = total_loss / total
        epoch_acc = (correct / total) * 100
        if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}%")
            
    return model

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 2. Fetch Project and gold annotations
    project_name = "Manuscript Dating Project"
    project = load_dataset()
    if project.name != project_name:
        raise ValueError(f"Expected project {project_name!r}, found {project.name!r}")

    gold_annos = project.gold_annotations(split="train")
    print(f"Loaded {len(gold_annos)} gold annotations from the train split.")
    
    labels = project.labels
    class_to_idx = {lbl.name: idx for idx, lbl in enumerate(labels)}
    n_classes = len(labels)
    
    # Load cached embeddings
    if not os.path.exists(CACHE_PATH):
        print(f"Error: Embeddings cache not found at {CACHE_PATH}")
        sys.exit(1)
        
    with open(CACHE_PATH, "rb") as f:
        embeddings_cache = pickle.load(f)
        
    # Prepare training datasets
    cls_features = []
    cls_labels = []
    patch_features = []
    patch_labels = []
    
    valid_annos = []
    for anno in gold_annos:
        path = anno.image.image.path
        if path in embeddings_cache:
            emb = embeddings_cache[path]
            label_idx = class_to_idx[anno.label.name]
            
            cls_features.append(emb['cls_token'])
            cls_labels.append(label_idx)
            
            patch_features.append(emb['patch_tokens'])
            patch_labels.extend([label_idx] * 256)
            
            valid_annos.append(anno)
            
    cls_features = np.array(cls_features)
    cls_labels = np.array(cls_labels)
    patch_features = np.concatenate(patch_features, axis=0)
    patch_labels = np.array(patch_labels)
    
    print(f"CLS training shape: {cls_features.shape}, labels: {cls_labels.shape}")
    print(f"Patch training shape: {patch_features.shape}, labels: {patch_labels.shape}")
    
    # Step 1: Retrain the Balanced Patch Head
    print("\nTraining Balanced Patch Head (h_phi^patch)...")
    h_patch = train_linear_head(
        train_features=patch_features,
        train_labels=patch_labels,
        n_classes=n_classes,
        epochs=15,
        batch_size=128,
        lr=1e-3,
        device=device
    )
    
    # Step 2: Retrain the Balanced CLS Head
    print("\nTraining Balanced CLS Head (h_phi^cls)...")
    h_cls = train_linear_head(
        train_features=cls_features,
        train_labels=cls_labels,
        n_classes=n_classes,
        epochs=100,
        batch_size=32,
        lr=1e-3,
        device=device
    )
    
    # Evaluate accuracies on the gold split
    # For CLS head
    h_cls.eval()
    cls_features_t = torch.tensor(cls_features, dtype=torch.float32).to(device)
    with torch.no_grad():
        cls_logits = h_cls(cls_features_t)
        cls_preds = cls_logits.argmax(dim=-1).cpu().numpy()
    cls_gold_acc = np.mean(cls_preds == cls_labels) * 100
    
    # For Patch head (per patch accuracy)
    h_patch.eval()
    patch_features_t = torch.tensor(patch_features, dtype=torch.float32).to(device)
    
    # Run patch prediction batch-wise to prevent VRAM overflow
    patch_preds = []
    with torch.no_grad():
        for i in range(0, len(patch_features_t), 4096):
            batch = patch_features_t[i:i+4096]
            logits = h_patch(batch)
            patch_preds.extend(logits.argmax(dim=-1).cpu().numpy())
    patch_preds = np.array(patch_preds)
    patch_gold_acc = np.mean(patch_preds == patch_labels) * 100
    
    print(f"\nBalanced CLS head accuracy on gold split: {cls_gold_acc:.2f}%")
    print(f"Balanced patch head accuracy on gold split (per patch): {patch_gold_acc:.2f}%")
    
    # Step 3: Rerun validation
    results = []
    s_values = [8, 16, 32, 64, 128, 256]
    
    for idx, anno in enumerate(valid_annos):
        path = anno.image.image.path
        emb = embeddings_cache[path]
        
        cls_tok = torch.tensor(emb['cls_token'], dtype=torch.float32).to(device)
        pat_toks = torch.tensor(emb['patch_tokens'], dtype=torch.float32).to(device)
        
        with torch.no_grad():
            # Use h_cls for global (CLS) predictions
            p_global = F.softmax(h_cls(cls_tok), dim=-1)
            # Use h_patch for patch predictions
            p_patches = F.softmax(h_patch(pat_toks), dim=-1)
            
        true_label_name = anno.label.name
        true_label_idx = class_to_idx[true_label_name]
        correct = (p_global.argmax().item() == true_label_idx)
        
        omega_scores = {}
        for s in s_values:
            omega_scores[s] = compute_omega(p_global, p_patches, s, T=10, seed=42)
            
        results.append({
            'image_path': path,
            'true_label': true_label_name,
            'correct': correct,
            'omega_scores': omega_scores,
            'p_patches': p_patches.cpu()
        })
        
    metrics_summary = {}
    
    # Set plot style
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'figure.titlesize': 14,
        'grid.color': '#e2e8f0',
        'grid.linewidth': 0.8
    })
    
    # Plot 1: Overlapping KDEs for each s
    for s in s_values:
        correct_omegas = [r['omega_scores'][s] for r in results if r['correct']]
        incorrect_omegas = [r['omega_scores'][s] for r in results if not r['correct']]
        
        mean_correct = np.mean(correct_omegas) if correct_omegas else 0
        mean_incorrect = np.mean(incorrect_omegas) if incorrect_omegas else 0
        separation = mean_incorrect - mean_correct
        
        # Compute AUROC for this s
        y_true = [1 if not r['correct'] else 0 for r in results]
        scores = [r['omega_scores'][s] for r in results]
        
        # Check if AUROC can be computed (we need at least one correct and one incorrect)
        if len(set(y_true)) > 1:
            auroc = roc_auc_score(y_true, scores)
        else:
            auroc = float('nan')
            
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
            
        plt.title(f"Balanced Patch-Global Consistency $\\Omega_{{{s}}}$ Distribution (s={s})")
        plt.xlabel(f"Consistency Score $\\Omega_{{{s}}}$")
        plt.ylabel("Density")
        plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
        plt.tight_layout()
        
        plot_path = os.path.join(ARTIFACTS_DIR, f"omega_distribution_balanced_s{s}.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        
    # Plot 2: AUROC vs s curve
    aurocs = [metrics_summary[s]['auroc'] for s in s_values]
    plt.figure(figsize=(7, 5))
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.plot(s_values, aurocs, marker='o', color='#3b82f6', linewidth=2.5, markersize=8, label="AUROC score")
    plt.xscale('log', base=2)
    plt.xticks(s_values, [str(s) for s in s_values])
    plt.xlabel("Number of sampled patches (s)")
    plt.ylabel("AUROC Score (Predicting Errors)")
    plt.title("Balanced Error Prediction Performance (AUROC vs. $s$)")
    plt.ylim(0.4, 1.0)
    plt.axhline(0.6, color='#10b981', linestyle='--', alpha=0.7, label='Success Threshold (0.60)')
    plt.axhline(0.55, color='#f43f5e', linestyle='--', alpha=0.7, label='Failure Threshold (0.55)')
    plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
    plt.tight_layout()
    
    auroc_plot_path = os.path.join(ARTIFACTS_DIR, "auroc_vs_s_balanced.png")
    plt.savefig(auroc_plot_path, dpi=300)
    plt.close()
    
    # Plot 3: Boxplot of Omega_32 across classes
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
    plt.title("Distribution of Consistency Score $\\Omega_{32}$ across Century Classes (Balanced)")
    plt.tight_layout()
    
    boxplot_path = os.path.join(ARTIFACTS_DIR, "per_class_omega_boxplot_balanced.png")
    plt.savefig(boxplot_path, dpi=300)
    plt.close()
    
    # Compute per-class AUROC for s=32
    per_class_auroc = {}
    for c in chronological_classes:
        class_results = [r for r in results if r['true_label'] == c]
        if not class_results:
            per_class_auroc[c] = "N/A (No samples)"
            continue
            
        y_true_c = [1 if not r['correct'] else 0 for r in class_results]
        scores_c = [r['omega_scores'][32] for r in class_results]
        
        if len(set(y_true_c)) > 1:
            per_class_auroc[c] = f"{roc_auc_score(y_true_c, scores_c):.4f}"
        else:
            # If all are correct or all are misclassified in this class, AUROC is not defined
            # Let's count correct vs incorrect
            n_corr = sum(1 for y in y_true_c if y == 0)
            n_inc = sum(1 for y in y_true_c if y == 1)
            per_class_auroc[c] = f"N/A (All {'Correct' if n_inc == 0 else 'Incorrect'}, N={len(y_true_c)})"
            
    # Check if AUROC > 0.60 for any s
    success = False
    for s in s_values:
        if metrics_summary[s]['auroc'] > 0.60 and metrics_summary[s]['separation'] > 0:
            success = True
            break
            
    # If the validation failed, compute per-patch entropy distribution
    failed_balanced = all(metrics_summary[s]['auroc'] <= 0.55 for s in s_values if not np.isnan(metrics_summary[s]['auroc']))
    
    if failed_balanced:
        print("\nRetrained balanced model also failed (AUROC <= 0.55). Computing per-patch entropy distribution...")
        all_entropies = []
        for r in results:
            p_patches = r['p_patches'] # (256, 9)
            # H = -sum(p * log(p + eps))
            entropy = - (p_patches * torch.log(p_patches + 1e-8)).sum(dim=-1).numpy() # (256,)
            all_entropies.extend(entropy)
            
        all_entropies = np.array(all_entropies)
        mean_entropy = np.mean(all_entropies)
        median_entropy = np.median(all_entropies)
        std_entropy = np.std(all_entropies)
        min_entropy = np.min(all_entropies)
        max_entropy = np.max(all_entropies)
        
        print("Per-patch entropy statistics:")
        print(f"  Mean:   {mean_entropy:.4f}")
        print(f"  Median: {median_entropy:.4f}")
        print(f"  Std:    {std_entropy:.4f}")
        print(f"  Min:    {min_entropy:.4f}")
        print(f"  Max:    {max_entropy:.4f}")
        
        # Save plot of entropy distribution
        plt.figure(figsize=(7, 5))
        plt.grid(True, linestyle='--', alpha=0.5)
        
        kde_ent = gaussian_kde(all_entropies)
        x_ent = np.linspace(min_entropy, max_entropy, 200)
        y_ent = kde_ent(x_ent)
        
        plt.plot(x_ent, y_ent, color='#8b5cf6', linewidth=2.5, label='Patch Entropies')
        plt.fill_between(x_ent, y_ent, color='#8b5cf6', alpha=0.3)
        plt.title("Per-Patch Prediction Entropy Distribution")
        plt.xlabel("Entropy $H(p_k)$")
        plt.ylabel("Density")
        plt.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0")
        plt.tight_layout()
        
        entropy_plot_path = os.path.join(ARTIFACTS_DIR, "patch_entropy_distribution.png")
        plt.savefig(entropy_plot_path, dpi=300)
        plt.close()
        print(f"Saved entropy plot to {entropy_plot_path}")
        
        # We will save entropy stats in metadata
        entropy_summary = {
            'mean': float(mean_entropy),
            'median': float(median_entropy),
            'std': float(std_entropy),
            'min': float(min_entropy),
            'max': float(max_entropy)
        }
    else:
        entropy_summary = None
        
    # Print Table and Results
    print("\n" + "="*80)
    print("BALANCED VALIDATION SUMMARY")
    print("="*80)
    print(f"| s   | AUROC  | Mean \u03a9 Correct | Mean \u03a9 Incorrect | Separation |")
    print(f"|-----|--------|----------------|------------------|------------|")
    for s in s_values:
        m = metrics_summary[s]
        print(f"| {s:3d} | {m['auroc']:.4f} | {m['mean_correct']:.6f}       | {m['mean_incorrect']:.6f}         | {m['separation']:.6f}   |")
    
    print("\nPer-class AUROC for \u03a9_32 separation:")
    for c in chronological_classes:
        print(f"  {c:15s}: {per_class_auroc[c]}")
        
    # Save checkpoints
    torch.save(h_patch.state_dict(), os.path.join(_SKYLINE_RUN, "checkpoint_patch.pt"))
    torch.save(h_cls.state_dict(), os.path.join(_SKYLINE_RUN, "checkpoint_cls.pt"))
    print("\nRetrained heads checkpoints saved successfully.")
    
    # Save the output summary to a pkl file for easy writing
    summary_data = {
        'cls_gold_acc': float(cls_gold_acc),
        'patch_gold_acc': float(patch_gold_acc),
        'metrics_summary': metrics_summary,
        'per_class_auroc': per_class_auroc,
        'entropy_summary': entropy_summary,
        'success': success
    }
    with open(os.path.join(PROJECT_ROOT, "data/balanced_validation_summary.pkl"), "wb") as f:
        pickle.dump(summary_data, f)

if __name__ == "__main__":
    main()
