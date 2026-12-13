import os
import sys
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader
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

def extract_test_embeddings(test_imgs, device):
    if os.path.exists(CACHE_PATH_TEST):
        print(f"Loading test embeddings from {CACHE_PATH_TEST}...")
        with open(CACHE_PATH_TEST, "rb") as f:
            cache = pickle.load(f)
    else:
        cache = {}
        
    needed_imgs = [img for img in test_imgs if img.image.path not in cache]
    
    if needed_imgs:
        print(f"Extracting DINOv2 features for {len(needed_imgs)} test images on {device}...")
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
            for i in range(0, len(needed_imgs), batch_size):
                batch = needed_imgs[i:i+batch_size]
                batch_tensors = []
                valid_paths = []
                for img in batch:
                    p = img.image.path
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
                        
        with open(CACHE_PATH_TEST, "wb") as f:
            pickle.dump(cache, f)
        print("Test embeddings saved to cache.")
        del dino
        torch.cuda.empty_cache()
        
    return cache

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
    print(f"Loaded {len(test_imgs)} test images.")
    
    labels = project.labels
    class_to_idx = {lbl.name: idx for idx, lbl in enumerate(labels)}
    n_classes = len(labels)
    
    test_cache = extract_test_embeddings(test_imgs, device)
    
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
        
    # Compute accuracy on test split
    correct_count = sum(1 for r in results if r['correct'])
    test_acc = (correct_count / len(results)) * 100
    print(f"\nBalanced CLS head accuracy on test split: {test_acc:.2f}% ({correct_count}/{len(results)})")
    
    metrics_summary = {}
    for s in s_values:
        correct_omegas = [r['omega_scores'][s] for r in results if r['correct']]
        incorrect_omegas = [r['omega_scores'][s] for r in results if not r['correct']]
        
        mean_correct = np.mean(correct_omegas) if correct_omegas else 0
        mean_incorrect = np.mean(incorrect_omegas) if incorrect_omegas else 0
        separation = mean_incorrect - mean_correct
        
        y_true = [1 if not r['correct'] else 0 for r in results]
        scores = [r['omega_scores'][s] for r in results]
        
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
        
    print("\n" + "="*80)
    print("TEST SPLIT BALANCED VALIDATION SUMMARY")
    print("="*80)
    print(f"| s   | AUROC  | Mean \u03a9 Correct | Mean \u03a9 Incorrect | Separation |")
    print(f"|-----|--------|----------------|------------------|------------|")
    for s in s_values:
        m = metrics_summary[s]
        print(f"| {s:3d} | {m['auroc']:.4f} | {m['mean_correct']:.6f}       | {m['mean_incorrect']:.6f}         | {m['separation']:.6f}   |")
        
    # Compute per-class AUROC for s=32 on test split
    print("\nPer-class AUROC for \u03a9_32 separation on Test Split:")
    chronological_classes = ['2nd Century', '7th Century', '13th Century', '14th Century', '15th Century', '16th Century', '17th Century', '18th Century', '19th Century']
    for c in chronological_classes:
        class_results = [r for r in results if r['true_label'] == c]
        if not class_results:
            print(f"  {c:15s}: N/A (No samples)")
            continue
            
        y_true_c = [1 if not r['correct'] else 0 for r in class_results]
        scores_c = [r['omega_scores'][32] for r in class_results]
        
        if len(set(y_true_c)) > 1:
            print(f"  {c:15s}: {roc_auc_score(y_true_c, scores_c):.4f} (N={len(y_true_c)})")
        else:
            n_corr = sum(1 for y in y_true_c if y == 0)
            n_inc = sum(1 for y in y_true_c if y == 1)
            print(f"  {c:15s}: N/A (All {'Correct' if n_inc == 0 else 'Incorrect'}, N={len(y_true_c)})")
            
    # Save test summary to a pickle file for reporting
    summary_data = {
        'test_acc': float(test_acc),
        'metrics_summary': metrics_summary
    }
    with open(os.path.join(PROJECT_ROOT, "data/balanced_validation_test_summary.pkl"), "wb") as f:
        pickle.dump(summary_data, f)

if __name__ == "__main__":
    main()
