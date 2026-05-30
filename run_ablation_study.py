import os
import sys
import json
import pickle
import random
import tempfile
import numpy as np
from sklearn.cluster import KMeans
from collections import Counter

# Set up Django environment
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "gyanbharatam_paleography.settings")

import django
django.setup()

from django.conf import settings
# Monkeypatch NumPy for spear compatibility
np.int = int
np.float = float

from spear.cage import Cage
from projects.models import Project
from manuscripts.models import ManuscriptImage

EMBEDDING_CACHE_PATH = "data/embeddings.pkl"
DINO_CACHE_PATH = "data/embeddings_dinov2.pkl"
K_CLUSTERS = 15

def cosine_similarity(v1, v2):
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
    return np.dot(v1, v2) / denom if denom > 0 else 0.0

def main():
    print("=== Ablation Study: Sample Efficiency of ResNet50 + DINOv2 Weak Supervision ===")
    
    # 1. Fetch images and true centuries
    project_name = "Manuscript Dating Project"
    project = Project.objects.filter(name=project_name).first()
    if not project:
        print(f"Error: Project '{project_name}' not found. Please run setup_dating_project.py first.")
        sys.exit(1)
        
    db_images = list(ManuscriptImage.objects.filter(manuscript__project=project).order_by('id'))
    print(f"Loaded {len(db_images)} images from Django database.")
    
    # 2. Load embeddings cache
    resnet_cache = {}
    if os.path.exists(EMBEDDING_CACHE_PATH):
        with open(EMBEDDING_CACHE_PATH, 'rb') as f:
            resnet_cache = pickle.load(f)
            
    dinov2_cache = {}
    if os.path.exists(DINO_CACHE_PATH):
        with open(DINO_CACHE_PATH, 'rb') as f:
            dinov2_cache = pickle.load(f)
            
    # Filter images to those that have both embeddings
    images = []
    resnet_embs = []
    dinov2_embs = []
    
    for img in db_images:
        p = img.image.path
        if p in resnet_cache and p in dinov2_cache:
            images.append(img)
            resnet_embs.append(resnet_cache[p])
            dinov2_embs.append(dinov2_cache[p])
            
    n_images = len(images)
    print(f"Filtered to {n_images} images with both ResNet50 and DINOv2 embeddings.")
    
    resnet_embs = np.array(resnet_embs)
    dinov2_embs = np.array(dinov2_embs)
    
    # 3. Precompute unsupervised clusters
    print("Precomputing unsupervised K-Means clusters (K=15)...")
    kmeans_resnet = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    resnet_clusters = kmeans_resnet.fit_predict(resnet_embs)
    
    kmeans_dinov2 = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    dinov2_clusters = kmeans_dinov2.fit_predict(dinov2_embs)
    
    # Map class labels to integers
    labels = list(project.labels.all().order_by('id'))
    n_classes = len(labels)
    class_map = {lbl.name: idx for idx, lbl in enumerate(labels)}
    class_dict = {idx: lbl.name for idx, lbl in enumerate(labels)}
    
    print(f"Centuries classes: {class_dict}")
    
    # Grid of gold fractions
    gold_fractions = [0.01, 0.05, 0.10, 0.20, 0.50]
    results = []
    
    # Group image indexes by century for stratified splitting
    century_groups = {}
    for idx, img in enumerate(images):
        cent = img.metadata["true_century"]
        if cent not in century_groups:
            century_groups[cent] = []
        century_groups[cent].append(idx)
        
    random.seed(42) # Reproducibility
    
    for frac in gold_fractions:
        print(f"\n--- Running Experiment: Gold Fraction = {frac:.2f} ---")
        
        # Stratified sampling
        gold_indices = set()
        test_indices = set()
        
        for cent, indices in century_groups.items():
            shuffled = list(indices)
            random.shuffle(shuffled)
            num_gold = max(1, int(len(shuffled) * frac))
            gold_indices.update(shuffled[:num_gold])
            test_indices.update(shuffled[num_gold:])
            
        print(f"Partitioned: {len(gold_indices)} Gold, {len(test_indices)} Test images.")
        
        # Compute centroids on gold set
        resnet_centroids = {}
        dinov2_centroids = {}
        
        for cent, indices in century_groups.items():
            gold_in_cent = [idx for idx in indices if idx in gold_indices]
            if gold_in_cent:
                resnet_centroids[cent] = np.mean(resnet_embs[gold_in_cent], axis=0)
                dinov2_centroids[cent] = np.mean(dinov2_embs[gold_in_cent], axis=0)
                
        # Map clusters to majority gold labels
        resnet_cluster_majority = {}
        for clus_id in range(K_CLUSTERS):
            gold_in_cluster = []
            for idx, c_id in enumerate(resnet_clusters):
                if c_id == clus_id and idx in gold_indices:
                    gold_in_cluster.append(images[idx].metadata["true_century"])
            if gold_in_cluster:
                resnet_cluster_majority[clus_id] = Counter(gold_in_cluster).most_common(1)[0][0]
            else:
                resnet_cluster_majority[clus_id] = None
                
        dinov2_cluster_majority = {}
        for clus_id in range(K_CLUSTERS):
            gold_in_cluster = []
            for idx, c_id in enumerate(dinov2_clusters):
                if c_id == clus_id and idx in gold_indices:
                    gold_in_cluster.append(images[idx].metadata["true_century"])
            if gold_in_cluster:
                dinov2_cluster_majority[clus_id] = Counter(gold_in_cluster).most_common(1)[0][0]
            else:
                dinov2_cluster_majority[clus_id] = None
                
        # Build LF list and target class array (k)
        # We define 48 LFs:
        # 0-8: ResNet similarity
        # 9-23: ResNet clusters
        # 24-32: DINOv2 similarity
        # 33-47: DINOv2 clusters
        n_lfs = 48
        k = np.zeros((n_lfs,), dtype=np.int32)
        
        # Populate target class maps (k)
        for c_idx, lbl in enumerate(labels):
            k[c_idx] = c_idx # ResNet similarity target
            k[24 + c_idx] = c_idx # DINOv2 similarity target
            
        for clus_id in range(K_CLUSTERS):
            majority = resnet_cluster_majority[clus_id]
            k[9 + clus_id] = class_map[majority] if majority else 0
            
            majority_dino = dinov2_cluster_majority[clus_id]
            k[33 + clus_id] = class_map[majority_dino] if majority_dino else 0
            
        # Build LF vote matrix (l) and coverage matrix (m)
        l = np.empty((n_images, n_lfs), dtype=object)
        m = np.zeros((n_images, n_lfs), dtype=np.int32)
        
        for idx in range(n_images):
            # 1. ResNet similarity
            best_cent = None
            best_sim = -1.0
            for cent, centroid in resnet_centroids.items():
                sim = cosine_similarity(resnet_embs[idx], centroid)
                if sim > best_sim:
                    best_sim = sim
                    best_cent = cent
            
            for c_idx, lbl in enumerate(labels):
                if best_sim >= 0.60 and best_cent == lbl.name:
                    l[idx, c_idx] = c_idx
                    m[idx, c_idx] = 1
                else:
                    l[idx, c_idx] = None
                    m[idx, c_idx] = 0
                    
            # 2. ResNet clusters
            clus_id = resnet_clusters[idx]
            majority = resnet_cluster_majority[clus_id]
            for c_id in range(K_CLUSTERS):
                if clus_id == c_id and majority:
                    l[idx, 9 + c_id] = class_map[majority]
                    m[idx, 9 + c_id] = 1
                else:
                    l[idx, 9 + c_id] = None
                    m[idx, 9 + c_id] = 0
                    
            # 3. DINOv2 similarity
            best_cent_dino = None
            best_sim_dino = -1.0
            for cent, centroid in dinov2_centroids.items():
                sim = cosine_similarity(dinov2_embs[idx], centroid)
                if sim > best_sim_dino:
                    best_sim_dino = sim
                    best_cent_dino = cent
                    
            for c_idx, lbl in enumerate(labels):
                if best_sim_dino >= 0.60 and best_cent_dino == lbl.name:
                    l[idx, 24 + c_idx] = c_idx
                    m[idx, 24 + c_idx] = 1
                else:
                    l[idx, 24 + c_idx] = None
                    m[idx, 24 + c_idx] = 0
                    
            # 4. DINOv2 clusters
            clus_id_dino = dinov2_clusters[idx]
            majority_dino = dinov2_cluster_majority[clus_id_dino]
            for c_id in range(K_CLUSTERS):
                if clus_id_dino == c_id and majority_dino:
                    l[idx, 33 + c_id] = class_map[majority_dino]
                    m[idx, 33 + c_id] = 1
                else:
                    l[idx, 33 + c_id] = None
                    m[idx, 33 + c_id] = 0
                    
        # Gold annotations matrix
        L = np.empty((n_images, 1), dtype=object)
        d = np.zeros((n_images, 1), dtype=np.int32)
        for idx in range(n_images):
            if idx in gold_indices:
                L[idx, 0] = class_map[images[idx].metadata["true_century"]]
                d[idx, 0] = 1
            else:
                L[idx, 0] = None
                d[idx, 0] = 0
                
        # 4. Run Majority Vote
        mv_correct = 0
        for idx in test_indices:
            votes = [val for val in l[idx] if val is not None]
            if votes:
                majority_idx = Counter(votes).most_common(1)[0][0]
                true_idx = class_map[images[idx].metadata["true_century"]]
                if majority_idx == true_idx:
                    mv_correct += 1
        mv_acc = (mv_correct / len(test_indices)) * 100
        print(f"Majority Vote Test Accuracy: {mv_acc:.2f}%")
        
        # 5. Run CAGE
        x = np.zeros((n_images, 0), dtype=np.float32)
        r = np.zeros((0, 0), dtype=np.int32)
        s = np.full((n_images, n_lfs), None, dtype=object)
        n = np.zeros((n_lfs,), dtype=np.int32)
        
        temp_dir = tempfile.mkdtemp(dir=settings.BASE_DIR)
        pkl_path = os.path.join(temp_dir, 'train_data.pkl')
        test_pkl_path = os.path.join(temp_dir, 'test_data.pkl')
        json_path = os.path.join(temp_dir, 'class_map.json')
        
        matrices = [x, l, m, L, d, r, s, n, k, n_classes]
        with open(pkl_path, 'wb') as f:
            for val in matrices:
                pickle.dump(val, f)
                
        # Dummy test data
        x_test = np.zeros((1, 0), dtype=np.float32)
        l_test = np.full((1, n_lfs), None, dtype=object)
        m_test = np.zeros((1, n_lfs), dtype=np.int32)
        L_test = np.zeros((1, 1), dtype=np.int32)
        d_test = np.ones((1, 1), dtype=np.int32)
        r_test = np.zeros((0, 0), dtype=np.int32)
        s_test = np.full((1, n_lfs), None, dtype=object)
        n_test = np.zeros((n_lfs,), dtype=np.int32)
        
        test_matrices = [x_test, l_test, m_test, L_test, d_test, r_test, s_test, n_test, k, n_classes]
        with open(test_pkl_path, 'wb') as f:
            for val in test_matrices:
                pickle.dump(val, f)
                
        json_dict = {str(k_id): v_name for k_id, v_name in class_dict.items()}
        with open(json_path, 'w') as f:
            json.dump(json_dict, f)
            
        try:
            cage = Cage(json_path, n_lfs)
            proba = cage.fit_and_predict_proba(pkl_path, path_test=test_pkl_path, n_epochs=100, lr=0.01)
            
            cage_correct = 0
            for idx in test_indices:
                predicted_idx = np.argmax(proba[idx])
                true_idx = class_map[images[idx].metadata["true_century"]]
                if predicted_idx == true_idx:
                    cage_correct += 1
            cage_acc = (cage_correct / len(test_indices)) * 100
            print(f"CAGE Test Accuracy: {cage_acc:.2f}%")
        except Exception as e:
            print(f"Error running CAGE: {e}")
            cage_acc = 0.0
            
        results.append({
            'gold_fraction': frac,
            'gold_count': len(gold_indices),
            'test_count': len(test_indices),
            'mv_acc': mv_acc,
            'cage_acc': cage_acc
        })
        
    # 6. Report results as Markdown Table
    print("\n" + "=" * 60)
    print("ABLATION STUDY SUMMARY REPORT")
    print("-" * 60)
    print(f"| Gold Fraction | Gold Count | Test Count | MV Accuracy (%) | CAGE Accuracy (%) |")
    print(f"| --- | --- | --- | --- | --- |")
    for r in results:
        print(f"| {r['gold_fraction']*100:.0f}% | {r['gold_count']} | {r['test_count']} | {r['mv_acc']:.2f}% | {r['cage_acc']:.2f}% |")
    print("=" * 60)

if __name__ == "__main__":
    main()
