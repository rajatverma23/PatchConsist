import os
import pickle
import json
import numpy as np
import tempfile
from django.conf import settings

# Monkeypatch NumPy for backward compatibility with spear package on modern Python/NumPy environments
np.int = int
np.float = float

from spear.cage import Cage
from services.lf_executor import execute_lf

def build_spear_matrices(project, images, lfs):
    """
    Constructs the standard 9 numpy arrays and json class mapping required by SPEAR CAGE.
    """
    labels = list(project.labels.all().order_by('id'))
    n_classes = len(labels)
    n_images = len(images)
    n_lfs = len(lfs)
    
    class_map = {lbl.id: idx for idx, lbl in enumerate(labels)}
    class_dict = {idx: lbl.name for idx, lbl in enumerate(labels)}
    
    # Initialize arrays
    x = np.zeros((n_images, 0), dtype=np.float32)
    l = np.empty((n_images, n_lfs), dtype=object)
    m = np.zeros((n_images, n_lfs), dtype=np.int32)
    L = np.empty((n_images, 1), dtype=object)
    d = np.zeros((n_images, 1), dtype=np.int32)
    r = np.zeros((0, 0), dtype=np.int32)
    s = np.full((n_images, n_lfs), None, dtype=object)
    n = np.zeros((n_lfs,), dtype=np.int32)
    k = np.array([class_map[lf.target_label.id] for lf in lfs], dtype=np.int32)
    
    for img_idx, img in enumerate(images):
        # 1. Evaluate Labeling Functions
        for lf_idx, lf in enumerate(lfs):
            res = execute_lf(lf, img)
            if not res['abstain'] and res['predicted_label']:
                l[img_idx, lf_idx] = class_map[res['predicted_label'].id]
                m[img_idx, lf_idx] = 1
            else:
                l[img_idx, lf_idx] = None
                m[img_idx, lf_idx] = 0
                
        # 2. Check for Gold Annotations
        gold_anno = img.annotations.filter(is_gold=True).first()
        if gold_anno and gold_anno.label:
            L[img_idx, 0] = class_map[gold_anno.label.id]
            d[img_idx, 0] = 1
        else:
            L[img_idx, 0] = None
            d[img_idx, 0] = 0
            
    return {
        'matrices': [x, l, m, L, d, r, s, n, k, n_classes],
        'class_dict': class_dict,
        'labels': labels,
        'class_map': class_map
    }

def run_majority_vote(project, images, lfs):
    """
    Computes Majority Vote predictions for selected images.
    """
    data = build_spear_matrices(project, images, lfs)
    labels = data['labels']
    class_map = data['class_map']
    
    predictions = []
    
    for img_idx, img in enumerate(images):
        votes = []
        lf_votes_dict = {}
        
        for lf_idx, lf in enumerate(lfs):
            res = execute_lf(lf, img)
            if not res['abstain'] and res['predicted_label']:
                votes.append(res['predicted_label'].id)
                lf_votes_dict[str(lf.id)] = {
                    'name': lf.name,
                    'vote_label_id': res['predicted_label'].id,
                    'vote_label_name': res['predicted_label'].name
                }
                
        conflicts = len(set(votes)) > 1
        
        if votes:
            # Count class votes
            counts = {}
            for v in votes:
                counts[v] = counts.get(v, 0) + 1
                
            majority_label_id = max(counts, key=counts.get)
            prob = counts[majority_label_id] / len(votes)
            predicted_label = next(lbl for lbl in labels if lbl.id == majority_label_id)
            
            # Compute top-k probabilities list
            top_k = []
            for lbl in labels:
                lbl_votes = counts.get(lbl.id, 0)
                top_k.append({
                    'label_id': lbl.id,
                    'label_name': lbl.name,
                    'probability': float(lbl_votes / len(votes))
                })
            top_k = sorted(top_k, key=lambda val: val['probability'], reverse=True)
            
        else:
            predicted_label = None
            prob = 0.0
            top_k = [{'label_id': lbl.id, 'label_name': lbl.name, 'probability': 0.0} for lbl in labels]
            
        predictions.append({
            'image': img,
            'predicted_label': predicted_label,
            'probability': prob,
            'top_k': top_k,
            'lf_votes': lf_votes_dict,
            'conflicts': conflicts
        })
        
    return predictions

def run_cage_model(project, images, lfs, n_epochs=100, lr=0.01):
    """
    Computes aggregated label probabilities using SPEAR CAGE.
    """
    data = build_spear_matrices(project, images, lfs)
    matrices = data['matrices']
    class_dict = data['class_dict']
    labels = data['labels']
    class_map = data['class_map']
    
    # Write matrices to temporary files
    temp_dir = tempfile.mkdtemp(dir=settings.BASE_DIR)
    pkl_path = os.path.join(temp_dir, 'train_data.pkl')
    test_pkl_path = os.path.join(temp_dir, 'test_data.pkl')
    json_path = os.path.join(temp_dir, 'class_map.json')
    
    # Save standard format pickle
    with open(pkl_path, 'wb') as f:
        for arr_or_val in matrices:
            pickle.dump(arr_or_val, f)
            
    # Save a dummy fully-labeled test set to satisfy the CAGE y_true_test >= 0 assertion bug
    n_lfs = len(lfs)
    x_test = np.zeros((1, 0), dtype=np.float32)
    l_test = np.full((1, n_lfs), None, dtype=object)
    m_test = np.zeros((1, n_lfs), dtype=np.int32)
    L_test = np.zeros((1, 1), dtype=np.int32)  # Class index 0
    d_test = np.ones((1, 1), dtype=np.int32)
    r_test = np.zeros((0, 0), dtype=np.int32)
    s_test = np.full((1, n_lfs), None, dtype=object)
    n_test = np.zeros((n_lfs,), dtype=np.int32)
    k_test = matrices[8]  # Target label classes of LFs (k array)
    
    test_matrices = [x_test, l_test, m_test, L_test, d_test, r_test, s_test, n_test, k_test, matrices[9]]
    with open(test_pkl_path, 'wb') as f:
        for arr_or_val in test_matrices:
            pickle.dump(arr_or_val, f)
            
    # Save class dictionary json (keys must be string integers)
    json_dict = {str(k): v for k, v in class_dict.items()}
    with open(json_path, 'w') as f:
        json.dump(json_dict, f)
        
    try:
        # Run CAGE model
        cage = Cage(json_path, len(lfs))
        
        # Fit and predict probabilities using the dummy test set for validation metric checking
        proba = cage.fit_and_predict_proba(pkl_path, path_test=test_pkl_path, n_epochs=n_epochs, lr=lr)
        
        predictions = []
        for img_idx, img in enumerate(images):
            prob_row = proba[img_idx]
            
            # Normalize to get conditional probabilities P(Y | L)
            row_sum = np.sum(prob_row)
            if row_sum > 0:
                prob_row = prob_row / row_sum
                
            # Map index probabilities to actual ProjectLabel
            top_k = []
            for idx, prob in enumerate(prob_row):
                lbl_name = class_dict[idx]
                lbl = next(l for l in labels if l.name == lbl_name)
                top_k.append({
                    'label_id': lbl.id,
                    'label_name': lbl.name,
                    'probability': float(prob)
                })
                
            top_k = sorted(top_k, key=lambda val: val['probability'], reverse=True)
            
            # Predict argmax label
            best_prediction = top_k[0]
            predicted_label = next(l for l in labels if l.id == best_prediction['label_id']) if best_prediction['probability'] > 0 else None
            
            # Extract LF votes for this image
            lf_votes_dict = {}
            votes = []
            for lf_idx, lf in enumerate(lfs):
                res = execute_lf(lf, img)
                if not res['abstain'] and res['predicted_label']:
                    votes.append(res['predicted_label'].id)
                    lf_votes_dict[str(lf.id)] = {
                        'name': lf.name,
                        'vote_label_id': res['predicted_label'].id,
                        'vote_label_name': res['predicted_label'].name
                    }
                    
            conflicts = len(set(votes)) > 1
            
            predictions.append({
                'image': img,
                'predicted_label': predicted_label,
                'probability': best_prediction['probability'],
                'top_k': top_k,
                'lf_votes': lf_votes_dict,
                'conflicts': conflicts
            })
            
        return predictions
    finally:
        # Cleanup temp directory
        try:
            if os.path.exists(pkl_path):
                os.remove(pkl_path)
            if os.path.exists(test_pkl_path):
                os.remove(test_pkl_path)
            if os.path.exists(json_path):
                os.remove(json_path)
            if os.path.exists(temp_dir):
                os.rmdir(temp_dir)
        except OSError:
            pass
