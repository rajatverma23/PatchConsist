import os
import sys
import csv
import zipfile
import random
import pickle
import unicodedata
import numpy as np
from django.core.files.base import ContentFile
from django.db import transaction

# Setup Django environment
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "gyanbharatam_paleography.settings")

import django
django.setup()

from django.contrib.auth.models import User
from projects.models import Project, ProjectLabel
from manuscripts.models import Manuscript, ManuscriptImage
from annotations.models import Annotation
from labeling.models import LabelingFunction
from training.models import TrainingDataset, TrainingRun
from services.spear_runner import run_majority_vote, run_cage_model
from results.models import Prediction

ZIP_PATH = "data/Manuscript ss-20260527T135734Z-3-001.zip"
CSV_PATH = "data/Manuscripts initial dataset creation for proposal - Main Sheet.csv"
EMBEDDING_CACHE_PATH = "data/embeddings.pkl"
GOLD_FRACTION = 0.10  # 10% gold labels
K_CLUSTERS = 15

def clean_string(s):
    if not s:
        return ""
    # Strip accents
    s = unicodedata.normalize("NFKD", s)
    s = "".join([c for c in s if not unicodedata.combining(c)])
    # Lowercase alphanumeric
    s = "".join([c.lower() for c in s if c.isalnum()])
    return s

def normalize_century_name(date_str):
    cleaned = date_str.strip()
    # Normalize "17th century" -> "17th Century"
    cleaned = re.sub(r'(?i)century', 'Century', cleaned)
    return cleaned

import re

def get_or_create_admin():
    user = User.objects.filter(is_superuser=True).first()
    if not user:
        user = User.objects.filter(username="admin").first()
    if not user:
        user = User.objects.create_superuser("admin", "admin@example.com", "adminpass")
        print("Created superuser 'admin' (password: adminpass)")
    return user

def load_embedding_cache():
    if os.path.exists(EMBEDDING_CACHE_PATH):
        try:
            with open(EMBEDDING_CACHE_PATH, 'rb') as f:
                cache = pickle.load(f)
                print(f"Loaded {len(cache)} cached embeddings.")
                return cache
        except Exception as e:
            print(f"Error loading embedding cache: {e}. Starting fresh.")
    return {}

def save_embedding_cache(cache):
    os.makedirs(os.path.dirname(EMBEDDING_CACHE_PATH), exist_ok=True)
    with open(EMBEDDING_CACHE_PATH, 'wb') as f:
        pickle.dump(cache, f)
    print(f"Saved {len(cache)} embeddings to cache.")

def main():
    user = get_or_create_admin()
    
    print("\n=== STEP 1: Cleaning and Creating Project ===")
    project_name = "Manuscript Dating Project"
    Project.objects.filter(name=project_name).delete()
    project = Project.objects.create(name=project_name, description="Dating manuscripts using weak supervision.", owner=user)
    print(f"Created Project: {project.name}")

    print("\n=== STEP 2: Loading CSV and Mapping ZIP ===")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        namelist = zf.namelist()
        
        # Index ZIP files by (century, manuscript_name) -> list of file paths
        zip_manuscripts = {}
        for name in namelist:
            if name.startswith("Manuscript ss/") and not name.endswith("/"):
                parts = name.split("/")
                if len(parts) >= 4:
                    century = clean_string(parts[1])
                    ms_name = clean_string(parts[2])
                    key = (century, ms_name)
                    if key not in zip_manuscripts:
                        zip_manuscripts[key] = []
                    zip_manuscripts[key].append(name)
        
        # Load CSV
        rows = []
        with open(CSV_PATH, mode="r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if row and row[0].strip():
                    rows.append(row)
                    
        print(f"Loaded {len(rows)} metadata entries from CSV.")
        
        # Map CSV rows to ZIP files
        mapped_manuscripts = [] # list of dicts
        unique_centuries = set()
        
        for row in rows:
            sr_no = row[0].strip()
            date = normalize_century_name(row[1])
            title = row[2].strip()
            ss_folder = row[8].strip()
            
            century_clean = clean_string(date)
            
            # Find the ZIP files
            zip_files = []
            matched_key = None
            
            # Match strategy 1: Ss folder / title with century
            for cand in [ss_folder, title]:
                if not cand or cand.upper() == "NA" or cand.startswith("https://"):
                    continue
                cand_clean = clean_string(cand)
                key = (century_clean, cand_clean)
                if key in zip_manuscripts:
                    zip_files = zip_manuscripts[key]
                    matched_key = key
                    break
                    
            # Match strategy 2: Title across any century (if century was mistyped in CSV)
            if not zip_files:
                for cand in [ss_folder, title]:
                    if not cand or cand.upper() == "NA" or cand.startswith("https://"):
                        continue
                    cand_clean = clean_string(cand)
                    for (z_cent, z_name), files in zip_manuscripts.items():
                        if z_name == cand_clean:
                            zip_files = files
                            matched_key = (z_cent, z_name)
                            # Correct the century name based on zip folder name
                            date = parts[1].strip() if len(files[0].split("/")) >= 2 else date
                            break
                    if zip_files:
                        break
                        
            if zip_files:
                unique_centuries.add(date)
                mapped_manuscripts.append({
                    "sr_no": sr_no,
                    "date": date,
                    "title": title,
                    "zip_files": zip_files
                })
                
        print(f"Successfully mapped {len(mapped_manuscripts)} / {len(rows)} manuscripts to ZIP files.")
        print(f"Distinct Dating Classes (Centuries): {sorted(list(unique_centuries))}")
        
        # Create Project Labels
        label_objs = {}
        for cent in unique_centuries:
            lbl = ProjectLabel.objects.create(project=project, name=cent, color=f"#{random.randint(0, 0xFFFFFF):06x}")
            label_objs[cent] = lbl
        print(f"Created {len(label_objs)} Century Project Labels.")
        
        print("\n=== STEP 3: Importing Images ===")
        all_imported_images = []
        with transaction.atomic():
            for ms_data in mapped_manuscripts:
                ms = Manuscript.objects.create(
                    project=project,
                    title=ms_data["title"],
                    description=f"CSV Sr. No. {ms_data['sr_no']}, Date: {ms_data['date']}"
                )
                
                # Sort zip files to maintain page order
                sorted_files = sorted(ms_data["zip_files"])
                for idx, zip_file_path in enumerate(sorted_files):
                    page_num = idx + 1
                    try:
                        # Read data from zip
                        img_data = zf.read(zip_file_path)
                        filename = os.path.basename(zip_file_path)
                        
                        ms_img = ManuscriptImage(
                            manuscript=ms,
                            page_number=page_num,
                            metadata={"true_century": ms_data["date"]}
                        )
                        # Save file to media root
                        ms_img.image.save(filename, ContentFile(img_data), save=False)
                        ms_img.save()
                        all_imported_images.append(ms_img)
                    except Exception as e:
                        print(f"Failed to import {zip_file_path}: {e}")
                        
        print(f"Successfully imported {len(all_imported_images)} images into database.")

    # Stratified Gold Split (Uniform Random Fraction)
    print("\n=== STEP 4: Creating Stratified Gold Label Partition ===")
    gold_images = []
    non_gold_images = []
    
    # Group images by true century
    century_groups = {}
    for img in all_imported_images:
        cent = img.metadata["true_century"]
        if cent not in century_groups:
            century_groups[cent] = []
        century_groups[cent].append(img)
        
    random.seed(42) # For reproducibility
    
    with transaction.atomic():
        for cent, imgs in century_groups.items():
            random.shuffle(imgs)
            num_gold = max(1, int(len(imgs) * GOLD_FRACTION))
            
            gold_split = imgs[:num_gold]
            non_gold_split = imgs[num_gold:]
            
            # Save gold annotations
            lbl = label_objs[cent]
            for img in gold_split:
                Annotation.objects.create(
                    image=img,
                    label=lbl,
                    is_gold=True,
                    annotator=user,
                    confidence=1.0,
                    notes="Stratified gold selection"
                )
                gold_images.append(img)
                
            non_gold_images.extend(non_gold_split)
            
    print(f"Partitioned: {len(gold_images)} Gold images, {len(non_gold_images)} Non-Gold (Test) images.")

    print("\n=== STEP 5: Extracting Image Embeddings (ResNet50 GPU) ===")
    # Load embedding cache
    embeddings_cache = load_embedding_cache()
    
    # Load Keras ResNet50
    from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
    from tensorflow.keras.preprocessing import image as keras_image
    from PIL import Image
    
    print("Loading pre-trained ResNet50 model...")
    resnet = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    
    # Gather paths to extract
    images_to_extract = []
    paths_to_extract = []
    for img in all_imported_images:
        path = img.image.path
        if path not in embeddings_cache:
            images_to_extract.append(img)
            paths_to_extract.append(path)
            
    if paths_to_extract:
        print(f"Extracting embeddings for {len(paths_to_extract)} new images in batches of 64...")
        batch_size = 64
        for i in range(0, len(paths_to_extract), batch_size):
            batch_paths = paths_to_extract[i:i+batch_size]
            batch_imgs = []
            valid_paths = []
            
            for p in batch_paths:
                try:
                    pil_img = Image.open(p).convert("RGB").resize((224, 224))
                    x = keras_image.img_to_array(pil_img)
                    batch_imgs.append(x)
                    valid_paths.append(p)
                except Exception as e:
                    print(f"Error loading image file {p}: {e}")
                    
            if batch_imgs:
                batch_x = np.array(batch_imgs)
                batch_x = preprocess_input(batch_x)
                # Model inference
                features = resnet.predict(batch_x, verbose=0)
                for path, feat in zip(valid_paths, features):
                    embeddings_cache[path] = feat
                    
            # Print progress
            completed = min(i + batch_size, len(paths_to_extract))
            print(f"Extracted {completed}/{len(paths_to_extract)}")
            
        save_embedding_cache(embeddings_cache)
    else:
        print("All image embeddings retrieved from cache.")

    print("\n=== STEP 6: Computing Cosine Similarity Century Anchors ===")
    # Calculate centroids for each century using gold annotations
    century_centroids = {}
    for cent, imgs in century_groups.items():
        gold_embeddings = []
        for img in imgs:
            if img in gold_images:
                path = img.image.path
                if path in embeddings_cache:
                    gold_embeddings.append(embeddings_cache[path])
        if gold_embeddings:
            centroid = np.mean(gold_embeddings, axis=0)
            century_centroids[cent] = centroid
            
    print(f"Computed centroids for {len(century_centroids)} centuries.")
    
    # Helper to calculate cosine similarity
    def cosine_similarity(v1, v2):
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
        return np.dot(v1, v2) / denom if denom > 0 else 0.0
        
    # Annotate all images with their closest similarity anchor
    for img in all_imported_images:
        path = img.image.path
        if path in embeddings_cache:
            emb = embeddings_cache[path]
            best_cent = None
            best_sim = -1.0
            for cent, centroid in century_centroids.items():
                sim = cosine_similarity(emb, centroid)
                if sim > best_sim:
                    best_sim = sim
                    best_cent = cent
            
            # Apply threshold (e.g. 0.60) to avoid noisy votes on dissimilar layouts
            if best_sim >= 0.60:
                img.metadata["cosine_similar_century"] = best_cent
            else:
                img.metadata["cosine_similar_century"] = None
        else:
            img.metadata["cosine_similar_century"] = None
            
    print("Computed closest similarity anchor for all images.")

    print("\n=== STEP 7: Computing Unsupervised K-Means Clustering ===")
    from sklearn.cluster import KMeans
    
    # Gather embeddings for all images
    all_embeddings = []
    ordered_images = []
    for img in all_imported_images:
        path = img.image.path
        if path in embeddings_cache:
            all_embeddings.append(embeddings_cache[path])
            ordered_images.append(img)
            
    all_embeddings = np.array(all_embeddings)
    print(f"Running K-Means (K={K_CLUSTERS}) on {len(all_embeddings)} embeddings...")
    kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(all_embeddings)
    
    # Save clusters
    for img, clus_id in zip(ordered_images, cluster_labels):
        img.metadata["resnet_cluster"] = int(clus_id)
        
    # Determine the majority gold label for each cluster
    cluster_majority = {}
    for clus_id in range(K_CLUSTERS):
        # Find gold images in this cluster
        gold_labels_in_cluster = []
        for img, c_id in zip(ordered_images, cluster_labels):
            if c_id == clus_id and img in gold_images:
                gold_labels_in_cluster.append(img.metadata["true_century"])
                
        if gold_labels_in_cluster:
            # Find majority label
            from collections import Counter
            majority = Counter(gold_labels_in_cluster).most_common(1)[0][0]
            cluster_majority[clus_id] = majority
        else:
            cluster_majority[clus_id] = None
            
    print(f"K-Means complete. Cluster majority century mappings:")
    for clus_id, maj in cluster_majority.items():
        print(f"  Cluster {clus_id:02d}: {maj or 'Abstain (No gold labels)'}")
        
    # Save the updated metadata fields in database
    with transaction.atomic():
        for img in all_imported_images:
            img.save()
            
    print("Metadata updated in database.")

    print("\n=== STEP 8: Registering Labeling Functions ===")
    lfs = []
    # 1. Cosine Similarity LFs
    for cent in label_objs.keys():
        lf_code = (
            "def lf(metadata):\n"
            f"    if metadata.get('cosine_similar_century') == '{cent}':\n"
            f"        return '{cent}'\n"
            "    return None"
        )
        lf = LabelingFunction.objects.create(
            project=project,
            name=f"lf_similarity_{clean_string(cent)}",
            description=f"Votes '{cent}' if image features are close to the gold anchor centroid.",
            target_label=label_objs[cent],
            mode="python",
            code=lf_code,
            created_by=user
        )
        lfs.append(lf)
        
    # 2. Cluster Majority LFs
    for clus_id, majority_label in cluster_majority.items():
        if majority_label:
            lf_code = (
                "def lf(metadata):\n"
                f"    if metadata.get('resnet_cluster') == {clus_id}:\n"
                f"        return '{majority_label}'\n"
                "    return None"
            )
            lf = LabelingFunction.objects.create(
                project=project,
                name=f"lf_cluster_{clus_id:02d}",
                description=f"Votes '{majority_label}' based on unsupervised cluster {clus_id:02d} membership.",
                target_label=label_objs[majority_label],
                mode="python",
                code=lf_code,
                created_by=user
            )
            lfs.append(lf)
            
    print(f"Registered {len(lfs)} Labeling Functions in Django.")

    print("\n=== STEP 9: Creating Training Dataset and Running CAGE ===")
    dataset = TrainingDataset.objects.create(
        project=project,
        name="Manuscript Dating CAGE Dataset",
        description="Dataset mapping for CAGE using visual similarity and clustering LFs."
    )
    dataset.labeling_functions.set(lfs)
    dataset.labelled_images.set(gold_images)
    dataset.unlabelled_images.set(non_gold_images)
    
    # Run aggregation
    print("Running Majority Vote Aggregation...")
    mv_predictions = run_majority_vote(project, all_imported_images, lfs)
    
    print("Running CAGE Joint Learning (Epochs=100)...")
    cage_predictions = run_cage_model(project, all_imported_images, lfs, n_epochs=100, lr=0.01)
    
    # Save CAGE predictions to DB under a run so the user can inspect in the Web UI dashboard
    run = TrainingRun.objects.create(
        dataset=dataset,
        spear_approach="cage",
        status="completed",
        logs="Import script automated CAGE run."
    )
    
    with transaction.atomic():
        for p in cage_predictions:
            Prediction.objects.create(
                run=run,
                image=p['image'],
                predicted_label=p['predicted_label'],
                probability=p['probability'],
                top_k=p['top_k'],
                lf_votes=p['lf_votes'],
                conflicts=p['conflicts']
            )
            
    print(f"Saved aggregation predictions under TrainingRun #{run.id} in DB.")

    print("\n=== STEP 10: Evaluation & Metrics on Test Set ===")
    # Calculate accuracy against the ground truth date from CSV metadata on non-gold images
    mv_correct = 0
    cage_correct = 0
    test_total = 0
    
    # Index predictions
    mv_pred_dict = {p['image'].id: p['predicted_label'] for p in mv_predictions}
    cage_pred_dict = {p['image'].id: p['predicted_label'] for p in cage_predictions}
    
    for img in non_gold_images:
        true_lbl = img.metadata["true_century"]
        test_total += 1
        
        # MV eval
        mv_pred = mv_pred_dict.get(img.id)
        if mv_pred and mv_pred.name == true_lbl:
            mv_correct += 1
            
        # CAGE eval
        cage_pred = cage_pred_dict.get(img.id)
        if cage_pred and cage_pred.name == true_lbl:
            cage_correct += 1
            
    mv_acc = (mv_correct / test_total) * 100 if test_total > 0 else 0
    cage_acc = (cage_correct / test_total) * 100 if test_total > 0 else 0
    
    print("=" * 60)
    print(f"METRICS REPORT ON TEST SET (Non-Gold Images: {test_total})")
    print("-" * 60)
    print(f"Majority Vote Accuracy: {mv_acc:.2f}% ({mv_correct}/{test_total})")
    print(f"CAGE Joint Learning Accuracy: {cage_acc:.2f}% ({cage_correct}/{test_total})")
    print("=" * 60)
    
    # Save metrics back to training run
    run.metrics = {
        "test_total": test_total,
        "majority_vote_accuracy": mv_acc,
        "cage_accuracy": cage_acc
    }
    run.save()

if __name__ == "__main__":
    main()
