import sys
try:
    import lzma
except ImportError:
    from backports import lzma
    sys.modules['lzma'] = lzma

import os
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
DINO_CACHE_PATH = "data/embeddings_dinov2.pkl"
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

def load_cache(path):
    if os.path.exists(path):
        try:
            with open(path, 'rb') as f:
                cache = pickle.load(f)
                print(f"Loaded {len(cache)} cached embeddings from {path}.")
                return cache
        except Exception as e:
            print(f"Error loading cache from {path}: {e}. Starting fresh.")
    return {}

def save_cache(cache, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(cache, f)
    print(f"Saved {len(cache)} embeddings to cache at {path}.")

def main():
    user = get_or_create_admin()
    
    print("\n=== STEP 1: Cleaning and Creating Project ===")
    project_name = "Manuscript Dating Project"
    
    project = Project.objects.filter(name=project_name).first()
    all_imported_images = []
    label_objs = {}
    
    # Check if project already has images in the database
    if project and ManuscriptImage.objects.filter(manuscript__project=project).count() > 0:
        print(f"Project '{project_name}' already exists in database with images. Skipping import step and loading from DB...")
        all_imported_images = list(ManuscriptImage.objects.filter(manuscript__project=project))
        
        # Load unique centuries
        unique_centuries = set(img.metadata.get("true_century") for img in all_imported_images if img.metadata.get("true_century"))
        label_objs = {lbl.name: lbl for lbl in project.labels.all()}
        for cent in unique_centuries:
            if cent not in label_objs:
                lbl = ProjectLabel.objects.create(project=project, name=cent, color=f"#{random.randint(0, 0xFFFFFF):06x}")
                label_objs[cent] = lbl
                
        # Group images by true century
        century_groups = {}
        for img in all_imported_images:
            cent = img.metadata["true_century"]
            if cent not in century_groups:
                century_groups[cent] = []
            century_groups[cent].append(img)
            
    else:
        # Delete project and recreate it if starting fresh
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
            for cent in unique_centuries:
                lbl = ProjectLabel.objects.create(project=project, name=cent, color=f"#{random.randint(0, 0xFFFFFF):06x}")
                label_objs[cent] = lbl
            print(f"Created {len(label_objs)} Century Project Labels.")
            
            print("\n=== STEP 3: Importing Images ===")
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

    print("\n=== STEP 5: Extracting Image Embeddings (ResNet50 & DINOv2 GPU) ===")
    
    # 5.1: ResNet50 extraction
    # 5.1: ResNet50 extraction
    resnet_cache = load_cache(EMBEDDING_CACHE_PATH)
    
    resnet_to_extract = [img for img in all_imported_images if img.image.path not in resnet_cache]
    if resnet_to_extract:
        # Hide GPU from TensorFlow so it runs on CPU and leaves all VRAM for PyTorch
        print("Loading pre-trained ResNet50 model on CPU...")
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        
        from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
        from tensorflow.keras.preprocessing import image as keras_image
        from PIL import Image
        
        resnet = ResNet50(weights="imagenet", include_top=False, pooling="avg")
        
        print(f"Extracting ResNet50 embeddings for {len(resnet_to_extract)} new images in batches of 64...")
        batch_size = 64
        for i in range(0, len(resnet_to_extract), batch_size):
            batch = resnet_to_extract[i:i+batch_size]
            batch_imgs = []
            valid_paths = []
            for img in batch:
                p = img.image.path
                try:
                    pil_img = Image.open(p).convert("RGB").resize((224, 224))
                    x = keras_image.img_to_array(pil_img)
                    batch_imgs.append(x)
                    valid_paths.append(p)
                except Exception as e:
                    print(f"Error loading image file {p}: {e}")
            if batch_imgs:
                batch_x = preprocess_input(np.array(batch_imgs))
                features = resnet.predict(batch_x, verbose=0)
                for path, feat in zip(valid_paths, features):
                    resnet_cache[path] = feat
        save_cache(resnet_cache, EMBEDDING_CACHE_PATH)
        
        # Free TensorFlow memory/session to be safe
        tf.keras.backend.clear_session()
    else:
        print("All ResNet50 image embeddings retrieved from cache.")
    
    # 5.2: DINOv2 extraction
    dinov2_cache = load_cache(DINO_CACHE_PATH)
    
    dinov2_to_extract = [img for img in all_imported_images if img.image.path not in dinov2_cache]
    if dinov2_to_extract:
        print("Loading pre-trained DINOv2 model...")
        import torch
        import torchvision.transforms as T
        from PIL import Image
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').to(device)
        dino.eval()
        
        transform = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        print(f"Extracting DINOv2 embeddings for {len(dinov2_to_extract)} new images in batches of 16...")
        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(dinov2_to_extract), batch_size):
                batch = dinov2_to_extract[i:i+batch_size]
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
                        print(f"Error loading image file {p} for DINOv2: {e}")
                if batch_tensors:
                    batch_x = torch.stack(batch_tensors).to(device)
                    features = dino(batch_x)
                    features_np = features.cpu().numpy()
                    for path, feat in zip(valid_paths, features_np):
                        dinov2_cache[path] = feat
        save_cache(dinov2_cache, DINO_CACHE_PATH)
        
        # Free PyTorch GPU memory
        del dino
        torch.cuda.empty_cache()
    else:
        print("All DINOv2 image embeddings retrieved from cache.")

    print("\n=== STEP 6: Computing Cosine Similarity Century Anchors ===")
    
    # Helper to calculate cosine similarity
    def cosine_similarity(v1, v2):
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
        return np.dot(v1, v2) / denom if denom > 0 else 0.0

    # Calculate centroids for each century using gold annotations (ResNet50)
    resnet_centroids = {}
    for cent, imgs in century_groups.items():
        gold_embeddings = []
        for img in imgs:
            if img in gold_images:
                path = img.image.path
                if path in resnet_cache:
                    gold_embeddings.append(resnet_cache[path])
        if gold_embeddings:
            centroid = np.mean(gold_embeddings, axis=0)
            resnet_centroids[cent] = centroid
            
    print(f"Computed ResNet50 centroids for {len(resnet_centroids)} centuries.")
    
    # Calculate centroids for each century using gold annotations (DINOv2)
    dinov2_centroids = {}
    for cent, imgs in century_groups.items():
        gold_embeddings = []
        for img in imgs:
            if img in gold_images:
                path = img.image.path
                if path in dinov2_cache:
                    gold_embeddings.append(dinov2_cache[path])
        if gold_embeddings:
            centroid = np.mean(gold_embeddings, axis=0)
            dinov2_centroids[cent] = centroid
            
    print(f"Computed DINOv2 centroids for {len(dinov2_centroids)} centuries.")
    
    # Annotate all images with their closest similarity anchors
    for img in all_imported_images:
        path = img.image.path
        
        # ResNet similarity
        if path in resnet_cache:
            emb = resnet_cache[path]
            best_cent = None
            best_sim = -1.0
            for cent, centroid in resnet_centroids.items():
                sim = cosine_similarity(emb, centroid)
                if sim > best_sim:
                    best_sim = sim
                    best_cent = cent
            if best_sim >= 0.60:
                img.metadata["cosine_similar_century"] = best_cent
            else:
                img.metadata["cosine_similar_century"] = None
        else:
            img.metadata["cosine_similar_century"] = None
            
        # DINOv2 similarity
        if path in dinov2_cache:
            emb = dinov2_cache[path]
            best_cent = None
            best_sim = -1.0
            for cent, centroid in dinov2_centroids.items():
                sim = cosine_similarity(emb, centroid)
                if sim > best_sim:
                    best_sim = sim
                    best_cent = cent
            if best_sim >= 0.60:
                img.metadata["dinov2_similar_century"] = best_cent
            else:
                img.metadata["dinov2_similar_century"] = None
        else:
            img.metadata["dinov2_similar_century"] = None
            
    print("Computed closest similarity anchors for both models.")

    print("\n=== STEP 7: Computing Unsupervised K-Means Clustering ===")
    from sklearn.cluster import KMeans
    from collections import Counter
    
    # 7.1 ResNet50 K-Means
    resnet_embeddings = []
    resnet_ordered_images = []
    for img in all_imported_images:
        path = img.image.path
        if path in resnet_cache:
            resnet_embeddings.append(resnet_cache[path])
            resnet_ordered_images.append(img)
            
    resnet_embeddings = np.array(resnet_embeddings)
    print(f"Running K-Means (K={K_CLUSTERS}) on {len(resnet_embeddings)} ResNet50 embeddings...")
    kmeans_resnet = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    resnet_labels = kmeans_resnet.fit_predict(resnet_embeddings)
    
    for img, clus_id in zip(resnet_ordered_images, resnet_labels):
        img.metadata["resnet_cluster"] = int(clus_id)
        
    resnet_cluster_majority = {}
    for clus_id in range(K_CLUSTERS):
        gold_labels_in_cluster = []
        for img, c_id in zip(resnet_ordered_images, resnet_labels):
            if c_id == clus_id and img in gold_images:
                gold_labels_in_cluster.append(img.metadata["true_century"])
        if gold_labels_in_cluster:
            majority = Counter(gold_labels_in_cluster).most_common(1)[0][0]
            resnet_cluster_majority[clus_id] = majority
        else:
            resnet_cluster_majority[clus_id] = None
            
    # 7.2 DINOv2 K-Means
    dinov2_embeddings = []
    dinov2_ordered_images = []
    for img in all_imported_images:
        path = img.image.path
        if path in dinov2_cache:
            dinov2_embeddings.append(dinov2_cache[path])
            dinov2_ordered_images.append(img)
            
    dinov2_embeddings = np.array(dinov2_embeddings)
    print(f"Running K-Means (K={K_CLUSTERS}) on {len(dinov2_embeddings)} DINOv2 embeddings...")
    kmeans_dino = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    dinov2_labels = kmeans_dino.fit_predict(dinov2_embeddings)
    
    for img, clus_id in zip(dinov2_ordered_images, dinov2_labels):
        img.metadata["dinov2_cluster"] = int(clus_id)
        
    dinov2_cluster_majority = {}
    for clus_id in range(K_CLUSTERS):
        gold_labels_in_cluster = []
        for img, c_id in zip(dinov2_ordered_images, dinov2_labels):
            if c_id == clus_id and img in gold_images:
                gold_labels_in_cluster.append(img.metadata["true_century"])
        if gold_labels_in_cluster:
            majority = Counter(gold_labels_in_cluster).most_common(1)[0][0]
            dinov2_cluster_majority[clus_id] = majority
        else:
            dinov2_cluster_majority[clus_id] = None
            
    print("ResNet50 cluster majorities complete.")
    print("DINOv2 cluster majorities complete.")
    
    # Save the updated metadata fields in database
    with transaction.atomic():
        for img in all_imported_images:
            img.save()
            
    print("Metadata updated in database.")

    print("\n=== STEP 8: Registering Labeling Functions ===")
    lfs = []
    
    # 8.1 ResNet50 Similarity LFs
    for cent in label_objs.keys():
        lf_code = (
            "def lf(metadata):\n"
            f"    if metadata.get('cosine_similar_century') == '{cent}':\n"
            f"        return '{cent}'\n"
            "    return None"
        )
        lf = LabelingFunction.objects.create(
            project=project,
            name=f"lf_resnet_similarity_{clean_string(cent)}",
            description=f"Votes '{cent}' if ResNet50 features are close to the gold anchor centroid.",
            target_label=label_objs[cent],
            mode="python",
            code=lf_code,
            created_by=user
        )
        lfs.append(lf)
        
    # 8.2 ResNet50 Cluster LFs
    for clus_id, majority_label in resnet_cluster_majority.items():
        if majority_label:
            lf_code = (
                "def lf(metadata):\n"
                f"    if metadata.get('resnet_cluster') == {clus_id}:\n"
                f"        return '{majority_label}'\n"
                "    return None"
            )
            lf = LabelingFunction.objects.create(
                project=project,
                name=f"lf_resnet_cluster_{clus_id:02d}",
                description=f"Votes '{majority_label}' based on unsupervised ResNet50 cluster {clus_id:02d} membership.",
                target_label=label_objs[majority_label],
                mode="python",
                code=lf_code,
                created_by=user
            )
            lfs.append(lf)
            
    # 8.3 DINOv2 Similarity LFs
    for cent in label_objs.keys():
        lf_code = (
            "def lf(metadata):\n"
            f"    if metadata.get('dinov2_similar_century') == '{cent}':\n"
            f"        return '{cent}'\n"
            "    return None"
        )
        lf = LabelingFunction.objects.create(
            project=project,
            name=f"lf_dinov2_similarity_{clean_string(cent)}",
            description=f"Votes '{cent}' if DINOv2 features are close to the gold anchor centroid.",
            target_label=label_objs[cent],
            mode="python",
            code=lf_code,
            created_by=user
        )
        lfs.append(lf)
        
    # 8.4 DINOv2 Cluster LFs
    for clus_id, majority_label in dinov2_cluster_majority.items():
        if majority_label:
            lf_code = (
                "def lf(metadata):\n"
                f"    if metadata.get('dinov2_cluster') == {clus_id}:\n"
                f"        return '{majority_label}'\n"
                "    return None"
            )
            lf = LabelingFunction.objects.create(
                project=project,
                name=f"lf_dinov2_cluster_{clus_id:02d}",
                description=f"Votes '{majority_label}' based on unsupervised DINOv2 cluster {clus_id:02d} membership.",
                target_label=label_objs[majority_label],
                mode="python",
                code=lf_code,
                created_by=user
            )
            lfs.append(lf)
            
    print(f"Registered {len(lfs)} Labeling Functions (ResNet50 + DINOv2) in Django.")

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
