import os
import sys
import pickle
import numpy as np
from PIL import Image
import torch

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DTD_ROOT = os.path.join(PROJECT_ROOT, "data/DTD")
DTD_IMAGES_DIR = os.path.join(DTD_ROOT, "images")
DTD_LABELS_DIR = os.path.join(DTD_ROOT, "labels")
DTD_DINO_CACHE = os.path.join(PROJECT_ROOT, "data/dtd_embeddings_dinov2.pkl")


def get_class_names():
    return sorted([d for d in os.listdir(DTD_IMAGES_DIR)
                   if os.path.isdir(os.path.join(DTD_IMAGES_DIR, d))])


def load_cache(path):
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                cache = pickle.load(f)
            print(f"Loaded {len(cache)} cached embeddings from {path}.")
            return cache
        except Exception as e:
            print(f"Error loading cache from {path}: {e}. Starting fresh.")
    return {}


def save_cache(cache, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(cache, f)
    print(f"Saved {len(cache)} embeddings to cache at {path}.")


def collect_all_images():
    class_names = get_class_names()
    all_paths = []
    for cls in class_names:
        cls_dir = os.path.join(DTD_IMAGES_DIR, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                all_paths.append(os.path.join(cls_dir, fname))
    return all_paths


def main():
    if not os.path.isdir(DTD_IMAGES_DIR):
        print(f"Error: DTD images directory not found at {DTD_IMAGES_DIR}")
        sys.exit(1)

    class_names = get_class_names()
    print(f"\n=== DTD Dataset Statistics ===")
    print(f"Number of classes: {len(class_names)}")
    for cls in class_names:
        cls_dir = os.path.join(DTD_IMAGES_DIR, cls)
        n = len([f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        print(f"  {cls}: {n} images")

    all_paths = collect_all_images()
    print(f"\nTotal images: {len(all_paths)}")

    print("\n=== Extracting DINOv2 CLS Embeddings ===")
    import torch
    import torchvision.transforms as T

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dino_cache = load_cache(DTD_DINO_CACHE)

    to_extract = [p for p in all_paths if p not in dino_cache]
    if to_extract:
        print(f"Extracting DINOv2 embeddings for {len(to_extract)} images in batches of 16...")
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device)
        dino.eval()

        transform = T.Compose([
            T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(to_extract), batch_size):
                batch_paths = to_extract[i:i + batch_size]
                batch_tensors = []
                valid_paths = []
                for p in batch_paths:
                    try:
                        img = Image.open(p).convert("RGB")
                        batch_tensors.append(transform(img))
                        valid_paths.append(p)
                    except Exception as e:
                        print(f"Error loading {p}: {e}")
                if batch_tensors:
                    batch_x = torch.stack(batch_tensors).to(device)
                    features = dino(batch_x)
                    for path, feat in zip(valid_paths, features.cpu().numpy()):
                        dino_cache[path] = feat
                if (i // batch_size) % 50 == 0:
                    print(f"  Processed {min(i + batch_size, len(to_extract))}/{len(to_extract)}")

        save_cache(dino_cache, DTD_DINO_CACHE)
        del dino
        torch.cuda.empty_cache()
    else:
        print("All DINOv2 embeddings retrieved from cache.")

    print(f"\nDone. Cache contains {len(dino_cache)} embeddings.")
    print(f"Cache saved to: {DTD_DINO_CACHE}")


if __name__ == "__main__":
    main()
