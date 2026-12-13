import os
import sys
import pickle
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # CLaMM TIFs exceed PIL's default decompression-bomb limit
import torch

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CLAMM_ROOT = os.path.join(PROJECT_ROOT, "data", "CLaMM")
CLAMM_TRAIN_DIR = os.path.join(CLAMM_ROOT, "ICDAR2017_CLaMM_Training")
CLAMM_TEST3_DIR = os.path.join(CLAMM_ROOT, "ICDAR2017_CLaMM_task1_task3")
CLAMM_TEST4_DIR = os.path.join(CLAMM_ROOT, "ICDAR2017_CLaMM_task2_task4")
CLAMM_DINO_CACHE = os.path.join(PROJECT_ROOT, "data", "clamm_embeddings_dinov2.pkl")

IMAGE_EXTS = (".tif", ".tiff", ".jpg", ".jpeg", ".JPG", ".JPEG", ".png")


def collect_images_from_dir(img_dir):
    paths = []
    for fname in sorted(os.listdir(img_dir)):
        if fname.endswith(IMAGE_EXTS):
            paths.append(os.path.join(img_dir, fname))
    return paths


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


def main():
    for d in (CLAMM_TRAIN_DIR, CLAMM_TEST3_DIR, CLAMM_TEST4_DIR):
        if not os.path.isdir(d):
            print(f"Error: directory not found at {d}")
            sys.exit(1)

    train_paths = collect_images_from_dir(CLAMM_TRAIN_DIR)
    test3_paths = collect_images_from_dir(CLAMM_TEST3_DIR)
    test4_paths = collect_images_from_dir(CLAMM_TEST4_DIR)

    print(f"\n=== CLaMM Dataset Statistics ===")
    print(f"Training images:  {len(train_paths)}")
    print(f"Task 3 test images: {len(test3_paths)}")
    print(f"Task 4 test images: {len(test4_paths)}")

    all_paths = train_paths + test3_paths + test4_paths
    print(f"Total images: {len(all_paths)}")

    print("\n=== Extracting DINOv2 CLS Embeddings ===")
    import torchvision.transforms as T

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dino_cache = load_cache(CLAMM_DINO_CACHE)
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
                        print(f"Warning: error loading {p}: {e}")
                if batch_tensors:
                    batch_x = torch.stack(batch_tensors).to(device)
                    features = dino(batch_x)
                    for path, feat in zip(valid_paths, features.cpu().numpy()):
                        dino_cache[path] = feat
                if (i // batch_size) % 50 == 0:
                    print(f"  Processed {min(i + batch_size, len(to_extract))}/{len(to_extract)}")

        save_cache(dino_cache, CLAMM_DINO_CACHE)
        del dino
        torch.cuda.empty_cache()
    else:
        print("All DINOv2 embeddings retrieved from cache.")

    print(f"\nDone. Cache contains {len(dino_cache)} embeddings.")
    print(f"Cache saved to: {CLAMM_DINO_CACHE}")


if __name__ == "__main__":
    main()
