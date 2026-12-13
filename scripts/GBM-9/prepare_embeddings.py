"""Create the ResNet50 and DINOv2 caches used by GBM-9 weak supervision."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

from dataset import (
    PROJECT_ROOT,
    load_dataset,
)

RESNET_CACHE_PATH = PROJECT_ROOT / "data" / "embeddings.pkl"
DINO_CACHE_PATH = PROJECT_ROOT / "data" / "embeddings_dinov2.pkl"


def _relative_key(key: str) -> str:
    marker = "manuscripts/"
    marker_index = key.find(marker)
    if marker_index < 0:
        raise ValueError(f"Embedding cache key does not contain {marker!r}: {key!r}")
    return key[marker_index:]


def _load_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        cache = pickle.load(handle)
    if not isinstance(cache, dict):
        raise ValueError(f"Embedding cache must contain a dictionary: {path}")
    normalized = {}
    for key, value in cache.items():
        relative_key = _relative_key(str(key))
        if relative_key in normalized:
            raise ValueError(f"Duplicate image key after path normalization: {relative_key}")
        normalized[relative_key] = value
    return normalized


def _save_cache(cache: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as handle:
        pickle.dump(cache, handle)
    temporary_path.replace(path)


def _check_image_files(dataset) -> None:
    missing = [image.image.path for image in dataset.images if not Path(image.image.path).is_file()]
    if missing:
        preview = "\n".join(f"  {path}" for path in missing[:10])
        more = f"\n  ... and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"{len(missing)} GBM-9 image files are missing. Check GBM9_IMAGE_ROOT:\n"
            f"{preview}{more}"
        )


def extract_resnet_embeddings(
    image_records,
    cache: dict[str, Any],
    batch_size: int,
) -> dict[str, Any]:
    missing = [image for image in image_records if image.image.name not in cache]
    if not missing:
        return cache

    import tensorflow as tf
    import numpy as np
    from PIL import Image
    from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
    from tensorflow.keras.preprocessing import image as keras_image

    tf.config.set_visible_devices([], "GPU")
    model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    print(f"Extracting ResNet50 features for {len(missing)} images.")
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        batch_arrays = []
        keys = []
        for record in batch:
            with Image.open(record.image.path) as source:
                resized = source.convert("RGB").resize((224, 224))
            batch_arrays.append(keras_image.img_to_array(resized))
            keys.append(record.image.name)
        batch_x = preprocess_input(np.asarray(batch_arrays))
        features = model.predict(batch_x, verbose=0)
        cache.update({key: feature for key, feature in zip(keys, features)})
        print(f"  ResNet50: {min(start + batch_size, len(missing))}/{len(missing)}")
    tf.keras.backend.clear_session()
    return cache


def extract_dinov2_embeddings(
    image_records,
    cache: dict[str, Any],
    batch_size: int,
    device,
) -> dict[str, Any]:
    import torch
    import torchvision.transforms as transforms
    from PIL import Image

    missing = [image for image in image_records if image.image.name not in cache]
    if not missing:
        return cache

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device)
    model.eval()
    transform = transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    print(f"Extracting DINOv2 features for {len(missing)} images on {device}.")
    with torch.no_grad():
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            tensors = []
            keys = []
            for record in batch:
                with Image.open(record.image.path) as source:
                    tensors.append(transform(source.convert("RGB")))
                keys.append(record.image.name)
            features = model(torch.stack(tensors).to(device)).cpu().numpy()
            cache.update({key: feature for key, feature in zip(keys, features)})
            print(f"  DINOv2: {min(start + batch_size, len(missing))}/{len(missing)}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--resnet-cache", type=Path, default=RESNET_CACHE_PATH)
    parser.add_argument("--dinov2-cache", type=Path, default=DINO_CACHE_PATH)
    parser.add_argument("--resnet-batch-size", type=int, default=64)
    parser.add_argument("--dinov2-batch-size", type=int, default=16)
    parser.add_argument("--device", default=None, help="Torch device (defaults to CUDA when available).")
    args = parser.parse_args()
    if args.resnet_batch_size < 1 or args.dinov2_batch_size < 1:
        parser.error("batch sizes must be positive")

    dataset = load_dataset(args.manifest, args.image_root)
    _check_image_files(dataset)
    import torch

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    resnet_cache = extract_resnet_embeddings(
        dataset.images,
        _load_cache(args.resnet_cache),
        args.resnet_batch_size,
    )
    _save_cache(resnet_cache, args.resnet_cache)

    dinov2_cache = extract_dinov2_embeddings(
        dataset.images,
        _load_cache(args.dinov2_cache),
        args.dinov2_batch_size,
        device,
    )
    _save_cache(dinov2_cache, args.dinov2_cache)
    print(f"Saved {len(resnet_cache)} ResNet50 embeddings to {args.resnet_cache}")
    print(f"Saved {len(dinov2_cache)} DINOv2 embeddings to {args.dinov2_cache}")


if __name__ == "__main__":
    main()
