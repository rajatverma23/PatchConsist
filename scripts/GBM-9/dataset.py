"""Standalone GBM-9 dataset manifest reader."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "gbm9_manifest.json"
DEFAULT_IMAGE_ROOT = PROJECT_ROOT / "media"
MANIFEST_VERSION = 1


@dataclass(frozen=True)
class ImageFile:
    path: str
    name: str


@dataclass(frozen=True)
class Manuscript:
    id: int
    title: str


@dataclass
class DatasetImage:
    pk: int
    image: ImageFile
    metadata: dict[str, Any]
    manuscript: Manuscript
    is_gold: bool = False
    gold_label: str | None = None

    @property
    def id(self) -> int:
        return self.pk


@dataclass(frozen=True)
class DatasetLabel:
    id: int
    name: str


@dataclass(frozen=True)
class GoldAnnotation:
    image: DatasetImage
    label: DatasetLabel


@dataclass
class ExperimentDataset:
    name: str
    labels: list[DatasetLabel]
    images: list[DatasetImage]
    manifest_path: Path

    def gold_annotations(self, split: str | None = None) -> list[GoldAnnotation]:
        labels_by_name = {label.name: label for label in self.labels}
        annotations = []
        for image in self.images:
            if not image.is_gold or (split and image.metadata.get("split") != split):
                continue
            if image.gold_label is None:
                raise ValueError(f"Gold image {image.pk} has no gold_label in the manifest")
            try:
                label = labels_by_name[image.gold_label]
            except KeyError as exc:
                raise ValueError(
                    f"Gold image {image.pk} references unknown class {image.gold_label!r}"
                ) from exc
            annotations.append(GoldAnnotation(image=image, label=label))
        return annotations


def _default_manifest() -> Path:
    return Path(os.environ.get("GBM9_MANIFEST", DEFAULT_MANIFEST_PATH)).expanduser().resolve()


def _default_image_root() -> Path:
    configured_root = os.environ.get("GBM9_IMAGE_ROOT")
    if configured_root:
        return Path(configured_root).expanduser().resolve()
    if DEFAULT_IMAGE_ROOT.is_dir():
        return DEFAULT_IMAGE_ROOT
    alternate_root = PROJECT_ROOT / "data" / "media"
    return alternate_root if alternate_root.is_dir() else DEFAULT_IMAGE_ROOT


def load_dataset(
    manifest_path: str | os.PathLike[str] | None = None,
    image_root: str | os.PathLike[str] | None = None,
) -> ExperimentDataset:
    """Load image metadata and labels without importing Django."""
    manifest = Path(manifest_path).expanduser().resolve() if manifest_path else _default_manifest()
    root = Path(image_root).expanduser().resolve() if image_root else _default_image_root()
    if not manifest.is_file():
        raise FileNotFoundError(
            f"GBM-9 manifest not found: {manifest}. "
            "Create it with export_dataset_manifest.py or set GBM9_MANIFEST."
        )

    with manifest.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("version") != MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported GBM-9 manifest version {payload.get('version')!r}; "
            f"expected {MANIFEST_VERSION}"
        )

    labels = [
        DatasetLabel(id=int(item["id"]), name=str(item["name"]))
        for item in sorted(payload["classes"], key=lambda item: int(item["id"]))
    ]
    labels_by_name = {label.name for label in labels}
    images = []
    for item in sorted(payload["images"], key=lambda record: int(record["id"])):
        relative_path = str(item["path"])
        image_path = Path(relative_path)
        if not image_path.is_absolute():
            image_path = root / image_path
        metadata = item.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError(f"Image {item['id']} metadata must be a JSON object")
        is_gold = item.get("is_gold", False)
        if not isinstance(is_gold, bool):
            raise ValueError(f"Image {item['id']} is_gold must be a boolean")
        gold_label = item.get("gold_label")
        if gold_label is not None and not isinstance(gold_label, str):
            raise ValueError(f"Image {item['id']} gold_label must be a string or null")
        if gold_label is not None and gold_label not in labels_by_name:
            raise ValueError(f"Image {item['id']} references unknown class {gold_label!r}")
        images.append(
            DatasetImage(
                pk=int(item["id"]),
                image=ImageFile(path=str(image_path), name=relative_path),
                metadata=metadata,
                manuscript=Manuscript(
                    id=int(item["manuscript_id"]),
                    title=str(item.get("manuscript_title", "")),
                ),
                is_gold=is_gold,
                gold_label=gold_label,
            )
        )

    return ExperimentDataset(
        name=str(payload["project"]),
        labels=labels,
        images=images,
        manifest_path=manifest,
    )


def save_dataset(dataset: ExperimentDataset) -> None:
    """Persist split and gold-label updates to the dataset's manifest."""
    payload = {
        "version": MANIFEST_VERSION,
        "project": dataset.name,
        "classes": [{"id": label.id, "name": label.name} for label in dataset.labels],
        "images": [
            {
                "id": image.pk,
                "manuscript_id": image.manuscript.id,
                "manuscript_title": image.manuscript.title,
                "path": image.image.name,
                "metadata": image.metadata,
                "is_gold": image.is_gold,
                "gold_label": image.gold_label,
            }
            for image in dataset.images
        ],
    }
    dataset.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = dataset.manifest_path.with_suffix(dataset.manifest_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary_path.replace(dataset.manifest_path)

