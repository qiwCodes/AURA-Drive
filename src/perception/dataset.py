"""Load comma10k segmentation pairs with synchronized geometric transforms."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from operator import index
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, default_collate, get_worker_info

from src.perception.comma10k import (
    UNKNOWN_CLASS_ID,
    decode_mask_rgb,
    load_rgb_image,
    parse_comma10k_filename,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(
    image_hw: tuple[int, int], split: str = "train", normalize: bool = True
) -> A.Compose:
    """Apply geometry to both targets and photometric transforms to the image."""
    try:
        height, width = map(index, image_hw)
    except (TypeError, ValueError) as exc:
        raise ValueError("image_hw must contain two positive integers") from exc
    if height <= 0 or width <= 0:
        raise ValueError("image_hw must contain two positive integers")
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be 'train', 'val', or 'test'")

    transforms = []
    if split == "train":
        transforms.extend([
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.92, 1.08),
                translate_percent=(-0.04, 0.04),
                rotate=(-5, 5),
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=UNKNOWN_CLASS_ID,
                p=0.5,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.35),
            A.RandomGamma(gamma_limit=(85, 115), p=0.25),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=10, p=0.25),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5)),
                A.MotionBlur(blur_limit=(3, 5)),
                A.GaussNoise(std_range=(0.02, 0.06)),
            ], p=0.2),
        ])
    transforms.append(A.Resize(height, width, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST))
    if normalize:
        transforms.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return A.Compose(transforms, strict=True)


@dataclass(frozen=True)
class _Sample:
    filename: str
    route_id: str | None
    image_path: Path
    mask_path: Path


def _sample_path(root: Path, value: str) -> Path:
    relative = Path(value)
    if relative.anchor or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Expected a relative sample path within data_root, got {value!r}")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Sample path {value!r} resolves outside data_root")
    return resolved


class Comma10kSegmentationDataset(Dataset[dict]):
    """Read road-class PNG pairs and return CHW float32 images and HW int64 masks.

    Unnormalized uint8 images are scaled to [0, 1]. A supplied transform replaces
    the default augmentation, resize, and normalization pipeline.
    """

    def __init__(
        self,
        entries: list[dict] | Path | str,
        data_root: Path | str,
        image_hw: tuple[int, int] = (256, 448),
        split: str = "train",
        transform: A.Compose | None = None,
        normalize: bool = True,
    ) -> None:
        if isinstance(entries, (str, Path)):
            entries = json.loads(Path(entries).read_text(encoding="utf-8"))
            if isinstance(entries, dict):
                entries = entries.get("entries")
        if not isinstance(entries, list):
            raise ValueError("Expected a list of samples in the split manifest")

        root = Path(data_root).resolve()
        self._samples = []
        for i, entry in enumerate(entries):
            for key in ("filename", "image_relpath", "mask_relpath"):
                if not isinstance(entry, dict) or not isinstance(entry.get(key), str) or not entry[key]:
                    raise ValueError(f"Sample {i} requires a non-empty {key}")
            filename = entry["filename"]
            route_id = entry.get("route_id") or parse_comma10k_filename(filename)["route_id"]
            self._samples.append(_Sample(
                filename, route_id,
                _sample_path(root, entry["image_relpath"]),
                _sample_path(root, entry["mask_relpath"]),
            ))
        self.transform = transform if transform is not None else build_transforms(image_hw, split, normalize)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self._samples[idx]
        image = load_rgb_image(sample.image_path)
        mask_rgb = load_rgb_image(sample.mask_path)
        if image.shape != mask_rgb.shape:
            raise ValueError(f"Image and mask size mismatch for {sample.filename}: {image.shape[:2]} vs {mask_rgb.shape[:2]}")
        mask, _ = decode_mask_rgb(mask_rgb)
        transformed = self.transform(image=image, mask=mask)

        image = transformed["image"]
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        image = image.float().div_(255.0) if image.dtype == torch.uint8 else image.float()
        mask = transformed["mask"]
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(np.ascontiguousarray(mask))
        return {
            "image": image.contiguous(),
            "mask": mask.long().contiguous(),
            "filename": sample.filename,
            "route_id": sample.route_id,
        }


def _comma10k_dataset(dataset: Dataset) -> Comma10kSegmentationDataset | None:
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset if isinstance(dataset, Comma10kSegmentationDataset) else None


def _init_worker(worker_id: int) -> None:
    info = get_worker_info()
    if info is None:
        return
    random.seed(info.seed)
    np.random.seed(info.seed % (2**32))
    dataset = _comma10k_dataset(info.dataset)
    if dataset is not None:
        dataset.transform.set_random_seed(info.seed)


def _collate_samples(batch: list[dict]) -> dict:
    return {
        "image": default_collate([sample["image"] for sample in batch]),
        "mask": default_collate([sample["mask"] for sample in batch]),
        "filename": [sample["filename"] for sample in batch],
        "route_id": [sample["route_id"] for sample in batch],
    }


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42,
    drop_last: bool = False,
) -> DataLoader:
    """Seed sampling and augmentation, including in Windows spawn workers."""
    source = _comma10k_dataset(dataset)
    if num_workers == 0 and source is not None:
        source.transform.set_random_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=_init_worker,
        collate_fn=_collate_samples if source is not None else None,
    )
