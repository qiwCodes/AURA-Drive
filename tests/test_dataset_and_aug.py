"""Exercise synchronized augmentation and Windows multiprocessing on real pairs."""

from __future__ import annotations

import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Subset

from src.perception.comma10k import ROAD_CLASS_RGB, UNKNOWN_CLASS_ID, parse_comma10k_filename
from src.perception.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    Comma10kSegmentationDataset,
    build_dataloader,
    build_transforms,
)

_SAMPLE_ROOT = Path(__file__).resolve().parents[1] / "data" / "samples" / "comma10k"


def test_flip_and_affine_move_image_and_mask_together() -> None:
    height, width = 96, 144
    mask = np.full((height, width), 2, dtype=np.uint8)
    mask[21:65, 24:59] = 4
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[mask == 4, 0] = 255
    image[mask == 2, 1] = 255

    flip, affine = build_transforms((height, width), "train", normalize=False).transforms[:2]
    flip.p = affine.p = 1.0
    affine.scale = {axis: (0.92, 0.92) for axis in ("x", "y")}
    affine.translate_percent = {axis: (0.04, 0.04) for axis in ("x", "y")}
    affine.rotate = (5, 5)
    flipped = flip(image=image, mask=mask)
    np.testing.assert_array_equal(flipped["mask"], mask[:, ::-1])
    np.testing.assert_array_equal(flipped["image"], image[:, ::-1])

    augmented = affine(**flipped)
    assert set(np.unique(augmented["mask"])) == {2, 4, UNKNOWN_CLASS_ID}
    assert augmented["mask"][0, 0] == UNKNOWN_CLASS_ID
    np.testing.assert_array_equal(augmented["image"][0, 0], [0, 0, 0])
    foreground = (augmented["mask"] == 4).astype(np.uint8)
    assert np.where(foreground)[1].mean() > width / 2
    red = augmented["image"][..., 0] >= 128
    # Bilinear RGB and nearest-neighbor labels can differ along the one-pixel boundary.
    kernel = np.ones((3, 3), np.uint8)
    assert np.all(cv2.erode(foreground, kernel) <= red)
    assert np.all(red <= cv2.dilate(foreground, kernel))


@pytest.mark.parametrize("normalize", [True, False])
def test_val_and_test_are_deterministic(normalize: bool) -> None:
    image = np.full((19, 24, 3), 64, dtype=np.uint8)
    mask = np.tile(np.array([0, 1, 2, 3, 4, 255] * 4, dtype=np.uint8), (19, 1))
    val = build_transforms((32, 48), "val", normalize=normalize)
    test = build_transforms((32, 48), "test", normalize=normalize)
    assert isinstance(val.transforms[0], A.Resize)
    assert len(val.transforms) == len(test.transforms) == (2 if normalize else 1)
    reference = val(image=image, mask=mask)
    for transform in (val, test):
        transformed = transform(image=image, mask=mask)
        np.testing.assert_array_equal(transformed["image"], reference["image"])
        np.testing.assert_array_equal(transformed["mask"], reference["mask"])
    assert reference["image"].shape == (32, 48, 3)
    assert set(np.unique(reference["mask"])) == {0, 1, 2, 3, 4, UNKNOWN_CLASS_ID}
    expected = (64 / 255 - np.array(IMAGENET_MEAN)) / IMAGENET_STD if normalize else [64, 64, 64]
    np.testing.assert_allclose(reference["image"][0, 0], expected, atol=1e-6)


@pytest.mark.parametrize("pil_mode", ["P", "RGBA"])
def test_dataset_preserves_unknown_pixels_and_nullable_routes(tmp_path: Path, pil_mode: str) -> None:
    image = np.full((12, 24, 3), 128, dtype=np.uint8)
    mask = np.empty_like(image)
    mask[:, :8] = ROAD_CLASS_RGB[0]
    mask[:, 8:16] = (1, 2, 3)
    mask[:, 16:] = ROAD_CLASS_RGB[3]
    Image.fromarray(image).save(tmp_path / "image.png")
    mask_image = (
        Image.fromarray(mask).quantize(colors=3) if pil_mode == "P"
        else Image.fromarray(np.dstack((mask, np.zeros(mask.shape[:2], dtype=np.uint8))))
    )
    assert mask_image.mode == pil_mode
    mask_image.save(tmp_path / "mask.png")

    entry = {"filename": "legacy.png", "image_relpath": "image.png", "mask_relpath": "mask.png"}
    parsed_name = "0000_device_2018-08-19--13-26-08_11_864.png"
    manifest = tmp_path / "train.json"
    manifest.write_text(json.dumps([entry, {**entry, "filename": parsed_name}]), encoding="utf-8")
    dataset = Comma10kSegmentationDataset(manifest, tmp_path, (12, 24), split="val", normalize=False)
    loader = build_dataloader(dataset, 2, shuffle=False, num_workers=0, pin_memory=False)

    (batch,) = list(loader)
    assert batch["filename"] == [entry["filename"], parsed_name]
    assert batch["route_id"] == [None, parse_comma10k_filename(parsed_name)["route_id"]]
    torch.testing.assert_close(batch["image"], torch.full((2, 3, 12, 24), 128 / 255))
    assert torch.all(batch["mask"][..., :8] == 0)
    assert torch.all(batch["mask"][..., 8:16] == UNKNOWN_CLASS_ID)
    assert torch.all(batch["mask"][..., 16:] == 3)


@pytest.mark.parametrize("num_workers", [0, 1])
def test_seeded_dataloader_on_bundled_pairs(num_workers: int) -> None:
    def load_batch() -> dict:
        dataset = Comma10kSegmentationDataset(_SAMPLE_ROOT / "manifest.json", _SAMPLE_ROOT, (96, 160))
        loader = build_dataloader(
            Subset(dataset, [0, 1, 2]), batch_size=2, shuffle=True, num_workers=num_workers,
            pin_memory=False, seed=314, drop_last=True,
        )
        assert loader.persistent_workers == (num_workers > 0)
        (batch,) = list(loader)
        return batch

    first, second = load_batch(), load_batch()
    assert first["image"].shape == (2, 3, 96, 160)
    assert first["image"].dtype == torch.float32
    assert first["mask"].shape == (2, 96, 160)
    assert first["mask"].dtype == torch.int64
    assert set(first["mask"].unique().tolist()) <= {0, 1, 2, 3, 4, UNKNOWN_CLASS_ID}
    assert all(first["route_id"])
    assert first["filename"] == second["filename"]
    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["mask"], second["mask"])


def test_invalid_split_and_outside_sample_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="split must be"):
        build_transforms((16, 24), split="training")
    with pytest.raises(ValueError, match="two positive integers"):
        build_transforms((0, 24))
    with pytest.raises(ValueError, match="within data_root"):
        Comma10kSegmentationDataset(
            [{"filename": "outside.png", "image_relpath": "../outside.png", "mask_relpath": "mask.png"}], tmp_path
        )
