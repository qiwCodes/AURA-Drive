"""Load and audit comma10k semantic segmentation samples."""

from __future__ import annotations

import random
import re
from collections.abc import Iterable
from operator import index
from pathlib import Path

import numpy as np
from PIL import Image

ROAD_CLASS_NAMES = ("road", "lane_markings", "undrivable", "movable", "my_car")
DRIVER_CLASS_NAMES = ROAD_CLASS_NAMES + ("movable_in_my_car",)
ROAD_CLASS_RGB = {
    0: (64, 32, 32),
    1: (255, 0, 0),
    2: (128, 128, 96),
    3: (0, 255, 102),
    4: (204, 0, 255),
}
DRIVER_CLASS_RGB = {**ROAD_CLASS_RGB, 5: (0, 204, 255)}
UNKNOWN_CLASS_ID = 255

_UNKNOWN_RGB = (255, 255, 0)
_MAX_UNKNOWN_COLORS = 20
_FILENAME_PATTERN = re.compile(
    r"(?P<prefix>[a-z0-9]+)_(?P<dongle_id>[a-z0-9]+)_"
    r"(?P<route_timestamp>\d{4}-\d{2}-\d{2}--\d{2}-\d{2}-\d{2})_"
    r"(?P<segment>\d+)_(?P<frame>\d+)\.png",
    re.ASCII | re.IGNORECASE,
)


def load_image_with_meta(path: str | Path) -> tuple[np.ndarray, dict]:
    """Expand a PNG to RGB and keep its original PIL mode and dimensions."""
    with Image.open(path) as image:
        width, height = image.size
        meta = {"path": str(path), "pil_mode": image.mode, "height": height, "width": width}
        if image.mode == "P" and "transparency" in image.info:
            image = image.convert("RGBA")
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    return rgb, meta


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load a PNG as an H × W × 3 uint8 RGB array."""
    rgb, _ = load_image_with_meta(path)
    return rgb


def _as_rgb8(rgb: np.ndarray, name: str) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3)")
    if rgb.dtype == np.uint8:
        return rgb
    if not np.issubdtype(rgb.dtype, np.integer) or (
        rgb.size and (rgb.min() < 0 or rgb.max() > 255)
    ):
        raise ValueError(f"{name} must contain integer RGB channels in [0, 255]")
    return rgb.astype(np.uint8)


def decode_mask_rgb(mask_rgb: np.ndarray, allow_driver_class: bool = False) -> tuple[np.ndarray, dict]:
    """Decode exact palette colors and report counts over all mask pixels."""
    mask_rgb = _as_rgb8(mask_rgb, "mask_rgb")
    class_names = DRIVER_CLASS_NAMES if allow_driver_class else ROAD_CLASS_NAMES
    palette = DRIVER_CLASS_RGB if allow_driver_class else ROAD_CLASS_RGB

    # Pack RGB into 24 bits so palette matching and the unknown-color audit use scalar arrays.
    colors = mask_rgb[..., 0].astype(np.uint32) << 16
    colors |= mask_rgb[..., 1].astype(np.uint32) << 8
    colors |= mask_rgb[..., 2]
    mask_ids = np.full(colors.shape, UNKNOWN_CLASS_ID, dtype=np.uint8)
    class_pixel_counts: dict[str, int] = {}
    for class_id, (red, green, blue) in palette.items():
        matches = colors == ((red << 16) | (green << 8) | blue)
        mask_ids[matches] = class_id
        class_pixel_counts[class_names[class_id]] = int(np.count_nonzero(matches))

    total_pixels = mask_ids.size
    unknown_pixel_count = total_pixels - sum(class_pixel_counts.values())
    unknown_colors = []
    if unknown_pixel_count:
        unique_colors = np.unique(colors[mask_ids == UNKNOWN_CLASS_ID])[:_MAX_UNKNOWN_COLORS]
        unknown_colors = [
            (color >> 16, (color >> 8) & 255, color & 255) for color in unique_colors.tolist()
        ]

    return mask_ids, {
        "total_pixels": total_pixels,
        "unknown_pixel_count": unknown_pixel_count,
        "unknown_pixel_ratio": unknown_pixel_count / total_pixels if total_pixels else 0.0,
        "unique_unknown_rgbs": unknown_colors,
        "class_pixel_counts": class_pixel_counts,
        "class_pixel_ratios": {
            name: count / total_pixels if total_pixels else 0.0
            for name, count in class_pixel_counts.items()
        },
    }


def _validate_mask_geometry(image_rgb: np.ndarray, mask_ids: np.ndarray) -> None:
    if mask_ids.shape != image_rgb.shape[:2] or not mask_ids.size:
        raise ValueError("mask_ids must have non-empty shape (H, W) matching image_rgb")
    if not np.issubdtype(mask_ids.dtype, np.integer):
        raise ValueError("mask_ids must have an integer dtype")


def resize_image_and_mask(
    image_rgb: np.ndarray, mask_ids: np.ndarray, target_hw: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Resize RGB and categorical labels to (height, width), keeping the mask dtype."""
    image_rgb = _as_rgb8(image_rgb, "image_rgb")
    _validate_mask_geometry(image_rgb, mask_ids)
    try:
        height, width = map(index, target_hw)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_hw must contain two positive integers") from exc
    if height <= 0 or width <= 0:
        raise ValueError("target_hw must contain two positive integers")

    size = (width, height)
    image = Image.fromarray(image_rgb).resize(size, resample=Image.Resampling.BILINEAR)
    if mask_ids.dtype == np.uint8:
        mask = Image.fromarray(mask_ids).resize(size, resample=Image.Resampling.NEAREST)
        return np.array(image), np.array(mask)

    # PIL supports signed 32-bit images. Dense indices preserve wider label values losslessly.
    labels, indices = np.unique(mask_ids, return_inverse=True)
    index_image = Image.fromarray(indices.reshape(mask_ids.shape).astype(np.int32))
    resized_indices = index_image.resize(size, resample=Image.Resampling.NEAREST)
    return np.array(image), labels[np.asarray(resized_indices)]


def render_overlay(image_rgb: np.ndarray, mask_ids: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend class colors with RGB and draw unknown pixels in solid yellow."""
    image_rgb = _as_rgb8(image_rgb, "image_rgb")
    _validate_mask_geometry(image_rgb, mask_ids)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")

    unknown = mask_ids == UNKNOWN_CLASS_ID
    if np.any((mask_ids < 0) | ((mask_ids >= len(DRIVER_CLASS_NAMES)) & ~unknown)):
        raise ValueError("mask_ids must contain comma10k class IDs (0–5) or 255 for unknown")

    palette = np.zeros((UNKNOWN_CLASS_ID + 1, 3), dtype=np.uint8)
    palette[list(DRIVER_CLASS_RGB)] = list(DRIVER_CLASS_RGB.values())
    overlay = np.array(Image.blend(Image.fromarray(image_rgb), Image.fromarray(palette[mask_ids]), alpha))
    overlay[unknown] = _UNKNOWN_RGB
    return overlay


def parse_comma10k_filename(filename: str | Path) -> dict:
    """Parse a basename and flag the legacy validation suffix independently of the route."""
    name = Path(filename).name
    match = _FILENAME_PATTERN.fullmatch(name)
    fields = match.groupdict() if match else {}
    return {
        "filename": name,
        "prefix": fields.get("prefix"),
        "dongle_id": fields.get("dongle_id"),
        "route_timestamp": fields.get("route_timestamp"),
        "route_id": f"{fields['dongle_id']}_{fields['route_timestamp']}" if match else None,
        "segment": int(fields["segment"]) if match else None,
        "frame": int(fields["frame"]) if match else None,
        "is_official_val9": name.lower().endswith("9.png"),
        "matched": match is not None,
    }


def group_split_by_route(
    filenames: Iterable[str | Path], val_ratio: float = 0.1, test_ratio: float = 0.1, seed: int = 42
) -> dict[str, list[str]]:
    """Shuffle whole routes and floor the holdout sizes by route count.

    Files without a parsed route are kept together in train.
    """
    if not (0 <= val_ratio < 1 and 0 <= test_ratio < 1 and val_ratio + test_ratio < 1):
        raise ValueError("val_ratio and test_ratio must be in [0, 1) and sum to less than 1")

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    routes: dict[str, list[str]] = {}
    for filename in sorted(map(str, filenames)):
        route_id = parse_comma10k_filename(filename)["route_id"]
        if route_id is None:
            splits["train"].append(filename)
        else:
            routes.setdefault(route_id, []).append(filename)

    route_ids = sorted(routes)
    random.Random(seed).shuffle(route_ids)
    val_end = int(len(route_ids) * val_ratio)
    test_end = val_end + int(len(route_ids) * test_ratio)
    for split, assigned_routes in (
        ("val", route_ids[:val_end]),
        ("test", route_ids[val_end:test_end]),
        ("train", route_ids[test_end:]),
    ):
        for route_id in assigned_routes:
            splits[split].extend(routes[route_id])
    return splits


def _load_sample_file(path: Path, role: str, errors: list[str]) -> tuple[np.ndarray | None, dict]:
    try:
        return load_image_with_meta(path)
    except FileNotFoundError:
        errors.append(f"Missing {role} file: {path}")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        errors.append(f"Could not load {role} file {path}: {exc}")
    return None, {}


def validate_sample_pair(
    image_path: str | Path,
    mask_path: str | Path,
    expected_hw: tuple[int, int] | None = None,
    allow_driver_class: bool = False,
) -> dict:
    """Audit both files and return a JSON-serializable report with errors and warnings."""
    image_path, mask_path = Path(image_path), Path(mask_path)
    errors: list[str] = []
    warnings: list[str] = []
    image, image_meta = _load_sample_file(image_path, "image", errors)
    mask, mask_meta = _load_sample_file(mask_path, "mask", errors)
    image_hw = image.shape[:2] if image is not None else None
    mask_hw = mask.shape[:2] if mask is not None else None

    if image_hw is not None and mask_hw is not None and image_hw != mask_hw:
        errors.append(f"Image and mask shape mismatch: image {image_hw}, mask {mask_hw}")
    if expected_hw is not None:
        for role, hw in (("image", image_hw), ("mask", mask_hw)):
            if hw is not None and hw != expected_hw:
                errors.append(f"Unexpected {role} shape {hw}, expected {expected_hw}")

    decode_stats: dict = {}
    if mask is not None:
        if mask_meta["pil_mode"] != "RGB":
            warnings.append(f"Mask PIL mode {mask_meta['pil_mode']} was converted to RGB")
        _, decode_stats = decode_mask_rgb(mask, allow_driver_class=allow_driver_class)
        if decode_stats["unknown_pixel_count"]:
            errors.append(f"Mask contains {decode_stats['unknown_pixel_count']} unknown RGB pixels")

    return {
        "image_path": str(image_path),
        "mask_path": str(mask_path),
        "image_meta": image_meta,
        "mask_meta": mask_meta,
        "decode_stats": decode_stats,
        "route_meta": parse_comma10k_filename(image_path.name),
        "is_valid": not errors,
        "errors": errors,
        "warnings": warnings,
    }
