"""Synthetic and bundled-sample checks for the comma10k perception API."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.perception.comma10k import (
    DRIVER_CLASS_NAMES,
    DRIVER_CLASS_RGB,
    ROAD_CLASS_NAMES,
    ROAD_CLASS_RGB,
    UNKNOWN_CLASS_ID,
    decode_mask_rgb,
    group_split_by_route,
    load_image_with_meta,
    load_rgb_image,
    parse_comma10k_filename,
    render_overlay,
    resize_image_and_mask,
    validate_sample_pair,
)

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = yaml.safe_load((_ROOT / "configs" / "comma10k_sample.yaml").read_text(encoding="utf-8"))
_SAMPLE_DIR = _ROOT / _CONFIG["samples"]["subset_dir"]
_SAMPLES = _CONFIG["samples"]["pairs"]
_DONGLE = "0085e9e41513078a"
_TIMESTAMP = "2018-08-19--13-26-08"


def _png_bytes(image: Image.Image, **options: object) -> bytes:
    with BytesIO() as buffer:
        image.save(buffer, format="PNG", **options)
        return buffer.getvalue()


def _mock_png_reads(monkeypatch: pytest.MonkeyPatch, images: dict[Path, bytes]) -> None:
    open_image = Image.open

    def open_png(path: Path) -> Image.Image:
        if path in images:
            return open_image(BytesIO(images[path]))
        return open_image(path)

    monkeypatch.setattr(Image, "open", open_png)


@pytest.mark.parametrize("mode", ["P", "RGBA"])
def test_load_png_preserves_rgb_under_transparency(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    expected = np.array([[ROAD_CLASS_RGB[0], ROAD_CLASS_RGB[4]]], dtype=np.uint8)
    if mode == "P":
        image = Image.new("P", (2, 1))
        image.putpalette([0, 0, 0, *ROAD_CLASS_RGB[0], *ROAD_CLASS_RGB[4]])
        image.putdata([1, 2])
        png = _png_bytes(image, transparency=b"\xff\x00\x40")
    else:
        rgba = np.dstack((expected, np.array([[0, 127]], dtype=np.uint8)))
        png = _png_bytes(Image.fromarray(rgba))
    path = Path("synthetic-mask.png")
    _mock_png_reads(monkeypatch, {path: png})

    rgb, meta = load_image_with_meta(path)

    assert meta == {"path": str(path), "pil_mode": mode, "height": 1, "width": 2}
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb, expected)
    np.testing.assert_array_equal(load_rgb_image(path), expected)


@pytest.mark.parametrize("allow_driver_class", [False, True])
def test_decode_matches_exact_palette_and_reports_unknown(allow_driver_class: bool) -> None:
    unknown_color = (64, 32, 33)
    rgb = np.array([[*DRIVER_CLASS_RGB.values(), ROAD_CLASS_RGB[0], unknown_color]], dtype=np.uint8)

    mask, stats = decode_mask_rgb(rgb, allow_driver_class=allow_driver_class)

    driver_id = 5 if allow_driver_class else UNKNOWN_CLASS_ID
    names = DRIVER_CLASS_NAMES if allow_driver_class else ROAD_CLASS_NAMES
    counts = dict.fromkeys(names, 1)
    counts["road"] = 2
    unknown_colors = [unknown_color] if allow_driver_class else [DRIVER_CLASS_RGB[5], unknown_color]
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask, [[0, 1, 2, 3, 4, driver_id, 0, UNKNOWN_CLASS_ID]])
    assert stats == {
        "total_pixels": 8,
        "unknown_pixel_count": len(unknown_colors),
        "unknown_pixel_ratio": len(unknown_colors) / 8,
        "unique_unknown_rgbs": unknown_colors,
        "class_pixel_counts": counts,
        "class_pixel_ratios": {name: count / 8 for name, count in counts.items()},
    }


def test_decode_caps_reported_colors_but_counts_all_unknown_pixels() -> None:
    unknown_colors = [(0, 0, blue) for blue in range(24)]
    rgb = np.array([[*reversed(unknown_colors), unknown_colors[0]]], dtype=np.uint8)

    mask, stats = decode_mask_rgb(rgb)

    assert np.all(mask == UNKNOWN_CLASS_ID)
    assert stats["unknown_pixel_count"] == 25
    assert stats["unknown_pixel_ratio"] == 1.0
    assert stats["unique_unknown_rgbs"] == unknown_colors[:20]


@pytest.mark.parametrize(
    ("labels", "dtype"),
    [([[0, 4], [255, 1]], np.uint8), ([[-1, 2**40], [255, 1]], np.int64)],
)
def test_resize_preserves_categorical_labels(labels: list[list[int]], dtype: type) -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[:, 1] = 100
    mask = np.array(labels, dtype=dtype)

    resized_image, resized_mask = resize_image_and_mask(image, mask, (4, 6))

    assert resized_image.shape == (4, 6, 3)
    assert resized_image.dtype == np.uint8
    assert 0 < resized_image[0, 2, 0] < 100
    assert resized_mask.dtype == mask.dtype
    np.testing.assert_array_equal(resized_mask, mask.repeat(2, axis=0).repeat(3, axis=1))


def test_resize_rejects_invalid_shape_dtype_and_size() -> None:
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    mask = np.zeros((2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        resize_image_and_mask(image, mask.T, (4, 6))
    with pytest.raises(ValueError, match="integer dtype"):
        resize_image_and_mask(image, mask.astype(float), (4, 6))
    for invalid_size in ((0, 6), (4, -1), (4.5, 6), (4,)):
        with pytest.raises(ValueError, match="positive integers"):
            resize_image_and_mask(image, mask, invalid_size)


def test_overlay_blends_class_colors_and_marks_unknown_in_yellow() -> None:
    image = np.full((1, 3, 3), 20, dtype=np.uint8)
    mask = np.array([[0, 5, UNKNOWN_CLASS_ID]], dtype=np.uint8)

    overlay = render_overlay(image, mask, alpha=0.5)

    assert overlay.shape == image.shape
    assert overlay.dtype == np.uint8
    np.testing.assert_array_equal(overlay, [[[42, 26, 26], [10, 112, 137], [255, 255, 0]]])
    np.testing.assert_array_equal(render_overlay(image, mask, 0)[0, :2], image[0, :2])
    np.testing.assert_array_equal(render_overlay(image, mask, 1)[0, 1], DRIVER_CLASS_RGB[5])


def test_overlay_rejects_invalid_alpha_and_mismatched_shapes() -> None:
    image = np.zeros((1, 2, 3), dtype=np.uint8)
    mask = np.zeros((1, 2), dtype=np.uint8)
    for alpha in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match="alpha"):
            render_overlay(image, mask, alpha)
    with pytest.raises(ValueError, match="shape"):
        render_overlay(image, mask.T)


@pytest.mark.parametrize(
    ("prefix", "frame", "is_official_val9"), [("0000", 864, False), ("h000", 714, False), ("1012", 929, True)]
)
def test_parse_comma10k_filename(prefix: str, frame: int, is_official_val9: bool) -> None:
    filename = f"{prefix}_{_DONGLE}_{_TIMESTAMP}_11_{frame}.png"

    assert parse_comma10k_filename(Path("imgs") / filename) == {
        "filename": filename,
        "prefix": prefix,
        "dongle_id": _DONGLE,
        "route_timestamp": _TIMESTAMP,
        "route_id": f"{_DONGLE}_{_TIMESTAMP}",
        "segment": 11,
        "frame": frame,
        "is_official_val9": is_official_val9,
        "matched": True,
    }


def test_parse_comma10k_filename_falls_back_on_invalid_name() -> None:
    assert parse_comma10k_filename("unrecognized.png") == {
        "filename": "unrecognized.png",
        "prefix": None,
        "dongle_id": None,
        "route_timestamp": None,
        "route_id": None,
        "segment": None,
        "frame": None,
        "is_official_val9": False,
        "matched": False,
    }


def test_route_split_is_deterministic_and_keeps_all_frames_of_each_route_together() -> None:
    unmatched = ["unrecognized.png", "unrecognized9.png"]
    filenames = [
        f"{prefix}_{_DONGLE}_2018-06-{day:02d}--19-47-02_{segment}_{frame}.png"
        for day in range(1, 11)
        for prefix, segment, frame in [("0000", 4, 28), ("h000", 5, 29)]
    ] + unmatched

    splits = group_split_by_route(filenames, val_ratio=0.2, test_ratio=0.2, seed=91)

    assert splits == group_split_by_route(reversed(filenames), val_ratio=0.2, test_ratio=0.2, seed=91)
    assert sorted(filename for split in splits.values() for filename in split) == sorted(filenames)
    assert set(unmatched).issubset(splits["train"])
    routes = {
        split: {parse_comma10k_filename(filename)["route_id"] for filename in names}.difference({None})
        for split, names in splits.items()
    }
    assert {split: len(ids) for split, ids in routes.items()} == {"train": 6, "val": 2, "test": 2}
    assert len(set.union(*routes.values())) == 10


@pytest.mark.parametrize(
    ("val_ratio", "test_ratio"), [(-0.1, 0.0), (0.0, -0.1), (1.0, 0.0), (0.0, 1.0), (0.6, 0.4), (float("nan"), 0.0)]
)
def test_route_split_rejects_invalid_ratios(val_ratio: float, test_ratio: float) -> None:
    with pytest.raises(ValueError, match="val_ratio and test_ratio"):
        group_split_by_route([], val_ratio=val_ratio, test_ratio=test_ratio)


def test_validate_pair_reports_shape_and_color_errors_and_mode_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    image_path = Path("synthetic-image.png")
    mask_path = Path("synthetic-mask.png")
    _mock_png_reads(monkeypatch, {
        image_path: _png_bytes(Image.new("RGB", (2, 1))),
        mask_path: _png_bytes(Image.new("RGBA", (1, 1), (64, 32, 33, 0))),
    })

    report = validate_sample_pair(image_path, mask_path, expected_hw=(1, 2))

    assert report["is_valid"] is False
    assert any("shape mismatch" in error for error in report["errors"])
    assert any("Unexpected mask shape" in error for error in report["errors"])
    assert any("unknown RGB pixels" in error for error in report["errors"])
    assert any("RGBA" in warning for warning in report["warnings"])
    assert report["decode_stats"]["unique_unknown_rgbs"] == [(64, 32, 33)]
    json.dumps(report)


def test_validate_pair_reports_missing_and_unreadable_files(monkeypatch: pytest.MonkeyPatch) -> None:
    image_path = _SAMPLE_DIR / "missing-image.png"
    mask_path = Path("unreadable.png")
    _mock_png_reads(monkeypatch, {mask_path: b"invalid PNG"})

    report = validate_sample_pair(image_path, mask_path)

    assert report["is_valid"] is False
    assert any("Missing image file" in error for error in report["errors"])
    assert any("Could not load mask file" in error for error in report["errors"])
    assert report["decode_stats"] == {}
    assert report["route_meta"]["matched"] is False


def test_palette_and_sample_count_match_config() -> None:
    road_classes = [entry for entry in _CONFIG["classes"] if entry["scope"] == "all"]
    assert ROAD_CLASS_NAMES == tuple(entry["name"] for entry in road_classes)
    assert DRIVER_CLASS_NAMES == tuple(entry["name"] for entry in _CONFIG["classes"])
    assert ROAD_CLASS_RGB == {entry["id"]: tuple(entry["rgb"]) for entry in road_classes}
    assert DRIVER_CLASS_RGB == {entry["id"]: tuple(entry["rgb"]) for entry in _CONFIG["classes"]}
    assert UNKNOWN_CLASS_ID == 255
    assert len(_SAMPLES) == 10


@pytest.mark.parametrize("sample", _SAMPLES, ids=lambda entry: entry["filename"])
def test_real_sample_pair_loads_and_overlays(sample: dict[str, str]) -> None:
    filename = sample["filename"]
    image_path = _SAMPLE_DIR / sample["split_dir"] / filename
    mask_path = _SAMPLE_DIR / sample["mask_dir"] / filename
    expected_hw = (874, 1164)

    report = validate_sample_pair(image_path, mask_path, expected_hw=expected_hw)

    assert report["is_valid"] is True, report["errors"]
    for meta in (report["image_meta"], report["mask_meta"]):
        assert (meta["height"], meta["width"]) == expected_hw
    assert report["route_meta"]["matched"] is True
    stats = report["decode_stats"]
    assert stats["unknown_pixel_count"] == 0
    assert sum(stats["class_pixel_counts"].values()) == 874 * 1164

    image = load_rgb_image(image_path)
    mask, _ = decode_mask_rgb(load_rgb_image(mask_path))
    overlay = render_overlay(image, mask)
    assert image.shape == overlay.shape == (*expected_hw, 3)
    assert image.dtype == overlay.dtype == np.uint8
    assert mask.shape == expected_hw
