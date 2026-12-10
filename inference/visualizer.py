"""Render comma10k predictions, confidence, and offline demo panels in RGB."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.perception.comma10k import DRIVER_CLASS_RGB, ROAD_CLASS_NAMES, UNKNOWN_CLASS_ID, render_overlay

if TYPE_CHECKING:
    from inference.engine import PredictionResult

DEMO_MODES = ("overlay", "mask", "confidence", "road", "lanes", "movable", "side_by_side", "dashboard")
DISCLAIMER = "Experimental Prediction - Not Safe Driving Guidance"
_FOCUS = {"road": "road", "lanes": "lane_markings", "movable": "movable"}
_PALETTE = np.zeros((UNKNOWN_CLASS_ID + 1, 3), dtype=np.uint8)
_PALETTE[list(DRIVER_CLASS_RGB)] = list(DRIVER_CLASS_RGB.values())
_PALETTE[UNKNOWN_CLASS_ID] = (255, 255, 0)
_BACKGROUND = (19, 25, 33)
_TEXT = (232, 238, 244)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def colorize_mask(class_ids: np.ndarray) -> np.ndarray:
    """Map class IDs to the dataset palette, including yellow for ignored pixels."""
    if class_ids.ndim != 2 or not class_ids.size or not np.issubdtype(class_ids.dtype, np.integer):
        raise ValueError("class_ids must be a non-empty (H, W) integer array")
    unknown = class_ids == UNKNOWN_CLASS_ID
    if np.any((class_ids < 0) | ((class_ids >= len(DRIVER_CLASS_RGB)) & ~unknown)):
        raise ValueError("class_ids must contain comma10k class IDs or 255 for unknown pixels")
    return _PALETTE[class_ids]


def render_segmentation_overlay(image_rgb: np.ndarray, class_ids: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    return render_overlay(image_rgb, class_ids, alpha)


def render_confidence_map(confidence: np.ndarray, low_conf_threshold: float = 0.6) -> np.ndarray:
    """Render a Viridis heatmap with uncertainty highlighted in red."""
    if not 0 <= low_conf_threshold <= 1:
        raise ValueError("low_conf_threshold must be in [0, 1]")
    if (confidence.ndim != 2 or not confidence.size or not np.isfinite(confidence).all()
            or np.any((confidence < 0) | (confidence > 1))):
        raise ValueError("confidence must be a non-empty (H, W) array with values in [0, 1]")
    intensity = np.rint(confidence * 255).astype(np.uint8)
    heatmap = cv2.cvtColor(cv2.applyColorMap(intensity, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    heatmap[confidence < low_conf_threshold] = (255, 72, 51)
    return heatmap


def render_class_focus(
    image_rgb: np.ndarray, class_ids: np.ndarray, focus_classes: tuple[str, ...], alpha: float = 0.55,
) -> np.ndarray:
    unknown = set(focus_classes).difference(ROAD_CLASS_NAMES)
    if unknown:
        raise ValueError(f"Unknown focus classes: {', '.join(sorted(unknown))}")
    overlay = render_segmentation_overlay(image_rgb, class_ids, alpha)
    selected = np.isin(class_ids, [ROAD_CLASS_NAMES.index(name) for name in focus_classes])
    focused = image_rgb.astype(np.uint8, copy=True)
    focused[selected] = overlay[selected]
    return focused


def validate_demo_options(mode: str, alpha: float) -> None:
    if mode not in DEMO_MODES:
        raise ValueError(f"Invalid demo mode {mode!r}. Choose from {', '.join(DEMO_MODES)}")
    if not 0 <= alpha <= 1:
        raise ValueError("overlay_alpha must be in [0, 1]")


def _text(
    canvas: np.ndarray, label: str, x: int, y: int, width: int, scale: float = 0.53,
    color: tuple[int, int, int] = _TEXT,
) -> None:
    text_width = cv2.getTextSize(label, _FONT, scale, 1)[0][0]
    if text_width > width:
        scale *= width / text_width
    cv2.putText(canvas, label, (x, y), _FONT, scale, color, max(1, round(scale)), cv2.LINE_AA)


def _background(height: int, width: int) -> np.ndarray:
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = _BACKGROUND
    return canvas


def _hud_scale(tile_width: int) -> float:
    return max(1.0, min(2.5, tile_width / 360))


def _tile(image: np.ndarray, label: str, hw: tuple[int, int], nearest: bool = False) -> np.ndarray:
    height, width = hw
    hud = _hud_scale(width)
    header_height = round(27 * hud)
    image_height, image_width = image.shape[:2]
    scale = min(height / image_height, width / image_width)
    resized_hw = (max(1, round(image_height * scale)), max(1, round(image_width * scale)))
    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    display = cv2.resize(image, resized_hw[::-1], interpolation=interpolation)
    canvas = _background(height + header_height, width)
    y = header_height + (height - resized_hw[0]) // 2
    x = (width - resized_hw[1]) // 2
    canvas[y:y + resized_hw[0], x:x + resized_hw[1]] = display
    _text(canvas, label, round(9 * hud), round(18 * hud), width - round(18 * hud), scale=0.53 * hud)
    return canvas


def _legend(canvas: np.ndarray, y: int, columns: int, hud: float, include_unknown: bool = False) -> None:
    names = tuple(enumerate(ROAD_CLASS_NAMES))
    if include_unknown:
        names += ((UNKNOWN_CLASS_ID, "Ignored ground truth"),)
    column_width = canvas.shape[1] // columns
    for i, (class_id, name) in enumerate(names):
        x = (i % columns) * column_width + round(9 * hud)
        baseline = y + round((i // columns) * 19 * hud)
        canvas[baseline - round(10 * hud):baseline + round(2 * hud), x:x + round(12 * hud)] = _PALETTE[class_id]
        _text(canvas, name.replace("_", " "), x + round(17 * hud), baseline,
              column_width - round(27 * hud), scale=0.44 * hud)


def _measurement(value: float | None, unit: str) -> str:
    return f"{value:.1f}{unit}" if value is not None else "N/A"


def _dashboard_footer(prediction: PredictionResult, telemetry: Mapping, width: int, legend: bool) -> np.ndarray:
    hud = _hud_scale(width // (2 if legend else 3))
    footer = _background(round((106 if legend else 84) * hud), width)
    metadata = prediction.metadata
    height, input_width = metadata["input_hw"]
    inference_ms = telemetry.get("inference_ms", telemetry.get("latency_ms", prediction.timings_ms.get("inference_ms")))
    total_ms = telemetry.get("total_ms", prediction.timings_ms.get("total_ms"))
    model_fps = telemetry.get("model_only_fps", telemetry.get("fps", 1000 / inference_ms if inference_ms else None))
    end_to_end_fps = telemetry.get("end_to_end_fps")
    vram = telemetry.get("cuda_allocated_mib", metadata.get("cuda_allocated_mib"))
    lines = (
        DISCLAIMER,
        f"{metadata['arch']}  |  {metadata['device'].upper()}  |  Model input {input_width} x {height}",
        f"Inference {_measurement(inference_ms, ' ms')}  |  Prediction {_measurement(total_ms, ' ms')}  |  "
        f"Model FPS {_measurement(model_fps, '')}  |  End-to-end FPS {_measurement(end_to_end_fps, '')}",
        f"VRAM allocated {_measurement(vram, ' MiB')}  |  Mean confidence {prediction.mean_confidence:.1%}  |  "
        f"Low confidence {prediction.low_confidence_ratio:.1%}",
    )
    for i, label in enumerate(lines):
        _text(footer, label, round(9 * hud), round((18 + i * 19) * hud), width - round(18 * hud),
              scale=0.53 * hud, color=(255, 211, 133) if i == 0 else _TEXT)
    if legend:
        _legend(footer, round(95 * hud), len(ROAD_CLASS_NAMES), hud)
    return footer


def compose_demo_panel(
    image_rgb: np.ndarray,
    prediction: PredictionResult,
    mode: str = "dashboard",
    overlay_alpha: float = 0.45,
    ground_truth_ids: np.ndarray | None = None,
    telemetry: Mapping | None = None,
) -> np.ndarray:
    """Compose RGB panels while keeping predicted IDs and ground truth visually separate."""
    validate_demo_options(mode, overlay_alpha)
    image_hw = image_rgb.shape[:2]
    if (image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8 or not image_rgb.size
            or prediction.class_ids.shape != image_hw or prediction.confidence.shape != image_hw):
        raise ValueError("Expected a uint8 RGB image and prediction arrays with matching spatial dimensions")
    ground_truth = None
    if ground_truth_ids is not None:
        if ground_truth_ids.shape != image_hw:
            raise ValueError("ground_truth_ids must match the input image size")
        ground_truth = colorize_mask(ground_truth_ids)

    height, width = image_hw
    tile_width = max(260, min(width, 960))
    hud = _hud_scale(tile_width)
    tile_hw = (max(round(126 * hud), min(height, 540)), tile_width)
    threshold = prediction.metadata.get("low_conf_threshold", 0.6)
    ids = prediction.class_ids
    if mode in {"side_by_side", "dashboard"}:
        original = _tile(image_rgb, "Original", tile_hw)
        overlay = _tile(render_segmentation_overlay(image_rgb, ids, overlay_alpha), "Predicted overlay", tile_hw)
        if mode == "side_by_side" and ground_truth is None:
            return np.hstack((original, overlay))
        mask = _tile(colorize_mask(ids), "Predicted mask", tile_hw, nearest=True)
        if ground_truth is not None:
            truth = _tile(ground_truth, "Ground truth mask", tile_hw, nearest=True)
            top = np.hstack((original, truth, mask))
        else:
            top = np.hstack((original, mask))
        if mode == "side_by_side":
            return top
        heatmap = render_confidence_map(prediction.confidence, threshold)
        confidence = _tile(heatmap, "Confidence (red = low)", tile_hw, nearest=True)
        panels = [overlay, confidence]
        if ground_truth is not None:
            legend = _background(overlay.shape[0], tile_width)
            _text(legend, "Class legend", round(9 * hud), round(18 * hud), tile_width - round(18 * hud), scale=0.53 * hud)
            _legend(legend, round(46 * hud), 1, hud, include_unknown=True)
            panels.append(legend)
        footer = _dashboard_footer(prediction, telemetry or {}, top.shape[1], legend=ground_truth is None)
        return np.vstack((top, np.hstack(panels), footer))

    if mode == "overlay":
        rendered, title = render_segmentation_overlay(image_rgb, ids, overlay_alpha), "Predicted overlay"
    elif mode == "mask":
        rendered, title = colorize_mask(ids), "Predicted mask"
    elif mode == "confidence":
        rendered, title = render_confidence_map(prediction.confidence, threshold), "Predicted confidence"
    else:
        name = _FOCUS[mode]
        rendered, title = render_class_focus(image_rgb, ids, (name,), overlay_alpha), f"Predicted {name.replace('_', ' ')}"
    if ground_truth is None:
        return rendered
    return np.hstack((
        _tile(rendered, title, tile_hw, nearest=mode in {"mask", "confidence"}),
        _tile(ground_truth, "Ground truth mask", tile_hw, nearest=True),
    ))
