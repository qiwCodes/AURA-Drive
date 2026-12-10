"""Estimator interface and display utilities for non-metric inverse depth."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from math import isfinite
from numbers import Integral
from time import perf_counter

import cv2
import numpy as np
import torch

from src.contracts import DEPTH_SEMANTICS_RELATIVE_INVERSE, DepthResult, ValidityStatus

_LOGGER = logging.getLogger(__name__)


class _InvalidDepthResult(ValueError):
    """An input or prediction cannot produce a usable depth map."""


def compute_depth_normalization_metadata(
    raw_depth: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0,
) -> dict[str, float]:
    """Compute display percentiles over finite pixels. Undefined stats are NaN."""
    if not 0 <= low_pct < high_pct <= 100:
        raise ValueError("Percentiles must satisfy 0 <= low_pct < high_pct <= 100")
    depth = np.asarray(raw_depth)
    finite = depth[np.isfinite(depth)].astype(np.float64, copy=False)
    p_low = median = p_high = minimum = maximum = float("nan")
    if finite.size:
        p_low, median, p_high = map(float, np.percentile(finite, (low_pct, 50, high_pct), overwrite_input=True))
        minimum, maximum = float(finite.min()), float(finite.max())
    return {
        "p_low": p_low,
        "p_high": p_high,
        "min": minimum,
        "max": maximum,
        "median": median,
        "finite_ratio": finite.size / depth.size if depth.size else 0.0,
        "low_pct": float(low_pct),
        "high_pct": float(high_pct),
    }


def normalize_depth_for_visualization(
    raw_depth: np.ndarray,
    metadata: Mapping[str, float] | None = None,
    low_pct: float = 2.0,
    high_pct: float = 98.0,
) -> np.ndarray:
    """Create a separate [0, 1] float32 buffer. Invalid values display as zero."""
    if metadata is None:
        metadata = compute_depth_normalization_metadata(raw_depth, low_pct, high_pct)
    depth = np.asarray(raw_depth)
    normalized = np.zeros(depth.shape, dtype=np.float32)
    low, high = float(metadata["p_low"]), float(metadata["p_high"])
    span = high - low
    if isfinite(span) and span > 0:
        finite = np.isfinite(depth)
        clipped = np.clip(depth[finite].astype(np.float64, copy=False), low, high)
        normalized[finite] = (clipped - low) / span
    return normalized


def colorize_relative_depth(
    raw_depth: np.ndarray,
    colormap: int = cv2.COLORMAP_INFERNO,
    metadata: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Return an RGB uint8 display image with magenta marking non-finite depth."""
    normalized = normalize_depth_for_visualization(raw_depth, metadata)
    if normalized.ndim != 2 or not normalized.size:
        raise ValueError("raw_depth must be a non-empty (H, W) depth map")
    gray = np.rint(normalized * 255).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(gray, colormap), cv2.COLOR_BGR2RGB)
    rgb[~np.isfinite(raw_depth)] = (255, 0, 255)
    return rgb


class BaseDepthEstimator(ABC):
    """Produce raw closer-is-higher float32 maps in original-frame coordinates."""

    def __init__(
        self,
        model_id: str,
        device: str | torch.device = "auto",
        input_hw: tuple[int, int] | None = None,
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("device must select CPU or CUDA")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if input_hw is not None and (
            not isinstance(input_hw, (tuple, list)) or len(input_hw) != 2
            or not all(isinstance(size, Integral) and not isinstance(size, bool) and size > 0 for size in input_hw)
        ):
            raise ValueError("input_hw must contain two positive integers (height, width)")
        self.input_hw = None if input_hw is None else (int(input_hw[0]), int(input_hw[1]))
        self.model_id = model_id

    @abstractmethod
    def _estimate_raw_depth(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return the original-frame depth map in the model's raw representation."""

    @torch.inference_mode()
    def estimate(self, image_rgb: np.ndarray, frame_id: int = 0, timestamp: float = 0.0) -> DepthResult:
        start = perf_counter()
        cuda_oom = False
        try:
            if (not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3
                    or image_rgb.shape[2] != 3 or not image_rgb.size or image_rgb.dtype != np.uint8):
                raise _InvalidDepthResult("image_rgb must be a non-empty RGB uint8 array shaped (H, W, 3)")

            raw = self._estimate_raw_depth(image_rgb)
            if not isinstance(raw, np.ndarray) or raw.shape != image_rgb.shape[:2] or raw.dtype.kind not in "fiu":
                raise _InvalidDepthResult("Depth output must be a real array with the original (H, W) shape")
            with np.errstate(over="ignore"):
                raw = raw.astype(np.float32, copy=False)
            metadata = compute_depth_normalization_metadata(raw)
            if metadata["finite_ratio"] != 1.0:
                raise _InvalidDepthResult("Depth output contains non-finite values")
            if metadata["max"] <= metadata["min"]:
                raise _InvalidDepthResult("Depth output is spatially constant")
        except _InvalidDepthResult as exc:
            status, error_message = ValidityStatus.INVALID, str(exc)
        except Exception as exc:
            status = ValidityStatus.ERROR
            details = str(exc)
            cuda_oom = self.device.type == "cuda" and (
                isinstance(exc, torch.cuda.OutOfMemoryError) or "cuda out of memory" in details.lower()
                or "cuda error: out of memory" in details.lower()
            )
            if cuda_oom:
                error_message = f"CUDA out of memory during depth inference for {self.model_id} ({details})"
            else:
                error_message = f"{type(exc).__name__}: {details}"
                _LOGGER.exception("Depth estimation failed for %s on frame %s", self.model_id, frame_id)
        else:
            status, error_message = ValidityStatus.VALID, None

        if status != ValidityStatus.VALID:
            raw, metadata = None, {}
        if cuda_oom:
            # The failed forward's traceback is out of scope before clearing the cache.
            _LOGGER.warning("%s on frame %s", error_message, frame_id)
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                _LOGGER.exception("Could not clear the CUDA cache for %s", self.model_id)

        return DepthResult(
            source_frame_id=frame_id,
            source_timestamp=timestamp,
            relative_depth_map=raw,
            representation_type=DEPTH_SEMANTICS_RELATIVE_INVERSE,
            normalization_metadata=metadata,
            model_id=self.model_id,
            validity_status=status,
            inference_ms=(perf_counter() - start) * 1000,
            error_message=error_message,
        )
