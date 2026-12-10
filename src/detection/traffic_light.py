"""Experimental photometric classifier for localized traffic-light crops."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import cv2
import numpy as np

from src.contracts import TrafficLightAssessment, TrafficLightState

_ACTIVE_STATES = (TrafficLightState.RED, TrafficLightState.YELLOW, TrafficLightState.GREEN)
_BULB_POSITIONS = (1 / 6, 1 / 2, 5 / 6)


@dataclass(frozen=True)
class TrafficLightStateClassifier:
    """Score visible bulb colors in RGB crops using HSV and relative position.

    Thresholds for saturation and value use the OpenCV uint8 range [0, 255].
    Confidence is a heuristic. The assessment describes only the crop's
    appearance and carries no information about which lanes a light governs.
    """

    min_side_px: int = 10
    min_area_px: int = 140
    max_aspect_ratio: float = 5.0
    white_min_value: int = 240
    white_max_saturation: int = 35
    max_white_fraction: float = 0.60
    min_saturation: int = 90
    min_value: int = 140
    min_lit_fraction: float = 0.02
    min_dominance: float = 0.65
    min_margin: float = 0.20
    min_confidence: float = 0.55
    off_max_value: int = 65

    def __post_init__(self) -> None:
        for name in ("min_side_px", "min_area_px"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isfinite(self.max_aspect_ratio) or self.max_aspect_ratio < 1:
            raise ValueError("max_aspect_ratio must be finite and at least one")
        for name in ("white_min_value", "white_max_saturation", "min_saturation", "min_value", "off_max_value"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or isinstance(value, bool) or not 0 <= value <= 255:
                raise ValueError(f"{name} must be an integer in [0, 255]")
        for name in ("max_white_fraction", "min_lit_fraction", "min_dominance", "min_margin", "min_confidence"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

    def classify(self, crop_rgb: np.ndarray) -> TrafficLightAssessment:
        """Assess a localized ``(H, W, 3)`` uint8 crop without modifying it."""
        crop_hw = crop_rgb.shape[:2] if isinstance(crop_rgb, np.ndarray) and crop_rgb.ndim >= 2 else (0, 0)
        if (not isinstance(crop_rgb, np.ndarray) or crop_rgb.ndim != 3
                or crop_rgb.shape[2] != 3 or crop_rgb.dtype != np.uint8):
            return TrafficLightAssessment(TrafficLightState.UNKNOWN, 0.0, "invalid_crop", crop_hw)
        height, width = crop_hw
        if min(crop_hw) < self.min_side_px or height * width < self.min_area_px:
            return TrafficLightAssessment(TrafficLightState.UNKNOWN, 0.0, "crop_too_small", crop_hw)
        if max(crop_hw) / min(crop_hw) > self.max_aspect_ratio:
            return TrafficLightAssessment(TrafficLightState.UNKNOWN, 0.0, "ambiguous_aspect_or_occluded", crop_hw)

        hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
        hue, saturation, value = np.moveaxis(hsv, -1, 0)
        near_white = (value > self.white_min_value) & (saturation < self.white_max_saturation)
        if float(near_white.mean()) > self.max_white_fraction:
            return TrafficLightAssessment(TrafficLightState.UNKNOWN, 0.0, "overexposed", crop_hw)

        lit = (saturation >= self.min_saturation) & (value >= self.min_value)
        color_masks = ((hue <= 10) | (hue >= 170), (hue >= 15) & (hue <= 38), (hue >= 39) & (hue <= 96))
        max_value = int(value.max())
        if not lit.any() and max_value <= self.off_max_value:
            return TrafficLightAssessment(TrafficLightState.OFF, 1.0 - max_value / 255, "dark_no_lit_pixels", crop_hw)

        vertical = height >= width
        axis_length = height if vertical else width
        positions = (np.arange(axis_length, dtype=np.float32) + 0.5) / axis_length
        brightness = value.astype(np.float32) / 255
        scores = []
        fractions = []
        for position, mask in zip(_BULB_POSITIONS, color_masks, strict=True):
            active_pixels = lit & mask
            # Give greatest weight to the expected bulb position along the long axis.
            spatial = np.clip(1 - 1.5 * np.abs(positions - position), 0, 1)
            weight = spatial[:, None] if vertical else spatial[None, :]
            fractions.append(float(active_pixels.mean()))
            scores.append(float(np.mean(brightness * active_pixels * weight, dtype=np.float64)))

        winner, runner_up = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]
        total_score = sum(scores)
        if total_score > 0 and fractions[winner] >= self.min_lit_fraction:
            dominance = scores[winner] / total_score
            margin = (scores[winner] - scores[runner_up]) / total_score
            confidence = dominance * scores[winner] / fractions[winner]
            if dominance >= self.min_dominance and margin >= self.min_margin and confidence >= self.min_confidence:
                return TrafficLightAssessment(_ACTIVE_STATES[winner], confidence, "dominant_lit_bulb", crop_hw)
        return TrafficLightAssessment(TrafficLightState.UNKNOWN, 0.0, "ambiguous_or_low_confidence", crop_hw)
