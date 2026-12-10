"""Detector interface and shared validation for original-frame detections."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from math import ceil, floor, isfinite
from numbers import Integral, Real
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import ArrayLike

from src.contracts import BoundingBoxXYXY, Detection, DetectionResult, ValidityStatus

from .taxonomy import CocoIdScheme, coco_name_for_id, map_to_canonical

if TYPE_CHECKING:
    from .traffic_light import TrafficLightStateClassifier

_LOGGER = logging.getLogger(__name__)


def validate_rgb_frame(image_rgb: np.ndarray) -> np.ndarray:
    """Return the input unchanged or raise ValueError for an invalid RGB frame.

    Empty and non-uint8 frames are rejected. Strided and read-only frames are
    accepted, and callers retain ownership of the data.
    """
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must be a NumPy array shaped (H, W, 3)")
    if min(image_rgb.shape[:2]) == 0:
        raise ValueError("image_rgb must be non-empty")
    if image_rgb.dtype != np.uint8:
        raise ValueError("image_rgb must contain RGB uint8 pixels")
    return image_rgb


def _validate_hw(hw: tuple[int, int], name: str) -> tuple[int, int]:
    if (not isinstance(hw, (tuple, list)) or len(hw) != 2
            or not all(isinstance(size, Integral) and not isinstance(size, bool) and size > 0 for size in hw)):
        raise ValueError(f"{name} must contain two positive integers (height, width)")
    return int(hw[0]), int(hw[1])


def _as_numpy(values: ArrayLike | torch.Tensor) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu()
        return (values.float() if values.dtype == torch.bfloat16 else values).numpy()
    return np.asarray(values)


def _box_array(boxes_xyxy: ArrayLike | torch.Tensor) -> np.ndarray:
    boxes = _as_numpy(boxes_xyxy).astype(np.float64, copy=False)
    if boxes.shape == (0,):
        return boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes_xyxy must have shape (N, 4)")
    return boxes


def restore_boxes_from_letterbox(
    boxes_xyxy: ArrayLike | torch.Tensor,
    orig_hw: tuple[int, int],
    target_hw: tuple[int, int],
    scale: float,
    pad_xy: tuple[float, float],
) -> np.ndarray:
    """Undo uniform resizing and the recorded left/top padding.

    Padding may be asymmetric. The resized image must fit the target after
    rounding its extent to pixels. Coordinates stay unclipped for sanitation.
    """
    orig_h, orig_w = _validate_hw(orig_hw, "orig_hw")
    target_h, target_w = _validate_hw(target_hw, "target_hw")
    if not isinstance(scale, Real) or isinstance(scale, bool) or not isfinite(scale) or scale <= 0:
        raise ValueError("Letterbox scale must be finite and positive")
    if (not isinstance(pad_xy, (tuple, list)) or len(pad_xy) != 2
            or not all(isinstance(pad, Real) and isfinite(pad) and pad >= 0 for pad in pad_xy)):
        raise ValueError("pad_xy must contain finite non-negative left and top offsets")
    pad_x, pad_y = pad_xy
    resized_w, resized_h = orig_w * float(scale), orig_h * float(scale)
    if (not isfinite(resized_w) or not isfinite(resized_h)
            or pad_x + max(1, round(resized_w)) > target_w
            or pad_y + max(1, round(resized_h)) > target_h):
        raise ValueError("Letterbox content and padding must fit within target_hw")
    with np.errstate(over="ignore"):
        return (_box_array(boxes_xyxy) - (pad_x, pad_y, pad_x, pad_y)) / scale


def restore_boxes_from_resize(
    boxes_xyxy: ArrayLike | torch.Tensor,
    orig_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> np.ndarray:
    """Undo separate horizontal and vertical factors for a direct resize."""
    orig_h, orig_w = _validate_hw(orig_hw, "orig_hw")
    target_h, target_w = _validate_hw(target_hw, "target_hw")
    x_scale, y_scale = orig_w / target_w, orig_h / target_h
    with np.errstate(over="ignore"):
        return _box_array(boxes_xyxy) * (x_scale, y_scale, x_scale, y_scale)


def _validate_detection_limits(conf_threshold: float, max_detections: int | None) -> None:
    if (not isinstance(conf_threshold, Real) or isinstance(conf_threshold, bool)
            or not 0 <= conf_threshold <= 1):
        raise ValueError("conf_threshold must be in [0, 1]")
    if max_detections is not None and (
        not isinstance(max_detections, Integral) or isinstance(max_detections, bool) or max_detections < 1
    ):
        raise ValueError("max_detections must be a positive integer")


def sanitize_detections(
    boxes_xyxy: ArrayLike | torch.Tensor,
    scores: ArrayLike | torch.Tensor,
    labels: ArrayLike | torch.Tensor,
    *,
    orig_hw: tuple[int, int],
    model_id: str,
    frame_id: int = 0,
    timestamp: float = 0.0,
    id_to_label: Mapping[int, str] | None = None,
    coco_id_scheme: CocoIdScheme | None = None,
    conf_threshold: float = 0.25,
    max_detections: int | None = None,
    retain_extra_classes: tuple[str, ...] = (),
) -> list[Detection]:
    """Filter, clip, map, and rank model predictions given original-frame boxes.

    Invalid rows are dropped. Output is sorted by descending score, preserving
    input order for ties. The limit applies after taxonomy filtering. When the
    model supplied a name, it is retained verbatim including generated labels.
    """
    height, width = _validate_hw(orig_hw, "orig_hw")
    _validate_detection_limits(conf_threshold, max_detections)
    boxes = _box_array(boxes_xyxy)
    confidences = _as_numpy(scores).astype(np.float64, copy=False)
    class_ids = _as_numpy(labels)
    if confidences.shape != (len(boxes),) or class_ids.shape != (len(boxes),):
        raise ValueError("scores and labels must each have shape (N,) aligned with boxes_xyxy")

    valid = np.isfinite(boxes).all(axis=1) & np.isfinite(confidences)
    clipped = np.clip(boxes, 0.0, (width, height, width, height))
    valid &= (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
    valid &= (confidences >= conf_threshold) & (confidences <= 1.0)
    indices = np.flatnonzero(valid)
    ranked = indices[np.argsort(-confidences[indices], kind="stable")]

    label_names = id_to_label or {}
    detections = []
    for index in ranked:
        label = class_ids[index]
        if not isinstance(label, Real) or not isfinite(label) or label < 0 or label != int(label):
            continue
        class_id = int(label)
        source_name = label_names.get(class_id)
        canonical = map_to_canonical(source_name, class_id, coco_id_scheme=coco_id_scheme,
                                     retain_extra_classes=retain_extra_classes)
        if canonical is None:
            continue
        if not source_name and coco_id_scheme is not None:
            source_name = coco_name_for_id(class_id, coco_id_scheme)
        detections.append(Detection(
            frame_id=frame_id,
            timestamp=timestamp,
            bbox=BoundingBoxXYXY(*clipped[index]),
            canonical_class=canonical,
            source_class_id=class_id,
            source_class_name=source_name or f"LABEL_{class_id}",
            confidence=float(confidences[index]),
            model_id=model_id,
        ))
        if len(detections) == max_detections:
            break
    return detections


class BaseObjectDetector(ABC):
    """Template for detectors that produce boxes in original-frame pixels.

    Initialization errors are raised. At inference time invalid images return
    INVALID, backend failures (including CUDA OOM) return ERROR, and successful
    inference without any retained detections returns a VALID empty result.
    """

    def __init__(
        self,
        model_id: str,
        device: str | torch.device = "auto",
        conf_threshold: float = 0.25,
        *,
        max_detections: int = 100,
        retain_extra_classes: tuple[str, ...] = (),
        traffic_light_classifier: TrafficLightStateClassifier | None = None,
    ) -> None:
        _validate_detection_limits(conf_threshold, max_detections)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("device must select CPU or CUDA")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.model_id = model_id
        self.conf_threshold = conf_threshold
        self.max_detections = max_detections
        self.retain_extra_classes = retain_extra_classes
        self.traffic_light_classifier = traffic_light_classifier
        self._id_to_label: Mapping[int, str] = {}
        self._coco_id_scheme: CocoIdScheme | None = None

    @abstractmethod
    def _predict(self, image_rgb: np.ndarray) -> Mapping[str, torch.Tensor | np.ndarray]:
        """Return aligned boxes, scores, and labels for one original image."""

    def detect(self, image_rgb: np.ndarray, frame_id: int = 0, timestamp: float = 0.0) -> DetectionResult:
        try:
            validate_rgb_frame(image_rgb)
        except ValueError as exc:
            return DetectionResult(frame_id, timestamp, [], self.model_id, ValidityStatus.INVALID,
                                   error_message=str(exc))

        start = perf_counter()
        try:
            detections = self._collect_detections(image_rgb, frame_id, timestamp)
        except Exception as exc:
            details = str(exc)
            cuda_oom = self.device.type == "cuda" and (
                isinstance(exc, torch.cuda.OutOfMemoryError)
                or "cuda out of memory" in details.lower()
                or "cuda error: out of memory" in details.lower()
            )
            if not cuda_oom:
                _LOGGER.exception("Detection failed for %s on frame %s", self.model_id, frame_id)
            error_message = f"{type(exc).__name__}: {details}"
        else:
            return DetectionResult(frame_id, timestamp, detections, self.model_id, ValidityStatus.VALID,
                                   inference_ms=(perf_counter() - start) * 1000)

        if cuda_oom:
            # The inference traceback is out of scope before the cache is cleared.
            error_message = f"CUDA out of memory during inference for {self.model_id} ({details})"
            _LOGGER.warning("%s on frame %s", error_message, frame_id)
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                _LOGGER.exception("Could not clear the CUDA cache for %s", self.model_id)
        return DetectionResult(frame_id, timestamp, [], self.model_id, ValidityStatus.ERROR,
                               inference_ms=(perf_counter() - start) * 1000, error_message=error_message)

    @torch.inference_mode()
    def _collect_detections(self, image_rgb: np.ndarray, frame_id: int, timestamp: float) -> list[Detection]:
        raw = self._predict(image_rgb)
        detections = sanitize_detections(
            raw["boxes"], raw["scores"], raw["labels"],
            orig_hw=image_rgb.shape[:2],
            model_id=self.model_id,
            frame_id=frame_id,
            timestamp=timestamp,
            id_to_label=self._id_to_label,
            coco_id_scheme=self._coco_id_scheme,
            conf_threshold=self.conf_threshold,
            max_detections=self.max_detections,
            retain_extra_classes=self.retain_extra_classes,
        )
        classifier = self.traffic_light_classifier
        if classifier is not None:
            for detection in detections:
                if detection.canonical_class == "traffic_light":
                    x1, y1, x2, y2 = detection.bbox.as_tuple()
                    crop = image_rgb[floor(y1):ceil(y2), floor(x1):ceil(x2)]
                    crop.setflags(write=False)
                    detection.traffic_light = classifier.classify(crop)
        return detections
