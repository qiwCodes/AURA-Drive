"""Offline Depth Anything V2 Small inference for relative inverse depth."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .base import BaseDepthEstimator, _InvalidDepthResult

_LOGGER = logging.getLogger(__name__)
_MODEL_ID = "depth_anything_v2_small"
_DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints/phase02/depth-anything-v2-small-hf"
_PATCH_SIZE = 14
_DEFAULT_INPUT_HW = (518, 518)


class DepthAnythingV2Adapter(BaseDepthEstimator):
    """Predict raw relative inverse depth, where larger values indicate closer surfaces.

    ``input_hw`` is a height/width limit (at least 14 in each dimension).
    With ``None`` the limit is 518 × 518. The limit is rounded down to patch
    multiples, then one uniform scale fits the RGB image inside it, to the
    nearest whole pixel. Edge replication pads only the bottom/right to the
    next patch multiple. The adapter removes that padding in model coordinates
    before bilinear interpolation restores the original frame shape.
    """

    def __init__(
        self,
        checkpoint_path: str | Path = _DEFAULT_CHECKPOINT,
        *,
        device: str | torch.device = "auto",
        input_hw: tuple[int, int] | None = None,
        amp_fp16: bool = True,
        model_id: str = _MODEL_ID,
        model: torch.nn.Module | None = None,
        processor: Callable[..., Mapping[str, torch.Tensor]] | None = None,
    ) -> None:
        super().__init__(model_id=model_id, device=device, input_hw=input_hw)
        if self.input_hw is not None and min(self.input_hw) < _PATCH_SIZE:
            raise ValueError(f"input_hw limits must each be at least {_PATCH_SIZE} pixels")
        if model is None or processor is None:
            if model is not None or processor is not None:
                raise ValueError("Inject both model and processor together")
            checkpoint = Path(checkpoint_path).resolve()
            if not checkpoint.is_dir():
                raise FileNotFoundError(f"Depth checkpoint directory not found: {checkpoint}")
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            processor = AutoImageProcessor.from_pretrained(
                checkpoint, local_files_only=True, trust_remote_code=False,
            )
            model = AutoModelForDepthEstimation.from_pretrained(
                checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            )

        if getattr(getattr(model, "config", None), "depth_estimation_type", "relative") != "relative":
            raise ValueError("DepthAnythingV2Adapter requires a relative inverse-depth model")
        self._model = model.to(device=self.device, dtype=torch.float32).eval()
        self._processor = processor
        self.amp_fp16 = amp_fp16 and self.device.type == "cuda"

    def _prepare_input(self, image_rgb: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        height, width = image_rgb.shape[:2]
        limit_h, limit_w = (size // _PATCH_SIZE * _PATCH_SIZE for size in (self.input_hw or _DEFAULT_INPUT_HW))
        scale = min(limit_h / height, limit_w / width)
        resized_h, resized_w = max(1, round(height * scale)), max(1, round(width * scale))
        resized = image_rgb
        if (resized_h, resized_w) != (height, width):
            resized = cv2.resize(image_rgb, (resized_w, resized_h), interpolation=cv2.INTER_CUBIC)
        pad_h, pad_w = -resized_h % _PATCH_SIZE, -resized_w % _PATCH_SIZE
        if pad_h or pad_w:
            resized = cv2.copyMakeBorder(resized, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        resized = np.require(resized, requirements=["C", "W"])
        pixel_values = self._processor(
            images=resized, return_tensors="pt", do_resize=False, do_pad=False,
        )["pixel_values"]
        if pixel_values.shape != (1, 3, resized_h + pad_h, resized_w + pad_w):
            raise ValueError("Depth processor must preserve the padded RGB image size")
        return pixel_values.to(device=self.device, dtype=torch.float32), (resized_h, resized_w)

    def _predict_aligned(
        self,
        pixel_values: torch.Tensor,
        resized_hw: tuple[int, int],
        original_hw: tuple[int, int],
        *,
        amp_fp16: bool,
    ) -> np.ndarray:
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=amp_fp16):
            output = self._model(pixel_values=pixel_values)
        predicted = output["predicted_depth"] if isinstance(output, Mapping) else output.predicted_depth
        if (not isinstance(predicted, torch.Tensor) or predicted.ndim != 3
                or predicted.shape[0] != 1 or predicted.numel() == 0):
            raise _InvalidDepthResult("predicted_depth must have shape (1, H, W) with positive dimensions")

        depth = predicted.unsqueeze(1).float()
        minimum, maximum = torch.aminmax(depth)
        # Nonzero range detects zero variance without squaring depth values.
        usable = torch.isfinite(depth).all() & (maximum > minimum)
        padded_hw = pixel_values.shape[-2:]
        if depth.shape[-2:] != padded_hw:
            depth = F.interpolate(depth, size=padded_hw, mode="bilinear", align_corners=False)
        resized_h, resized_w = resized_hw
        depth = depth[:, :, :resized_h, :resized_w]
        if resized_hw != original_hw:
            depth = F.interpolate(depth, size=original_hw, mode="bilinear", align_corners=False)
        if amp_fp16:
            minimum, maximum = torch.aminmax(depth)
            usable = usable & torch.isfinite(depth).all() & (maximum > minimum)
        if not usable.item():
            raise _InvalidDepthResult("predicted_depth contains non-finite values or is spatially constant")
        return depth[0, 0].cpu().numpy()

    def _estimate_raw_depth(self, image_rgb: np.ndarray) -> np.ndarray:
        pixel_values, resized_hw = self._prepare_input(image_rgb)
        original_hw = image_rgb.shape[:2]
        if self.amp_fp16:
            try:
                return self._predict_aligned(pixel_values, resized_hw, original_hw, amp_fp16=True)
            except _InvalidDepthResult as exc:
                _LOGGER.warning("FP16 depth failed for %s (%s). Retrying in FP32.", self.model_id, exc)
        return self._predict_aligned(pixel_values, resized_hw, original_hw, amp_fp16=False)


def build_depth_estimator(name: str = _MODEL_ID, **kwargs: Any) -> BaseDepthEstimator:
    """Build the requested local relative-depth backend."""
    if name != _MODEL_ID:
        raise ValueError(f"Unknown depth estimator {name!r}. Supported estimator: {_MODEL_ID}")
    return DepthAnythingV2Adapter(**kwargs)
