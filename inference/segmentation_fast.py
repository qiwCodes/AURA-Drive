"""Fast segmentation of recorded and simulated frames using the Phase 01 model."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from inference.engine import _latency_summary, _validate_limit
from inference.visualizer_v2 import fast_render_segmentation_overlay
from src.contracts import SegmentationResult, ValidityStatus
from src.detection.base import validate_rgb_frame
from src.models import build_segmentation_model
from src.perception.comma10k import ROAD_CLASS_NAMES
from training.trainer import cuda_autocast, load_checkpoint, load_checkpoint_weights, resolve_device, validate_image_hw

DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[1] / "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt"
)
_LOGGER = logging.getLogger(__name__)


class FastSegmentationAdapter:
    """Run a trusted local Phase 01 checkpoint or an injected logits model.

    Checkpoint metadata supplies normalization and classes. An injected model
    uses ImageNet normalization and defaults to the Phase 01 input size and
    comma10k classes. Its output must have shape (1, number of classes, H, W).
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        input_hw: tuple[int, int] | None = None,
        amp_fp16: bool = True,
        low_conf_threshold: float = 0.6,
        *,
        compute_confidence: bool = False,
        model: nn.Module | None = None,
        arch: str | None = None,
        class_names: Sequence[str] | None = None,
    ) -> None:
        if not 0 <= low_conf_threshold <= 1:
            raise ValueError("low_conf_threshold must be in [0, 1]")

        self.checkpoint_path: Path | None = None
        if model is None:
            self.checkpoint_path = DEFAULT_CHECKPOINT_PATH if checkpoint_path is None else Path(checkpoint_path)
            checkpoint = load_checkpoint(self.checkpoint_path)
            arch = checkpoint["arch"]
            class_names = checkpoint["class_names"]
            input_hw = checkpoint["image_hw"] if input_hw is None else input_hw
            mean, std = checkpoint["imagenet_mean"], checkpoint["imagenet_std"]
            model = build_segmentation_model(arch, checkpoint["num_classes"], pretrained=False)
            load_checkpoint_weights(model, checkpoint)
        else:
            arch = "injected" if arch is None else arch
            class_names = ROAD_CLASS_NAMES if class_names is None else class_names
            input_hw = (384, 512) if input_hw is None else input_hw
            # Avoid importing the training dataset and its augmentation stack for injected models.
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

        if (isinstance(class_names, str) or not 1 <= len(class_names) <= 256
                or any(not isinstance(name, str) or not name for name in class_names)):
            raise ValueError("class_names must contain between 1 and 256 non-empty names")
        self.arch = self.model_id = arch
        self.class_names = tuple(class_names)
        self.input_hw = validate_image_hw(input_hw)
        self.device = resolve_device(device)
        self.amp_fp16 = amp_fp16 and self.device.type == "cuda"
        self.compute_confidence = compute_confidence
        self.low_conf_threshold = low_conf_threshold
        self.model = model.to(self.device).eval()
        self._mean = np.asarray(mean, dtype=np.float32)
        self._std = np.asarray(std, dtype=np.float32)
        if self.device.type == "cuda":
            self._mean_t = torch.as_tensor(self._mean, device=self.device).view(3, 1, 1)
            self._std_t = torch.as_tensor(self._std, device=self.device).view(3, 1, 1)

    def predict_frame(
        self,
        image_rgb: np.ndarray,
        frame_id: int = 0,
        timestamp: float = 0.0,
        compute_confidence: bool | None = None,
    ) -> SegmentationResult:
        """Return an original-size class mask and optional confidence statistics.

        Confidence is computed only when requested. The summary is empty and
        the map is None when confidence is bypassed.
        """
        try:
            validate_rgb_frame(image_rgb)
        except ValueError as exc:
            return SegmentationResult(frame_id, timestamp, None, {}, self.model_id, ValidityStatus.INVALID,
                                      error_message=str(exc))

        use_confidence = self.compute_confidence if compute_confidence is None else compute_confidence
        started = perf_counter()
        try:
            mask, confidence, timings = self._predict(image_rgb, compute_confidence=use_confidence)
        except Exception as exc:
            return SegmentationResult(
                frame_id, timestamp, None, {}, self.model_id, ValidityStatus.ERROR,
                inference_ms=(perf_counter() - started) * 1000, error_message=f"{type(exc).__name__}: {exc}",
            )

        summary = {}
        if confidence is not None:
            summary = {
                "mean_confidence": float(confidence.mean()),
                "low_confidence_ratio": float(np.count_nonzero(confidence < self.low_conf_threshold) / confidence.size),
            }
        return SegmentationResult(
            frame_id, timestamp, mask, summary, self.model_id, ValidityStatus.VALID,
            confidence_map=confidence, inference_ms=timings["inference_ms"],
        )

    def _predict(
        self, image: np.ndarray, *, compute_confidence: bool, bgr_input: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, float]]:
        try:
            return self._infer(image, compute_confidence=compute_confidence, bgr_input=bgr_input)
        except RuntimeError as exc:
            detail = str(exc)
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and not (
                self.device.type == "cuda" and (
                    "cuda out of memory" in detail.lower() or "cuda error: out of memory" in detail.lower()
                )
            ):
                raise

        # Release the failed forward's traceback before releasing unused device memory.
        try:
            torch.cuda.empty_cache()
        except Exception:
            _LOGGER.exception("Could not clear the CUDA cache for %s", self.model_id)
        raise RuntimeError(f"CUDA out of memory during segmentation inference for {self.model_id} ({detail})")

    @torch.inference_mode()
    def _infer(
        self, image: np.ndarray, *, compute_confidence: bool, bgr_input: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, float]]:
        started = perf_counter()
        original_hw = image.shape[:2]
        resized = image
        if original_hw != self.input_hw:
            resized = cv2.resize(resized, self.input_hw[::-1], interpolation=cv2.INTER_LINEAR)
        if bgr_input:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        using_cuda = self.device.type == "cuda"
        if using_cuda:
            if not resized.flags.c_contiguous or not resized.flags.writeable:
                resized = resized.copy(order="C")
            tensor = torch.from_numpy(resized).to(self.device, non_blocking=True).permute(2, 0, 1)
            tensor = tensor.float(memory_format=torch.contiguous_format).div_(255.0)
            tensor.sub_(self._mean_t).div_(self._std_t)
            torch.cuda.synchronize(self.device)
        else:
            normalized = resized.astype(np.float32)
            normalized /= np.float32(255)
            normalized -= self._mean
            normalized /= self._std
            tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))
        prepared = perf_counter()

        with cuda_autocast(self.amp_fp16):
            logits = self.model(tensor.unsqueeze(0))
        if using_cuda:
            torch.cuda.synchronize(self.device)
        inferred = perf_counter()
        if logits.ndim != 4 or logits.shape[:2] != (1, len(self.class_names)) or not logits.numel():
            raise ValueError("Segmentation model must return non-empty logits shaped (1, number of classes, H, W)")

        mask = logits[0].argmax(dim=0).to(torch.uint8).cpu().numpy()
        if mask.shape != original_hw:
            mask = cv2.resize(mask, original_hw[::-1], interpolation=cv2.INTER_NEAREST)

        confidence = None
        if compute_confidence:
            confidence = logits[0].softmax(dim=0, dtype=torch.float32).amax(dim=0).cpu().numpy()
            if confidence.shape != original_hw:
                confidence = cv2.resize(confidence, original_hw[::-1], interpolation=cv2.INTER_LINEAR)
            np.clip(confidence, 0, 1, out=confidence)
        return mask, confidence, {
            "preprocess_ms": (prepared - started) * 1000,
            "inference_ms": (inferred - prepared) * 1000,
            "postprocess_ms": (perf_counter() - inferred) * 1000,
        }

    def predict_video_fast(
        self,
        video_path: str | Path,
        output_video_path: str | Path,
        overlay_alpha: float = 0.45,
        max_frames: int | None = None,
        fps_override: float | None = None,
    ) -> dict[str, Any]:
        """Write comma10k overlays in BGR and report Phase 01 video timings."""
        if not 0 <= overlay_alpha <= 1:
            raise ValueError("overlay_alpha must be in [0, 1]")
        _validate_limit(max_frames, "max_frames")
        if fps_override is not None and (not math.isfinite(fps_override) or fps_override <= 0):
            raise ValueError("fps_override must be finite and positive")
        source, destination = Path(video_path), Path(output_video_path)
        if not source.is_file():
            raise FileNotFoundError(f"Video file not found: {source}")
        if destination.suffix.lower() != ".mp4" or source.resolve() == destination.resolve():
            raise ValueError("Video output must be a separate .mp4 file")

        started = perf_counter()
        capture = cv2.VideoCapture(str(source))
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open video {source}. The video is corrupt or its container/codec is unsupported.")
            reported_fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps_override or (reported_fps if math.isfinite(reported_fps) and reported_fps > 0 else 30.0)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".video-", dir=destination.parent) as staging:
                staged = Path(staging) / destination.name
                timings, corrupted_frames = self._write_overlays(capture, staged, fps, overlay_alpha, max_frames)
                if timings:
                    staged.replace(destination)
        finally:
            capture.release()

        elapsed = perf_counter() - started
        model_seconds = sum(frame["inference_ms"] for frame in timings) / 1000
        return {
            "frames_processed": len(timings),
            "corrupted_frames": corrupted_frames,
            "model_only_fps": len(timings) / model_seconds if model_seconds else 0.0,
            "end_to_end_fps": len(timings) / elapsed,
            "latency_summary": _latency_summary(timings),
            "per_frame_timings": timings,
            "output_video_path": str(destination) if timings else None,
            "output_fps": fps,
        }

    def _write_overlays(
        self,
        capture: cv2.VideoCapture,
        staged: Path,
        fps: float,
        alpha: float,
        max_frames: int | None,
    ) -> tuple[list[dict[str, float | int]], int]:
        reported_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        expected_frames = int(reported_count) if math.isfinite(reported_count) and reported_count > 0 else 0
        timings: list[dict[str, float | int]] = []
        grabbed_frames = corrupted_frames = 0
        writer = out_buf = color_buf = None
        try:
            while max_frames is None or len(timings) < max_frames:
                started = perf_counter()
                if not capture.grab():
                    corrupted_frames += max(0, expected_frames - grabbed_frames)
                    break
                grabbed_frames += 1
                ok, bgr = capture.retrieve()
                if (not ok or bgr is None or not bgr.size or bgr.ndim != 3
                        or bgr.shape[2] != 3 or bgr.dtype != np.uint8):
                    corrupted_frames += 1
                    continue
                decoded = perf_counter()
                mask, _, prediction_timings = self._predict(bgr, bgr_input=True, compute_confidence=False)

                render_started = perf_counter()
                if out_buf is None or out_buf.shape != bgr.shape:
                    out_buf = np.empty_like(bgr)
                    color_buf = np.empty_like(bgr)
                output = fast_render_segmentation_overlay(bgr, mask, alpha, bgr_mode=True,
                                                          out_buf=out_buf, color_buf=color_buf)
                height, width = output.shape[:2]
                if height % 2 or width % 2:
                    output = cv2.copyMakeBorder(output, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
                if writer is not None and output.shape[:2][::-1] != output_wh:
                    output = cv2.resize(output, output_wh, interpolation=cv2.INTER_NEAREST)
                rendered = perf_counter()
                if writer is None:
                    output_wh = output.shape[:2][::-1]
                    writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*"mp4v"), fps, output_wh)
                    if not writer.isOpened():
                        raise ValueError(f"Could not open MP4 writer using mp4v for {staged.name}")
                writer.write(output)
                finished = perf_counter()
                timings.append({
                    "frame_index": grabbed_frames - 1,
                    "decode_ms": (decoded - started) * 1000,
                    **prediction_timings,
                    "render_ms": (rendered - render_started) * 1000,
                    "encode_ms": (finished - rendered) * 1000,
                    "total_ms": (finished - started) * 1000,
                })
        finally:
            if writer is not None:
                writer.release()
        return timings, corrupted_frames
