"""Load a segmentation checkpoint and run offline inference on recorded media."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from inference.visualizer import DEMO_MODES, compose_demo_panel, validate_demo_options
from src.models import build_segmentation_model
from src.perception.comma10k import load_rgb_image
from training.trainer import cuda_autocast, load_checkpoint, load_checkpoint_weights, resolve_device, validate_image_hw

_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
_VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ts", ".webm", ".wmv"}
_VIDEO_STAGES = ("decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "render_ms", "encode_ms")


@dataclass
class PredictionResult:
    """Predictions at the original RGB image size, with timing and model metadata."""

    class_ids: np.ndarray
    confidence: np.ndarray
    probs: np.ndarray | None
    low_confidence_ratio: float
    mean_confidence: float
    class_pixel_ratios: dict[str, float]
    timings_ms: dict[str, float]
    metadata: dict


def _read_rgb(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    try:
        return load_rgb_image(path)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Could not decode image {path}: {exc}") from exc


def _validate_limit(value: int | None, name: str) -> None:
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError(f"{name} must be a positive integer")


def _latency_summary(frames: list[dict]) -> dict[str, dict | None]:
    summary = {}
    for key in (*_VIDEO_STAGES, "total_ms"):
        values = [frame[key] for frame in frames]
        if values:
            p50, p95 = np.percentile(values, [50, 95])
            summary[key] = {"mean": float(np.mean(values)), "p50": float(p50), "p95": float(p95)}
        else:
            summary[key] = None
    return summary


class SegmentationInferenceEngine:
    """Run one frozen Phase 01 model on images, folders, and recorded video."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "auto",
        input_hw: tuple[int, int] | None = None,
        amp_fp16: bool = True,
        low_conf_threshold: float = 0.6,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        checkpoint = load_checkpoint(self.checkpoint_path)
        self.device = resolve_device(device)
        self.input_hw = checkpoint["image_hw"] if input_hw is None else validate_image_hw(input_hw)
        if not 0 <= low_conf_threshold <= 1:
            raise ValueError("low_conf_threshold must be in [0, 1]")
        self.low_conf_threshold = low_conf_threshold
        self.amp_fp16 = amp_fp16 and self.device.type == "cuda"
        self.arch = checkpoint["arch"]
        self.class_names = tuple(checkpoint["class_names"])
        self._mean = np.asarray(checkpoint["imagenet_mean"], dtype=np.float32)
        self._std = np.asarray(checkpoint["imagenet_std"], dtype=np.float32)
        self.model = build_segmentation_model(self.arch, checkpoint["num_classes"], pretrained=False)
        load_checkpoint_weights(self.model, checkpoint)
        self.model.to(self.device).eval()

    def predict_rgb(
        self, image_rgb: np.ndarray, input_hw: tuple[int, int] | None = None, return_probs: bool = False,
    ) -> PredictionResult:
        """Predict on an RGB array with channel values in [0, 255]."""
        if (not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3
                or image_rgb.shape[2] != 3 or not image_rgb.size):
            raise ValueError("image_rgb must be a non-empty (H, W, 3) NumPy array")
        target_hw = self.input_hw if input_hw is None else validate_image_hw(input_hw)
        try:
            return self._predict(image_rgb, target_hw, return_probs)
        except torch.cuda.OutOfMemoryError:
            pass
        # The failed forward's tensor references can be released before clearing the CUDA cache.
        torch.cuda.empty_cache()
        raise RuntimeError("CUDA out of memory during inference. Try a smaller input_hw or use device='cpu'.")

    @torch.inference_mode()
    def _predict(self, image_rgb: np.ndarray, input_hw: tuple[int, int], return_probs: bool) -> PredictionResult:
        started = perf_counter()
        original_hw = image_rgb.shape[:2]
        if image_rgb.dtype != np.uint8:
            if (image_rgb.dtype.kind not in "iuf" or not np.isfinite(image_rgb).all()
                    or image_rgb.min() < 0 or image_rgb.max() > 255):
                raise ValueError("image_rgb must contain numeric RGB channels in [0, 255]")
            image_rgb = image_rgb.astype(np.float32)
        if original_hw != input_hw:
            image_rgb = cv2.resize(image_rgb, input_hw[::-1], interpolation=cv2.INTER_LINEAR)
        normalized = image_rgb.astype(np.float32) / np.float32(255)
        normalized -= self._mean
        normalized /= self._std
        tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0).to(self.device)
        using_cuda = self.device.type == "cuda"
        if using_cuda:
            torch.cuda.synchronize(self.device)
        prepared = perf_counter()

        with cuda_autocast(self.amp_fp16):
            logits = self.model(tensor)
        if using_cuda:
            torch.cuda.synchronize(self.device)
        inferred = perf_counter()

        probabilities = logits[0].softmax(dim=0, dtype=torch.float32)
        confidence, labels = probabilities.max(dim=0)
        class_ids = labels.to(torch.uint8).cpu().numpy()
        confidence_map = confidence.cpu().numpy()
        probs = probabilities.cpu().numpy() if return_probs else None
        if original_hw != input_hw:
            original_size = original_hw[::-1]
            class_ids = cv2.resize(class_ids, original_size, interpolation=cv2.INTER_NEAREST)
            confidence_map = cv2.resize(confidence_map, original_size, interpolation=cv2.INTER_LINEAR)
            if probs is not None:
                probs = np.stack([cv2.resize(channel, original_size, interpolation=cv2.INTER_LINEAR) for channel in probs])
        np.clip(confidence_map, 0, 1, out=confidence_map)
        ratios = np.bincount(class_ids.ravel(), minlength=len(self.class_names)) / class_ids.size
        class_pixel_ratios = dict(zip(self.class_names, ratios.tolist(), strict=True))
        low_confidence_ratio = float(np.count_nonzero(confidence_map < self.low_conf_threshold) / confidence_map.size)
        mean_confidence = float(confidence_map.mean())
        allocated_mib = torch.cuda.memory_allocated(self.device) / 1024**2 if using_cuda else None
        finished = perf_counter()
        return PredictionResult(
            class_ids=class_ids,
            confidence=confidence_map,
            probs=probs,
            low_confidence_ratio=low_confidence_ratio,
            mean_confidence=mean_confidence,
            class_pixel_ratios=class_pixel_ratios,
            timings_ms={
                "preprocess_ms": (prepared - started) * 1000,
                "inference_ms": (inferred - prepared) * 1000,
                "postprocess_ms": (finished - inferred) * 1000,
                "total_ms": (finished - started) * 1000,
            },
            metadata={
                "arch": self.arch,
                "device": str(self.device),
                "input_hw": input_hw,
                "original_hw": original_hw,
                "checkpoint_path": str(self.checkpoint_path),
                "amp_fp16": self.amp_fp16,
                "low_conf_threshold": self.low_conf_threshold,
                "cuda_allocated_mib": allocated_mib,
            },
        )

    def predict_image_file(
        self, image_path: str | Path, input_hw: tuple[int, int] | None = None, return_probs: bool = False,
    ) -> PredictionResult:
        return self.predict_rgb(_read_rgb(Path(image_path)), input_hw=input_hw, return_probs=return_probs)

    def predict_folder(
        self,
        folder_path: str | Path,
        output_dir: str | Path,
        mode: str = "overlay",
        overlay_alpha: float = 0.45,
        max_images: int | None = None,
    ) -> dict:
        validate_demo_options(mode, overlay_alpha)
        _validate_limit(max_images, "max_images")
        source, destination = Path(folder_path), Path(output_dir)
        if not source.is_dir():
            raise FileNotFoundError(f"Image folder not found: {source}")
        if source.resolve() == destination.resolve():
            raise ValueError("Folder output must be separate from the input folder")
        paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES)
        outputs = []
        errors = []
        if not paths:
            errors.append({"path": str(source), "error": "No supported image files found"})
        else:
            destination.mkdir(parents=True, exist_ok=True)
        for path in paths[:max_images]:
            try:
                image = _read_rgb(path)
            except (OSError, ValueError) as exc:
                errors.append({"path": str(path), "error": str(exc)})
                continue
            prediction = self.predict_rgb(image)
            rendered = compose_demo_panel(image, prediction, mode, overlay_alpha)
            target = destination / f"{path.name}.{mode}.png"
            Image.fromarray(rendered).save(target)
            outputs.append(str(target))
        return {"processed": len(outputs), "errors": errors, "outputs": outputs}

    def predict_video(
        self,
        video_path: str | Path,
        output_video_path: str | Path,
        mode: str = "dashboard",
        overlay_alpha: float = 0.45,
        max_frames: int | None = None,
        fps_override: float | None = None,
    ) -> dict:
        validate_demo_options(mode, overlay_alpha)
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
        writer = None
        timings = []
        grabbed_frames = corrupted_frames = 0
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open video {source}. The video is corrupt or its container/codec is unsupported.")
            reported_fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps_override or (reported_fps if math.isfinite(reported_fps) and reported_fps > 0 else 30.0)
            reported_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            expected_frames = int(reported_count) if math.isfinite(reported_count) and reported_count > 0 else 0
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".video-", dir=destination.parent) as staging:
                staged = Path(staging) / destination.name
                try:
                    while max_frames is None or len(timings) < max_frames:
                        frame_started = perf_counter()
                        if not capture.grab():
                            # A backend may stop decoding before its advertised end of stream.
                            corrupted_frames += max(0, expected_frames - grabbed_frames)
                            break
                        grabbed_frames += 1
                        ok, bgr = capture.retrieve()
                        if not ok or bgr is None or not bgr.size or bgr.ndim != 3 or bgr.shape[2] != 3:
                            corrupted_frames += 1
                            continue
                        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        decoded = perf_counter()
                        prediction = self.predict_rgb(image)
                        render_started = perf_counter()
                        live_fps = len(timings) / (frame_started - started) if timings else None
                        panel = compose_demo_panel(
                            image, prediction, mode, overlay_alpha, telemetry={"end_to_end_fps": live_fps},
                        )
                        height, width = panel.shape[:2]
                        # mp4v encoders may truncate odd dimensions. Preserve the last row and column.
                        if height % 2 or width % 2:
                            panel = cv2.copyMakeBorder(panel, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
                        if writer is not None and panel.shape[:2][::-1] != output_wh:
                            panel = cv2.resize(panel, output_wh, interpolation=cv2.INTER_NEAREST)
                        output_bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
                        rendered = perf_counter()
                        if writer is None:
                            output_wh = (panel.shape[1], panel.shape[0])
                            writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*"mp4v"), fps, output_wh)
                            if not writer.isOpened():
                                raise ValueError(f"Could not open MP4 writer for {destination} using mp4v")
                        writer.write(output_bgr)
                        finished = perf_counter()
                        timings.append({
                            "frame_index": grabbed_frames - 1,
                            "decode_ms": (decoded - frame_started) * 1000,
                            **prediction.timings_ms,
                            "render_ms": (rendered - render_started) * 1000,
                            "encode_ms": (finished - rendered) * 1000,
                            "total_ms": (finished - frame_started) * 1000,
                        })
                finally:
                    if writer is not None:
                        writer.release()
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted local segmentation checkpoint")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=DEMO_MODES, default="dashboard")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--alpha", type=float, default=0.45)
    args = parser.parse_args(argv)
    try:
        validate_demo_options(args.mode, args.alpha)
        engine = SegmentationInferenceEngine(args.checkpoint, device=args.device)
        source, destination = args.input, args.output
        if source.is_dir():
            summary = engine.predict_folder(source, destination, args.mode, args.alpha)
        elif source.suffix.lower() in _VIDEO_SUFFIXES:
            summary = engine.predict_video(source, destination, args.mode, args.alpha)
            summary.pop("per_frame_timings")
        else:
            if source.resolve() == destination.resolve():
                raise ValueError("Image output must be separate from the input image")
            image = _read_rgb(source)
            prediction = engine.predict_rgb(image)
            panel = compose_demo_panel(image, prediction, args.mode, args.alpha)
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(panel).save(destination)
            summary = {"output_image_path": str(destination), "timings_ms": prediction.timings_ms}
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
