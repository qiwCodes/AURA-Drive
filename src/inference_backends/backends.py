"""Phase 07 model adapters with shared RGB and explicit provider selection."""

from __future__ import annotations

import json
import logging
from math import ceil, floor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.contracts import DEPTH_SEMANTICS_RELATIVE_INVERSE, DepthResult, DetectionResult, SegmentationResult, ValidityStatus
from src.depth.base import _InvalidDepthResult, compute_depth_normalization_metadata
from src.detection.base import _validate_detection_limits, sanitize_detections, validate_rgb_frame
from src.detection.traffic_light import TrafficLightStateClassifier

from .compatibility import bootstrap_cuda_and_trt_dlls, load_tensorrt_module
from .contracts import BackendProvenance, BackendUnavailableError, InferenceBackendKind, PrecisionFormat
from .exporters import (
    ARTIFACT_REVISION, CHECKPOINTS, DEFAULT_EXPORT_DIR, INPUT_SHAPES, MODEL_IDS, OUTPUT_NAMES, SEGMENTATION_SHA256,
    _DepthOutputs, _DetectionOutputs, _load_hf_model, _segmentation_model,
    artifact_path, checkpoint_weights, sha256_file,
)

_LOGGER = logging.getLogger(__name__)
_CUDA_EP = "CUDAExecutionProvider"
_TORCH_TYPES = {"float": torch.float32, "float16": torch.float16}
_NUMPY_TYPES = {torch.float32: np.float32, torch.float16: np.float16}
_IMAGE_MEAN = (0.485, 0.456, 0.406)
_IMAGE_STD = (0.229, 0.224, 0.225)


class _OnnxCudaRunner:
    provider = _CUDA_EP

    def __init__(
        self, path: Path, device: torch.device, output_names: tuple[str, ...] | None = None, *,
        initial_hw: tuple[int, int] | None = None,
    ) -> None:
        bootstrap_cuda_and_trt_dlls()
        import onnxruntime as ort

        if _CUDA_EP not in ort.get_available_providers():
            raise BackendUnavailableError(f"{_CUDA_EP} is unavailable")
        self.ort = ort
        self.path = path
        self.device = device
        self.device_index = torch.cuda.current_device() if device.index is None else device.index
        self.output_names = output_names
        self.stream = None
        self._closed = False
        self.session = None
        self._open_session(initial_hw)

    def _open_session(self, hw: tuple[int, int] | None) -> None:
        if self.session is not None:
            torch.cuda.synchronize(self.device)
            self.input, self.outputs = None, ()
            self.session = None
        options = self.ort.SessionOptions()
        options.intra_op_num_threads = 1
        # Specialize dynamic depth dimensions so ORT folds CPU-preferred shape nodes.
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        if hw is not None:
            options.add_free_dimension_override_by_name("height", hw[0])
            options.add_free_dimension_override_by_name("width", hw[1])
        # Use ORT's internal CUDA stream: passing a PyTorch-owned user_compute_stream causes
        # ORT 1.26.0 on Windows to abort during CUDAExecutionProvider teardown after cuDNN runs.
        session = self.ort.InferenceSession(
            str(self.path), sess_options=options,
            providers=[(_CUDA_EP, {"device_id": self.device_index})],
        )
        session.disable_fallback()
        if session.get_providers()[:1] != [_CUDA_EP]:
            raise BackendUnavailableError(f"ORT active providers are {session.get_providers()}")
        (self.input,) = session.get_inputs()
        outputs = {output.name: output for output in session.get_outputs()}
        if self.output_names is not None and set(self.output_names) != outputs.keys():
            raise ValueError(f"Unexpected ONNX output names: {list(outputs)}")
        self.outputs = tuple(outputs[name] for name in (self.output_names or tuple(outputs)))
        self.bound_hw = hw
        self.session = session

    def __call__(self, pixels: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self._closed:
            raise RuntimeError("ONNX Runtime session is closed")
        if pixels.device.type != "cuda" or (pixels.device.index or 0) != self.device_index:
            raise ValueError("ONNX Runtime IOBinding requires input on its CUDA device")
        if self.session is None or (self.bound_hw is not None and pixels.shape[-2:] != self.bound_hw):
            self._open_session(tuple(pixels.shape[-2:]))
        dtype = _TORCH_TYPES[self.input.type.removeprefix("tensor(").removesuffix(")")]
        pixels = pixels.to(dtype=dtype).contiguous()
        axes = dict(zip(self.input.shape, pixels.shape, strict=True))
        binding = self.session.io_binding()
        binding.bind_input(self.input.name, "cuda", self.device_index, _NUMPY_TYPES[dtype],
                           tuple(pixels.shape), pixels.data_ptr())
        results = []
        for output in self.outputs:
            shape = tuple(axes.get(dim, dim) if isinstance(dim, str) else dim for dim in output.shape)
            if not all(isinstance(dim, int) and dim > 0 for dim in shape):
                raise ValueError(f"Cannot resolve ONNX output shape {output.name}: {output.shape}")
            out_dtype = _TORCH_TYPES[output.type.removeprefix("tensor(").removesuffix(")")]
            tensor = torch.empty(shape, dtype=out_dtype, device=self.device)
            binding.bind_output(output.name, "cuda", self.device_index, _NUMPY_TYPES[out_dtype],
                                shape, tensor.data_ptr())
            results.append(tensor)
        torch.cuda.current_stream(self.device).synchronize()
        self.session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return tuple(results)

    def close(self) -> None:
        self._closed = True
        try:
            if self.session is not None and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
        finally:
            self.input, self.outputs = None, ()
            self.session = None


class _TensorRTRunner:
    provider = "TensorRT"

    def __init__(
        self, path: Path, device: torch.device, output_names: tuple[str, ...] | None = None, *,
        require_fast_fp16: bool = True,
    ) -> None:
        trt = load_tensorrt_module()
        if trt is None:
            raise BackendUnavailableError("TensorRT bindings are missing")
        self.device = device
        with torch.cuda.device(device):
            self.logger = trt.Logger(trt.Logger.ERROR)
            if require_fast_fp16 and not trt.Builder(self.logger).platform_has_fast_fp16:
                raise BackendUnavailableError("TensorRT reports no fast FP16 support on the selected GPU")
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
            if self.engine is None:
                raise BackendUnavailableError(f"TensorRT could not deserialize {path}")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise BackendUnavailableError(f"TensorRT could not create an execution context for {path}")
            names = [self.engine.get_tensor_name(index) for index in range(self.engine.num_io_tensors)]
            (self.input_name,) = [name for name in names if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
            outputs = tuple(name for name in names if name != self.input_name)
            if output_names is not None and set(output_names) != set(outputs):
                raise ValueError(f"Unexpected TensorRT output names: {outputs}")
            self.output_names = output_names or outputs
            self.dtypes = {
                name: {trt.float32: torch.float32, trt.float16: torch.float16}[self.engine.get_tensor_dtype(name)]
                for name in names
            }
            self.dynamic = any(dim < 0 for dim in self.engine.get_tensor_shape(self.input_name))
            self.stream = torch.cuda.Stream(device=device)

    def __call__(self, pixels: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.context is None:
            raise RuntimeError("TensorRT context is closed")
        if pixels.device != self.stream.device:
            raise ValueError("TensorRT requires input on its CUDA device")
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            shape = tuple(pixels.shape)
            if self.dynamic:
                if not self.context.set_input_shape(self.input_name, shape):
                    raise ValueError(f"TensorRT shape {shape} is outside the profile for {self.input_name}")
            elif shape != tuple(self.engine.get_tensor_shape(self.input_name)):
                raise ValueError(f"Unexpected TensorRT input shape {shape} for {self.input_name}")
            pixels = pixels.to(dtype=self.dtypes[self.input_name]).contiguous()
            results = []
            for name in self.output_names:
                output_shape = tuple(self.context.get_tensor_shape(name))
                if any(dim < 1 for dim in output_shape):
                    raise ValueError(f"TensorRT could not resolve output {name}: {output_shape}")
                results.append(torch.empty(output_shape, dtype=self.dtypes[name], device=self.device))
            for name, tensor in zip((self.input_name, *self.output_names), (pixels, *results), strict=True):
                if not self.context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"TensorRT rejected buffer for {name}")
            pixels.record_stream(self.stream)
            if not self.context.execute_async_v3(int(self.stream.cuda_stream)):
                raise RuntimeError("TensorRT execute_async_v3 failed")
        caller.wait_stream(self.stream)
        for tensor in results:
            tensor.record_stream(caller)
        return tuple(results)

    def close(self) -> None:
        try:
            if self.stream is not None:
                self.stream.synchronize()
        finally:
            self.context = self.engine = self.runtime = self.stream = self.logger = None


class _TorchRunner:
    def __init__(self, model: nn.Module, device: torch.device, *, amp: bool, channels_last: bool) -> None:
        self.device = device
        self.amp = amp
        self.memory_format = torch.channels_last if channels_last else torch.contiguous_format
        self.model = model.to(device=device, dtype=torch.float32, memory_format=self.memory_format).eval()
        if channels_last:
            torch.backends.cudnn.benchmark = True

    def __call__(self, pixels: torch.Tensor, *, fp32: bool = False) -> tuple[torch.Tensor, ...]:
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp and not fp32):
            output = self.model(pixels.contiguous(memory_format=self.memory_format))
        return (output,) if isinstance(output, torch.Tensor) else output

    def close(self) -> None:
        self.model = None


class _StageClock:
    """Use stream events for GPU stages and wall time for completed results."""

    def __init__(self, device: torch.device, gpu_preprocessing: bool) -> None:
        self.device = device
        self.started = perf_counter()
        self.gpu_start = self._event() if gpu_preprocessing else None
        self.prepared = self.inferred = None
        self.prepared_at = self.inferred_at = self.started

    def _event(self) -> torch.cuda.Event:
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    def prepared_input(self) -> None:
        self.prepared_at = perf_counter()
        if self.device.type == "cuda":
            self.prepared = self._event()

    def inferred_output(self) -> None:
        self.inferred_at = perf_counter()
        if self.device.type == "cuda":
            self.inferred = self._event()

    def timings(self) -> dict[str, float]:
        total = (perf_counter() - self.started) * 1000
        pre = (self.prepared_at - self.started) * 1000
        infer = (self.inferred_at - self.prepared_at) * 1000 if self.inferred_at >= self.prepared_at else 0.0
        if self.prepared is not None and self.inferred is not None:
            # Host materialization normally completed these events already.
            if not self.inferred.query():
                self.inferred.synchronize()
                total = (perf_counter() - self.started) * 1000
            if self.gpu_start is not None:
                pre = self.gpu_start.elapsed_time(self.prepared)
            infer = self.prepared.elapsed_time(self.inferred)
        return {"preprocess_ms": pre, "infer_ms": infer, "postprocess_ms": max(0.0, total - pre - infer)}


def _cpu_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.require(image, requirements=("C", "W"))).permute(2, 0, 1).unsqueeze(0)


def upload_rgb(image: np.ndarray, device: torch.device) -> torch.Tensor:
    return _cpu_tensor(image).to(device=device, non_blocking=True).contiguous()


def _resize_gpu_rgb(rgb: torch.Tensor, size: tuple[int, int], mode: str) -> torch.Tensor:
    pixels = rgb.float()
    if pixels.shape[-2:] == size:
        return pixels
    return F.interpolate(pixels, size=size, mode=mode, align_corners=False).round_().clamp_(0, 255)


class _VisionBackend:
    def __init__(self, runner, device: torch.device, provenance: BackendProvenance, model_id: str) -> None:
        self.runner = runner
        self.device = device
        self.provenance = provenance
        self.model_id = model_id
        self.last_timings: dict[str, float] = {}

    def _validate_shared(self, rgb: torch.Tensor, original_hw: tuple[int, int]) -> None:
        if (not self.provenance.is_gpu_accelerated or rgb.device != self.device or rgb.dtype != torch.uint8
                or rgb.shape != (1, 3, *original_hw) or min(original_hw) < 1 or not rgb.is_contiguous()):
            raise ValueError("Expected contiguous (1, 3, H, W) uint8 RGB on the backend CUDA device")

    def _infer(self, pixels: torch.Tensor, *, fp32: bool = False) -> tuple[torch.Tensor, ...]:
        if self.runner is None:
            raise RuntimeError("Inference backend is closed")
        if isinstance(self.runner, _TorchRunner):
            return self.runner(pixels, fp32=fp32)
        return self.runner(pixels)

    @property
    def _uses_amp(self) -> bool:
        return self.provenance.precision == PrecisionFormat.AMP_FP16

    def close(self) -> None:
        if self.runner is not None:
            try:
                self.runner.close()
            finally:
                self.runner = None


class _SegmentationBackend(_VisionBackend):
    def __init__(
        self, runner, device, provenance, model_id, *,
        input_hw, mean, std, class_names, compute_confidence=False, low_conf_threshold=0.6,
    ) -> None:
        super().__init__(runner, device, provenance, model_id)
        if not 0 <= low_conf_threshold <= 1:
            raise ValueError("low_conf_threshold must be in [0, 1]")
        self.input_hw = input_hw
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.class_names = class_names
        self.compute_confidence = compute_confidence
        self.low_conf_threshold = low_conf_threshold
        self.last_seg_top2: tuple[np.ndarray, np.ndarray] | None = None

    def _prepare(self, rgb: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(rgb, torch.Tensor):
            pixels = _resize_gpu_rgb(rgb, self.input_hw, "bilinear")
        else:
            resized = rgb if rgb.shape[:2] == self.input_hw else cv2.resize(
                rgb, self.input_hw[::-1], interpolation=cv2.INTER_LINEAR,
            )
            pixels = _cpu_tensor(resized).to(device=self.device, dtype=torch.float32)
        return pixels.div_(255.0).sub_(self.mean).div_(self.std)

    def predict_frame(self, image_rgb, frame_id=0, timestamp=0.0, compute_confidence=None) -> SegmentationResult:
        return self._predict(image_rgb, frame_id, timestamp, compute_confidence, False)

    def predict_frame_with_logits(self, image_rgb, frame_id=0, timestamp=0.0, compute_confidence=None):
        """Return the normal result and (class IDs, probabilities) shaped (2, H, W) in logits space."""
        result = self._predict(image_rgb, frame_id, timestamp, compute_confidence, True)
        return result, self.last_seg_top2

    def predict_from_gpu_rgb(
        self, rgb_gpu_chw_uint8, original_hw, frame_id=0, timestamp=0.0, *,
        compute_confidence=None, return_top2=False, image_rgb=None,
    ) -> SegmentationResult:
        self._validate_shared(rgb_gpu_chw_uint8, original_hw)
        return self._predict(rgb_gpu_chw_uint8, frame_id, timestamp, compute_confidence, return_top2)

    @torch.inference_mode()
    def _predict(self, rgb, frame_id, timestamp, compute_confidence, return_top2) -> SegmentationResult:
        self.last_seg_top2 = None
        shared = isinstance(rgb, torch.Tensor)
        self.last_timings = {}
        if not shared:
            try:
                validate_rgb_frame(rgb)
            except ValueError as exc:
                return SegmentationResult(frame_id, timestamp, None, {}, self.model_id, ValidityStatus.INVALID,
                                          error_message=str(exc))
        original_hw = tuple(rgb.shape[-2:] if shared else rgb.shape[:2])
        clock = _StageClock(self.device, shared)
        use_confidence = self.compute_confidence if compute_confidence is None else compute_confidence
        try:
            pixels = self._prepare(rgb)
            clock.prepared_input()
            logits, = self._infer(pixels)
            clock.inferred_output()
            if logits.ndim != 4 or logits.shape[:2] != (1, len(self.class_names)) or not logits.numel():
                raise ValueError("Segmentation logits must be shaped (1, classes, H, W)")
            mask = logits[0].argmax(0).to(torch.uint8).cpu().numpy()
            if mask.shape != original_hw:
                mask = cv2.resize(mask, original_hw[::-1], interpolation=cv2.INTER_NEAREST)
            summary, confidence = {}, None
            if use_confidence or return_top2:
                probabilities = logits[0].softmax(dim=0, dtype=torch.float32)
                if return_top2:
                    values, indices = probabilities.topk(min(2, len(self.class_names)), dim=0)
                    self.last_seg_top2 = indices.to(torch.uint8).cpu().numpy(), values.cpu().numpy()
                if use_confidence:
                    confidence = probabilities.amax(0).cpu().numpy()
                    if confidence.shape != original_hw:
                        confidence = cv2.resize(confidence, original_hw[::-1], interpolation=cv2.INTER_LINEAR)
                    np.clip(confidence, 0, 1, out=confidence)
                    summary = {"mean_confidence": float(confidence.mean()),
                               "low_confidence_ratio": float((confidence < self.low_conf_threshold).mean())}
            status, error = ValidityStatus.VALID, None
        except Exception as exc:
            mask, summary, confidence = None, {}, None
            status, error = ValidityStatus.ERROR, f"{type(exc).__name__}: {exc}"
            self.last_seg_top2 = None
        self.last_timings = clock.timings()
        return SegmentationResult(frame_id, timestamp, mask, summary, self.model_id, status, confidence_map=confidence,
                                  inference_ms=self.last_timings["infer_ms"], error_message=error)

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.mean = self.std = self.last_seg_top2 = None


class _DetectionBackend(_VisionBackend):
    def __init__(
        self, runner, device, provenance, model_id, *, processor, id_to_label,
        conf_threshold=0.25, max_detections=100, retain_extra_classes=(), traffic_light_classifier=None,
    ) -> None:
        super().__init__(runner, device, provenance, model_id)
        _validate_detection_limits(conf_threshold, max_detections)
        self.processor = processor
        self.id_to_label = id_to_label
        self.conf_threshold = conf_threshold
        self.max_detections = max_detections
        self.retain_extra_classes = retain_extra_classes
        self.traffic_light_classifier = traffic_light_classifier

    def _prepare(self, rgb: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(rgb, torch.Tensor):
            # Using the installed processor also preserves its antialiased downsampling.
            return self.processor(images=rgb, input_data_format="channels_first", return_tensors="pt",
                                  device=self.device)["pixel_values"]
        return self.processor(images=np.require(rgb, requirements=("C", "W")), input_data_format="channels_last",
                              return_tensors="pt")["pixel_values"].to(self.device)

    def detect(self, image_rgb, frame_id=0, timestamp=0.0) -> DetectionResult:
        return self._detect(image_rgb, frame_id, timestamp, image_rgb)

    def predict_from_gpu_rgb(
        self, rgb_gpu_chw_uint8, original_hw, frame_id=0, timestamp=0.0, *, image_rgb=None,
    ) -> DetectionResult:
        self._validate_shared(rgb_gpu_chw_uint8, original_hw)
        if image_rgb is not None and validate_rgb_frame(image_rgb).shape[:2] != original_hw:
            raise ValueError("Host RGB shape must match shared GPU RGB")
        return self._detect(rgb_gpu_chw_uint8, frame_id, timestamp, image_rgb)

    @torch.inference_mode()
    def _detect(self, rgb, frame_id, timestamp, image_rgb) -> DetectionResult:
        self.last_timings = {}
        shared = isinstance(rgb, torch.Tensor)
        if not shared:
            try:
                validate_rgb_frame(rgb)
            except ValueError as exc:
                return DetectionResult(frame_id, timestamp, [], self.model_id, ValidityStatus.INVALID,
                                       error_message=str(exc))
        original_hw = tuple(rgb.shape[-2:] if shared else rgb.shape[:2])
        clock = _StageClock(self.device, shared)
        try:
            pixels = self._prepare(rgb)
            clock.prepared_input()
            try:
                raw = self._infer_detections(pixels, original_hw, clock)
            except FloatingPointError:
                if not self._uses_amp:
                    raise
                _LOGGER.warning("RT-DETRv2 AMP produced non-finite outputs. Retrying in FP32.")
                raw = self._infer_detections(pixels, original_hw, clock, fp32=True)
            detections = sanitize_detections(
                raw["boxes"], raw["scores"], raw["labels"], orig_hw=original_hw,
                model_id=self.model_id, frame_id=frame_id, timestamp=timestamp, id_to_label=self.id_to_label,
                coco_id_scheme="coco80", conf_threshold=self.conf_threshold, max_detections=self.max_detections,
                retain_extra_classes=self.retain_extra_classes,
            )
            if self.traffic_light_classifier is not None:
                for detection in detections:
                    if detection.canonical_class == "traffic_light":
                        x1, y1, x2, y2 = detection.bbox.as_tuple()
                        rows, cols = slice(floor(y1), ceil(y2)), slice(floor(x1), ceil(x2))
                        rgb_crop = (rgb[0, :, rows, cols].permute(1, 2, 0).contiguous().cpu().numpy()
                                    if image_rgb is None else image_rgb[rows, cols])
                        rgb_crop.setflags(write=False)
                        detection.traffic_light = self.traffic_light_classifier.classify(rgb_crop)
            status, error = ValidityStatus.VALID, None
        except Exception as exc:
            detections = []
            status, error = ValidityStatus.ERROR, f"{type(exc).__name__}: {exc}"
        self.last_timings = clock.timings()
        return DetectionResult(frame_id, timestamp, detections, self.model_id, status,
                               inference_ms=(perf_counter() - clock.started) * 1000, error_message=error)

    def _infer_detections(
        self, pixels: torch.Tensor, original_hw: tuple[int, int], clock: _StageClock, *, fp32: bool = False,
    ) -> dict[str, torch.Tensor]:
        logits, boxes = (output.float() for output in self._infer(pixels, fp32=fp32))
        clock.inferred_output()
        with torch.autocast(self.device.type, enabled=False):
            raw = self.processor.post_process_object_detection(
                SimpleNamespace(logits=logits, pred_boxes=boxes), target_sizes=[original_hw], threshold=-1.0,
            )[0]
        finite = torch.isfinite(logits).all() & torch.isfinite(boxes).all()
        if self._uses_amp and not fp32:
            finite &= torch.isfinite(raw["boxes"]).all() & torch.isfinite(raw["scores"]).all()
        if not bool(finite):
            raise FloatingPointError("Non-finite RT-DETRv2 logits, boxes, or post-processed detections")
        return raw


class _DepthBackend(_VisionBackend):
    def __init__(self, runner, device, provenance, model_id, *, processor) -> None:
        super().__init__(runner, device, provenance, model_id)
        self.processor = processor
        # Torchvision's DPT processor folds rescaling into the mean and std.
        scale = 1.0 / processor.rescale_factor
        self.mean = (torch.tensor(processor.image_mean, dtype=torch.float32, device=device) * scale).view(1, 3, 1, 1)
        self.std = (torch.tensor(processor.image_std, dtype=torch.float32, device=device) * scale).view(1, 3, 1, 1)

    def _prepare(self, rgb: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        shared = isinstance(rgb, torch.Tensor)
        height, width = rgb.shape[-2:] if shared else rgb.shape[:2]
        limit_h, limit_w = (size // 14 * 14 for size in (518, 518))
        scale = min(limit_h / height, limit_w / width)
        resized_hw = max(1, round(height * scale)), max(1, round(width * scale))
        pad_h, pad_w = (-dim % 14 for dim in resized_hw)
        if shared:
            px = _resize_gpu_rgb(rgb, resized_hw, "bicubic")
            if pad_h or pad_w:
                px = F.pad(px, (0, pad_w, 0, pad_h), mode="replicate")
            px.sub_(self.mean).div_(self.std)
        else:
            resized = rgb if resized_hw == (height, width) else cv2.resize(
                rgb, resized_hw[::-1], interpolation=cv2.INTER_CUBIC,
            )
            if pad_h or pad_w:
                resized = cv2.copyMakeBorder(resized, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
            px = self.processor(
                images=np.require(resized, requirements=("C", "W")), return_tensors="pt", do_resize=False, do_pad=False,
            )["pixel_values"].to(device=self.device, dtype=torch.float32)
        return px, resized_hw

    def estimate(self, image_rgb, frame_id=0, timestamp=0.0) -> DepthResult:
        return self._estimate(image_rgb, frame_id, timestamp)

    def predict_from_gpu_rgb(
        self, rgb_gpu_chw_uint8, original_hw, frame_id=0, timestamp=0.0, *, image_rgb=None,
    ) -> DepthResult:
        self._validate_shared(rgb_gpu_chw_uint8, original_hw)
        return self._estimate(rgb_gpu_chw_uint8, frame_id, timestamp)

    @torch.inference_mode()
    def _estimate(self, rgb, frame_id, timestamp) -> DepthResult:
        shared = isinstance(rgb, torch.Tensor)
        clock = _StageClock(self.device, shared)
        depth, metadata = None, {}
        try:
            if not shared:
                try:
                    validate_rgb_frame(rgb)
                except ValueError as exc:
                    raise _InvalidDepthResult(str(exc)) from exc
            original_hw = tuple(rgb.shape[-2:] if shared else rgb.shape[:2])
            pixels, resized_hw = self._prepare(rgb)
            clock.prepared_input()
            try:
                aligned = self._aligned(pixels, resized_hw, original_hw, clock)
            except _InvalidDepthResult as exc:
                if not self._uses_amp:
                    raise
                _LOGGER.warning("AMP depth output unusable (%s). Retrying in FP32.", exc)
                aligned = self._aligned(pixels, resized_hw, original_hw, clock, fp32=True)
            stats = compute_depth_normalization_metadata(aligned)
            if stats["finite_ratio"] != 1.0 or stats["max"] <= stats["min"]:
                raise _InvalidDepthResult("Aligned depth contains non-finite values or is spatially constant")
            depth, metadata = aligned, stats
            status, error = ValidityStatus.VALID, None
        except _InvalidDepthResult as exc:
            status, error = ValidityStatus.INVALID, str(exc)
        except Exception as exc:
            status, error = ValidityStatus.ERROR, f"{type(exc).__name__}: {exc}"
        self.last_timings = clock.timings()
        return DepthResult(frame_id, timestamp, depth, DEPTH_SEMANTICS_RELATIVE_INVERSE, metadata, self.model_id, status,
                           inference_ms=(perf_counter() - clock.started) * 1000, error_message=error)

    def _aligned(self, pixels, resized_hw, original_hw, clock, *, fp32=False) -> np.ndarray:
        predicted, = self._infer(pixels, fp32=fp32)
        clock.inferred_output()
        if predicted.ndim != 3 or predicted.shape[0] != 1 or not predicted.numel():
            raise _InvalidDepthResult("predicted_depth must have shape (1, H, W) with positive dimensions")
        depth = predicted.unsqueeze(1).float()
        minimum, maximum = torch.aminmax(depth)
        usable = torch.isfinite(depth).all() & (maximum > minimum)
        if depth.shape[-2:] != pixels.shape[-2:]:
            depth = F.interpolate(depth, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
        resized_h, resized_w = resized_hw
        depth = depth[:, :, :resized_h, :resized_w]
        if resized_hw != original_hw:
            depth = F.interpolate(depth, size=original_hw, mode="bilinear", align_corners=False)
        minimum, maximum = torch.aminmax(depth)
        usable &= torch.isfinite(depth).all() & (maximum > minimum)
        if not bool(usable):
            raise _InvalidDepthResult("predicted_depth contains non-finite values or is spatially constant")
        return depth[0, 0].cpu().numpy()

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.mean = self.std = None


def _load_processor(role: str, checkpoint: Path):
    from transformers import AutoImageProcessor

    if role == "detection":
        config = json.loads((checkpoint / "preprocessor_config.json").read_text(encoding="utf-8"))
        expected = {"size": {"height": 640, "width": 640}, "resample": 2, "do_resize": True,
                    "do_normalize": False, "do_rescale": True, "rescale_factor": 1 / 255, "do_pad": False}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError("RT-DETRv2 preprocessor_config.json does not match the frozen 640x640 RGB contract")
    return AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)


def _construct_adapter(role, kind, requested, device, export_dir, fallback_reason, kwargs):
    checkpoint = Path(kwargs.pop("checkpoint_path", CHECKPOINTS[role])).resolve()
    model = kwargs.pop("model", None)
    injected = model is not None
    use_amp = kwargs.pop("amp_fp16", True) and device.type == "cuda"
    path = checkpoint_weights(role, checkpoint)
    source_digest = None
    notes = []
    if kind in {InferenceBackendKind.ONNXRUNTIME_CUDA, InferenceBackendKind.TENSORRT_FP16}:
        if model is not None:
            raise ValueError("An injected model is only supported by PyTorch backends")
        fmt = "onnx" if kind == InferenceBackendKind.ONNXRUNTIME_CUDA else "tensorrt_fp16"
        path = artifact_path(export_dir, role, fmt)
        if not path.is_file():
            raise BackendUnavailableError(f"Missing {kind.value} artifact: {path}")
        try:
            if fmt == "onnx":
                hw = INPUT_SHAPES[role][-2:] if role == "depth" else None
                runner = _OnnxCudaRunner(path, device, OUTPUT_NAMES[role], initial_hw=hw)
                if hw is not None:
                    notes.append("CUDA-only ORT session specializes dynamic depth H/W at each resolution change.")
            else:
                runner = _TensorRTRunner(path, device, OUTPUT_NAMES[role])
        except Exception as exc:
            raise BackendUnavailableError(f"{kind.value} could not open {path}: {type(exc).__name__}: {exc}") from exc
        precision = PrecisionFormat.FP32 if fmt == "onnx" else PrecisionFormat.FP16
        provider = runner.provider
    else:
        runner = None
        precision = PrecisionFormat.AMP_FP16 if use_amp else PrecisionFormat.FP32
        provider = "PyTorch CUDA" if device.type == "cuda" else "PyTorch CPU"

    try:
        if role == "segmentation":
            from training.trainer import load_checkpoint

            from src.perception.comma10k import ROAD_CLASS_NAMES

            if not injected:
                source_digest = sha256_file(checkpoint)
                if source_digest != SEGMENTATION_SHA256:
                    raise ValueError(f"Unexpected SHA-256 for frozen segmentation checkpoint: {source_digest}")
                metadata = load_checkpoint(checkpoint)
            else:
                metadata = {}
            if runner is None and model is None:
                model = _segmentation_model(metadata)
            model_id = metadata.get("arch", "injected")
            input_hw = tuple(metadata.get("image_hw", INPUT_SHAPES[role][-2:]))
            init = dict(
                input_hw=input_hw, mean=metadata.get("imagenet_mean", _IMAGE_MEAN),
                std=metadata.get("imagenet_std", _IMAGE_STD), class_names=tuple(metadata.get("class_names", ROAD_CLASS_NAMES)),
            )
            adapter_cls = _SegmentationBackend
            notes.append("Shared CUDA RGB uses bilinear resize with uint8 rounding; host path uses OpenCV INTER_LINEAR.")
        else:
            processor = _load_processor(role, checkpoint)
            init = {"processor": processor}
            if runner is None and model is None:
                model = _load_hf_model(role, checkpoint)
            model_id = "rt_detr_v2_r18" if role == "detection" else MODEL_IDS[role]
            if role == "detection":
                config = getattr(model, "config", None)
                labels = getattr(config, "id2label", None)
                if labels is None:
                    labels = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["id2label"]
                init["id_to_label"] = {int(index): label for index, label in labels.items()}
                if model is not None:
                    model = _DetectionOutputs(model)
                init["traffic_light_classifier"] = kwargs.pop("traffic_light_classifier", TrafficLightStateClassifier())
                adapter_cls = _DetectionBackend
            else:
                if model is not None:
                    if getattr(getattr(model, "config", None), "depth_estimation_type", "relative") != "relative":
                        raise ValueError("Depth Anything requires a relative depth model")
                    model = _DepthOutputs(model)
                adapter_cls = _DepthBackend
                notes.append("Depth is relative inverse and non-metric. Shared CUDA RGB uses bicubic uint8 rounding.")
        if runner is None:
            runner = _TorchRunner(model, device, amp=use_amp, channels_last=(
                kind == InferenceBackendKind.PYTORCH_OPTIMIZED and role == "segmentation"
            ))
        digest = None
        if not injected:
            digest = source_digest if path == checkpoint else sha256_file(path)
        provenance = BackendProvenance(
            kind, requested, provider, precision, str(device), MODEL_IDS[role],
            ARTIFACT_REVISION if kind in {InferenceBackendKind.ONNXRUNTIME_CUDA, InferenceBackendKind.TENSORRT_FP16}
            else f"sha256:{digest}" if digest is not None else "injected",
            str(path) if digest is not None else None, digest, device.type == "cuda",
            fallback_reason is not None, fallback_reason, tuple(notes),
        )
        return adapter_cls(runner, device, provenance, model_id, **(init | kwargs))
    except Exception:
        if runner is not None:
            runner.close()
        raise


def build_model_backend(
    model_role: str,
    backend_kind: InferenceBackendKind | str,
    *,
    export_dir: Path = DEFAULT_EXPORT_DIR,
    device: str | torch.device = "cuda",
    allow_cpu_fallback: bool = False,
    **kwargs: Any,
) -> _SegmentationBackend | _DetectionBackend | _DepthBackend:
    """Select one backend. Fallback is explicit and records the initialization failure."""
    if model_role not in MODEL_IDS:
        raise ValueError(f"Unknown model role {model_role!r}. Choose from {', '.join(MODEL_IDS)}")
    requested = InferenceBackendKind(backend_kind)
    selected = torch.device(device)
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("device must select CPU or CUDA")
    directory = Path(export_dir).resolve()
    if requested == InferenceBackendKind.CPU_FALLBACK:
        return _construct_adapter(model_role, requested, requested, torch.device("cpu"), directory, None, kwargs)
    if selected.type == "cpu" and requested == InferenceBackendKind.PYTORCH_FROZEN_BASELINE:
        return _construct_adapter(model_role, requested, requested, selected, directory, None, kwargs)

    try:
        if selected.type != "cuda" or not torch.cuda.is_available():
            raise BackendUnavailableError("The requested backend requires an available CUDA device")
        index = torch.cuda.current_device() if selected.index is None else selected.index
        if index >= torch.cuda.device_count():
            raise BackendUnavailableError(f"CUDA device index {index} is unavailable")
        selected = torch.device("cuda", index)
        return _construct_adapter(model_role, requested, requested, selected, directory, None, kwargs.copy())
    except (BackendUnavailableError, ImportError, OSError, RuntimeError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if not allow_cpu_fallback:
            if isinstance(exc, BackendUnavailableError):
                raise
            raise BackendUnavailableError(f"{requested.value}: {reason}") from exc
    return _construct_adapter(model_role, InferenceBackendKind.CPU_FALLBACK, requested, torch.device("cpu"),
                              directory, reason, kwargs)
