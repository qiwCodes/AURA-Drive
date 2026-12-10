"""Export frozen Phase 01–02 models into versioned Phase 07 artifacts."""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .compatibility import load_tensorrt_module
from .contracts import ModelExportRecord

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPORT_DIR = _ROOT / "checkpoints/phase07/exports"
ARTIFACT_REVISION = "v1"
SEGMENTATION_SHA256 = "b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f"
MODEL_IDS = {
    "segmentation": "segmentation_mobilenet_v3_large_unet",
    "detection": "detection_rtdetr_v2_r18",
    "depth": "depth_anything_v2_small",
}
CHECKPOINTS = {
    "segmentation": _ROOT / "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt",
    "detection": _ROOT / "checkpoints/phase02/rtdetr-v2-r18vd",
    "depth": _ROOT / "checkpoints/phase02/depth-anything-v2-small-hf",
}
INPUT_SHAPES = {"segmentation": (1, 3, 384, 512), "detection": (1, 3, 640, 640),
                "depth": (1, 3, 392, 518)}
OUTPUT_NAMES = {"segmentation": ("logits",), "detection": ("logits", "pred_boxes"),
                "depth": ("predicted_depth",)}
DEPTH_PROFILE = ((1, 3, 154, 280), INPUT_SHAPES["depth"], (1, 3, 518, 518))
_DEPTH_AXES = {"pixel_values": {2: "height", 3: "width"}, "predicted_depth": {1: "height", 2: "width"}}


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checkpoint_weights(role: str, path: Path) -> Path:
    return path if role == "segmentation" else path / "model.safetensors"


def artifact_path(output_dir: Path, role: str, export_format: str) -> Path:
    extension = "onnx" if export_format == "onnx" else f"{export_format}.engine"
    return output_dir / f"{MODEL_IDS[role]}.{ARTIFACT_REVISION}.{extension}"


def _segmentation_model(checkpoint: dict) -> nn.Module:
    from src.models import build_segmentation_model
    from training.trainer import load_checkpoint_weights

    model = build_segmentation_model(checkpoint["arch"], checkpoint["num_classes"], pretrained=False)
    load_checkpoint_weights(model, checkpoint)
    return model.eval()


def _load_hf_model(role: str, path: Path, *, for_export: bool = False) -> nn.Module:
    from transformers import AutoModelForDepthEstimation, AutoModelForObjectDetection

    cls = AutoModelForObjectDetection if role == "detection" else AutoModelForDepthEstimation
    options = {"attn_implementation": "eager"} if for_export else {}
    return cls.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True, **options,
    ).eval()


class _DetectionOutputs(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        result = self.model(pixel_values=pixel_values)
        return result.logits, result.pred_boxes


class _DepthOutputs(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).predicted_depth


class _DynamicDepthHead(nn.Module):
    """Retain the upstream head arithmetic with symbolic resize dimensions."""

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.head = head

    def forward(self, hidden_states: list[torch.Tensor], patch_height, patch_width) -> torch.Tensor:
        head = self.head
        depth = head.conv1(hidden_states[head.head_in_index])
        # Upstream int(...) freezes H/W at the trace sample in the legacy exporter.
        depth = F.interpolate(depth, (patch_height * head.patch_size, patch_width * head.patch_size),
                              mode="bilinear", align_corners=True)
        depth = head.conv3(head.activation1(head.conv2(depth)))
        return (head.activation2(depth) * head.max_depth).squeeze(1)


def _load_export_model(role: str, checkpoint: Path) -> nn.Module:
    if role == "segmentation":
        from training.trainer import load_checkpoint

        return _segmentation_model(load_checkpoint(checkpoint))
    model = _load_hf_model(role, checkpoint, for_export=True)
    if role == "detection":
        return _DetectionOutputs(model).eval()
    if model.config.depth_estimation_type != "relative":
        raise ValueError("The Phase 07 depth export requires a relative depth model")
    model.head = _DynamicDepthHead(model.head)
    return _DepthOutputs(model).eval()


def _export_onnx(
    model: nn.Module,
    sample: torch.Tensor,
    path: Path,
    output_names: tuple[str, ...],
    *,
    opset: int,
    dynamic_axes: dict[str, dict[int, str]] | None = None,
) -> None:
    import onnx

    with torch.no_grad(), warnings.catch_warnings():
        # These notices originate in the explicitly required legacy tracer.
        warnings.filterwarnings("ignore", category=DeprecationWarning,
                                message=r"You are using the legacy TorchScript-based ONNX export.*")
        warnings.filterwarnings("ignore", category=DeprecationWarning,
                                message=r"The feature will be removed.*", module=r"torch\.onnx\.utils")
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        # Slice constant folding is advisory; the non-folded graph is checked below.
        warnings.filterwarnings("ignore", category=UserWarning,
                                message=r"Constant folding.*onnx::Slice.*")
        torch.onnx.export(
            model, sample, str(path), input_names=["pixel_values"], output_names=list(output_names),
            opset_version=opset, dynamo=False, dynamic_axes=dynamic_axes,
        )
    onnx.checker.check_model(str(path))


def _build_trt_engine(
    onnx_path: Path,
    destination: Path,
    *,
    fp16: bool,
    profile: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
    device: torch.device = torch.device("cuda"),
) -> None:
    trt = load_tensorrt_module()
    if trt is None or not torch.cuda.is_available():
        raise RuntimeError("TensorRT bindings and CUDA are required to build an engine")

    class ErrorLogger(trt.ILogger):
        def __init__(self) -> None:
            super().__init__()
            self.errors: list[str] = []

        def log(self, severity, message) -> None:
            if severity <= trt.ILogger.Severity.ERROR:
                self.errors.append(message)

    with torch.cuda.device(device):
        logger = ErrorLogger()
        builder = trt.Builder(logger)
        if fp16 and not builder.platform_has_fast_fp16:
            raise RuntimeError("TensorRT reports no fast FP16 support on the selected GPU")
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_path)):
            errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
            raise RuntimeError(f"TensorRT ONNX parser failed:\n{errors}")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 * 1024**2)
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        else:
            config.clear_flag(trt.BuilderFlag.TF32)
        if profile is not None:
            optimization = builder.create_optimization_profile()
            optimization.set_shape("pixel_values", *profile)
            if not optimization or config.add_optimization_profile(optimization) < 0:
                raise ValueError(f"Invalid TensorRT optimization profile: {profile}")
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            details = "\n".join(logger.errors)
            raise RuntimeError(f"TensorRT build_serialized_network returned no engine. {details}".rstrip())
        destination.write_bytes(memoryview(engine))


def _onnx_shapes(values) -> dict[str, tuple[int | str | None, ...]]:
    return {value.name: tuple(
        dim.dim_param or (dim.dim_value if dim.HasField("dim_value") else None)
        for dim in value.type.tensor_type.shape.dim
    ) for value in values}


def _export_model_onnx(role: str, destination: Path) -> ModelExportRecord:
    started = perf_counter()
    checkpoint = CHECKPOINTS[role]
    axes = _DEPTH_AXES if role == "depth" else {}
    record = ModelExportRecord(
        MODEL_IDS[role], str(checkpoint), None, "onnx", str(destination), None, 0, 17,
        {"pixel_values": INPUT_SHAPES[role]}, {}, axes, 0.0, 0, (), False,
    )
    try:
        digest = sha256_file(checkpoint_weights(role, checkpoint))
        record = replace(record, source_sha256=digest)
        if role == "segmentation" and digest != SEGMENTATION_SHA256:
            raise ValueError(f"Frozen segmentation SHA-256 mismatch: expected {SEGMENTATION_SHA256}, got {digest}")
        import onnx

        model = _load_export_model(role, checkpoint)
        sample = torch.zeros(INPUT_SHAPES[role], dtype=torch.float32)
        with TemporaryDirectory(prefix=".onnx-", dir=destination.parent) as directory:
            staged = Path(directory) / destination.name
            try:
                _export_onnx(model, sample, staged, OUTPUT_NAMES[role], opset=17, dynamic_axes=axes or None)
            except torch.onnx.errors.UnsupportedOperatorError as exc:
                if role != "detection":
                    raise
                record = replace(record, opset_version=18)
                try:
                    _export_onnx(model, sample, staged, OUTPUT_NAMES[role], opset=18)
                except Exception as retry_error:
                    raise RuntimeError(f"Opset 17: {exc}; opset 18: {retry_error}") from retry_error
            graph = onnx.load(staged).graph
            record = replace(
                record, input_shapes=_onnx_shapes(graph.input), output_shapes=_onnx_shapes(graph.output),
                operator_count=len(graph.node), unique_op_types=tuple(sorted({node.op_type for node in graph.node})),
                artifact_sha256=sha256_file(staged), artifact_size_bytes=staged.stat().st_size,
            )
            staged.replace(destination)
    except Exception as exc:
        return replace(record, success=False, artifact_sha256=None, artifact_size_bytes=0,
                       blocker_reason=f"{type(exc).__name__}: {exc}", export_duration_sec=perf_counter() - started)
    return replace(record, success=True, export_duration_sec=perf_counter() - started)


def _export_model_engine(
    role: str, source: ModelExportRecord, destination: Path, *, fp16: bool,
) -> ModelExportRecord:
    started = perf_counter()
    record = replace(
        source, export_format="tensorrt_fp16" if fp16 else "tensorrt_fp32",
        artifact_path=str(destination), artifact_sha256=None, artifact_size_bytes=0, success=False,
    )
    try:
        if not source.success:
            raise RuntimeError(f"Prerequisite ONNX export failed: {source.blocker_reason}")
        with TemporaryDirectory(prefix=".trt-", dir=destination.parent) as directory:
            staged = Path(directory) / destination.name
            _build_trt_engine(Path(source.artifact_path), staged, fp16=fp16,
                              profile=DEPTH_PROFILE if role == "depth" else None)
            _validate_engine(role, staged, fp16=fp16)
            record = replace(record, artifact_sha256=sha256_file(staged), artifact_size_bytes=staged.stat().st_size)
            staged.replace(destination)
    except Exception as exc:
        return replace(record, artifact_sha256=None, artifact_size_bytes=0,
                       blocker_reason=f"{type(exc).__name__}: {exc}", export_duration_sec=perf_counter() - started)
    return replace(record, success=True, blocker_reason=None, export_duration_sec=perf_counter() - started)


def _validate_engine(role: str, path: Path, *, fp16: bool) -> None:
    from .backends import _TensorRTRunner

    device = torch.device("cuda", torch.cuda.current_device())
    runner = _TensorRTRunner(path, device, require_fast_fp16=fp16)
    shapes = (INPUT_SHAPES[role], (1, 3, 168, 518)) if role == "depth" else (INPUT_SHAPES[role],)
    try:
        for shape in shapes:
            sample = torch.linspace(-2, 2, steps=shape[-1], device=device).expand(shape).contiguous()
            outputs = runner(sample)
            for name, output in zip(OUTPUT_NAMES[role], outputs, strict=True):
                if not bool(torch.isfinite(output).all()):
                    raise FloatingPointError(f"TensorRT {name} contains non-finite values for input {shape}")
            if role == "depth" and outputs[0].shape != (1, *shape[-2:]):
                raise ValueError(f"TensorRT depth output {tuple(outputs[0].shape)} does not match input {shape}")
    finally:
        runner.close()


def export_all_phase07_models(
    output_dir: Path = DEFAULT_EXPORT_DIR,
    *,
    build_trt_fp16: bool = True,
    build_trt_fp32: bool = False,
) -> dict[str, Any]:
    """Attempt each requested artifact and atomically publish the export manifest."""
    output_dir = Path(output_dir).resolve()
    for protected in (_ROOT / "checkpoints/phase01", _ROOT / "checkpoints/phase02"):
        if output_dir.is_relative_to(protected):
            raise ValueError(f"Export destination is inside a frozen checkpoint directory: {protected}")
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for role in MODEL_IDS:
        onnx_record = _export_model_onnx(role, artifact_path(output_dir, role, "onnx"))
        records.append(onnx_record)
        for fp16, enabled in ((True, build_trt_fp16), (False, build_trt_fp32)):
            if enabled:
                fmt = "tensorrt_fp16" if fp16 else "tensorrt_fp32"
                records.append(_export_model_engine(role, onnx_record, artifact_path(output_dir, role, fmt), fp16=fp16))
    manifest = {"schema_version": "1.0.0", "artifact_revision": ARTIFACT_REVISION,
                "records": [record.to_dict() for record in records]}
    with TemporaryDirectory(prefix=".manifest-", dir=output_dir) as directory:
        staged = Path(directory) / "export_manifest.json"
        staged.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output_dir / staged.name)
    return manifest
