"""Phase 07 inference and export metadata."""

from dataclasses import dataclass
from enum import Enum

from src.contracts.perception import _JsonContract


class InferenceBackendKind(str, Enum):
    PYTORCH_FROZEN_BASELINE = "pytorch_frozen_baseline"
    PYTORCH_OPTIMIZED = "pytorch_optimized"
    ONNXRUNTIME_CUDA = "onnxruntime_cuda"
    TENSORRT_FP16 = "tensorrt_fp16"
    CPU_FALLBACK = "cpu_fallback"


class PrecisionFormat(str, Enum):
    FP32 = "fp32"
    AMP_FP16 = "amp_fp16"
    FP16 = "fp16"


class SchedulingProfile(str, Enum):
    EVERY_FRAME = "every_frame"
    DEPTH_STRIDE_2 = "depth_stride_2"
    DEPTH_STRIDE_4 = "depth_stride_4"

    @property
    def depth_stride(self) -> int:
        return {self.EVERY_FRAME: 1, self.DEPTH_STRIDE_2: 2, self.DEPTH_STRIDE_4: 4}[self]


class BackendUnavailableError(RuntimeError):
    """The requested execution backend cannot be initialized."""


@dataclass(frozen=True)
class BackendProvenance(_JsonContract):
    backend_kind: InferenceBackendKind
    requested_backend: InferenceBackendKind
    actual_provider: str
    precision: PrecisionFormat
    device: str
    model_id: str
    model_revision: str
    artifact_path: str | None
    artifact_sha256: str | None
    is_gpu_accelerated: bool
    fallback_occurred: bool
    fallback_reason: str | None = None
    compatibility_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelExportRecord(_JsonContract):
    model_id: str
    source_checkpoint: str
    source_sha256: str | None
    export_format: str
    artifact_path: str
    artifact_sha256: str | None
    artifact_size_bytes: int
    opset_version: int | None
    input_shapes: dict[str, tuple[int | str | None, ...]]
    output_shapes: dict[str, tuple[int | str | None, ...]]
    dynamic_axes: dict[str, dict[int, str]]
    export_duration_sec: float
    operator_count: int
    unique_op_types: tuple[str, ...]
    success: bool
    blocker_reason: str | None = None

    def to_dict(self) -> dict:
        # JSON object keys are strings, including axis indices in the manifest.
        from dataclasses import asdict

        record = asdict(self)
        record["dynamic_axes"] = {
            name: {str(axis): label for axis, label in axes.items()}
            for name, axes in self.dynamic_axes.items()
        }
        record["input_shapes"] = {name: list(shape) for name, shape in self.input_shapes.items()}
        record["output_shapes"] = {name: list(shape) for name, shape in self.output_shapes.items()}
        record["unique_op_types"] = list(self.unique_op_types)
        return record


@dataclass(frozen=True)
class FrameTimingBreakdown(_JsonContract):
    frame_id: int
    timestamp_sec: float
    rgb_upload_ms: float
    seg_preprocess_ms: float
    seg_infer_ms: float
    seg_postprocess_ms: float
    det_preprocess_ms: float
    det_infer_ms: float
    det_postprocess_ms: float
    depth_preprocess_ms: float
    depth_infer_ms: float
    depth_postprocess_ms: float
    tracking_ms: float
    total_perception_ms: float
    seg_fresh: bool
    det_fresh: bool
    depth_fresh: bool
    seg_age_sec: float | None
    det_age_sec: float | None
    depth_age_sec: float | None
    backend_kinds: dict[str, str]
