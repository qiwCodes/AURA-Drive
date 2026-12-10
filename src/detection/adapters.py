"""Local checkpoint adapters for the Phase 02 detector registry."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .base import BaseObjectDetector, _validate_hw
from .taxonomy import CocoIdScheme

if TYPE_CHECKING:
    from transformers.image_processing_utils import BaseImageProcessor

    from .traffic_light import TrafficLightStateClassifier

_LOGGER = logging.getLogger(__name__)
_CHECKPOINT_ROOT = Path(__file__).resolve().parents[2] / "checkpoints" / "phase02"
_HF_CHECKPOINTS: dict[str, tuple[str, CocoIdScheme]] = {
    "rf_detr_nano": ("rf-detr-nano", "coco91"),
    "rt_detr_v2_r18": ("rtdetr-v2-r18vd", "coco80"),
    "rt_detr_r18": ("rtdetr-r18vd", "coco80"),
}
_SSDLITE_ID = "ssdlite320_mobilenet_v3"


def _writable_rgb(image_rgb: np.ndarray) -> np.ndarray:
    # PyTorch expects writable storage, including when wrapping a read-only FramePacket view.
    return np.require(image_rgb, requirements=("C", "W"))


class HuggingFaceDetectorAdapter(BaseObjectDetector):
    """Wrap RF-DETR, RT-DETR, and RT-DETRv2 with original-image post-processing.

    Checkpoints default to the project's local Phase 02 registry directories.
    A local model_path can override the default. Tests can inject a model and
    its processor together. CUDA autocast uses FP16 for the forward pass and
    retries in FP32 when model or post-processing outputs are non-finite.
    """

    def __init__(
        self,
        model_id: str,
        model_path: str | Path | None = None,
        *,
        device: str | torch.device = "auto",
        amp_fp16: bool = True,
        input_hw: tuple[int, int] | None = None,
        conf_threshold: float = 0.25,
        max_detections: int = 100,
        retain_extra_classes: tuple[str, ...] = (),
        traffic_light_classifier: TrafficLightStateClassifier | None = None,
        model: torch.nn.Module | None = None,
        processor: BaseImageProcessor | None = None,
    ) -> None:
        if model_id not in _HF_CHECKPOINTS:
            raise ValueError(f"Unknown Hugging Face detector {model_id!r}")
        super().__init__(model_id, device, conf_threshold, max_detections=max_detections,
                         retain_extra_classes=retain_extra_classes, traffic_light_classifier=traffic_light_classifier)

        self.input_hw = _validate_hw(input_hw, "input_hw") if input_hw is not None else None
        self.amp_fp16 = amp_fp16
        directory_name, self._coco_id_scheme = _HF_CHECKPOINTS[model_id]
        if model is None and processor is None:
            checkpoint = Path(model_path) if model_path is not None else _CHECKPOINT_ROOT / directory_name
            if not checkpoint.is_dir():
                raise FileNotFoundError(f"Hugging Face checkpoint directory not found at {checkpoint}")
            from transformers import AutoImageProcessor, AutoModelForObjectDetection

            processor = AutoImageProcessor.from_pretrained(
                checkpoint, local_files_only=True, trust_remote_code=False,
            )
            model = AutoModelForObjectDetection.from_pretrained(
                checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            )
        elif model is None or processor is None:
            raise ValueError("Supply the Hugging Face model and processor together")
        elif model_path is not None:
            raise ValueError("Supply a model_path or inject a model and processor")

        self.model = model.float().to(self.device).eval()
        self.processor = processor
        config = getattr(self.model, "config", None)
        self._id_to_label = {int(index): name for index, name in (getattr(config, "id2label", None) or {}).items()}

    def _predict(self, image_rgb: np.ndarray) -> Mapping[str, torch.Tensor]:
        resize_options = {}
        if self.input_hw is not None:
            height, width = self.input_hw
            resize_options = {"do_resize": True, "size": {"height": height, "width": width}}
        inputs = self.processor(
            images=_writable_rgb(image_rgb), input_data_format="channels_last", return_tensors="pt", **resize_options,
        )
        model_inputs = {key: tensor.to(self.device) for key, tensor in inputs.items()}
        orig_hw = image_rgb.shape[:2]

        if self.amp_fp16 and self.device.type == "cuda":
            try:
                return self._predict_with_precision(model_inputs, orig_hw, use_amp=True)
            except FloatingPointError as exc:
                _LOGGER.warning("%s FP16 output was non-finite (%s). Retrying in FP32.", self.model_id, exc)
        return self._predict_with_precision(model_inputs, orig_hw, use_amp=False)

    def _predict_with_precision(
        self, inputs: Mapping[str, torch.Tensor], orig_hw: tuple[int, int], *, use_amp: bool,
    ) -> Mapping[str, torch.Tensor]:
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            output = self.model(**inputs)

        logits, boxes = output.logits.float(), output.pred_boxes.float()
        if not bool(torch.isfinite(logits).all() & torch.isfinite(boxes).all()):
            raise FloatingPointError("non-finite model logits or boxes")

        # Preserve FP32 arithmetic even if the caller enabled autocast.
        with torch.autocast(device_type=self.device.type, enabled=False):
            prediction = self.processor.post_process_object_detection(
                SimpleNamespace(logits=logits, pred_boxes=boxes),
                target_sizes=[orig_hw],
                threshold=-1.0,  # The shared sanitizer applies the inclusive score cutoff.
            )[0]
        if use_amp and not bool(torch.isfinite(prediction["boxes"]).all() & torch.isfinite(prediction["scores"]).all()):
            raise FloatingPointError("non-finite post-processed boxes or scores")
        return prediction


class TorchvisionSSDLiteAdapter(BaseObjectDetector):
    """Wrap the COCO SSDLite model with local-only state-dict loading.

    Torchvision performs the internal 320x320 resize and already returns
    original-image coordinates. An injected model can bypass checkpoint IO.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        device: str | torch.device = "auto",
        conf_threshold: float = 0.25,
        max_detections: int = 100,
        retain_extra_classes: tuple[str, ...] = (),
        traffic_light_classifier: TrafficLightStateClassifier | None = None,
        model: torch.nn.Module | None = None,
    ) -> None:
        super().__init__(_SSDLITE_ID, device, conf_threshold, max_detections=max_detections,
                         retain_extra_classes=retain_extra_classes, traffic_light_classifier=traffic_light_classifier)
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        coco_weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        categories = coco_weights.meta["categories"]
        self._id_to_label = dict(enumerate(categories))
        self._coco_id_scheme = "coco91"
        if model is not None and weights_path is not None:
            raise ValueError("Supply a weights_path or inject a torchvision model")
        if model is None:
            checkpoint = (Path(weights_path) if weights_path is not None else
                          _CHECKPOINT_ROOT / "ssdlite320-mobilenetv3" / Path(coco_weights.url).name)
            if not checkpoint.is_file():
                raise FileNotFoundError(f"SSDLite checkpoint file not found at {checkpoint}")
            model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=len(categories))
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

        self.model = model.float().to(self.device).eval()

    def _predict(self, image_rgb: np.ndarray) -> Mapping[str, torch.Tensor]:
        image = torch.from_numpy(_writable_rgb(image_rgb)).permute(2, 0, 1)
        image = image.to(device=self.device, dtype=torch.float32).div_(255.0)
        return self.model([image])[0]


def build_detector(detector_name: str, **kwargs: Any) -> BaseObjectDetector:
    """Build a named Phase 02 detector with adapter-specific options."""
    if detector_name in _HF_CHECKPOINTS:
        return HuggingFaceDetectorAdapter(detector_name, **kwargs)
    if detector_name == _SSDLITE_ID:
        return TorchvisionSSDLiteAdapter(**kwargs)
    raise ValueError(f"Unknown detector {detector_name!r}. Choose from {', '.join((*_HF_CHECKPOINTS, _SSDLITE_ID))}")
