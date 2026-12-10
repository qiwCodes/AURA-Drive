"""Model factories, losses, and metrics for AURA Drive segmentation."""

from src.models.losses import WeightedCEDiceLoss, compute_class_weights_from_counts
from src.models.metrics import SegmentationMetrics, compute_majority_baseline
from src.models.unet import (
    SUPPORTED_ARCHITECTURES,
    EfficientNetB0UNet,
    MobileNetV3LargeUNet,
    build_segmentation_model,
    count_parameters,
)

__all__ = [
    "SUPPORTED_ARCHITECTURES",
    "EfficientNetB0UNet",
    "MobileNetV3LargeUNet",
    "SegmentationMetrics",
    "WeightedCEDiceLoss",
    "build_segmentation_model",
    "compute_class_weights_from_counts",
    "compute_majority_baseline",
    "count_parameters",
]
