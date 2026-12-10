"""Class balancing and ignore-aware semantic segmentation losses."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from src.perception.comma10k import ROAD_CLASS_NAMES, UNKNOWN_CLASS_ID


def compute_class_weights_from_counts(
    class_pixel_counts: dict[str, int],
    class_names: Sequence[str] = ROAD_CLASS_NAMES,
    method: str = "sqrt_inv_freq",
    max_weight: float = 8.0,
) -> torch.Tensor:
    """Scale weights to mean one before clipping. Absent classes start at one.

    Use training-split counts so balancing is independent of evaluation data.
    """
    exponents = {"inv_freq": -1.0, "sqrt_inv_freq": -0.5}
    if method not in exponents:
        raise ValueError(f"Unknown weighting method {method!r}. Choose from {', '.join(exponents)}")
    if not math.isfinite(max_weight) or max_weight < 0.25:
        raise ValueError("max_weight must be finite and at least 0.25")
    counts = torch.tensor([class_pixel_counts.get(name, 0) for name in class_names], dtype=torch.float64)
    if not torch.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Class pixel counts must be finite and non-negative")

    present = counts > 0
    weights = torch.ones_like(counts)
    if present.any():
        inverse = counts[present].pow(exponents[method])
        weights[present] = inverse / inverse.mean()
    return weights.clamp_(0.25, max_weight).float()


class WeightedCEDiceLoss(nn.Module):
    """Combine weighted cross-entropy with macro soft Dice over valid pixels."""

    def __init__(
        self,
        num_classes: int = 5,
        class_weights: torch.Tensor | None = None,
        ignore_index: int = UNKNOWN_CLASS_ID,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if any(not math.isfinite(value) or value < 0 for value in (ce_weight, dice_weight, smooth)):
            raise ValueError("Loss weights and smooth must be finite and non-negative")
        if class_weights is not None:
            class_weights = class_weights.detach().float().clone()
            if class_weights.shape != (num_classes,):
                raise ValueError(f"class_weights must contain one weight for each of {num_classes} classes")
            if not torch.isfinite(class_weights).all() or (class_weights < 0).any():
                raise ValueError("class_weights must be finite and non-negative")
        self.register_buffer("class_weights", class_weights)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or logits.shape[1] != self.num_classes or not logits.is_floating_point():
            raise ValueError(f"Expected floating-point logits with shape [B, {self.num_classes}, H, W]")
        if targets.shape != (logits.shape[0], *logits.shape[2:]) or targets.device != logits.device:
            raise ValueError("Targets must have shape [B, H, W] and share the logits' device")
        if targets.is_floating_point() or targets.is_complex():
            raise ValueError("Targets must contain integer class IDs")

        with torch.autocast(device_type=logits.device.type, enabled=False):
            targets = targets.long()
            valid = targets != self.ignore_index
            safe_targets = targets.masked_fill(~valid, 0)
            # Mask before log-softmax so even non-finite ignored scores have zero gradient.
            log_probs = logits.float().masked_fill(~valid.unsqueeze(1), 0).log_softmax(dim=1)
            weights = self.class_weights.float() if self.class_weights is not None else None
            ce_sum = F.nll_loss(log_probs, targets, weight=weights, ignore_index=self.ignore_index, reduction="sum")
            normalizer = valid.sum(dtype=torch.float32) if weights is None else (weights[safe_targets] * valid).sum()
            cross_entropy = ce_sum / normalizer.masked_fill(normalizer == 0, 1)

            valid_channels = valid.unsqueeze(1)
            probs = log_probs.exp() * valid_channels
            labels = torch.zeros_like(probs).scatter_(1, safe_targets.unsqueeze(1), valid_channels.float())
            dims = (0, 2, 3)
            intersection = (probs * labels).sum(dim=dims)
            volumes = probs.sum(dim=dims) + labels.sum(dim=dims)
            denominator = volumes + self.smooth
            dice_loss = ((volumes - 2 * intersection) / denominator.masked_fill(denominator == 0, 1)).mean()
        return self.ce_weight * cross_entropy + self.dice_weight * dice_loss
