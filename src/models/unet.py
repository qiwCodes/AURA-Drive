"""Lightweight U-Nets with torchvision encoders and stride-2 skip features."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    efficientnet_b0,
    mobilenet_v3_large,
)

_DEFAULT_DECODER_CHANNELS = (256, 128, 64, 32)


class _DecoderBlock(nn.Module):
    def __init__(self, input_channels: int, skip_channels: int, output_channels: int) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(input_channels + skip_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.convs(torch.cat((x, skip), dim=1))


class _EncoderUNet(nn.Module):
    def __init__(
        self,
        features: nn.Sequential,
        stage_ends: tuple[int, ...],
        stage_channels: tuple[int, ...],
        num_classes: int,
        decoder_channels: tuple[int, ...],
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if len(decoder_channels) != 4 or any(channels <= 0 for channels in decoder_channels):
            raise ValueError("decoder_channels must contain four positive sizes")

        self.encoder = nn.ModuleList(
            features[start:end] for start, end in zip((0, *stage_ends[:-1]), stage_ends, strict=True)
        )
        self.decoder = nn.ModuleList(
            _DecoderBlock(inputs, skip, outputs)
            for inputs, skip, outputs in zip(
                (stage_channels[-1], *decoder_channels[:-1]),
                reversed(stage_channels[:-1]),
                decoder_channels,
                strict=True,
            )
        )
        self.classifier = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[-2:]
        features = []
        for stage in self.encoder:
            x = stage(x)
            features.append(x)
        for block, skip in zip(self.decoder, reversed(features[:-1]), strict=True):
            x = block(x, skip)
        # Project at stride 2 so only class logits need full-resolution storage.
        return F.interpolate(self.classifier(x), size=input_hw, mode="bilinear", align_corners=False)


class MobileNetV3LargeUNet(_EncoderUNet):
    """MobileNetV3-Large U-Net tapping stride 2, 4, 8, 16, and 32 bottlenecks."""

    def __init__(
        self, num_classes: int = 5, pretrained: bool = True,
        decoder_channels: tuple[int, ...] = _DEFAULT_DECODER_CHANNELS,
    ) -> None:
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        features = mobilenet_v3_large(weights=weights).features
        # Exclusive feature indices, ending before the classification expansion layer.
        super().__init__(features, (2, 4, 7, 13, 16), (16, 24, 40, 112, 160), num_classes, decoder_channels)


class EfficientNetB0UNet(_EncoderUNet):
    """EfficientNet-B0 U-Net tapping stride 2, 4, 8, 16, and 32 MBConv stages."""

    def __init__(
        self, num_classes: int = 5, pretrained: bool = True,
        decoder_channels: tuple[int, ...] = _DEFAULT_DECODER_CHANNELS,
    ) -> None:
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        features = efficientnet_b0(weights=weights).features
        super().__init__(features, (2, 3, 4, 6, 8), (16, 24, 40, 112, 320), num_classes, decoder_channels)


_ARCHITECTURES = {
    "mobilenet_v3_large_unet": MobileNetV3LargeUNet,
    "efficientnet_b0_unet": EfficientNetB0UNet,
}
SUPPORTED_ARCHITECTURES = tuple(_ARCHITECTURES)


def build_segmentation_model(arch: str, num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    """Build the segmentation model named in the experiment configuration."""
    try:
        model_class = _ARCHITECTURES[arch]
    except KeyError as exc:
        raise ValueError(f"Unknown architecture {arch!r}. Choose from {', '.join(SUPPORTED_ARCHITECTURES)}") from exc
    return model_class(num_classes=num_classes, pretrained=pretrained)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count model parameters by training eligibility."""
    total = trainable = 0
    for parameter in model.parameters():
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    return {"total": total, "trainable": trainable}
