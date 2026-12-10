"""Regression checks for U-Nets, ignore-aware loss, and streaming metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.models import (
    SUPPORTED_ARCHITECTURES,
    EfficientNetB0UNet,
    MobileNetV3LargeUNet,
    SegmentationMetrics,
    WeightedCEDiceLoss,
    build_segmentation_model,
    compute_class_weights_from_counts,
    compute_majority_baseline,
    count_parameters,
)
from src.perception.comma10k import ROAD_CLASS_NAMES, UNKNOWN_CLASS_ID


@pytest.mark.parametrize(("arch", "model_class"), tuple(zip(
    SUPPORTED_ARCHITECTURES, (MobileNetV3LargeUNet, EfficientNetB0UNet), strict=True,
)))
def test_unet_multiscale_shapes_and_backward(arch: str, model_class: type) -> None:
    torch.manual_seed(27)
    model = build_segmentation_model(arch, pretrained=False)
    assert isinstance(model, model_class)
    counts = count_parameters(model)
    assert counts["total"] == counts["trainable"] > 0
    for height, width in ((256, 448), (320, 448)):
        logits = model(torch.rand(2, 3, height, width))
        assert logits.shape == (2, 5, height, width)
        logits.square().mean().backward()
        for parameter in (next(model.encoder.parameters()), model.classifier.weight):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
        model.zero_grad(set_to_none=True)

    feature_shapes = []

    def record_shape(module, inputs, output):
        feature_shapes.append(output.shape[-2:])

    handles = [stage.register_forward_hook(record_shape) for stage in model.encoder]
    model.eval()
    with torch.inference_mode():
        assert model(torch.rand(2, 3, 384, 512)).shape == (2, 5, 384, 512)
        assert feature_shapes == [(384 // stride, 512 // stride) for stride in (2, 4, 8, 16, 32)]
        for handle in handles:
            handle.remove()
        assert model(torch.rand(1, 3, 97, 161)).shape == (1, 5, 97, 161)
    model.encoder.requires_grad_(False)
    frozen_counts = count_parameters(model)
    assert frozen_counts["total"] == counts["total"] and 0 < frozen_counts["trainable"] < counts["total"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("model_class", [MobileNetV3LargeUNet, EfficientNetB0UNet])
def test_unet_fp16_cuda_forward_backward(model_class: type) -> None:
    torch.manual_seed(19)
    model = model_class(pretrained=False).cuda()
    inputs = torch.rand(2, 3, 256, 448, device="cuda")
    targets = torch.randint(5, (2, 256, 448), device="cuda")
    targets[..., ::8] = UNKNOWN_CLASS_ID
    criterion = WeightedCEDiceLoss(class_weights=torch.tensor([0.5, 2, 0.5, 1.5, 1])).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    classifier_dtypes = []
    handle = model.classifier.register_forward_hook(lambda module, args, output: classifier_dtypes.append(output.dtype))
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(inputs)
        loss = criterion(logits, targets)
    handle.remove()
    # CUDA autocast may promote the final bilinear resize to FP32.
    assert classifier_dtypes == [torch.float16]
    assert logits.shape == (2, 5, 256, 448)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    scaler.step(optimizer)
    scaler.update()

    metrics = SegmentationMetrics()
    metrics.update(logits, targets)
    assert metrics.compute()["valid_pixels"] == 2 * 256 * (448 - 448 // 8)


def test_custom_decoder_and_invalid_architecture() -> None:
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_segmentation_model("unknown", pretrained=False)
    model = MobileNetV3LargeUNet(num_classes=3, pretrained=False, decoder_channels=(32, 24, 16, 8)).eval()
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 65, 97)).shape == (1, 3, 65, 97)


def test_class_weights_normalize_clip_and_handle_absent_classes() -> None:
    counts = dict(zip(ROAD_CLASS_NAMES, [16, 4, 4, 16, 0], strict=True))
    sqrt_weights = compute_class_weights_from_counts(counts)
    torch.testing.assert_close(sqrt_weights, torch.tensor([2 / 3, 4 / 3, 4 / 3, 2 / 3, 1]))
    inverse = compute_class_weights_from_counts(counts, method="inv_freq")
    torch.testing.assert_close(inverse, torch.tensor([0.4, 1.6, 1.6, 0.4, 1]))
    clipped = compute_class_weights_from_counts({"road": 100_000, "lane_markings": 1}, max_weight=1.5)
    torch.testing.assert_close(clipped, torch.tensor([0.25, 1.5, 1, 1, 1]))
    torch.testing.assert_close(compute_class_weights_from_counts({}), torch.ones(5))


def test_ce_dice_matches_hand_calculation_and_ignores_nonfinite_scores() -> None:
    targets = torch.tensor([[[0, 1, UNKNOWN_CLASS_ID]]])
    logits = torch.tensor([[[[0.8, 0.25, math.nan]], [[0.2, 0.75, math.nan]]]]).log().requires_grad_()
    weights = torch.tensor([0.4, 1.8])
    criterion = WeightedCEDiceLoss(2, weights, ce_weight=0.3, dice_weight=0.7)
    torch.testing.assert_close(dict(criterion.named_buffers())["class_weights"], weights)

    loss = criterion(logits, targets)
    cross_entropy = -(0.4 * math.log(0.8) + 1.8 * math.log(0.75)) / 2.2
    dice = 1 - (2.6 / 3.05 + 2.5 / 2.95) / 2
    torch.testing.assert_close(loss, torch.tensor(0.3 * cross_entropy + 0.7 * dice))
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[..., :-1]) > 0
    assert torch.count_nonzero(logits.grad[..., -1]) == 0


@pytest.mark.parametrize("smooth", [0.0, 1.0])
def test_all_ignored_loss_is_differentiable_zero(smooth: float) -> None:
    logits = torch.full((1, 5, 3, 4), float("nan"), requires_grad=True)
    targets = torch.full((1, 3, 4), UNKNOWN_CLASS_ID)
    loss = WeightedCEDiceLoss(class_weights=torch.ones(5), smooth=smooth)(logits, targets)
    assert loss.item() == 0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_confusion_and_majority_metrics_match_hand_calculations() -> None:
    names = ROAD_CLASS_NAMES[:3]
    metrics = SegmentationMetrics(num_classes=3, class_names=names)
    metrics.update(
        np.array([[0, 0, 1], [1, 2, 99]])[:, ::-1],
        np.array([[0, 0, 0], [1, 1, UNKNOWN_CLASS_ID]])[:, ::-1],
    )
    indices = torch.tensor([[[2, 0, 2], [2, 2, 0]]])
    logits = F.one_hot(indices, num_classes=3).permute(0, 3, 1, 2).float()
    metrics.update(logits, torch.tensor([[1, 2, 2], [2, 2, UNKNOWN_CLASS_ID]]))
    result = metrics.compute()
    assert result["confusion_matrix"] == [[2, 1, 0], [0, 1, 2], [1, 0, 3]]
    assert result["valid_pixels"] == 10
    assert result["pixel_accuracy"] == pytest.approx(0.6)
    assert result["mean_iou"] == pytest.approx(5 / 12)
    assert result["mean_dice"] == pytest.approx(26 / 45)
    assert result["per_class_iou"] == pytest.approx(dict(zip(names, [1 / 2, 1 / 4, 1 / 2], strict=True)))
    assert result["per_class_dice"] == pytest.approx(dict(zip(names, [2 / 3, 2 / 5, 2 / 3], strict=True)))
    assert result["per_class_precision"] == pytest.approx(dict(zip(names, [2 / 3, 1 / 2, 3 / 5], strict=True)))
    assert result["per_class_recall"] == pytest.approx(dict(zip(names, [2 / 3, 1 / 3, 3 / 4], strict=True)))
    assert result["per_class_support"] == dict(zip(names, [3, 3, 4], strict=True))

    baseline = compute_majority_baseline(result["per_class_support"], names)
    assert baseline["majority_class"] == names[2]
    assert baseline["confusion_matrix"] == [[0, 0, 3], [0, 0, 3], [0, 0, 4]]
    assert baseline["pixel_accuracy"] == pytest.approx(0.4)
    assert baseline["mean_iou"] == pytest.approx(2 / 15)

    metrics.reset()
    metrics.update(np.zeros((2, 2), dtype=int), np.full((2, 2), UNKNOWN_CLASS_ID))
    assert metrics.compute()["valid_pixels"] == 0
    assert metrics.compute()["mean_iou"] == metrics.compute()["mean_dice"] == metrics.compute()["pixel_accuracy"] == 0


def test_metric_macro_averages_skip_absent_classes() -> None:
    metrics = SegmentationMetrics()
    metrics.update(np.array([[0, 1]]), np.array([[0, 0]]))
    assert metrics.compute()["mean_iou"] == pytest.approx(0.25)
    assert metrics.compute()["mean_dice"] == pytest.approx(1 / 3)
    assert compute_majority_baseline({"road": 2})["mean_iou"] == 1
    assert compute_majority_baseline({})["majority_class"] is None
    with pytest.raises(ValueError, match="Class IDs at valid pixels"):
        metrics.update(np.array([[5]]), np.array([[0]]))
