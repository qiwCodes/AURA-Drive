"""Offline relative-depth tests with lightweight model and processor doubles."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch

from src.contracts import (
    DEPTH_SEMANTICS_RELATIVE_INVERSE,
    BoundingBoxXYXY,
    DepthResult,
    Detection,
    ObservationStatus,
    TrackLifecycleState,
    TrackState,
    ValidityStatus,
)
from src.depth.base import (
    BaseDepthEstimator,
    colorize_relative_depth,
    compute_depth_normalization_metadata,
    normalize_depth_for_visualization,
)
from src.depth.depth_anything import DepthAnythingV2Adapter, build_depth_estimator
from src.depth.metrics import aggregate_relative_depth_metrics, evaluate_relative_depth_frame
from src.depth.object_depth import (
    compare_bbox_vs_robust_depth,
    summarize_object_relative_depth,
    summarize_objects_relative_depth,
)


class _Processor:
    def __call__(self, *, images, return_tensors, do_resize, do_pad):
        assert return_tensors == "pt" and not do_resize and not do_pad
        self.image = images
        return {"pixel_values": torch.from_numpy(images).permute(2, 0, 1).unsqueeze(0)}


class _Model(torch.nn.Module):
    def __init__(self, fp16_fault: str | None = None, *, low_resolution: bool = False):
        super().__init__()
        self.fp16_fault = fp16_fault
        self.low_resolution = low_resolution
        self.calls = []

    def forward(self, *, pixel_values):
        device = pixel_values.device.type
        amp = torch.is_autocast_enabled(device)
        assert torch.is_inference_mode_enabled() and not self.training
        self.calls.append((device, amp))
        depth = 12 + pixel_values[:, 0] + 2 * pixel_values[:, 1]
        if self.low_resolution:
            depth = torch.nn.functional.avg_pool2d(depth.unsqueeze(1), 2).squeeze(1)
        if amp:
            depth = depth.half()
            if self.fp16_fault == "nan":
                depth[0, 0, 0] = float("nan")
            elif self.fp16_fault == "constant":
                depth.fill_(3.2)
            elif self.fp16_fault == "padding_only":
                depth.fill_(2)
                depth[:, -1] = 3
        return SimpleNamespace(predicted_depth=depth)


class _DirectEstimator(BaseDepthEstimator):
    def __init__(self, predict, device="cpu"):
        super().__init__(model_id="direct-test", device=device)
        self.predict = predict

    def _estimate_raw_depth(self, image_rgb):
        return self.predict(image_rgb)


def _rgb_ramp(height: int, width: int) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.rint(np.linspace(0, 255, width)).astype(np.uint8)
    image[:, :, 1] = np.rint(np.linspace(0, 255, height)).astype(np.uint8)[:, None]
    return image


def _depth_result(raw: np.ndarray | None, status: ValidityStatus = ValidityStatus.VALID) -> DepthResult:
    return DepthResult(14, 1.5, raw, DEPTH_SEMANTICS_RELATIVE_INVERSE, {}, "test-depth", status)


def test_cpu_estimate_preserves_raw_closer_is_higher_depth_and_frame_identity():
    model, processor = _Model(), _Processor()
    depth = DepthAnythingV2Adapter(device="cpu", input_hw=(14, 28), model=model, processor=processor)
    image = _rgb_ramp(14, 28)
    image.setflags(write=False)
    result = depth.estimate(image, frame_id=17, timestamp=12.25)

    assert model.calls == [("cpu", False)]
    assert result.validity_status == ValidityStatus.VALID
    assert result.representation_type == DEPTH_SEMANTICS_RELATIVE_INVERSE
    assert (result.source_frame_id, result.source_timestamp) == (17, 12.25)
    raw = result.relative_depth_map
    assert raw.dtype == np.float32 and not raw.flags.writeable
    expected = 12 + image[:, :, 0].astype(np.float32) + 2 * image[:, :, 1].astype(np.float32)
    np.testing.assert_array_equal(raw, expected)
    assert raw[-1, -1] > raw[0, 0] > 1
    assert result.normalization_metadata["finite_ratio"] == 1.0

    display = normalize_depth_for_visualization(raw, result.normalization_metadata)
    assert display.dtype == np.float32 and not np.shares_memory(raw, display)
    assert (display[0, 0], display[-1, -1]) == (0.0, 1.0)
    display.fill(0)
    np.testing.assert_array_equal(raw, expected)


def test_visualization_uses_finite_percentiles_and_rgb_invalid_marker():
    raw = np.arange(100, dtype=np.float32).reshape((10, 10))
    raw.flat[0], raw.flat[-1] = -1e6, 1e6
    metadata = compute_depth_normalization_metadata(raw)
    assert metadata == pytest.approx({
        "p_low": 1.98, "p_high": 97.02, "min": -1e6, "max": 1e6, "median": 49.5,
        "finite_ratio": 1.0, "low_pct": 2.0, "high_pct": 98.0,
    })
    normalized = normalize_depth_for_visualization(raw)
    assert normalized[0, 1] == 0.0 and normalized[-1, -2] == 1.0

    mixed = np.array([[2.0, np.nan], [np.inf, 10.0]], dtype=np.float32)
    assert compute_depth_normalization_metadata(mixed)["finite_ratio"] == 0.5
    np.testing.assert_array_equal(normalize_depth_for_visualization(mixed), [[0, 0], [0, 1]])
    rgb = colorize_relative_depth(mixed, cv2.COLORMAP_JET)
    assert rgb.shape == (2, 2, 3) and rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb[0, 0], [0, 0, 128])
    np.testing.assert_array_equal(rgb[0, 1], [255, 0, 255])
    np.testing.assert_array_equal(rgb[1, 0], [255, 0, 255])


@pytest.mark.parametrize("fill", [2.2, np.nan, np.inf, -np.inf])
def test_visualization_handles_constant_and_nonfinite_maps(fill):
    raw = np.full((4, 6), fill, dtype=np.float32)
    metadata = compute_depth_normalization_metadata(raw)
    assert metadata["finite_ratio"] == float(np.isfinite(fill))
    np.testing.assert_array_equal(normalize_depth_for_visualization(raw), np.zeros(raw.shape))
    assert colorize_relative_depth(raw).shape == (4, 6, 3)


@pytest.mark.parametrize(
    ("image_hw", "input_hw", "resized_hw", "padded_hw"),
    [((375, 1242), (257, 519), (156, 518), (168, 518)),
     ((874, 1164), None, (389, 518), (392, 518)),
     ((58, 37), (125, 85), (112, 71), (112, 84))],
    ids=["kitti", "comma2k19", "portrait"],
)
def test_patch_resize_preserves_geometry_and_restores_original_alignment(image_hw, input_hw, resized_hw, padded_hw):
    processor = _Processor()
    estimator = DepthAnythingV2Adapter(device="cpu", input_hw=input_hw, model=_Model(), processor=processor)
    result = estimator.estimate(_rgb_ramp(*image_hw))

    assert processor.image.shape[:2] == padded_hw
    h, w = resized_hw
    if h < padded_hw[0]:
        assert np.all(processor.image[h:] == processor.image[h - 1])
    if w < padded_hw[1]:
        assert np.all(processor.image[:, w:] == processor.image[:, w - 1:w])
    assert result.validity_status == ValidityStatus.VALID
    raw = result.relative_depth_map
    assert raw.shape == image_hw and raw.dtype == np.float32
    for y_fraction, x_fraction in [(0.2, 0.1), (0.7, 0.35), (0.9, 0.95)]:
        y, x = round(y_fraction * (raw.shape[0] - 1)), round(x_fraction * (raw.shape[1] - 1))
        expected = 12 + 255 * (x / (raw.shape[1] - 1) + 2 * y / (raw.shape[0] - 1))
        assert raw[y, x] == pytest.approx(expected, abs=2.5)


def test_lower_resolution_prediction_is_aligned_before_padding_is_removed():
    image = _rgb_ramp(30, 70)
    estimator = DepthAnythingV2Adapter(device="cpu", input_hw=(28, 56), model=_Model(low_resolution=True),
                                       processor=_Processor())
    result = estimator.estimate(image)
    assert result.validity_status == ValidityStatus.VALID
    assert result.relative_depth_map.shape == (30, 70)
    expected = 12.0 + image[:, :, 0] + 2.0 * image[:, :, 1]
    np.testing.assert_allclose(result.relative_depth_map[8:-8, 8:-8], expected[8:-8, 8:-8], atol=1.75)


@pytest.mark.parametrize("fault", ["nan", "constant", "padding_only"])
def test_invalid_amp_output_retries_fp32(fault, monkeypatch, caplog):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = _Model(fp16_fault=fault), _Processor()
    estimator = DepthAnythingV2Adapter(device=device, input_hw=(28, 28), model=model, processor=processor)
    # Enable autocast explicitly on CPU-only hosts so fallback remains covered offline.
    monkeypatch.setattr(estimator, "amp_fp16", True)
    result = estimator.estimate(_rgb_ramp(10, 28))
    assert model.calls == [(device, True), (device, False)]
    assert result.validity_status == ValidityStatus.VALID
    assert np.isfinite(result.relative_depth_map).all()
    assert "Retrying in FP32" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_accepts_valid_fp16_forward_and_returns_float32():
    model = _Model()
    estimator = DepthAnythingV2Adapter(device="cuda", amp_fp16=True, input_hw=(28, 56),
                                       model=model, processor=_Processor())
    result = estimator.estimate(_rgb_ramp(21, 43))
    assert model.calls == [("cuda", True)]
    assert result.validity_status == ValidityStatus.VALID
    assert result.relative_depth_map.shape == (21, 43) and result.relative_depth_map.dtype == np.float32


@pytest.mark.parametrize("image", [None, np.zeros((4, 5)), np.zeros((0, 5, 3), np.uint8),
                                  np.zeros((4, 5, 4), np.uint8), np.zeros((4, 5, 3), np.float32)])
def test_bad_rgb_never_invokes_backend(image):
    predict = Mock()
    result = _DirectEstimator(predict).estimate(image, 8, 2.0)
    predict.assert_not_called()
    assert result.validity_status == ValidityStatus.INVALID and result.relative_depth_map is None
    assert result.error_message and (result.source_frame_id, result.source_timestamp) == (8, 2.0)


@pytest.mark.parametrize("raw", [np.full((4, 5), np.nan), np.full((4, 5), np.inf), np.full((4, 5), 3.2),
                                 np.zeros((4, 6)), np.resize([1.0, np.nan, 8.0], (4, 5))])
def test_invalid_depth_outputs_are_rejected(raw):
    result = _DirectEstimator(lambda _: raw).estimate(_rgb_ramp(4, 5))
    assert result.validity_status == ValidityStatus.INVALID
    assert result.relative_depth_map is None and result.error_message
    assert result.representation_type == DEPTH_SEMANTICS_RELATIVE_INVERSE


def test_cuda_oom_clears_cache_and_preserves_next_frame_inference(monkeypatch):
    clear_cache = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", clear_cache)
    predict = Mock(side_effect=[torch.cuda.OutOfMemoryError("mock allocation failed"),
                                np.arange(20, dtype=np.float32).reshape(4, 5)])
    estimator = _DirectEstimator(predict, "cuda")
    image = _rgb_ramp(4, 5)
    failure = estimator.estimate(image, 9, 1.0)
    assert failure.validity_status == ValidityStatus.ERROR and failure.relative_depth_map is None
    assert "CUDA out of memory" in failure.error_message
    assert (failure.source_frame_id, failure.source_timestamp) == (9, 1.0)
    clear_cache.assert_called_once_with()
    assert estimator.estimate(image, 10).validity_status == ValidityStatus.VALID


def test_loader_demands_local_safetensors_and_disables_remote_code(monkeypatch):
    model_loader = Mock(return_value=_Model())
    processor_loader = Mock(return_value=_Processor())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoImageProcessor=SimpleNamespace(from_pretrained=processor_loader),
        AutoModelForDepthEstimation=SimpleNamespace(from_pretrained=model_loader),
    ))
    local_dir = Path(__file__).resolve().parent
    estimator = build_depth_estimator(checkpoint_path=local_dir, device="cpu", input_hw=(14, 28))
    processor_loader.assert_called_once_with(local_dir, local_files_only=True, trust_remote_code=False)
    model_loader.assert_called_once_with(local_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    assert estimator.estimate(_rgb_ramp(14, 28)).validity_status == ValidityStatus.VALID


def test_rejects_metric_checkpoint_and_invalid_backend_configuration():
    model = _Model()
    model.config = SimpleNamespace(depth_estimation_type="metric")
    with pytest.raises(ValueError, match="relative inverse-depth"):
        DepthAnythingV2Adapter(device="cpu", model=model, processor=_Processor())
    with pytest.raises(ValueError, match="both model and processor"):
        DepthAnythingV2Adapter(device="cpu", model=model)
    with pytest.raises(ValueError, match="at least 14"):
        DepthAnythingV2Adapter(device="cpu", input_hw=(13, 28), model=model, processor=_Processor())
    with pytest.raises(ValueError, match="Unknown depth estimator"):
        build_depth_estimator("unknown")


@pytest.fixture
def foreground_box():
    raw = np.full((10, 10), 2, dtype=np.float32)
    raw[2:8, 2:8] = 10
    mask = (raw == 10).astype(np.uint8) * 3
    mask[0, :4] = 3  # A neighboring movable object leaks into the same box.
    return BoundingBoxXYXY(0, 0, 10, 10), raw, mask


def test_movable_intersection_and_eroded_center_reduce_background_contamination(foreground_box):
    bbox, raw, mask = foreground_box
    result = _depth_result(raw)
    comparison = compare_bbox_vs_robust_depth(bbox, result, mask, canonical_class="car")
    full, movable = comparison["bbox"], comparison["robust"]
    center = summarize_object_relative_depth(bbox, result, canonical_class="car")

    assert full.sampling_method == "bbox_trimmed" and full.relative_depth == 2
    assert movable.sampling_method == "seg_movable_intersection" and movable.relative_depth == 10
    assert center.sampling_method == "eroded_center_roi" and center.relative_depth == 10
    assert (movable.valid_pixel_coverage, center.valid_pixel_coverage) == (0.4, 0.36)
    assert comparison["relative_depth_shift"] == 8 and comparison["dispersion_reduction"] == 8
    assert movable.semantics == DEPTH_SEMANTICS_RELATIVE_INVERSE
    assert (movable.depth_frame_id, movable.depth_timestamp) == (14, 1.5)


@pytest.mark.parametrize("canonical_class", ["traffic_light", "stop_sign"])
def test_static_objects_ignore_movable_mask(foreground_box, canonical_class):
    bbox, raw, _ = foreground_box
    mask = (raw == 2).astype(np.uint8) * 3
    summary = summarize_object_relative_depth(bbox, _depth_result(raw), mask, canonical_class=canonical_class)
    assert summary.sampling_method == "eroded_center_roi" and summary.relative_depth == 10


@pytest.mark.parametrize("reason", ["low_overlap", "nonfinite_intersection", "misaligned_mask"])
def test_insufficient_movable_support_uses_eroded_center(foreground_box, reason):
    bbox, raw, _ = foreground_box
    mask = np.zeros((10, 10), dtype=np.uint8)
    if reason == "low_overlap":
        mask[:1, :] = 3  # Enough finite pixels, below the 15% intersection threshold.
    elif reason == "nonfinite_intersection":
        mask[:2, :] = 3
        raw[:2, :] = np.nan
    else:
        mask = np.full((8, 10), 3, dtype=np.uint8)
    summary = summarize_object_relative_depth(bbox, _depth_result(raw), mask, canonical_class="truck")
    assert summary.sampling_method == "eroded_center_roi" and summary.relative_depth == 10


def test_tiny_clipped_box_falls_back_and_reports_finite_pixel_coverage():
    raw = np.zeros((4, 4), dtype=np.float32)
    raw[:2, :2] = [[np.nan, 3], [4, 5]]
    summary = summarize_object_relative_depth(BoundingBoxXYXY(-2, -2, 2, 2), _depth_result(raw))
    assert summary.validity_status == ValidityStatus.VALID
    assert summary.sampling_method == "bbox_trimmed" and summary.relative_depth == 4
    assert summary.valid_pixel_coverage == 0.75 and summary.depth_dispersion == 1.0


@pytest.mark.parametrize("status", [ValidityStatus.MISSING, ValidityStatus.INVALID, ValidityStatus.STALE,
                                    ValidityStatus.ERROR])
def test_object_depth_preserves_source_failure_status(status):
    summary = summarize_object_relative_depth(BoundingBoxXYXY(0, 0, 4, 4), _depth_result(None, status))
    assert summary.validity_status == status and summary.relative_depth is None and summary.depth_dispersion is None
    assert summary.valid_pixel_coverage == 0 and (summary.depth_frame_id, summary.depth_timestamp) == (14, 1.5)


def test_object_depth_handles_absent_map_nonfinite_pixels_and_off_image_box():
    bbox = BoundingBoxXYXY(0, 0, 4, 4)
    assert summarize_object_relative_depth(bbox, None).validity_status == ValidityStatus.MISSING
    nonfinite = summarize_object_relative_depth(bbox, _depth_result(np.full((4, 4), np.nan)))
    off_image = summarize_object_relative_depth(BoundingBoxXYXY(9, 9, 10, 10), _depth_result(np.ones((4, 4))))
    for summary in (nonfinite, off_image):
        assert summary.validity_status == ValidityStatus.INVALID
        assert summary.relative_depth is None and summary.valid_pixel_coverage == 0
    assert compare_bbox_vs_robust_depth(bbox, None)["relative_depth_shift"] is None


def test_batch_object_depth_uses_track_ids_and_respects_each_class(foreground_box):
    bbox, raw, mask = foreground_box
    detection = Detection(14, 1.5, bbox, "traffic_light", 9, "traffic light", 0.9, "fake")
    track = TrackState(0, "camera", "bus", bbox, 0.9, 1.0, 1.5, 10, 14, 5, 5, 0,
                       TrackLifecycleState.CONFIRMED, ObservationStatus.OBSERVED)
    summaries = summarize_objects_relative_depth([bbox, detection, track], _depth_result(raw), mask,
                                                  canonical_class="bicycle")
    assert set(summaries) == {"box:0", "detection:1", "0"}
    assert summaries["box:0"].sampling_method == summaries["0"].sampling_method == "seg_movable_intersection"
    assert summaries["detection:1"].sampling_method == "eroded_center_roi"
    with pytest.raises(ValueError, match="Duplicate track ID"):
        summarize_objects_relative_depth([track, track], _depth_result(raw))


@pytest.mark.parametrize("direction", [1, -1])
def test_relative_depth_ranks_and_ordering_for_affine_and_inverted_predictions(direction):
    gt = np.linspace(2, 79, 3200).reshape(40, 80)
    pred = direction * 7.0 / gt + 12.0
    result = evaluate_relative_depth_frame(pred, gt)
    assert result["spearman_rho"] == float(direction)
    assert result["kendall_tau"] == pytest.approx(direction)
    assert result["pairwise_order_acc"] == (1.0 if direction > 0 else 0.0)
    if direction > 0:
        assert result["ssi_delta1"] == result["ssi_delta2"] == 1.0
        assert result["ssi_abs_rel"] == pytest.approx(0.0, abs=1e-12)
        assert result["ssi_rmse"] == pytest.approx(0.0, abs=1e-11)
    else:
        assert result["ssi_abs_rel"] is None and result["ssi_aligned_pixels"] == 0


def test_sampled_ordering_is_reproducible_and_ties_count_as_incorrect():
    gt = np.linspace(2, 78, 2100)
    pred = 1 / gt + 0.02 * np.sin(np.arange(gt.size))
    first = evaluate_relative_depth_frame(pred, gt, num_pairs=100, seed=123)
    assert first == evaluate_relative_depth_frame(pred, gt, num_pairs=100, seed=123)
    assert 0 < first["eligible_pairs"] <= 100

    small = evaluate_relative_depth_frame(np.array([2, 2, 2, 1]), np.array([10, 10.3, 11, 12]))
    assert small["eligible_pairs"] == 5 and small["correct_pairs"] == 3
    assert small["pairwise_order_acc"] == 0.6
    threshold = evaluate_relative_depth_frame(np.array([2, 1]), np.array([19, 20]))
    assert threshold["pairwise_order_acc"] == 1.0
    assert threshold["kendall_tau"] == 1.0


def test_sparse_kitti_mask_counts_finite_predictions_and_exact_bin_edges():
    encoded = np.array([[0, 256, 512, 15 * 256], [40 * 256, 60 * 256, 80 * 256, 81 * 256]], dtype=np.uint16)
    gt = encoded.astype(np.float64) / 256.0
    pred = np.array([[np.nan, 4, 3, 2], [1, np.inf, 0.5, np.nan]])
    mask = np.ones(gt.shape, dtype=bool)
    mask[0, 2] = False
    result = evaluate_relative_depth_frame(pred, gt, mask)
    assert result["finite_ratio"] == 5 / 8
    assert (result["valid_gt_pixels"], result["evaluated_pixels"]) == (5, 4)
    assert result["spearman_rho"] == result["pairwise_order_acc"] == 1.0
    bins = result["range_bins"]
    assert [bins[name]["valid_gt_pixels"] for name in ("near", "mid", "far")] == [1, 2, 2]
    assert bins["mid"]["pairwise_order_acc"] == 1.0
    assert bins["far"]["evaluated_pixels"] == 1 and bins["far"]["pairwise_order_acc"] is None
    assert evaluate_relative_depth_frame(pred, gt, mask, min_depth=0)["valid_gt_pixels"] == 5


def test_ssi_errors_and_bins_share_one_independently_computed_inverse_depth_fit():
    gt = np.array([3, 5, 14, 15, 22, 33, 40, 55, 70, 80], dtype=np.float64)
    pred = 5.5 + 3 / gt
    pred[-3:] += [0.4, -0.5, 0.3]
    result = evaluate_relative_depth_frame(pred, gt)
    (scale, shift), *_ = np.linalg.lstsq(np.column_stack((pred, np.ones_like(pred))), 1 / gt, rcond=None)
    assert scale > 0 and np.min(scale * pred + shift) < 0
    aligned = 1 / np.maximum(scale * pred + shift, 1 / 80.0)
    for metrics, selected in [(result, gt > 0), (result["range_bins"]["far"], gt > 40)]:
        residual = aligned[selected] - gt[selected]
        ratios = np.maximum(aligned[selected] / gt[selected], gt[selected] / aligned[selected])
        assert metrics["ssi_abs_rel"] == pytest.approx(np.mean(np.abs(residual) / gt[selected]))
        assert metrics["ssi_rmse"] == pytest.approx(np.sqrt(np.mean(residual**2)))
        assert metrics["ssi_delta1"] == np.mean(ratios < 1.25)
        assert metrics["ssi_delta2"] == np.mean(ratios < 1.25**2)


def test_metrics_have_explicit_no_support_and_undefined_score_states():
    gt = np.array([0, 10, 20])
    empty = evaluate_relative_depth_frame(np.full(gt.shape, np.nan), gt)
    assert empty["valid_gt_pixels"] == 2 and empty["evaluated_pixels"] == 0
    assert all(empty[key] is None for key in ("spearman_rho", "kendall_tau", "pairwise_order_acc", "ssi_abs_rel"))
    constant = evaluate_relative_depth_frame(np.ones(gt.shape), gt)
    assert constant["spearman_rho"] is None and constant["kendall_tau"] is None
    assert constant["pairwise_order_acc"] == 0.0 and constant["ssi_abs_rel"] is None
    assert evaluate_relative_depth_frame(gt, np.zeros_like(gt))["valid_gt_pixels"] == 0
    with pytest.raises(ValueError, match="same spatial shape"):
        evaluate_relative_depth_frame(np.ones((1, 3)), gt)


def test_aggregation_pools_pair_and_pixel_counts_and_averages_ranks_per_frame():
    z1 = np.array([2.0, 7.0, 20.0, 55.0])
    z2 = np.array([3.0, 9.0, 12.0, 35.0, 45.0, 75.0])
    first = evaluate_relative_depth_frame(1 / z1, z1)
    second = evaluate_relative_depth_frame(1 / z2 + [0, 0, 0, -0.08, 0.1, 0.02], z2)
    missing = evaluate_relative_depth_frame(np.array([np.nan, np.nan]), np.array([7.0, 48.0]))
    total = aggregate_relative_depth_metrics(iter([first, second, missing]))
    assert total["frame_count"] == 3 and total["valid_gt_pixels"] == 12 and total["evaluated_pixels"] == 10
    assert total["finite_ratio"] == 10 / 12
    assert total["spearman_rho"] == pytest.approx((first["spearman_rho"] + second["spearman_rho"]) / 2)
    assert total["pairwise_order_acc"] == (first["correct_pairs"] + second["correct_pairs"]) / (
        first["eligible_pairs"] + second["eligible_pairs"]
    )
    assert total["ssi_rmse"] == pytest.approx(np.sqrt((4 * first["ssi_rmse"]**2 + 6 * second["ssi_rmse"]**2) / 10))
    assert total["range_bins"]["far"]["valid_gt_pixels"] == 4
    assert aggregate_relative_depth_metrics([])["ssi_rmse"] is None
