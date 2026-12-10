"""Automated unit & equivalence tests for Phase 02 acquisition safety and optimized visualization."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import pytest

from inference.visualizer_v2 import (
    PHASE02_STAMP,
    VIZ_MODES,
    PerceptionVisualizerV2,
    fast_render_segmentation_overlay,
    render_relative_depth_colormap,
)
from src.contracts import (
    BoundingBoxXYXY,
    ComponentFreshness,
    DegradedModeStatus,
    DepthResult,
    Detection,
    DetectionResult,
    FramePacket,
    ObjectRelativeDepth,
    ObservationStatus,
    PerceptionFrame,
    SegmentationResult,
    TrackLifecycleState,
    TrackState,
    TrackingResult,
    TrafficLightAssessment,
    TrafficLightState,
    ValidityStatus,
)
from src.perception.comma10k import UNKNOWN_CLASS_ID, render_overlay
from tools.acquire_phase02_assets import BudgetTracker, safe_extract_tar, safe_subpath


def test_budget_tracker_enforces_hard_cap() -> None:
    tracker = BudgetTracker(max_bytes=1024)
    tracker.check_add(512)
    tracker.total_downloaded_bytes = 900
    with pytest.raises(RuntimeError, match="Download budget exceeded"):
        tracker.check_add(200)


def test_safe_subpath_blocks_traversal(tmp_path: Path) -> None:
    valid = safe_subpath(tmp_path, "nested/file.json")
    assert valid == (tmp_path / "nested" / "file.json").resolve()
    with pytest.raises(ValueError, match="Unsafe relative path"):
        safe_subpath(tmp_path, "../escape.txt")
    with pytest.raises(ValueError, match="Unsafe relative path"):
        safe_subpath(tmp_path, str(tmp_path / "abs.txt"))


def test_safe_extract_tar_blocks_path_traversal(tmp_path: Path) -> None:
    malicious_tar = tmp_path / "bad.tar"
    with tarfile.open(malicious_tar, "w") as tf:
        info = tarfile.TarInfo(name="../escaped.txt")
        data = b"nope"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="Unsafe tar member path"):
        safe_extract_tar(malicious_tar, tmp_path / "out")


def test_fast_overlay_matches_phase01_render_overlay_numerically() -> None:
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    mask = rng.integers(0, 5, size=(120, 160), dtype=np.uint8)
    mask[0:5, 0:5] = UNKNOWN_CLASS_ID

    baseline = render_overlay(image, mask, alpha=0.45)
    fast = fast_render_segmentation_overlay(image, mask, alpha=0.45)

    assert fast.shape == baseline.shape
    assert fast.dtype == np.uint8
    # OpenCV cv2.addWeighted vs PIL Image.blend may differ by at most 1 LSB due to rounding
    max_diff = int(np.max(np.abs(fast.astype(np.int16) - baseline.astype(np.int16))))
    assert max_diff <= 1
    assert np.all(fast[0:5, 0:5] == np.array([255, 255, 0], dtype=np.uint8))


def test_fast_overlay_bgr_mode_matches_rgb_swapped() -> None:
    rng = np.random.default_rng(11)
    image_rgb = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    mask = rng.integers(0, 5, size=(64, 96), dtype=np.uint8)
    mask[2, 2] = UNKNOWN_CLASS_ID

    rgb_out = fast_render_segmentation_overlay(image_rgb, mask, alpha=0.45, bgr_mode=False)
    bgr_out = fast_render_segmentation_overlay(image_rgb[..., ::-1].copy(), mask, alpha=0.45, bgr_mode=True)
    assert np.array_equal(rgb_out, bgr_out[..., ::-1])


def test_relative_depth_colormap_handles_nan_and_none() -> None:
    blank = render_relative_depth_colormap(None, target_hw=(80, 120))
    assert blank.shape == (80, 120, 3)

    arr = np.full((60, 80), np.nan, dtype=np.float32)
    nan_img = render_relative_depth_colormap(arr)
    assert nan_img.shape == (60, 80, 3)

    depth = np.linspace(1.0, 10.0, 60 * 80, dtype=np.float32).reshape(60, 80)
    depth[0, 0] = np.nan
    raw_copy = depth.copy()
    colored = render_relative_depth_colormap(depth)
    assert colored.shape == (60, 80, 3)
    # Analytical depth array must never be mutated
    assert np.array_equal(np.isnan(depth), np.isnan(raw_copy))
    assert np.array_equal(depth[1:], raw_copy[1:])


def _sample_perception_frame() -> PerceptionFrame:
    image = np.full((240, 320, 3), 40, dtype=np.uint8)
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[120:, :] = 0
    mask[120:, 155:165] = 1
    depth_map = np.linspace(0.5, 5.0, 240 * 320, dtype=np.float32).reshape(240, 320)

    pkt = FramePacket("test_stream", 5, 0.25, image.shape, image_rgb=image)
    seg = SegmentationResult(5, 0.25, mask, {"mean_confidence": 0.91}, "phase01_seg", ValidityStatus.VALID, inference_ms=15.0)
    det = Detection(
        frame_id=5,
        timestamp=0.25,
        bbox=BoundingBoxXYXY(50, 80, 140, 170),
        canonical_class="car",
        source_class_id=2,
        source_class_name="car",
        confidence=0.88,
        model_id="rt_detr_v2_r18",
    )
    tl_det = Detection(
        frame_id=5,
        timestamp=0.25,
        bbox=BoundingBoxXYXY(200, 20, 230, 80),
        canonical_class="traffic_light",
        source_class_id=9,
        source_class_name="traffic light",
        confidence=0.77,
        model_id="rt_detr_v2_r18",
        traffic_light=TrafficLightAssessment(TrafficLightState.RED, 0.9, "dominant_lit_bulb", (60, 30)),
    )
    det_res = DetectionResult(5, 0.25, [det, tl_det], "rt_detr_v2_r18", ValidityStatus.VALID, inference_ms=18.0)
    od = ObjectRelativeDepth(3.2, 0.85, 0.15, 5, 0.25, ValidityStatus.VALID, "eroded_center_roi")
    tracks = [
        TrackState(
            track_id=1,
            stream_id="test_stream",
            canonical_class="car",
            bbox=det.bbox,
            detection_confidence=0.88,
            first_seen_timestamp=0.0,
            last_seen_timestamp=0.25,
            first_seen_frame_id=0,
            last_seen_frame_id=5,
            age_frames=6,
            hits=6,
            time_since_update=0,
            lifecycle_state=TrackLifecycleState.CONFIRMED,
            observation_status=ObservationStatus.OBSERVED,
            history_centers=[(80.0, 120.0), (95.0, 125.0)],
            relative_depth=od,
        ),
        TrackState(
            track_id=2,
            stream_id="test_stream",
            canonical_class="person",
            bbox=BoundingBoxXYXY(240, 100, 280, 190),
            detection_confidence=0.61,
            first_seen_timestamp=0.05,
            last_seen_timestamp=0.20,
            first_seen_frame_id=1,
            last_seen_frame_id=4,
            age_frames=5,
            hits=3,
            time_since_update=1,
            lifecycle_state=TrackLifecycleState.LOST,
            observation_status=ObservationStatus.PREDICTED,
            history_centers=[(255.0, 140.0), (260.0, 145.0)],
        ),
    ]
    trk_res = TrackingResult(5, 0.25, "test_stream", tracks, "bytetrack", ValidityStatus.VALID, update_ms=0.8)
    dep_res = DepthResult(
        5,
        0.25,
        depth_map,
        "relative_inverse_depth_higher_is_closer_non_metric",
        {"p_low": 0.6, "p_high": 4.9},
        "depth_anything_v2_small",
        ValidityStatus.VALID,
        inference_ms=22.0,
    )
    freshness = {
        "segmentation": ComponentFreshness("segmentation", 5, 0.25, 0, 0.0, False, ValidityStatus.VALID),
        "detection": ComponentFreshness("detection", 5, 0.25, 0, 0.0, False, ValidityStatus.VALID),
        "tracking": ComponentFreshness("tracking", 5, 0.25, 0, 0.0, False, ValidityStatus.VALID),
        "depth": ComponentFreshness("depth", 4, 0.20, 1, 0.05, True, ValidityStatus.STALE),
    }
    return PerceptionFrame(
        frame_packet=pkt,
        segmentation=seg,
        detection=det_res,
        tracking=trk_res,
        depth=dep_res,
        object_depths={"track:1": od, "det:0": od},
        timing_ms={"segmentation_ms": 15.0, "detection_ms": 18.0, "tracking_ms": 0.8, "depth_ms": 22.0, "total_ms": 56.0},
        freshness=freshness,
        model_versions={"seg": "phase01_unet", "det": "rt_detr_v2_r18", "depth": "depth_v2_s"},
        degraded_mode_status=DegradedModeStatus.PARTIAL,
    )


@pytest.mark.parametrize("mode", VIZ_MODES)
def test_visualizer_v2_renders_all_modes_with_stamp(mode: str) -> None:
    viz = PerceptionVisualizerV2(overlay_alpha=0.45, stamp_text=PHASE02_STAMP)
    frame = _sample_perception_frame()
    rendered = viz.render_frame(frame, mode=mode, telemetry={"end_to_end_fps": 14.2, "cuda_allocated_mib": 410.0}, stamp=True)
    assert rendered.ndim == 3 and rendered.shape[2] == 3 and rendered.dtype == np.uint8
    banner = viz._get_stamp_banner(rendered.shape[1], height=28)
    assert rendered.shape[0] > 240
    assert np.array_equal(rendered[: banner.shape[0]], banner)
    # Right-most 4px margin of banner must stay clear of clipped gold text pixels
    assert int(banner[:, -4:, 0].max()) < 80


def test_visualizer_v2_narrow_banner_wraps_and_bgr_stamp_works() -> None:
    viz = PerceptionVisualizerV2(overlay_alpha=0.45, stamp_text=PHASE02_STAMP)
    narrow_banner = viz._get_stamp_banner(260, height=28)
    assert narrow_banner.shape[1] == 260
    assert narrow_banner.shape[0] >= 28
    # Unclipped right margin proves wrapped text fits inside narrow 260px canvas
    assert int(narrow_banner[:, -4:, 0].max()) < 80

    img = np.full((120, 260, 3), 50, dtype=np.uint8)
    mask = np.zeros((120, 260), dtype=np.uint8)
    bgr_stamped = viz.render_segmentation_only(img, mask, bgr_mode=True, stamp=True)
    assert bgr_stamped.shape[0] == 120 + narrow_banner.shape[0]
    assert np.array_equal(bgr_stamped[: narrow_banner.shape[0]], narrow_banner[:, :, ::-1])


def test_visualizer_v2_research_grid_marks_stale_detections_distinct_from_observed() -> None:
    viz = PerceptionVisualizerV2(overlay_alpha=0.45, preview_hw=(320, 480))
    frame_obs = _sample_perception_frame()
    frame_stale = _sample_perception_frame()
    frame_stale.freshness["detection"] = ComponentFreshness("detection", 4, 0.20, 1, 0.05, True, ValidityStatus.STALE)
    img_obs = viz.render_frame(frame_obs, mode="research_grid", stamp=True)
    img_stale = viz.render_frame(frame_stale, mode="research_grid", stamp=True)
    assert not np.array_equal(img_obs, img_stale)


def test_budget_tracker_concurrent_reservation_blocks_overshoot() -> None:
    from concurrent.futures import ThreadPoolExecutor

    tracker = BudgetTracker(max_bytes=10)
    outcomes: list[bool] = []

    def _try_reserve() -> bool:
        try:
            tracker.reserve(8)
            tracker.commit_downloaded(8, reserved_covered=8)
            return True
        except RuntimeError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda _: _try_reserve(), range(8)))
    assert sum(outcomes) == 1
    assert tracker.total_downloaded_bytes == 8
    assert tracker.reserved_bytes == 0


def test_lane_flicker_rate_bounded_and_zero_on_identical_valid_lanes() -> None:
    from tools.temporal_consistency import compute_lane_flicker_rate

    mask_curr = np.zeros((40, 40), dtype=np.uint8)
    warped_prev = np.zeros((40, 40), dtype=np.uint8)
    valid = np.ones((40, 40), dtype=bool)
    # Identical lanes inside valid region; invalid strip has lane in mask_curr only
    mask_curr[5:15, 5:15] = 1
    warped_prev[5:15, 5:15] = 1
    valid[:, :5] = False
    mask_curr[:, :5] = 1
    flicker = compute_lane_flicker_rate(mask_curr, warped_prev, valid, lane_class_id=1, min_union=20)
    assert flicker == 0.0

    # Complete flip inside valid region must equal exactly 1.0 (never > 1.0)
    warped_prev[5:15, 5:15] = 0
    flicker_full = compute_lane_flicker_rate(mask_curr, warped_prev, valid, lane_class_id=1, min_union=20)
    assert flicker_full == 1.0


def test_visualizer_v2_handles_missing_components_gracefully() -> None:
    image = np.zeros((160, 240, 3), dtype=np.uint8)
    pkt = FramePacket("s1", 0, 0.0, image.shape, image_rgb=image)
    empty_frame = PerceptionFrame(frame_packet=pkt)
    viz = PerceptionVisualizerV2()
    for mode in ("segmentation", "detection", "tracking", "depth", "combined", "research_grid"):
        out = viz.render_frame(empty_frame, mode=mode, stamp=True)
        assert out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8
