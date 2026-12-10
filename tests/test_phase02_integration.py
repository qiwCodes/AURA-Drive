"""End-to-end Phase 02 integration and failure-injection tests (Workstream M)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from inference.segmentation_fast import FastSegmentationAdapter
from inference.visualizer_v2 import PHASE02_STAMP, VIZ_MODES, PerceptionVisualizerV2
from src.contracts import (
    DEPTH_SEMANTICS_RELATIVE_INVERSE,
    BoundingBoxXYXY,
    DegradedModeStatus,
    DepthResult,
    Detection,
    DetectionResult,
    ObservationStatus,
    TrafficLightAssessment,
    TrafficLightState,
    ValidityStatus,
)
from src.perception.orchestrator import (
    OrchestratorConfig,
    PerceptionMode,
    PerceptionOrchestrator,
    SchedulePolicy,
)
from src.tracking.bytetrack import ByteTrackTracker
from tools.demo_phase02 import run_demo_clip

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE01_CKPT = PROJECT_ROOT / "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt"
EXPECTED_PHASE01_SHA256 = "b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f"


class _TinySegNet(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        logits = torch.zeros((b, 5, h, w), dtype=x.dtype, device=x.device)
        logits[:, 0, :, :] = 1.0  # road baseline
        logits[:, 3, h // 3 : (2 * h) // 3, w // 3 : (2 * w) // 3] = 4.0  # movable center
        return logits


class _MovingMockDetector:
    model_id = "mock_rt_detr_v2"

    def __init__(self, *, fail_on_frame: int | None = None, oom_on_frame: int | None = None) -> None:
        self.fail_on_frame = fail_on_frame
        self.oom_on_frame = oom_on_frame

    def detect(self, image_rgb: np.ndarray, frame_id: int, timestamp: float) -> DetectionResult:
        if self.oom_on_frame is not None and frame_id == self.oom_on_frame:
            raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM")
        if self.fail_on_frame is not None and frame_id == self.fail_on_frame:
            raise RuntimeError("Simulated detector backend crash")
        h, w = image_rgb.shape[:2]
        shift = (frame_id % 10) * 2.0
        car = Detection(
            frame_id=frame_id,
            timestamp=timestamp,
            bbox=BoundingBoxXYXY(30.0 + shift, 35.0, min(w - 2.0, 95.0 + shift), 85.0),
            canonical_class="car",
            source_class_id=2,
            source_class_name="car",
            confidence=0.88,
            model_id=self.model_id,
        )
        tl = Detection(
            frame_id=frame_id,
            timestamp=timestamp,
            bbox=BoundingBoxXYXY(12.0, 8.0, 26.0, 30.0),
            canonical_class="traffic_light",
            source_class_id=9,
            source_class_name="traffic light",
            confidence=0.72,
            model_id=self.model_id,
            traffic_light=TrafficLightAssessment(
                state=TrafficLightState.UNKNOWN,
                confidence=0.0,
                reason="tiny_region",
                crop_hw=(22, 14),
            ),
        )
        return DetectionResult(frame_id, timestamp, [car, tl], self.model_id, ValidityStatus.VALID, inference_ms=5.0)


class _MockDepthEstimator:
    model_id = "mock_depth_anything_v2"

    def __init__(self, *, return_nan_on_frame: int | None = None) -> None:
        self.return_nan_on_frame = return_nan_on_frame

    def estimate(self, image_rgb: np.ndarray, frame_id: int, timestamp: float) -> DepthResult:
        h, w = image_rgb.shape[:2]
        y_grad = np.linspace(1.0, 12.0, h, dtype=np.float32)[:, None]
        depth_map = np.broadcast_to(y_grad, (h, w)).copy()
        if self.return_nan_on_frame is not None and frame_id == self.return_nan_on_frame:
            depth_map[0, 0] = np.nan
        return DepthResult(
            source_frame_id=frame_id,
            source_timestamp=timestamp,
            relative_depth_map=depth_map,
            representation_type=DEPTH_SEMANTICS_RELATIVE_INVERSE,
            normalization_metadata={"p_low": 1.0, "p_high": 12.0},
            model_id=self.model_id,
            validity_status=ValidityStatus.VALID,
            inference_ms=4.0,
        )


def _write_synthetic_video(path: Path, n_frames: int = 8, hw: tuple[int, int] = (120, 160), fps: float = 20.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (hw[1], hw[0]))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.full((hw[0], hw[1], 3), (30 + i * 5, 45, 60), dtype=np.uint8)
        cv2.rectangle(frame, (30 + i * 2, 35), (95 + i * 2, 85), (220, 180, 90), -1)
        writer.write(frame)
    writer.release()


def test_phase01_checkpoint_preserved_sha256() -> None:
    if not PHASE01_CKPT.is_file():
        pytest.skip("Phase 01 checkpoint not present in this checkout")
    digest = hashlib.sha256(PHASE01_CKPT.read_bytes()).hexdigest()
    assert digest == EXPECTED_PHASE01_SHA256


@pytest.mark.parametrize("schedule", [SchedulePolicy.EVERY_FRAME, SchedulePolicy.SCHEDULED])
def test_end_to_end_video_orchestrator_visualizer_and_mp4_export(tmp_path: Path, schedule: SchedulePolicy) -> None:
    in_mp4 = tmp_path / "synthetic_road.mp4"
    out_mp4 = tmp_path / f"out_{schedule.value}.mp4"
    shot_png = tmp_path / f"shot_{schedule.value}.png"
    _write_synthetic_video(in_mp4, n_frames=8)

    seg = FastSegmentationAdapter(model=_TinySegNet(), arch="tiny_seg", input_hw=(64, 64), device="cpu", amp_fp16=False)
    det = _MovingMockDetector()
    trk = ByteTrackTracker(high_thresh=0.5, low_thresh=0.2, min_hits=2, max_lost_frames=10, default_fps=20.0, include_predicted=True)
    dep = _MockDepthEstimator()
    cfg = OrchestratorConfig(
        mode=PerceptionMode.FULL,
        schedule_policy=schedule,
        seg_stride=1,
        det_stride=2,
        depth_stride=4,
    )
    orch = PerceptionOrchestrator(cfg, segmentation=seg, detector=det, tracker=trk, depth_estimator=dep)
    viz = PerceptionVisualizerV2(preview_hw=(180, 240))

    try:
        summary, _ = run_demo_clip(
            source_path=in_mp4,
            output_video_path=out_mp4,
            stream_id=f"integ_{schedule.value}",
            mode="combined",
            orchestrator=orch,
            visualizer=viz,
            screenshot_path=shot_png,
        )
    finally:
        orch.close()

    assert summary["frames_processed"] == 8
    assert summary["interrupted"] is False
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert shot_png.is_file() and shot_png.stat().st_size > 0
    assert summary["temporal_consistency"]["unique_track_ids"] >= 1
    assert summary["temporal_consistency"]["traffic_light_states_observed"].get("unknown", 0) >= 1
    if schedule == SchedulePolicy.SCHEDULED:
        assert summary["temporal_consistency"]["predicted_track_instances"] > 0
        assert summary["temporal_consistency"]["stale_frame_counts"].get("detection", 0) == 4
        assert summary["temporal_consistency"]["stale_frame_counts"].get("depth", 0) == 6
    else:
        assert summary["temporal_consistency"]["stale_frame_counts"] == {}

    # Verify exported video is readable and preserves exact frame count
    cap = cv2.VideoCapture(str(out_mp4))
    read_count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        read_count += 1
        assert frame.shape[0] % 2 == 0 and frame.shape[1] % 2 == 0
    cap.release()
    assert read_count == 8


def test_integration_failure_injection_oom_nan_depth_and_stream_isolation() -> None:
    seg = FastSegmentationAdapter(model=_TinySegNet(), arch="tiny_seg", input_hw=(64, 64), device="cpu", amp_fp16=False)
    det = _MovingMockDetector(fail_on_frame=2, oom_on_frame=3)
    trk = ByteTrackTracker(high_thresh=0.5, low_thresh=0.2, min_hits=1, max_lost_frames=10, default_fps=20.0, include_predicted=True)
    dep = _MockDepthEstimator(return_nan_on_frame=4)
    orch = PerceptionOrchestrator(
        OrchestratorConfig(mode=PerceptionMode.FULL, schedule_policy=SchedulePolicy.EVERY_FRAME),
        segmentation=seg,
        detector=det,
        tracker=trk,
        depth_estimator=dep,
    )
    viz = PerceptionVisualizerV2(preview_hw=(160, 220))
    frame_rgb = np.full((120, 160, 3), 80, dtype=np.uint8)

    try:
        # Nominal frames 0, 1
        pf0 = orch.process_rgb(frame_rgb, stream_id="clip_A", frame_id=0, timestamp=0.0)
        pf1 = orch.process_rgb(frame_rgb, stream_id="clip_A", frame_id=1, timestamp=0.05)
        assert pf0.degraded_mode_status == DegradedModeStatus.NOMINAL
        assert pf1.degraded_mode_status == DegradedModeStatus.NOMINAL
        assert pf1.tracking is not None and pf1.tracking.observed_track_count >= 1

        # Frame 2: detector runtime exception -> DEGRADED, tracker coasts as PREDICTED (non-empty!)
        pf2 = orch.process_rgb(frame_rgb, stream_id="clip_A", frame_id=2, timestamp=0.10)
        assert pf2.degraded_mode_status == DegradedModeStatus.DEGRADED
        assert pf2.freshness["detection"].validity_status == ValidityStatus.ERROR
        assert pf2.freshness["segmentation"].validity_status == ValidityStatus.VALID
        assert pf2.tracking is not None and len(pf2.tracking.active_tracks) >= 1
        assert all(tr.observation_status == ObservationStatus.PREDICTED for tr in pf2.tracking.active_tracks)

        # Frame 3: simulated CUDA OOM in detector -> DEGRADED, isolated cleanly, renderable in all 7 viz modes
        pf3 = orch.process_rgb(frame_rgb, stream_id="clip_A", frame_id=3, timestamp=0.15)
        assert pf3.degraded_mode_status == DegradedModeStatus.DEGRADED
        assert pf3.detection is not None and "out of memory" in (pf3.detection.error_message or "").lower()
        for mode in VIZ_MODES:
            rendered = viz.render_frame(pf3, mode=mode, stamp=True)
            assert rendered.ndim == 3 and rendered.shape[2] == 3 and rendered.dtype == np.uint8

        # Frame 4: NaN depth map rejected -> DEGRADED, object_depths excluded, detector recovers to VALID
        pf4 = orch.process_rgb(frame_rgb, stream_id="clip_A", frame_id=4, timestamp=0.20)
        assert pf4.degraded_mode_status == DegradedModeStatus.DEGRADED
        assert pf4.freshness["detection"].validity_status == ValidityStatus.VALID
        assert pf4.freshness["depth"].validity_status == ValidityStatus.INVALID
        assert pf4.object_depths == {}

        # Frame 5: full recovery to NOMINAL
        pf5 = orch.process_rgb(frame_rgb, stream_id="clip_A", frame_id=5, timestamp=0.25)
        assert pf5.degraded_mode_status == DegradedModeStatus.NOMINAL
        assert pf5.depth is not None and pf5.depth.representation_type == DEPTH_SEMANTICS_RELATIVE_INVERSE

        # Cross-stream reset isolates track IDs starting cleanly back at 1
        pf_b0 = orch.process_rgb(frame_rgb, stream_id="clip_B", frame_id=0, timestamp=0.0)
        assert pf_b0.tracking is not None
        assert sorted(tr.track_id for tr in pf_b0.tracking.active_tracks) == [1, 2]
        assert "not driving guidance" in PHASE02_STAMP.lower()
    finally:
        orch.close()
        # Verify orchestrator refuses new frames cleanly after shutdown
        with pytest.raises(RuntimeError):
            orch.process_rgb(frame_rgb, stream_id="clip_B", frame_id=1, timestamp=0.05)


def test_keyboard_interrupt_cancels_demo_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    in_mp4 = tmp_path / "cancel_in.mp4"
    out_mp4 = tmp_path / "cancel_out.mp4"
    _write_synthetic_video(in_mp4, n_frames=6)

    seg = FastSegmentationAdapter(model=_TinySegNet(), arch="tiny_seg", input_hw=(64, 64), device="cpu", amp_fp16=False)
    orch = PerceptionOrchestrator(
        OrchestratorConfig(mode=PerceptionMode.SEGMENTATION_ONLY),
        segmentation=seg,
    )
    viz = PerceptionVisualizerV2(preview_hw=(120, 160))

    orig_process = orch.process_rgb
    call_count = 0

    def _interrupt_on_third(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 3:
            raise KeyboardInterrupt("User cancelled")
        return orig_process(*args, **kwargs)

    monkeypatch.setattr(orch, "process_rgb", _interrupt_on_third)
    try:
        summary, _ = run_demo_clip(
            source_path=in_mp4,
            output_video_path=out_mp4,
            stream_id="cancel_test",
            mode="segmentation",
            orchestrator=orch,
            visualizer=viz,
        )
    finally:
        orch.close()

    assert summary["interrupted"] is True
    assert summary["frames_processed"] == 2
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0


def test_demo_rejects_path_alias_and_counts_only_fresh_depth_pairs(tmp_path: Path) -> None:
    in_mp4 = tmp_path / "four_frames.mp4"
    out_mp4 = tmp_path / "four_frames_out.mp4"
    _write_synthetic_video(in_mp4, n_frames=4)

    seg = FastSegmentationAdapter(model=_TinySegNet(), arch="tiny_seg", input_hw=(64, 64), device="cpu", amp_fp16=False)
    det = _MovingMockDetector()
    trk = ByteTrackTracker(high_thresh=0.5, low_thresh=0.2, min_hits=1, max_lost_frames=10, default_fps=20.0, include_predicted=True)
    dep = _MockDepthEstimator()
    orch = PerceptionOrchestrator(
        OrchestratorConfig(mode=PerceptionMode.FULL, schedule_policy=SchedulePolicy.SCHEDULED, seg_stride=1, det_stride=1, depth_stride=4),
        segmentation=seg,
        detector=det,
        tracker=trk,
        depth_estimator=dep,
    )
    viz = PerceptionVisualizerV2(preview_hw=(120, 160))
    try:
        # Reject source == output path aliasing
        with pytest.raises(ValueError, match="alias"):
            run_demo_clip(
                source_path=in_mp4,
                output_video_path=in_mp4,
                stream_id="alias_test",
                mode="combined",
                orchestrator=orch,
                visualizer=viz,
            )
        # 4 frames with depth_stride=4 -> only 1 fresh depth frame (frame 0) -> 0 cross-frame fresh depth pairs!
        summary, _ = run_demo_clip(
            source_path=in_mp4,
            output_video_path=out_mp4,
            stream_id="fresh_depth_test",
            mode="combined",
            orchestrator=orch,
            visualizer=viz,
        )
        assert summary["temporal_consistency"]["relative_depth_order_pairs_evaluated"] == 0
    finally:
        orch.close()
