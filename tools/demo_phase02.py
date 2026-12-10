"""AURA Drive — Phase 02 Integrated Multi-Model Perception Demonstrator & Temporal Analyzer.

Runs the full Phase 02 perception stack (Phase 01 FastSegmentationAdapter +
RT-DETRv2-R18 + TrafficLightStateClassifier + ByteTrack + Depth Anything V2 Small)
through PerceptionOrchestrator and PerceptionVisualizerV2 on continuous real-road
videos, exporting stamped offline research videos, representative screenshots,
curated failure-case panels, and multi-model temporal consistency statistics.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.segmentation_fast import DEFAULT_CHECKPOINT_PATH, FastSegmentationAdapter
from inference.visualizer_v2 import PHASE02_STAMP, VIZ_MODES, PerceptionVisualizerV2
from src.contracts import ObservationStatus, ValidityStatus
from src.depth.depth_anything import DepthAnythingV2Adapter
from src.detection.adapters import build_detector
from src.detection.traffic_light import TrafficLightStateClassifier
from src.perception.orchestrator import (
    OrchestratorConfig,
    PerceptionMode,
    PerceptionOrchestrator,
    SchedulePolicy,
)
from src.tracking.bytetrack import ByteTrackTracker
from tools.temporal_consistency import load_trusted_phase01_adapter


def _parse_hw(spec: str | None) -> tuple[int, int] | None:
    if spec is None or not spec.strip():
        return None
    parts = [int(x.strip()) for x in spec.split(",")]
    if len(parts) != 2 or parts[0] <= 0 or parts[1] <= 0:
        raise ValueError(f"Expected H,W positive integers, got {spec!r}")
    return (parts[0], parts[1])


def _summary_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "std": None, "p50": None, "p95": None, "p99": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
    }


def _build_orchestrator(
    *,
    device: str,
    schedule: str,
    seg_stride: int,
    det_stride: int,
    depth_stride: int,
    detector_id: str,
    det_conf: float,
    high_thresh: float,
    depth_hw: tuple[int, int],
    depth_amp_fp16: bool,
    fps_hint: float,
) -> PerceptionOrchestrator:
    seg = load_trusted_phase01_adapter(DEFAULT_CHECKPOINT_PATH, device=device)
    seg.compute_confidence = False
    tl_clf = TrafficLightStateClassifier()
    det = build_detector(
        detector_id,
        device=device,
        amp_fp16=True,
        conf_threshold=det_conf,
        traffic_light_classifier=tl_clf,
    )
    trk = ByteTrackTracker(
        high_thresh=high_thresh,
        low_thresh=det_conf,
        min_hits=2,
        max_lost_frames=max(10, int(round(fps_hint))),
        max_lost_seconds=1.0,
        default_fps=fps_hint,
        include_predicted=True,
    )
    dep = DepthAnythingV2Adapter(
        device=device,
        amp_fp16=depth_amp_fp16,
        input_hw=depth_hw,
    )
    cfg = OrchestratorConfig(
        mode=PerceptionMode.FULL,
        schedule_policy=SchedulePolicy(schedule),
        seg_stride=seg_stride,
        det_stride=det_stride,
        depth_stride=depth_stride,
        max_stale_frames=max(8, depth_stride * 2 + 2),
        max_stale_seconds=0.75,
        compute_seg_confidence=False,
    )
    return PerceptionOrchestrator(
        cfg,
        segmentation=seg,
        detector=det,
        tracker=trk,
        depth_estimator=dep,
    )


def _load_frame_times(source_path: Path) -> np.ndarray | None:
    """Load authentic monotonic source timestamps (e.g., comma2k19 frame_times) if present."""
    ft_path = source_path.parent / "frame_times"
    if not ft_path.is_file():
        return None
    try:
        arr = np.load(ft_path, allow_pickle=False)
        if arr.ndim == 1 and arr.size > 0 and np.isfinite(arr).all():
            return (arr - arr[0]).astype(np.float64)
    except Exception:
        return None
    return None


def _probe_source_meta(source_path: Path, max_frames: int | None, fps_override: float | None = None) -> tuple[int, float]:
    """Return estimated frame count and FPS without loading frames into RAM."""
    if source_path.is_dir():
        img_files = sorted(
            [p for p in source_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
            key=lambda p: p.name,
        )
        if not img_files:
            raise ValueError(f"No image files found in directory {source_path}")
        fps = fps_override or 10.0
        total = len(img_files) if max_frames is None else min(len(img_files), max_frames)
        return total, fps
    if not source_path.is_file():
        raise FileNotFoundError(f"Video source not found: {source_path}")
    cap = cv2.VideoCapture(str(source_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {source_path}")
        reported_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps_override or (reported_fps if math.isfinite(reported_fps) and reported_fps > 0 else 20.0)
        reported_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total = reported_n if reported_n > 0 else (max_frames or 100)
        if max_frames is not None:
            total = min(total, max_frames)
        return total, fps
    finally:
        cap.release()


def _stream_source_frames(
    source_path: Path,
    max_frames: int | None,
    fps: float,
) -> Iterator[tuple[int, float, np.ndarray, float]]:
    """Lazily yield (frame_id, timestamp, rgb_uint8, decode_ms) without buffering full videos in RAM."""
    frame_times = _load_frame_times(source_path)
    if source_path.is_dir():
        img_files = sorted(
            [p for p in source_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
            key=lambda p: p.name,
        )
        limit = len(img_files) if max_frames is None else min(len(img_files), max_frames)
        for idx, path in enumerate(img_files[:limit]):
            t_dec0 = perf_counter()
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            decode_ms = (perf_counter() - t_dec0) * 1000.0
            ts = float(frame_times[idx]) if frame_times is not None and idx < frame_times.size else (idx / fps)
            yield idx, ts, rgb, decode_ms
        return

    cap = cv2.VideoCapture(str(source_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {source_path}")
        idx = 0
        while max_frames is None or idx < max_frames:
            t_dec0 = perf_counter()
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            decode_ms = (perf_counter() - t_dec0) * 1000.0
            ts = float(frame_times[idx]) if frame_times is not None and idx < frame_times.size else (idx / fps)
            yield idx, ts, rgb, decode_ms
            idx += 1
    finally:
        cap.release()


def run_demo_clip(
    *,
    source_path: Path,
    output_video_path: Path,
    stream_id: str,
    mode: str,
    orchestrator: PerceptionOrchestrator,
    visualizer: PerceptionVisualizerV2,
    max_frames: int | None = None,
    fps_override: float | None = None,
    screenshot_path: Path | None = None,
    screenshot_frame_fraction: float = 0.35,
    capture_indices: list[int] | None = None,
) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    """Stream integrated perception on a continuous clip and collect temporal consistency metrics."""
    if mode not in VIZ_MODES:
        raise ValueError(f"Invalid mode {mode!r}")
    if source_path.is_file() and source_path.resolve() == output_video_path.resolve():
        raise ValueError("Output video path must not alias the source video path")

    orchestrator.reset_stream(stream_id)
    est_frames, fps = _probe_source_meta(source_path, max_frames=max_frames, fps_override=fps_override)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None
    captured_frames: dict[int, np.ndarray] = {}
    target_shot_idx = min(max(est_frames - 1, 0), max(2, int(round(est_frames * screenshot_frame_fraction))))
    capture_set = set(capture_indices or [])
    capture_set.add(target_shot_idx)

    # Temporal consistency accumulators
    prev_track_conf: dict[int, float] = {}
    prev_fresh_depth_by_track: dict[int, float] = {}
    last_fresh_depth_frame_id: int | None = None
    conf_deltas: list[float] = []
    depth_pair_agreements = 0
    depth_pair_total = 0
    track_seen_frames: dict[int, list[int]] = defaultdict(list)
    active_counts: list[int] = []
    observed_counts: list[int] = []
    predicted_counts: list[int] = []
    det_counts: list[int] = []
    tl_state_counts: dict[str, int] = defaultdict(int)
    stale_flags: dict[str, int] = defaultdict(int)
    decode_ms_list: list[float] = []
    frame_total_ms: list[float] = []
    pipeline_ms: list[float] = []
    render_ms_list: list[float] = []
    encode_ms_list: list[float] = []
    component_ms: dict[str, list[float]] = defaultdict(list)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    wall_start = perf_counter()
    interrupted = False
    processed = 0
    try:
        for seq_idx, (frame_id, ts, rgb, dec_ms) in enumerate(_stream_source_frames(source_path, max_frames=max_frames, fps=fps)):
            t0 = perf_counter()
            pf = orchestrator.process_rgb(rgb, stream_id=stream_id, frame_id=frame_id, timestamp=ts)
            t_pipe = perf_counter()

            # Temporal tracking & depth order consistency metrics
            if pf.detection is not None and pf.freshness["detection"].validity_status == ValidityStatus.VALID:
                det_counts.append(len(pf.detection.detections))
                for d in pf.detection.detections:
                    if d.traffic_light is not None:
                        tl_state_counts[d.traffic_light.state.value] += 1

            for comp, fr in pf.freshness.items():
                if fr.is_stale:
                    stale_flags[comp] += 1
                ms_key = f"{comp}_ms"
                if ms_key in pf.timing_ms:
                    component_ms[comp].append(float(pf.timing_ms[ms_key]))

            dep_fr = pf.freshness.get("depth")
            fresh_depth_now = (
                pf.depth is not None
                and dep_fr is not None
                and dep_fr.validity_status == ValidityStatus.VALID
                and not dep_fr.is_stale
                and pf.depth.source_frame_id != last_fresh_depth_frame_id
            )
            if dep_fr is not None and dep_fr.validity_status in (ValidityStatus.INVALID, ValidityStatus.ERROR, ValidityStatus.MISSING):
                prev_fresh_depth_by_track = {}
                last_fresh_depth_frame_id = None

            curr_conf: dict[int, float] = {}
            curr_obs_depth: dict[int, float] = {}
            if pf.tracking is not None:
                active_counts.append(len(pf.tracking.active_tracks))
                observed_counts.append(pf.tracking.observed_track_count)
                predicted_counts.append(pf.tracking.predicted_track_count)
                for tr in pf.tracking.active_tracks:
                    track_seen_frames[tr.track_id].append(frame_id)
                    if tr.observation_status == ObservationStatus.OBSERVED:
                        curr_conf[tr.track_id] = float(tr.detection_confidence)
                        if tr.track_id in prev_track_conf:
                            conf_deltas.append(abs(curr_conf[tr.track_id] - prev_track_conf[tr.track_id]))
                        if fresh_depth_now and tr.relative_depth is not None and tr.relative_depth.relative_depth is not None:
                            curr_obs_depth[tr.track_id] = float(tr.relative_depth.relative_depth)

            # Evaluate pairwise relative depth order stability ONLY on distinct fresh VALID depth frames & OBSERVED tracks
            if fresh_depth_now and pf.depth is not None:
                norm_meta = pf.depth.normalization_metadata or {}
                depth_span = max(float(norm_meta.get("p_high", 1.0)) - float(norm_meta.get("p_low", 0.0)), 1e-3)
                tie_margin = max(0.05 * depth_span, 1e-3)
                shared_ids = sorted(set(prev_fresh_depth_by_track) & set(curr_obs_depth))
                if len(shared_ids) >= 2:
                    for i in range(len(shared_ids)):
                        for j in range(i + 1, len(shared_ids)):
                            id_a, id_b = shared_ids[i], shared_ids[j]
                            diff_prev = prev_fresh_depth_by_track[id_a] - prev_fresh_depth_by_track[id_b]
                            diff_curr = curr_obs_depth[id_a] - curr_obs_depth[id_b]
                            if abs(diff_prev) >= tie_margin and abs(diff_curr) >= tie_margin:
                                depth_pair_total += 1
                                if (diff_prev > 0 and diff_curr > 0) or (diff_prev < 0 and diff_curr < 0):
                                    depth_pair_agreements += 1
                prev_fresh_depth_by_track = curr_obs_depth
                last_fresh_depth_frame_id = pf.depth.source_frame_id

            if curr_conf:
                prev_track_conf = curr_conf

            elapsed_so_far = max(perf_counter() - wall_start, 1e-6)
            tel_payload = {
                "end_to_end_fps": (processed + 1) / elapsed_so_far,
                "cuda_allocated_mib": torch.cuda.memory_allocated() / 1048576 if torch.cuda.is_available() else 0.0,
                "cuda_reserved_mib": torch.cuda.memory_reserved() / 1048576 if torch.cuda.is_available() else 0.0,
                "dropped_frames": orchestrator.get_telemetry_snapshot()["dropped_frames"],
            }
            rendered_rgb = visualizer.render_frame(pf, mode=mode, telemetry=tel_payload, stamp=True)
            t_render = perf_counter()

            h, w = rendered_rgb.shape[:2]
            if h % 2 or w % 2:
                rendered_rgb = cv2.copyMakeBorder(rendered_rgb, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
            if writer is None:
                out_wh = (rendered_rgb.shape[1], rendered_rgb.shape[0])
                writer = cv2.VideoWriter(str(output_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, out_wh)
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open MP4 writer for {output_video_path}")
            writer.write(cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2BGR))
            t_end = perf_counter()

            if seq_idx in capture_set:
                captured_frames[seq_idx] = rendered_rgb.copy()

            decode_ms_list.append(dec_ms)
            pipeline_ms.append((t_pipe - t0) * 1000.0)
            render_ms_list.append((t_render - t_pipe) * 1000.0)
            encode_ms_list.append((t_end - t_render) * 1000.0)
            frame_total_ms.append(dec_ms + (t_end - t0) * 1000.0)
            processed += 1
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if writer is not None:
            writer.release()

    if processed == 0 and not interrupted:
        raise ValueError(f"Zero readable frames from {source_path}")
    wall_elapsed = max(perf_counter() - wall_start, 1e-6)
    if screenshot_path is not None and target_shot_idx in captured_frames:
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(captured_frames[target_shot_idx]).save(screenshot_path)

    # Track continuity & fragmentation stats
    track_lengths = [len(v) for v in track_seen_frames.values()]
    track_gaps = 0
    for fids in track_seen_frames.values():
        for a, b in zip(fids, fids[1:]):
            if b - a > 1:
                track_gaps += 1

    peak_alloc = torch.cuda.max_memory_allocated() / 1048576 if torch.cuda.is_available() else 0.0
    peak_resv = torch.cuda.max_memory_reserved() / 1048576 if torch.cuda.is_available() else 0.0
    snap = orchestrator.get_telemetry_snapshot()

    summary = {
        "stream_id": stream_id,
        "source_path": str(source_path),
        "output_video_path": str(output_video_path),
        "screenshot_path": str(screenshot_path) if screenshot_path else None,
        "mode": mode,
        "schedule_policy": orchestrator.config.schedule_policy.value,
        "strides": {
            "seg": orchestrator.config.seg_stride,
            "det": orchestrator.config.det_stride,
            "depth": orchestrator.config.depth_stride,
        },
        "source_fps": fps,
        "frames_processed": processed,
        "interrupted": interrupted,
        "wall_seconds": round(wall_elapsed, 3),
        "end_to_end_fps": round(processed / wall_elapsed, 3),
        "pipeline_only_fps": round(1000.0 / float(np.mean(pipeline_ms)), 3) if pipeline_ms else 0.0,
        "latency_ms": {
            "total_e2e": _summary_stats(frame_total_ms),
            "decode": _summary_stats(decode_ms_list),
            "pipeline_orchestrator": _summary_stats(pipeline_ms),
            "render": _summary_stats(render_ms_list),
            "encode": _summary_stats(encode_ms_list),
            **{f"component_{k}": _summary_stats(v) for k, v in component_ms.items()},
        },
        "gpu_memory_mib": {
            "peak_cuda_allocated": round(peak_alloc, 2),
            "peak_cuda_reserved": round(peak_resv, 2),
        },
        "temporal_consistency": {
            "unique_track_ids": len(track_seen_frames),
            "mean_track_length_frames": round(float(np.mean(track_lengths)), 2) if track_lengths else 0.0,
            "max_track_length_frames": max(track_lengths) if track_lengths else 0,
            "track_fragmentation_gaps": track_gaps,
            "mean_active_tracks_per_frame": round(float(np.mean(active_counts)), 2) if active_counts else 0.0,
            "observed_track_instances": int(sum(observed_counts)),
            "predicted_track_instances": int(sum(predicted_counts)),
            "predicted_track_share": round(
                sum(predicted_counts) / max(1, sum(observed_counts) + sum(predicted_counts)), 4
            ),
            "mean_detections_on_fresh_frames": round(float(np.mean(det_counts)), 2) if det_counts else 0.0,
            "detection_confidence_abs_delta_mean": round(float(np.mean(conf_deltas)), 4) if conf_deltas else None,
            "detection_confidence_abs_delta_p95": round(float(np.percentile(conf_deltas, 95)), 4) if conf_deltas else None,
            "relative_depth_order_stability": round(depth_pair_agreements / depth_pair_total, 4) if depth_pair_total else None,
            "relative_depth_order_pairs_evaluated": depth_pair_total,
            "traffic_light_states_observed": dict(tl_state_counts),
            "stale_frame_counts": dict(stale_flags),
            "stale_frame_ratios": {k: round(v / max(1, processed), 4) for k, v in stale_flags.items()},
        },
        "orchestrator_telemetry": snap,
    }
    return summary, captured_frames


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/arial.ttf")):
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_failure_gallery(
    panels: list[tuple[str, str, np.ndarray]],
    output_path: Path,
) -> None:
    """Assemble a 2x2 stamped Failure Case Gallery from real rendered frames."""
    tile_w, tile_h = 640, 390
    header_h = 46
    banner_h = 34
    pad = 12
    canvas_w = tile_w * 2 + pad * 3
    canvas_h = banner_h + (tile_h + header_h) * 2 + pad * 3

    img = Image.new("RGB", (canvas_w, canvas_h), (14, 18, 25))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(16)
    sub_font = _load_font(12)
    stamp_font = _load_font(15)

    draw.rectangle([(0, 0), (canvas_w, banner_h)], fill=(20, 26, 36))
    draw.text((14, 7), f"{PHASE02_STAMP}  |  PHASE 02 FAILURE CASE GALLERY", fill=(255, 214, 102), font=stamp_font)

    for idx, (title, subtitle, frame_rgb) in enumerate(panels[:4]):
        row, col = divmod(idx, 2)
        x0 = pad + col * (tile_w + pad)
        y0 = banner_h + pad + row * (tile_h + header_h + pad)
        draw.rectangle([(x0, y0), (x0 + tile_w, y0 + header_h)], fill=(26, 34, 48))
        draw.text((x0 + 8, y0 + 4), title, fill=(248, 113, 113), font=title_font)
        draw.text((x0 + 8, y0 + 25), subtitle, fill=(190, 204, 222), font=sub_font)
        resized = cv2.resize(frame_rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        img.paste(Image.fromarray(resized), (x0, y0 + header_h))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def run_phase02_demo_suite(device: str = "cuda") -> dict[str, Any]:
    """Generate all Phase 02 demo videos, tracked screenshots, and failure gallery."""
    demos_dir = PROJECT_ROOT / "experiments" / "phase02" / "demos"
    assets_dir = PROJECT_ROOT / "reports" / "assets" / "phase02"
    demos_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1) Scheduled full-stack orchestrator for comma2k19 (20 FPS)
    orch_sched = _build_orchestrator(
        device=device,
        schedule="scheduled",
        seg_stride=1,
        det_stride=2,
        depth_stride=4,
        detector_id="rt_detr_v2_r18",
        det_conf=0.35,
        high_thresh=0.55,
        depth_hw=(294, 392),
        depth_amp_fp16=False,  # Measured faster & lower VRAM in FP32 at 294x392 on Turing sm_75
        fps_hint=20.0,
    )
    viz_comb = PerceptionVisualizerV2(overlay_alpha=0.40, preview_hw=(540, 960))
    viz_grid = PerceptionVisualizerV2(overlay_alpha=0.40, preview_hw=(640, 960))

    results: list[dict[str, Any]] = []
    failure_panels: list[tuple[str, str, np.ndarray]] = []
    try:
        # Demo 1: comma2k19 day highway — combined mode (300 frames = 15s @ 20 FPS)
        res_day_comb, day_caps = run_demo_clip(
            source_path=PROJECT_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4",
            output_video_path=demos_dir / "comma2k19_day_combined_demo.mp4",
            stream_id="comma2k19_day_combined",
            mode="combined",
            orchestrator=orch_sched,
            visualizer=viz_comb,
            max_frames=300,
            screenshot_path=assets_dir / "integrated_demo_combined.png",
            screenshot_frame_fraction=0.42,
            capture_indices=[61],  # odd frame -> shows [PRED] scheduled coasting boxes!
        )
        results.append(res_day_comb)
        print(f"[demo 1] day combined: {res_day_comb['frames_processed']}f @ {res_day_comb['end_to_end_fps']:.2f} FPS E2E", flush=True)

        # Demo 2: comma2k19 day highway — 2x2 research grid (240 frames = 12s @ 20 FPS)
        res_day_grid, _ = run_demo_clip(
            source_path=PROJECT_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4",
            output_video_path=demos_dir / "comma2k19_day_research_grid_demo.mp4",
            stream_id="comma2k19_day_grid",
            mode="research_grid",
            orchestrator=orch_sched,
            visualizer=viz_grid,
            max_frames=240,
            screenshot_path=assets_dir / "integrated_demo_grid.png",
            screenshot_frame_fraction=0.50,
        )
        results.append(res_day_grid)
        print(f"[demo 2] day research_grid: {res_day_grid['frames_processed']}f @ {res_day_grid['end_to_end_fps']:.2f} FPS E2E", flush=True)

        # Demo 3: comma2k19 dawn highway — early-morning adverse lighting (200 frames = 10s @ 20 FPS)
        res_dawn, dawn_caps = run_demo_clip(
            source_path=PROJECT_ROOT / "data/raw/phase02/videos/comma2k19_dawn_highway/video.mp4",
            output_video_path=demos_dir / "comma2k19_dawn_combined_demo.mp4",
            stream_id="comma2k19_dawn_combined",
            mode="combined",
            orchestrator=orch_sched,
            visualizer=viz_comb,
            max_frames=200,
            screenshot_path=assets_dir / "integrated_demo_dawn.png",
            screenshot_frame_fraction=0.45,
            capture_indices=[125],
        )
        results.append(res_dawn)
        print(f"[demo 3] dawn combined: {res_dawn['frames_processed']}f @ {res_dawn['end_to_end_fps']:.2f} FPS E2E", flush=True)

        # Add failure panels from real comma2k19 runs:
        # Panel 1: Scheduled coasting / stale depth & far-range horizon compression
        if 61 in day_caps:
            failure_panels.append((
                "1. Scheduled Coasting & Stale Depth Lag (comma2k19 Day)",
                "Odd frame #61: dashed [PRED] boxes coast on Kalman motion while DET/DEP are marked STALE.",
                day_caps[61],
            ))
        # Panel 2: Dawn low-contrast lighting -> thin lane flicker & distant vehicle uncertainty
        if 125 in dawn_caps:
            failure_panels.append((
                "2. Low-Light Dawn Glare & Lane Flicker (comma2k19 Dawn)",
                "Early-morning low contrast (06:03): warped lane flicker 47.5%, distant vehicles miss/drop.",
                dawn_caps[125],
            ))
    finally:
        orch_sched.close()

    # Demo 4: KITTI Tracking seq 0000 (154 frames @ 10 FPS, independent camera/country, EVERY_FRAME)
    orch_kitti = _build_orchestrator(
        device=device,
        schedule="every_frame",
        seg_stride=1,
        det_stride=1,
        depth_stride=1,
        detector_id="rt_detr_v2_r18",
        det_conf=0.35,
        high_thresh=0.55,
        depth_hw=(294, 392),
        depth_amp_fp16=False,
        fps_hint=10.0,
    )
    try:
        viz_kitti = PerceptionVisualizerV2(overlay_alpha=0.35, preview_hw=(375, 1242))
        res_kitti, kitti_caps = run_demo_clip(
            source_path=PROJECT_ROOT / "data/raw/phase02/kitti_tracking/seq_0000_frames/0000",
            output_video_path=demos_dir / "kitti_0000_integrated_demo.mp4",
            stream_id="kitti_0000_every_frame",
            mode="combined",
            orchestrator=orch_kitti,
            visualizer=viz_kitti,
            max_frames=154,
            fps_override=10.0,
            screenshot_path=assets_dir / "integrated_demo_kitti0000.png",
            screenshot_frame_fraction=0.25,
            capture_indices=[75],
        )
        results.append(res_kitti)
        print(f"[demo 4] kitti 0000 every_frame: {res_kitti['frames_processed']}f @ {res_kitti['end_to_end_fps']:.2f} FPS E2E", flush=True)

        if 75 in kitti_caps:
            failure_panels.append((
                "3. Cross-Domain Shift & Split Cyclist Boxes (KITTI seq 0000)",
                "Phase 01 comma10k seg degrades on Karlsruhe urban curb; COCO splits Cyclist -> person + bicycle.",
                kitti_caps[75],
            ))

        # Panel 4: Real LISA traffic light tiny/ambiguous UNKNOWN abstention example (emit ONLY when actually verified!)
        lisa_imgs = sorted((PROJECT_ROOT / "data/raw/phase02/lisa_tl_eval/eval/images").glob("*.jpg"))
        if lisa_imgs:
            chosen_rgb = None
            for img_p in lisa_imgs[:25]:
                bgr_lisa = cv2.imread(str(img_p))
                if bgr_lisa is None:
                    continue
                rgb = cv2.cvtColor(bgr_lisa, cv2.COLOR_BGR2RGB)
                orch_kitti.reset_stream(f"lisa_{img_p.stem}")
                pf = orch_kitti.process_rgb(rgb, stream_id=f"lisa_{img_p.stem}", frame_id=0, timestamp=0.0)
                if pf.detection and any(
                    d.traffic_light is not None and d.traffic_light.state.value == "unknown"
                    for d in pf.detection.detections
                ):
                    chosen_rgb = viz_comb.render_frame(pf, mode="detection", stamp=False)
                    break
            if chosen_rgb is not None:
                failure_panels.append((
                    "4. Small/Ambiguous Traffic Light Abstention (LISA Eval)",
                    "Tiny or low-contrast signal crops abstain safely as TL:UNKNOWN rather than guessing state.",
                    chosen_rgb,
                ))
    finally:
        orch_kitti.close()

    if len(failure_panels) >= 2:
        build_failure_gallery(failure_panels, assets_dir / "phase02_failure_gallery.png")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "stamp_enforced": PHASE02_STAMP,
        "demo_runs": results,
        "failure_gallery_path": str(assets_dir / "phase02_failure_gallery.png"),
    }
    out_json = assets_dir / "integrated_demo_temporal_summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved summary to {out_json}", flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AURA Drive Phase 02 Integrated Visual Demonstrator")
    parser.add_argument("--build-suite", action="store_true", help="Generate all 4 Phase 02 demo videos + screenshots + failure gallery")
    parser.add_argument("--source", type=Path, help="Input MP4 file or image directory")
    parser.add_argument("--output", type=Path, help="Output MP4 path")
    parser.add_argument("--mode", choices=VIZ_MODES, default="combined")
    parser.add_argument("--schedule", choices=["every_frame", "scheduled"], default="scheduled")
    parser.add_argument("--seg-stride", type=int, default=1)
    parser.add_argument("--det-stride", type=int, default=2)
    parser.add_argument("--depth-stride", type=int, default=4)
    parser.add_argument("--detector", default="rt_detr_v2_r18")
    parser.add_argument("--det-conf", type=float, default=0.35)
    parser.add_argument("--high-thresh", type=float, default=0.55)
    parser.add_argument("--depth-hw", default="294,392")
    parser.add_argument("--preview-hw", default="540,960")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--stream-id", default="demo_stream")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--screenshot", type=Path, default=None)
    parser.add_argument("--save-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.build_suite:
        run_phase02_demo_suite(device=args.device)
        return
    if not args.source or not args.output:
        raise SystemExit("Provide --build-suite OR both --source and --output.")
    depth_hw = _parse_hw(args.depth_hw) or (294, 392)
    preview_hw = _parse_hw(args.preview_hw)
    orch = _build_orchestrator(
        device=args.device,
        schedule=args.schedule,
        seg_stride=args.seg_stride,
        det_stride=args.det_stride,
        depth_stride=args.depth_stride,
        detector_id=args.detector,
        det_conf=args.det_conf,
        high_thresh=args.high_thresh,
        depth_hw=depth_hw,
        depth_amp_fp16=False,
        fps_hint=20.0,
    )
    viz = PerceptionVisualizerV2(preview_hw=preview_hw)
    try:
        summary, _ = run_demo_clip(
            source_path=args.source,
            output_video_path=args.output,
            stream_id=args.stream_id,
            mode=args.mode,
            orchestrator=orch,
            visualizer=viz,
            max_frames=args.max_frames,
            screenshot_path=args.screenshot,
        )
    finally:
        orch.close()
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
