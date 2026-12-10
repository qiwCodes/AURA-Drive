"""Phase 07 Workstream C — End-to-End Neural Simulation Pipeline Profiler & Closed-Loop Throughput Benchmark.

Measures matched closed-loop `SIM_NEURAL_CAMERA` throughput, Real-Time Factor (RTF), fresh neural E2E FPS,
per-stage latency breakdown, per-model update frequency & observation age, CUDA VRAM, and PNG/telemetry
overhead across:
  1. Frozen Phase 05 PyTorch baseline (`NeuralCameraPerceptionBridge`, untouched)
  2. Phase 07 PyTorch Optimized (`every_frame`)
  3. Phase 07 all-ONNX CUDA exploratory comparison (`every_frame`)
  4. Phase 07 parity-selected backends (`every_frame`)
  5. Phase 07 parity-selected backends (`depth_stride_2`, with cached depth marked stale)
  6. Phase 07 bounded async worker (`maxsize=2`, `drop_oldest`, explicit drops and observation age)

Never counts duplicate/cached frames as fresh neural inferences. Never substitutes Ground Truth.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.presentation import encode_png
from simulation.core.closed_loop import ClosedLoopSimulator
from simulation.scenarios.loader import scenario_from_dict
from simulation.sensors.neural_bridge import NeuralCameraPerceptionBridge
from simulation.sensors.neural_bridge_v7 import NeuralCameraPerceptionBridgeV7, NeuralProfileV7Config
from simulation.sensors.virtual_camera import PerspectiveVirtualCamera, VirtualCameraConfig
from src.contracts.perception import FramePacket
from src.contracts.simulation import ExecutionPolicy, SimulationMode
from src.evaluation.memory_stability import interpret_sustained_memory
from src.inference_backends import (
    AsyncBoundedPerceptionWorker,
    InferenceBackendKind,
    SchedulingProfile,
)
from tools.eval_phase07_backends_and_export import parity_selected_backends

ASSETS_DIR = REPO_ROOT / "reports/assets/phase07"
MANIFEST_PATH = REPO_ROOT / "reports/assets/phase05/scenario_manifests_v5_1_lossless.json"


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _profile_clean_no_extra_probes(
    spec: Any,
    profile_label: str,
    bridge_factory,
    *,
    warmup_steps: int = 15,
    measured_steps: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    """Pure closed-loop timing with ZERO extra PNG/JSON side work inside the measured loop."""
    _reset_cuda()
    cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset="daylight"))
    bridge = bridge_factory(cam)
    sim = ClosedLoopSimulator(
        spec,
        simulation_mode=SimulationMode.SIM_NEURAL_CAMERA,
        execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME,
        seed=seed,
        virtual_camera=cam,
        neural_bridge=bridge,
    )
    stage_cam_render_ms: list[float] = []
    stage_bridge_total_ms: list[float] = []
    stage_perc_ms: list[float] = []
    stage_fusion_ms: list[float] = []
    stage_scene_adapt_ms: list[float] = []
    stage_rgb_upload_ms: list[float] = []
    stage_seg_ms: list[float] = []
    stage_det_ms: list[float] = []
    stage_depth_ms: list[float] = []
    stage_track_ms: list[float] = []

    fresh_seg = fresh_det = fresh_depth = all_fresh = total_neural = 0
    depth_ages_sec: list[float] = []
    measuring = False
    orig_render = cam.render
    orig_process = bridge.process_frame

    def timed_render(*args, **kwargs):
        t0 = perf_counter()
        out = orig_render(*args, **kwargs)
        if measuring:
            stage_cam_render_ms.append((perf_counter() - t0) * 1000.0)
        return out

    def timed_process(*args, **kwargs):
        nonlocal fresh_seg, fresh_det, fresh_depth, all_fresh, total_neural
        t0 = perf_counter()
        out = orig_process(*args, **kwargs)
        dt = (perf_counter() - t0) * 1000.0
        if measuring:
            total_neural += 1
            stage_bridge_total_ms.append(dt)
            stage_perc_ms.append(float(out.perception_latency_ms))
            stage_fusion_ms.append(float(out.fusion_latency_ms))
            tb = getattr(out, "timing_breakdown", None)
            if tb is not None:
                stage_scene_adapt_ms.append(float(getattr(out, "scene_adapt_latency_ms", 0.0)))
                stage_rgb_upload_ms.append(float(tb.rgb_upload_ms))
                stage_seg_ms.append(float(tb.seg_preprocess_ms + tb.seg_infer_ms + tb.seg_postprocess_ms))
                stage_det_ms.append(float(tb.det_preprocess_ms + tb.det_infer_ms + tb.det_postprocess_ms))
                stage_depth_ms.append(float(tb.depth_preprocess_ms + tb.depth_infer_ms + tb.depth_postprocess_ms))
                stage_track_ms.append(float(tb.tracking_ms))
                fresh_seg += int(tb.seg_fresh)
                fresh_det += int(tb.det_fresh)
                fresh_depth += int(tb.depth_fresh)
                all_fresh += int(tb.seg_fresh and tb.det_fresh and tb.depth_fresh)
                if tb.depth_age_sec is not None:
                    depth_ages_sec.append(float(tb.depth_age_sec))
            else:
                fresh_seg += 1
                fresh_det += 1
                fresh_depth += 1
                all_fresh += 1
                depth_ages_sec.append(0.0)
        return out

    cam.render = timed_render
    bridge.process_frame = timed_process

    for _ in range(warmup_steps):
        if sim.is_finished:
            sim.reset(seed)
        sim.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    measuring = True
    process = psutil.Process()
    rss_start_mib = process.memory_info().rss / 1024**2
    t_sim_start = sim.sim_time_sec
    step_latencies_ms: list[float] = []
    t_wall0 = perf_counter()
    steps_run = 0
    last_res = None
    for _ in range(measured_steps):
        if sim.is_finished:
            break
        ts0 = perf_counter()
        last_res = sim.step()
        step_latencies_ms.append((perf_counter() - ts0) * 1000.0)
        steps_run += 1
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_sec = perf_counter() - t_wall0
    rss_end_mib = process.memory_info().rss / 1024**2
    sim_sec = max(0.0, sim.sim_time_sec - t_sim_start)
    measuring = False

    # Measure isolated PNG encode overhead on 15 frames outside the closed-loop timer
    snap = getattr(last_res, "snapshot", last_res) if last_res is not None else sim.reset(seed)
    sample_cam, _ = orig_render(
        road=sim.road, ego_x_m=snap.ego_true.x_m, ego_y_m=snap.ego_true.y_m, ego_yaw_rad=snap.ego_true.yaw_rad,
        actors=sim._actor_states(snap.sim_time_sec), frame_id=999, timestamp_sec=snap.sim_time_sec,
    )
    png_ms = []
    for _ in range(15):
        tp0 = perf_counter()
        encode_png(sample_cam.rgb_image)
        png_ms.append((perf_counter() - tp0) * 1000.0)

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**2), 3) if torch.cuda.is_available() else 0.0
    peak_resv = round(torch.cuda.max_memory_reserved() / (1024**2), 3) if torch.cuda.is_available() else 0.0
    prov = bridge.provenance_summary() if hasattr(bridge, "provenance_summary") else {"profile_id": "frozen_phase05_pytorch"}
    bridge.close()
    del sim, bridge, cam
    _reset_cuda()

    return {
        "profile_label": profile_label,
        "provenance": prov,
        "measured_physics_steps": steps_run,
        "sim_seconds_elapsed": round(sim_sec, 4),
        "wall_seconds_elapsed": round(wall_sec, 4),
        "closed_loop_rtf": round(sim_sec / wall_sec, 4) if wall_sec > 0 else 0.0,
        "physics_steps_per_sec": round(steps_run / wall_sec, 3) if wall_sec > 0 else 0.0,
        "neural_sensor_frames_total": total_neural,
        "fresh_counts": {
            "seg": fresh_seg,
            "det": fresh_det,
            "depth": fresh_depth,
            "all_3_models_fresh": all_fresh,
        },
        "closed_loop_e2e_sensor_fps": round(total_neural / wall_sec, 3) if wall_sec > 0 else 0.0,
        "closed_loop_all_models_fresh_fps": round(all_fresh / wall_sec, 3) if wall_sec > 0 else 0.0,
        "per_model_fresh_hz": {
            "segmentation_hz": round(fresh_seg / wall_sec, 3) if wall_sec > 0 else 0.0,
            "detection_hz": round(fresh_det / wall_sec, 3) if wall_sec > 0 else 0.0,
            "depth_hz": round(fresh_depth / wall_sec, 3) if wall_sec > 0 else 0.0,
        },
        "depth_data_age_sec": _stats(depth_ages_sec),
        "cuda_memory_mib": {"peak_allocated_mib": peak_alloc, "peak_reserved_mib": peak_resv},
        "process_rss_mib": {"before_measured_loop": round(rss_start_mib, 2), "after_measured_loop": round(rss_end_mib, 2)},
        "isolated_png_encode_ms": _stats(png_ms),
        "stage_latencies_ms": {
            "physics_step_ms": _stats(step_latencies_ms),
            "virtual_camera_render_ms": _stats(stage_cam_render_ms),
            "bridge_total_ms": _stats(stage_bridge_total_ms),
            "perception_total_ms": _stats(stage_perc_ms),
            "fusion_ms": _stats(stage_fusion_ms),
            "scene_adapt_ms": _stats(stage_scene_adapt_ms),
            "rgb_upload_ms": _stats(stage_rgb_upload_ms),
            "segmentation_ms": _stats(stage_seg_ms),
            "detection_ms": _stats(stage_det_ms),
            "depth_ms": _stats(stage_depth_ms),
            "tracking_ms": _stats(stage_track_ms),
        },
    }


def _profile_async_worker(spec: Any) -> dict[str, Any]:
    _reset_cuda()
    cam = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset="daylight"))
    seg, det, depth = parity_selected_backends()
    bridge = NeuralCameraPerceptionBridgeV7(
        cam,
        NeuralProfileV7Config(
            profile_id="phase07_async_bounded",
            seg_backend=seg,
            det_backend=det,
            depth_backend=depth,
            scheduling_profile=SchedulingProfile.EVERY_FRAME,
        ),
    )
    sim = ClosedLoopSimulator(
        spec, simulation_mode=SimulationMode.SIM_ORACLE, execution_policy=ExecutionPolicy.DETERMINISTIC_SIM_TIME, seed=42,
    )
    frames: list[FramePacket] = []
    step_res = sim.reset(42)
    for i in range(30):
        snap = getattr(step_res, "snapshot", step_res)
        cf, _ = cam.render(
            road=sim.road, ego_x_m=snap.ego_true.x_m, ego_y_m=snap.ego_true.y_m, ego_yaw_rad=snap.ego_true.yaw_rad,
            actors=sim._actor_states(snap.sim_time_sec), frame_id=i, timestamp_sec=round(i * 0.1, 4),
        )
        frames.append(FramePacket("async_bench", i, round(i * 0.1, 4), cf.rgb_image.shape, {}, cf.rgb_image))
        for _ in range(5):
            if not sim.is_finished:
                step_res = sim.step()

    worker = AsyncBoundedPerceptionWorker(bridge.pipeline)
    try:
        # Warmup 3 frames
        for k in range(3):
            worker.submit_frame(frames[k]).result(timeout=30.0)
        # Burst submit remaining 27 frames (simulating fast 50 Hz producer into maxsize=2 bounded queue)
        t0 = perf_counter()
        futures = [worker.submit_frame(pkt) for pkt in frames[3:]]
        completed = []
        cancelled = 0
        for fut in futures:
            if fut.cancelled():
                cancelled += 1
                continue
            completed.append(fut.result(timeout=30.0))
        wall_sec = perf_counter() - t0
        obs_ages = [float(r.observation_age_sec) for r in completed if r.observation_age_sec is not None]
        q_waits = [float(r.queue_wait_sec) * 1000.0 for r in completed]
        perc_ms = [float(r.timing.total_perception_ms) for r in completed]
        dropped = worker.dropped_frames
    finally:
        worker.close()
        bridge.close()
    _reset_cuda()

    return {
        "submitted_frames": len(frames) - 3,
        "completed_fresh_frames": len(completed),
        "dropped_frames": dropped,
        "cancelled_futures": cancelled,
        "burst_wall_sec": round(wall_sec, 4),
        "completed_throughput_fps": round(len(completed) / wall_sec, 3) if wall_sec > 0 else 0.0,
        "observation_age_sec": _stats(obs_ages),
        "queue_wait_ms": _stats(q_waits),
        "perception_ms": _stats(perc_ms),
    }


def _profile_sustained(spec: Any, config: NeuralProfileV7Config, duration_sec: float, *, phase07r_evaluation: bool = False) -> dict[str, Any]:
    camera = PerspectiveVirtualCamera(VirtualCameraConfig(lighting_preset=spec.lighting_preset))
    bridge = NeuralCameraPerceptionBridgeV7(camera, config)
    process = psutil.Process()
    device = torch.device(bridge.device)
    samples = []
    try:
        sim = ClosedLoopSimulator(spec, simulation_mode=SimulationMode.SIM_NEURAL_CAMERA, seed=42,
                                  virtual_camera=camera, neural_bridge=bridge, phase07r_evaluation=phase07r_evaluation)
        for _ in range(20):
            sim.step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        steps = completed = neural_frames = 0
        sample_due = 0.0
        while True:
            elapsed = perf_counter() - started
            done = elapsed >= duration_sec
            if done or elapsed >= sample_due:
                free, total = torch.cuda.mem_get_info(device)
                samples.append({"elapsed_sec": elapsed, "rss_mib": process.memory_info().rss / 1024**2,
                                "cuda_reserved_mib": torch.cuda.memory_reserved(device) / 1024**2,
                                "device_used_mib": (total - free) / 1024**2})
                sample_due += 5.0
                if len(samples) == 1 or len(samples) % 12 == 0 or done:
                    print(f"  V7 soak {elapsed:.1f}s · {steps} physics steps · {neural_frames} neural frames", flush=True)
            if done:
                break
            if sim.is_finished:
                completed += 1
                sim.reset(42)
            step = sim.step()
            for event in sim._tick_events:
                if event["event_type"] == "sensor_error":
                    raise RuntimeError(event["message"])
            steps += 1
            neural_frames += int(step.executed_tick.neural_metrics is not None)
        rss = [sample["rss_mib"] for sample in samples]
        status = interpret_sustained_memory(ram_start_mb=rss[0], ram_end_mb=rss[-1], ram_peak_mb=max(rss),
                                            duration_sec=elapsed, samples_mb=rss,
                                            sample_times_sec=[sample["elapsed_sec"] for sample in samples])
        return {"schema_version": "7.0.0-sustained-neural-profile", "generated_utc": datetime.now(UTC).isoformat(),
                "scenario_id": spec.scenario_id, "seed": 42, "process_id": process.pid,
                "profile": bridge.provenance_summary(), "gpu": torch.cuda.get_device_name(device),
                "duration_sec": elapsed, "physics_steps": steps, "completed_episodes": completed,
                **({"phase07r_evaluation": True} if phase07r_evaluation else {}),
                "neural_frames": neural_frames, "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
                "peak_sampled_device_used_mib": max(sample["device_used_mib"] for sample in samples),
                "rss_interpretation": status.to_dict(), "samples": samples}
    finally:
        bridge.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sustained-seconds", type=int, help="Run a standalone sustained V7 profile for at least 600 seconds")
    args = parser.parse_args()
    if args.sustained_seconds is not None and args.sustained_seconds < 600:
        parser.error("--sustained-seconds must be at least 600")
    raw_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    spec_map = {item["scenario_id"]: scenario_from_dict(item) for item in raw_manifest.get("scenarios", [])}
    # Use p5_nom_06_moving_lead_follow (populated moving lead car + full road + detection + tracking + depth + fusion + planning!)
    spec = spec_map["p5_nom_06_moving_lead_follow"]

    promoted_seg, promoted_det, promoted_dep = parity_selected_backends()
    if args.sustained_seconds is not None:
        report = _profile_sustained(spec, NeuralProfileV7Config(
            profile_id="phase07_promoted_every_frame", seg_backend=promoted_seg,
            det_backend=promoted_det, depth_backend=promoted_dep,
        ), args.sustained_seconds)
        (ASSETS_DIR / "workstream_c_sustained_neural_profile.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        return 0

    profiles = [
        (
            "frozen_phase05_pytorch_baseline",
            lambda cam: NeuralCameraPerceptionBridge(cam, device="cuda"),
        ),
        (
            "phase07_pytorch_optimized_every_frame",
            lambda cam: NeuralCameraPerceptionBridgeV7(
                cam,
                NeuralProfileV7Config(
                    profile_id="phase07_pytorch_optimized_every_frame",
                    seg_backend=InferenceBackendKind.PYTORCH_OPTIMIZED,
                    det_backend=InferenceBackendKind.PYTORCH_OPTIMIZED,
                    depth_backend=InferenceBackendKind.PYTORCH_OPTIMIZED,
                    scheduling_profile=SchedulingProfile.EVERY_FRAME,
                ),
            ),
        ),
        (
            "phase07_onnxruntime_cuda_every_frame",
            lambda cam: NeuralCameraPerceptionBridgeV7(
                cam,
                NeuralProfileV7Config(
                    profile_id="phase07_onnxruntime_cuda_every_frame",
                    seg_backend=InferenceBackendKind.ONNXRUNTIME_CUDA,
                    det_backend=InferenceBackendKind.ONNXRUNTIME_CUDA,
                    depth_backend=InferenceBackendKind.ONNXRUNTIME_CUDA,
                    scheduling_profile=SchedulingProfile.EVERY_FRAME,
                ),
            ),
        ),
        (
            "phase07_promoted_every_frame",
            lambda cam: NeuralCameraPerceptionBridgeV7(
                cam,
                NeuralProfileV7Config(
                    profile_id="phase07_promoted_every_frame",
                    seg_backend=promoted_seg,
                    det_backend=promoted_det,
                    depth_backend=promoted_dep,
                    scheduling_profile=SchedulingProfile.EVERY_FRAME,
                ),
            ),
        ),
        (
            "phase07_promoted_depth_stride_2",
            lambda cam: NeuralCameraPerceptionBridgeV7(
                cam,
                NeuralProfileV7Config(
                    profile_id="phase07_promoted_depth_stride_2",
                    seg_backend=promoted_seg,
                    det_backend=promoted_det,
                    depth_backend=promoted_dep,
                    scheduling_profile=SchedulingProfile.DEPTH_STRIDE_2,
                ),
            ),
        ),
    ]

    results = []
    for label, factory in profiles:
        print(f"[Workstream C] Profiling closed-loop neural pipeline: {label} ...")
        res = _profile_clean_no_extra_probes(spec, label, factory, warmup_steps=15, measured_steps=150, seed=42)
        results.append(res)
        print(
            f"  {label:40s} | E2E_sensor={res['closed_loop_e2e_sensor_fps']:6.2f} FPS | "
            f"AllFresh={res['closed_loop_all_models_fresh_fps']:6.2f} FPS | RTF={res['closed_loop_rtf']:5.3f}x | "
            f"VRAM_peak={res['cuda_memory_mib']['peak_reserved_mib']:6.1f} MiB | "
            f"bridge_mean={res['stage_latencies_ms']['bridge_total_ms']['mean']:6.2f} ms"
        )

    print("[Workstream C] Profiling AsyncBoundedPerceptionWorker (maxsize=2, drop_oldest)...")
    async_res = _profile_async_worker(spec)
    print(f"  Async worker: completed={async_res['completed_fresh_frames']}/{async_res['submitted_frames']} dropped={async_res['dropped_frames']} fps={async_res['completed_throughput_fps']:.2f}")

    out = {
        "schema_version": "7.0.0-workstream-c-pipeline-profile",
        "generated_utc": datetime.now(UTC).isoformat(),
        "scenario_id": spec.scenario_id,
        "seed": 42,
        "promoted_backends_used": {
            "segmentation": promoted_seg.value,
            "detection": promoted_det.value,
            "depth": promoted_dep.value,
        },
        "closed_loop_profiles": results,
        "async_bounded_worker": async_res,
    }
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "workstream_c_pipeline_profile.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("[Workstream C] Saved reports/assets/phase07/workstream_c_pipeline_profile.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
