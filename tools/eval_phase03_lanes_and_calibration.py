"""AURA Drive — Phase 03 Temporal Lane Stabilization (Protocol F) & Confidence Calibration (Protocol G).

Protocol G (Post-Hoc Confidence Calibration on Frozen Phase 01 Segmentation Weights):
- Fits a single positive scalar temperature T > 0 strictly on comma10k val.json (987 frames)
  after verifying zero dongle/route overlap with test.json (988 frames) and verifying the
  frozen Phase 01 checkpoint SHA-256.
- Writes the versioned sidecar configs/phase03_segmentation_calibration.json without modifying
  checkpoint weights.
- Evaluates uncalibrated (T=1.0) vs calibrated (T=T_val) on BOTH the 250-frame Phase 02 baseline
  test slice AND all 988 held-out test frames (Global ECE, MCE with bin sample counts, NLL, Brier,
  class-wise calibration, boundary-region calibration, reliability diagrams, confidence-vs-coverage).

Protocol F (Lane Geometry Reconstruction & Causal Ego-Motion-Aware Temporal BEV Stabilization):
- Evaluates synthetic ground-truth curved lanes (accuracy, jitter, step lag, occlusion recovery,
  false persistence / expiry) and identical real-road sequences (comma2k19 day with verified
  recorded global_pose, comma2k19 dawn without pose, KITTI 0000 & untouched 0002 with OXTS pose)
  before vs after causal temporal stabilization.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference.segmentation_fast import DEFAULT_CHECKPOINT_PATH
from src.fusion.ego_mask import EgoMaskConfig, EgoMaskEvaluator
from src.fusion.ego_motion import (
    EgoMotionDelta,
    EgoMotionSource,
    EgoPoseRecord,
    RecordedPoseEgoMotionProvider,
    UnavailableEgoMotionProvider,
    load_comma2k19_global_poses,
    load_kitti_oxts_poses,
    warp_bev_points_2d,
)
from src.fusion.lane_geometry import (
    LaneEvidenceStatus,
    LaneReconstructionConfig,
    LaneReconstructor,
)
from src.fusion.temporal_bev import (
    TemporalBEVConfig,
    TemporalBEVStabilizer,
    non_causal_offline_smooth_lane_series,
)
from src.geometry import BEVGridSpec, IPMTransformer, RigidTransform, euler_zyx_from_rotation, load_camera_registry, rotation_from_euler_zyx
from src.perception.calibration import (
    CalibrationAccumulator,
    CalibrationArtifact,
    TemperatureScaler,
    validate_disjoint_split_ids,
)
from src.perception.comma10k import ROAD_CLASS_NAMES, decode_mask_rgb, load_rgb_image
from tools.acquire_phase03_assets import parse_kitti_keyval_file
from tools.temporal_consistency import (
    FROZEN_PHASE01_SHA256,
    _warp_mask_with_flow,
    compute_lane_flicker_rate,
    load_trusted_phase01_adapter,
)
from training.trainer import cuda_autocast

OUT_DIR = REPO_ROOT / "reports/assets/phase03"
SIDECAR_PATH = REPO_ROOT / "configs/phase03_segmentation_calibration.json"
CAMERAS_YAML = REPO_ROOT / "configs/phase03_cameras.yaml"
SPATIAL_YAML = REPO_ROOT / "configs/phase03_spatial.yaml"
COMMA10K_ROOT = REPO_ROOT / "data/raw/comma10k"


def _load_spatial_cfg() -> dict[str, Any]:
    return yaml.safe_load(SPATIAL_YAML.read_text(encoding="utf-8"))


def _transform_kitti_oxts_to_bev_vehicle_frame(
    oxts_poses: list[EgoPoseRecord], calib_path: Path, velo_height_m: float = 1.73
) -> list[EgoPoseRecord]:
    """Express KITTI OXTS poses (at IMU origin) in the BEV vehicle frame (origin on ground below Velodyne)."""
    kv = parse_kitti_keyval_file(calib_path)
    tr = kv["Tr_imu_velo"].reshape(3, 4)
    t_veh_from_imu = RigidTransform(tr[:, :3], tr[:, 3] + np.array([0.0, 0.0, velo_height_m], dtype=np.float64))
    t_imu_from_veh = t_veh_from_imu.inverse()
    out: list[EgoPoseRecord] = []
    origin = None
    for rec in oxts_poses:
        t_world_from_veh = rec.T_world_from_vehicle.compose(t_imu_from_veh)
        if origin is None:
            origin = t_world_from_veh.translation.copy()
        pos_rel = t_world_from_veh.translation - origin
        t_rel = RigidTransform(t_world_from_veh.rotation, pos_rel)
        roll, pitch, yaw = euler_zyx_from_rotation(t_rel.rotation)
        out.append(
            EgoPoseRecord(
                rec.frame_id,
                rec.timestamp_sec,
                rec.source,
                tuple(pos_rel.tolist()),
                roll,
                pitch,
                yaw,
                rec.speed_mps,
                t_rel,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Protocol G: Post-Hoc Confidence Calibration
# ---------------------------------------------------------------------------

def _iter_comma10k_logits_and_targets(
    adapter: Any, entries: list[dict[str, Any]], max_frames: int | None = None
):
    model = adapter.model
    device = adapter.device
    mean_t = adapter._mean_t if device.type == "cuda" else None
    std_t = adapter._std_t if device.type == "cuda" else None
    in_h, in_w = adapter.input_hw

    subset = entries[:max_frames] if max_frames is not None else entries
    with torch.inference_mode():
        for rec in subset:
            img_path = COMMA10K_ROOT / rec["image_relpath"]
            msk_path = COMMA10K_ROOT / rec["mask_relpath"]
            img_rgb = load_rgb_image(img_path)
            msk_rgb = load_rgb_image(msk_path)
            target_full, _ = decode_mask_rgb(msk_rgb, allow_driver_class=False)
            target_hw = cv2.resize(target_full, (in_w, in_h), interpolation=cv2.INTER_NEAREST)

            resized = cv2.resize(img_rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            if device.type == "cuda":
                tensor = torch.from_numpy(np.ascontiguousarray(resized)).to(device, non_blocking=True).permute(2, 0, 1)
                tensor = tensor.float().div_(255.0).sub_(mean_t).div_(std_t)
            else:
                arr = (resized.astype(np.float32) / 255.0 - adapter._mean) / adapter._std
                tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
            with cuda_autocast(adapter.amp_fp16):
                logits = model(tensor.unsqueeze(0))[0].float().cpu().numpy()  # (C, H, W)
            yield logits, target_hw


def _plot_reliability_and_coverage(before: dict[str, Any], after: dict[str, Any], temperature: float, out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=140)
    fig.patch.set_facecolor("#0f141c")
    for ax in axes.ravel():
        ax.set_facecolor("#161d28")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color="#283548", alpha=0.55)

    def plot_rel(ax, b_stats, a_stats, title):
        ax.plot([0, 1], [0, 1], ls="--", color="#94a3b8", lw=1.2, label="Perfect calibration")
        for st, col, lbl in ((b_stats, "#f87171", f"Uncalibrated (T=1.0, ECE={b_stats['ece']:.4f})"),
                             (a_stats, "#38bdf8", f"Calibrated (T={temperature:.3f}, ECE={a_stats['ece']:.4f})")):
            xs = [b["mean_conf"] for b in st["bins"] if b["count"] > 0]
            ys = [b["empirical_acc"] for b in st["bins"] if b["count"] > 0]
            ax.plot(xs, ys, marker="o", ms=4.5, lw=1.8, color=col, label=lbl)
        ax.set_title(title, color="#f1f5f9", fontsize=10)
        ax.set_xlabel("Mean Predicted Confidence", color="#cbd5e1")
        ax.set_ylabel("Empirical Accuracy", color="#cbd5e1")
        ax.set_xlim(0.2, 1.02)
        ax.set_ylim(0.2, 1.02)
        ax.legend(facecolor="#0f141c", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)

    plot_rel(axes[0, 0], before["global"], after["global"], "Global Reliability Diagram (Held-Out comma10k test, n=988)")
    plot_rel(axes[0, 1], before["boundary"], after["boundary"], "Boundary-Region Reliability Diagram (3x3 Label Edges)")

    # Rare classes predicted-class reliability: lane_markings & movable
    ax = axes[1, 0]
    ax.plot([0, 1], [0, 1], ls="--", color="#94a3b8", lw=1.2, label="Perfect")
    for cls_name, col_b, col_a in (("lane_markings", "#fb923c", "#34d399"), ("movable", "#f472b6", "#38bdf8")):
        sb = before["classwise"][cls_name]["predicted_class"]
        sa = after["classwise"][cls_name]["predicted_class"]
        ax.plot([b["mean_conf"] for b in sb["bins"] if b["count"] > 0],
                [b["empirical_acc"] for b in sb["bins"] if b["count"] > 0],
                ls=":", marker="x", ms=4, lw=1.5, color=col_b, label=f"{cls_name} raw (ECE={sb['ece']:.4f})")
        ax.plot([b["mean_conf"] for b in sa["bins"] if b["count"] > 0],
                [b["empirical_acc"] for b in sa["bins"] if b["count"] > 0],
                ls="-", marker="o", ms=4, lw=1.8, color=col_a, label=f"{cls_name} cal (ECE={sa['ece']:.4f})")
    ax.set_title("Rare-Class Predicted Reliability (lane_markings & movable)", color="#f1f5f9", fontsize=10)
    ax.set_xlabel("Mean Predicted Confidence", color="#cbd5e1")
    ax.set_ylabel("Empirical Accuracy", color="#cbd5e1")
    ax.set_xlim(0.2, 1.02)
    ax.set_ylim(0.2, 1.02)
    ax.legend(facecolor="#0f141c", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=7.5)

    # Confidence-vs-Coverage curve
    ax = axes[1, 1]
    for st, col, lbl in ((before, "#f87171", "Uncalibrated (T=1.0)"), (after, "#38bdf8", f"Calibrated (T={temperature:.3f})")):
        cov = [c["coverage"] for c in st["confidence_vs_coverage"] if c["selective_accuracy"] is not None]
        acc = [c["selective_accuracy"] for c in st["confidence_vs_coverage"] if c["selective_accuracy"] is not None]
        ax.plot(cov, acc, marker="o", ms=4.5, lw=1.8, color=col, label=lbl)
    ax.set_title("Selective Accuracy vs Coverage (Confidence Thresholds 0.50..0.99)", color="#f1f5f9", fontsize=10)
    ax.set_xlabel("Retained Pixel Coverage Fraction", color="#cbd5e1")
    ax.set_ylabel("Selective Pixel Accuracy", color="#cbd5e1")
    ax.legend(facecolor="#0f141c", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_protocol_g_calibration(adapter: Any, spatial_cfg: dict[str, Any], *, reuse_sidecar: bool = False) -> dict[str, Any]:
    val_entries = json.loads((REPO_ROOT / "data/processed/splits/val.json").read_text(encoding="utf-8"))
    test_entries = json.loads((REPO_ROOT / "data/processed/splits/test.json").read_text(encoding="utf-8"))

    validate_disjoint_split_ids([e["dongle_id"] for e in val_entries], [e["dongle_id"] for e in test_entries])
    validate_disjoint_split_ids([e["route_id"] for e in val_entries], [e["route_id"] for e in test_entries])
    validate_disjoint_split_ids([e["filename"] for e in val_entries], [e["filename"] for e in test_entries])

    ckpt_sha = hashlib.sha256(DEFAULT_CHECKPOINT_PATH.read_bytes()).hexdigest()
    if ckpt_sha != FROZEN_PHASE01_SHA256:
        raise RuntimeError(f"Frozen Phase 01 checkpoint hash mismatch: {ckpt_sha}")

    if reuse_sidecar and SIDECAR_PATH.is_file():
        artifact = CalibrationArtifact.load_json(SIDECAR_PATH)
        if artifact.checkpoint_sha256 != ckpt_sha:
            raise RuntimeError("Saved calibration sidecar checkpoint hash does not match frozen Phase 01 checkpoint")
        t_opt = artifact.temperature
        print(f"Reusing verified calibration sidecar T = {t_opt:.6f} (fitted on val.json, argmax_preserved={artifact.argmax_preservation_verified})")
    else:
        print(f"Fitting temperature strictly on comma10k val.json ({len(val_entries)} frames)...")
        scaler = TemperatureScaler(samples_per_frame=4096, max_fit_samples=4_000_000, seed=int(spatial_cfg["calibration"]["seed"]))
        t_opt = scaler.fit_streaming(_iter_comma10k_logits_and_targets(adapter, val_entries), ignore_index=255)
        print(f"Fitted T = {t_opt:.6f} (val sample NLL: {scaler.fit_nll_before:.5f} -> {scaler.fit_nll_after:.5f}, argmax_preserved={scaler.argmax_preservation_verified})")
        artifact = CalibrationArtifact(
            schema_version="3.0.0",
            model_id=adapter.model_id,
            checkpoint_sha256=ckpt_sha,
            method="temperature_scaling",
            temperature=t_opt,
            fit_split="data/processed/splits/val.json (987 device-disjoint frames)",
            fit_sample_count=scaler.fit_sample_count,
            fit_nll_before=scaler.fit_nll_before,
            fit_nll_after=scaler.fit_nll_after,
            argmax_preservation_verified=scaler.argmax_preservation_verified,
            notes="Post-hoc scalar temperature fitted strictly on comma10k val.json; frozen Phase 01 weights untouched. Calibrated confidence does not guarantee correctness, OOD detection, or driving safety.",
        )
        artifact.save_json(SIDECAR_PATH)

    # Exact Phase 02 strided 250-frame selection rule (matches tools/temporal_consistency.py:261 bit-for-bit!)
    p2_step = max(len(test_entries) // 250, 1)
    p2_slice_indices = set(range(0, len(test_entries), p2_step)[:250])
    num_bins = int(spatial_cfg["calibration"]["num_bins"])

    print(f"Evaluating uncalibrated (T=1.0) vs calibrated (T={t_opt:.4f}) on held-out comma10k test.json ({len(test_entries)} frames, Phase 02 strided slice n={len(p2_slice_indices)})...")
    acc_250_raw = CalibrationAccumulator(num_bins=num_bins, class_names=ROAD_CLASS_NAMES)
    acc_250_cal = CalibrationAccumulator(num_bins=num_bins, class_names=ROAD_CLASS_NAMES)
    acc_full_raw = CalibrationAccumulator(num_bins=num_bins, class_names=ROAD_CLASS_NAMES)
    acc_full_cal = CalibrationAccumulator(num_bins=num_bins, class_names=ROAD_CLASS_NAMES)
    argmax_identical_frames = 0

    for idx, (logits, target_hw) in enumerate(_iter_comma10k_logits_and_targets(adapter, test_entries)):
        if TemperatureScaler.verify_argmax_preserved(logits, t_opt, class_axis=0):
            argmax_identical_frames += 1
        acc_full_raw.update_from_logits(logits, target_hw, temperature=1.0, class_axis=0)
        acc_full_cal.update_from_logits(logits, target_hw, temperature=t_opt, class_axis=0)
        if idx in p2_slice_indices:
            acc_250_raw.update_from_logits(logits, target_hw, temperature=1.0, class_axis=0)
            acc_250_cal.update_from_logits(logits, target_hw, temperature=t_opt, class_axis=0)

    res_250_raw = acc_250_raw.compute()
    res_250_cal = acc_250_cal.compute()
    res_full_raw = acc_full_raw.compute()
    res_full_cal = acc_full_cal.compute()

    _plot_reliability_and_coverage(res_full_raw, res_full_cal, t_opt, OUT_DIR / "reliability_diagrams.png")

    # Compact summary stripping verbose raw bin sums while keeping bins & counts
    def strip_heavy(d: dict[str, Any]) -> dict[str, Any]:
        out = dict(d)
        for key in ("global", "boundary"):
            out[key] = {k: v for k, v in d[key].items() if k not in ("bin_conf_sum", "bin_acc_sum")}
        out["classwise"] = {}
        for cname, cdict in d["classwise"].items():
            out["classwise"][cname] = {
                "pixel_share": cdict["pixel_share"],
                "predicted_pixel_share": cdict["predicted_pixel_share"],
                "one_vs_rest": {k: v for k, v in cdict["one_vs_rest"].items() if k not in ("bin_conf_sum", "bin_acc_sum")},
                "predicted_class": {k: v for k, v in cdict["predicted_class"].items() if k not in ("bin_conf_sum", "bin_acc_sum")},
            }
        return out

    payload = {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sidecar_artifact": artifact.to_dict(),
        "split_isolation_verified": {
            "val_frames": len(val_entries),
            "test_frames": len(test_entries),
            "dongle_overlap": 0,
            "route_overlap": 0,
            "filename_overlap": 0,
        },
        "test_argmax_preservation": {
            "frames_checked": len(test_entries),
            "frames_identical_argmax": argmax_identical_frames,
            "exact_preservation_ratio": round(argmax_identical_frames / max(1, len(test_entries)), 6),
        },
        "test_250_phase02_slice_before": strip_heavy(res_250_raw),
        "test_250_phase02_slice_after": strip_heavy(res_250_cal),
        "test_full_988_before": strip_heavy(res_full_raw),
        "test_full_988_after": strip_heavy(res_full_cal),
    }
    (OUT_DIR / "calibration_eval_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Protocol F: Lane Reconstruction & Causal Temporal BEV Stabilization
# ---------------------------------------------------------------------------

def _warp_bev_mask_by_ego_motion(prev_mask: np.ndarray, motion: EgoMotionDelta, grid: BEVGridSpec) -> tuple[np.ndarray, np.ndarray]:
    """Warp a previous-frame BEV boolean mask into current vehicle BEV coordinates."""
    h, w = prev_mask.shape
    if not motion.can_warp_bev or motion.T_curr_from_prev_vehicle is None:
        return prev_mask.copy(), np.ones((h, w), dtype=bool)
    # Inverse transform maps current point -> previous point for cv2.remap backward mapping
    t_prev_from_curr = motion.T_curr_from_prev_vehicle.inverse()
    rows, cols = np.indices((h, w), dtype=np.float64)
    xs, ys = grid.bev_rc_to_vehicle_xy(rows.ravel(), cols.ravel())
    pts_curr = np.column_stack((xs, ys, np.zeros_like(xs)))
    pts_prev = t_prev_from_curr.transform_points(pts_curr)
    pr, pc = grid.vehicle_xy_to_bev_rc(pts_prev[:, 0], pts_prev[:, 1])
    map_x = pc.reshape(h, w).astype(np.float32)
    map_y = pr.reshape(h, w).astype(np.float32)
    valid = (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1)
    warped = cv2.remap(prev_mask.astype(np.uint8), map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return warped, valid


def _bev_mask_flicker_iou(curr_mask: np.ndarray, prev_mask: np.ndarray, motion: EgoMotionDelta, grid: BEVGridSpec, min_union: int = 15) -> tuple[float | None, float | None]:
    warped_prev, valid = _warp_bev_mask_by_ego_motion(prev_mask, motion, grid)
    union = (curr_mask | warped_prev) & valid
    uc = int(np.count_nonzero(union))
    if uc < min_union:
        return None, None
    inter = int(np.count_nonzero(curr_mask & warped_prev & valid))
    iou = inter / uc
    return iou, 1.0 - iou


def _reproject_bev_mask_to_image(bev_mask: np.ndarray, ipm: IPMTransformer, image_hw: tuple[int, int]) -> np.ndarray:
    """Reproject a BEV lane mask back into the image plane (H_image_from_bev maps BEV(col,row)->image(u,v))."""
    h_img, w_img = image_hw
    img_mask = cv2.warpPerspective(
        bev_mask.astype(np.uint8),
        ipm.H_image_from_bev,
        (w_img, h_img),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return img_mask > 0


def run_synthetic_temporal_benchmark(grid: BEVGridSpec, spatial_cfg: dict[str, Any]) -> dict[str, Any]:
    """Synthetic fixed-world curved-road benchmark testing accuracy, jitter, step lag, occlusion recovery, and expiry.

    Generates observations from a fixed world-frame gentle sinusoidal road curve transformed into
    the moving ego frame so ego-motion warping T_curr_from_prev_vehicle aligns t-1 onto t exactly.
    """
    rng = np.random.default_rng(42)
    lc = spatial_cfg["lane_reconstruction"]
    tc = spatial_cfg["temporal_bev"]
    recon = LaneReconstructor(
        None,
        LaneReconstructionConfig(
            min_component_area_px=int(lc["min_component_area_px"]),
            min_bev_points=int(lc["min_bev_points"]),
            min_x_span_m=float(lc["min_x_span_m"]),
            seed=42,
        ),
    )

    modes = ("raw_passthrough", "confidence_ema", "kalman", "adaptive_kalman_ema")
    results: dict[str, Any] = {}

    dx = 0.75
    dt = 0.05
    t_curr_from_prev = RigidTransform(np.eye(3), np.array([-dx, 0.0, 0.0]))
    motion = EgoMotionDelta(
        source=EgoMotionSource.SYNTHETIC_GROUND_TRUTH,
        is_external_dataset_pose=False,
        is_metric=True,
        valid=True,
        dt_sec=dt,
        dx_forward_m=dx,
        dy_lateral_m=0.0,
        dz_up_m=0.0,
        dyaw_rad=0.0,
        dpitch_rad=0.0,
        droll_rad=0.0,
        speed_mps=dx / dt,
        yaw_rate_rad_s=0.0,
        T_curr_from_prev_vehicle=t_curr_from_prev,
    )

    # Fixed world-frame road centerline: y_world(X_w) = 1.6 * sin(X_w / 60.0)
    # Ego drives along x_ego_world = fid * dx, shifting laterally by -0.80 m at fid >= 75 (lanes appear +0.80 m left in ego frame)
    def world_centerline_y(x_world: np.ndarray | float) -> np.ndarray | float:
        return 1.6 * np.sin(np.asarray(x_world) / 60.0)

    rows, cols = np.indices((grid.height_px, grid.width_px))
    gx, gy = grid.bev_rc_to_vehicle_xy(rows, cols)
    frames_data = []
    for fid in range(120):
        mask = np.zeros((grid.height_px, grid.width_px), dtype=np.uint8)
        gt_y_at_15 = None
        x_w_ego = fid * dx
        if fid < 60 or (64 <= fid < 105):
            shift = 0.80 if fid >= 75 else 0.0
            noise_l = float(rng.normal(0.0, 0.14))
            noise_r = float(rng.normal(0.0, 0.14))
            yc = world_centerline_y(gx + x_w_ego)
            yl_true = yc + 1.80 + shift
            yr_true = yc - 1.80 + shift
            yc15 = float(world_centerline_y(15.0 + x_w_ego))
            gt_y_at_15 = (yc15 + 1.80 + shift, yc15 - 1.80 + shift)
            valid_x = (gx >= 5.0) & (gx <= 38.0)
            dash_l = ((gx + x_w_ego) % 8.0) < 4.5
            lane_px = valid_x & (
                ((np.abs(gy - (yl_true + noise_l)) <= 0.25) & dash_l)
                | (np.abs(gy - (yr_true + noise_r)) <= 0.25)
            )
            mask[lane_px] = 1
        frames_data.append((fid, mask, gt_y_at_15))

    for mode in modes:
        stab = TemporalBEVStabilizer(
            TemporalBEVConfig(
                filter_mode=mode,
                base_ema_alpha=float(tc["base_ema_alpha"]),
                min_ema_alpha=float(tc["min_ema_alpha"]),
                max_ema_alpha=float(tc["max_ema_alpha"]),
                max_missing_frames=int(tc["max_missing_frames"]),
                max_stale_seconds=float(tc["max_stale_seconds"]),
            )
        )
        lat_errs, jitters, flickers = [], [], []
        prev_y_left = None
        prev_bev = None
        step_lag_frames = None
        occlusion_held_frames = 0
        occlusion_recovery_frames = None
        false_persistence_frames = 0
        series_for_noncausal = []
        gt_for_noncausal = []

        for fid, mask, gt_y15 in frames_data:
            lane_res = recon.reconstruct_bev(mask, grid, is_metric=True)
            out = stab.update("syn_curve", fid, fid * dt, lane_res, motion if fid > 0 else None, grid_spec=grid)

            # Match left boundary strictly whose support contains x=15m and closest to expected left lane
            left_lanes = [
                b for b in out.stabilized_lanes
                if b.poly_coeffs_y_of_x is not None and b.x_min_m <= 15.0 <= b.x_max_m
                and b.side == "left"
            ]
            left_lanes.sort(key=lambda b: abs(float(np.polyval(b.poly_coeffs_y_of_x, 15.0)) - (gt_y15[0] if gt_y15 else 2.0)))
            y_l15 = float(np.polyval(left_lanes[0].poly_coeffs_y_of_x, 15.0)) if left_lanes else None
            if y_l15 is not None and gt_y15 is not None and fid < 60:
                series_for_noncausal.append(y_l15)
                gt_for_noncausal.append(gt_y15[0])

            if gt_y15 is not None and y_l15 is not None:
                if fid < 60 or (64 <= fid < 75) or fid >= 82:
                    lat_errs.append(abs(y_l15 - gt_y15[0]))
                if prev_y_left is not None and fid < 60:
                    # Measure jitter relative to true world-curve progression (residual frame-to-frame jump)
                    jitters.append(abs((y_l15 - gt_y15[0]) - prev_y_left))
            prev_y_left = (y_l15 - gt_y15[0]) if (fid < 60 and y_l15 is not None and gt_y15 is not None) else None

            if 60 <= fid <= 63 and left_lanes:
                occlusion_held_frames += 1
            if fid >= 64 and occlusion_recovery_frames is None and left_lanes and left_lanes[0].evidence_status == LaneEvidenceStatus.FITTED_BOUNDARY:
                occlusion_recovery_frames = fid - 64
            if 75 <= fid < 105 and step_lag_frames is None and y_l15 is not None and gt_y15 is not None:
                # 80% of +0.80 m step reached -> within 0.16 m of new target gt_y15[0]
                if y_l15 >= (gt_y15[0] - 0.16):
                    step_lag_frames = fid - 75
            if fid >= 105 and out.stabilized_lanes:
                false_persistence_frames += 1

            if prev_bev is not None and out.stabilized_bev_lane_mask is not None and fid < 60:
                _, flk = _bev_mask_flicker_iou(out.stabilized_bev_lane_mask, prev_bev, motion, grid)
                if flk is not None:
                    flickers.append(flk)
            prev_bev = out.stabilized_bev_lane_mask

        rec_out = {
            "gt_lateral_mae_at_15m_m": round(float(np.mean(lat_errs)), 4) if lat_errs else None,
            "gt_lateral_rmse_at_15m_m": round(float(np.sqrt(np.mean(np.square(lat_errs)))), 4) if lat_errs else None,
            "lateral_jitter_mean_m": round(float(np.mean(jitters)), 4) if jitters else None,
            "bev_lane_flicker_mean": round(float(np.mean(flickers)), 4) if flickers else None,
            "step_80pct_response_lag_frames": step_lag_frames,
            "occlusion_4f_coasted_frames": occlusion_held_frames,
            "occlusion_recovery_frames": occlusion_recovery_frames,
            "false_persistence_after_disappearance_frames": false_persistence_frames,
            "hard_expiry_verified": false_persistence_frames <= int(tc["max_missing_frames"]),
        }
        if mode == "raw_passthrough" and len(series_for_noncausal) >= 10:
            nc = non_causal_offline_smooth_lane_series(np.asarray(series_for_noncausal), window=5)
            gt_arr = np.asarray(gt_for_noncausal)
            nc_err = float(np.mean(np.abs(nc - gt_arr)))
            nc_jit = float(np.mean(np.abs(np.diff(nc - gt_arr))))
            rec_out["separate_non_causal_offline_reference_w5"] = {
                "note": "NON-CAUSAL OFFLINE REFERENCE ONLY (uses future frames; not directly comparable to causal latency)",
                "gt_lateral_mae_m": round(nc_err, 4),
                "lateral_jitter_m": round(nc_jit, 4),
            }
        results[mode] = rec_out
    return results


def eval_real_clip_temporal_lanes(
    clip_name: str,
    frames_iter,
    profile: Any,
    ego_motion_provider: Any,
    seg_adapter: Any,
    grid: BEVGridSpec,
    spatial_cfg: dict[str, Any],
    *,
    fps: float,
    flow_hw: tuple[int, int] = (240, 320),
) -> dict[str, Any]:
    # Derive metric vs non-metric strictly from the resolved camera profile
    is_metric_geometry = bool(profile.is_metric_valid)
    is_non_metric = not is_metric_geometry
    lc = spatial_cfg["lane_reconstruction"]
    tc = spatial_cfg["temporal_bev"]
    ec = spatial_cfg["ego_mask"]

    ipm = IPMTransformer(profile, grid, min_horizon_margin_px=float(spatial_cfg["bev_grid"]["min_horizon_clearance_px"]))
    ego_eval = EgoMaskEvaluator(
        EgoMaskConfig(
            my_car_class_id=int(ec["my_car_class_id"]),
            road_class_id=int(ec["road_class_id"]),
            movable_class_id=int(ec["movable_class_id"]),
            temporal_ema_alpha=float(ec["temporal_ema_alpha"]),
        )
    )
    recon = LaneReconstructor(
        ipm,
        LaneReconstructionConfig(
            allow_non_metric_fitting=is_non_metric,
            min_component_area_px=int(lc["min_component_area_px"]),
            min_bev_points=int(lc["min_bev_points"]),
            min_x_span_m=float(lc["min_x_span_m"]),
            seed=42,
        ),
    )

    stab_raw = TemporalBEVStabilizer(
        TemporalBEVConfig(filter_mode="raw_passthrough", allow_non_metric_stabilization=is_non_metric)
    )
    stab_causal = TemporalBEVStabilizer(
        TemporalBEVConfig(
            filter_mode=str(tc.get("filter_mode", "adaptive_kalman_ema")),
            allow_non_metric_stabilization=is_non_metric,
            base_ema_alpha=float(tc["base_ema_alpha"]),
            min_ema_alpha=float(tc["min_ema_alpha"]),
            max_ema_alpha=float(tc["max_ema_alpha"]),
            max_missing_frames=int(tc["max_missing_frames"]),
            max_stale_seconds=float(tc["max_stale_seconds"]),
        )
    )

    # Paired common-support metrics (all comparisons evaluate identical valid frame pairs!)
    p2_raw_px_flickers: list[float] = []
    paired_bev_raw, paired_bev_stab = [], []
    paired_img_p2, paired_img_raw, paired_img_stab = [], [], []
    raw_lat_jitters, stab_lat_jitters = [], []
    raw_fit_rmses, stab_fit_rmses = [], []
    frames_with_obs_lanes = 0
    frames_with_stab_lanes = 0
    obs_lane_counts, pred_lane_counts = [], []
    motion_comp_frames = 0
    total_frames = 0

    prev_gray_small = None
    prev_p2_mask_small = None
    prev_raw_bev = None
    prev_stab_bev = None
    prev_raw_img_small = None
    prev_stab_img_small = None
    prev_raw_lane = None
    prev_stab_lane = None

    def _closest_ego_left_lane(lanes):
        cands = [
            b for b in lanes
            if b.poly_coeffs_y_of_x is not None and b.x_max_m > b.x_min_m and b.side == "left"
        ]
        if not cands:
            return None
        # Choose closest left boundary to ego centerline at the midpoint of its actual observed x support (zero extrapolation)
        return min(cands, key=lambda b: abs(float(np.polyval(b.poly_coeffs_y_of_x, 0.5 * (b.x_min_m + b.x_max_m)))))

    def _supported_pair_lateral_jump(curr_b, prev_b, motion: EgoMotionDelta) -> float | None:
        if curr_b is None or prev_b is None or curr_b.x_max_m <= curr_b.x_min_m or prev_b.x_max_m <= prev_b.x_min_m:
            return None
        # Warp previous curve sampled points into current vehicle frame for common-frame comparison
        prev_pts = np.asarray(prev_b.sampled_points_xy, dtype=np.float64)
        if prev_pts.ndim != 2 or len(prev_pts) < 2:
            return None
        warped_prev = warp_bev_points_2d(prev_pts, motion) if motion.can_warp_bev else prev_pts
        x_lo = max(float(curr_b.x_min_m), float(np.min(warped_prev[:, 0])))
        x_hi = min(float(curr_b.x_max_m), float(np.max(warped_prev[:, 0])))
        if x_hi - x_lo < 2.0:
            return None
        x_eval = 0.5 * (x_lo + x_hi)
        order = np.argsort(warped_prev[:, 0])
        y_prev = float(np.interp(x_eval, warped_prev[order, 0], warped_prev[order, 1]))
        y_curr = float(np.polyval(curr_b.poly_coeffs_y_of_x, x_eval))
        jump = abs(y_curr - y_prev)
        # Gate >1.2 m jumps as distinct physical boundary switch (not same lane oscillation)
        return jump if jump <= 1.2 else None

    for fid, ts, rgb in frames_iter:
        total_frames += 1
        h, w = rgb.shape[:2]
        seg_res = seg_adapter.predict_frame(rgb, frame_id=fid, timestamp=ts, compute_confidence=False)
        ego_res = ego_eval.evaluate([], profile, (h, w), seg_mask=seg_res.class_mask, stream_id=clip_name)

        motion = (
            ego_motion_provider.get_delta(fid - 1, fid)
            if hasattr(ego_motion_provider, "get_delta") and fid > 0
            else UnavailableEgoMotionProvider().get_delta()
        )
        lane_res = recon.reconstruct(seg_res, ego_mask=ego_res.verified_ego_mask)
        out_raw = stab_raw.update(clip_name, fid, ts, lane_res, motion if fid > 0 else None, grid_spec=grid)
        out_stab = stab_causal.update(clip_name, fid, ts, lane_res, motion if fid > 0 else None, grid_spec=grid)

        if out_raw.stabilized_lanes:
            frames_with_obs_lanes += 1
        if out_stab.stabilized_lanes:
            frames_with_stab_lanes += 1
        obs_lane_counts.append(out_stab.observed_lane_count)
        pred_lane_counts.append(out_stab.predicted_lane_count)
        if out_stab.motion_compensated:
            motion_comp_frames += 1

        for b in out_raw.stabilized_lanes:
            if b.fit_residual_rmse_m is not None:
                raw_fit_rmses.append(b.fit_residual_rmse_m)
        for b in out_stab.stabilized_lanes:
            if b.fit_residual_rmse_m is not None:
                stab_fit_rmses.append(b.fit_residual_rmse_m)

        cur_raw_l = _closest_ego_left_lane(out_raw.stabilized_lanes)
        cur_stab_l = _closest_ego_left_lane(out_stab.stabilized_lanes)
        jr = _supported_pair_lateral_jump(cur_raw_l, prev_raw_lane, motion)
        js = _supported_pair_lateral_jump(cur_stab_l, prev_stab_lane, motion)
        if jr is not None and js is not None:
            raw_lat_jitters.append(jr)
            stab_lat_jitters.append(js)
        prev_raw_lane, prev_stab_lane = cur_raw_l, cur_stab_l

        # Paired BEV-space motion-compensated flicker on identical valid frame pairs
        f_r = f_s = None
        if prev_raw_bev is not None and out_raw.stabilized_bev_lane_mask is not None:
            _, f_r = _bev_mask_flicker_iou(out_raw.stabilized_bev_lane_mask, prev_raw_bev, motion, grid)
        if prev_stab_bev is not None and out_stab.stabilized_bev_lane_mask is not None:
            _, f_s = _bev_mask_flicker_iou(out_stab.stabilized_bev_lane_mask, prev_stab_bev, motion, grid)
        if f_r is not None and f_s is not None:
            paired_bev_raw.append(f_r)
            paired_bev_stab.append(f_s)
        prev_raw_bev = out_raw.stabilized_bev_lane_mask
        prev_stab_bev = out_stab.stabilized_bev_lane_mask

        # Image-plane Farneback-warped flicker using CORRECT backward flow direction (curr -> prev)!
        gray_small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), flow_hw[::-1], interpolation=cv2.INTER_AREA)
        p2_mask_small = cv2.resize(seg_res.class_mask, flow_hw[::-1], interpolation=cv2.INTER_NEAREST)
        raw_img_mask = (
            _reproject_bev_mask_to_image(out_raw.stabilized_bev_lane_mask, ipm, (h, w))
            if out_raw.stabilized_bev_lane_mask is not None
            else np.zeros((h, w), dtype=bool)
        )
        stab_img_mask = (
            _reproject_bev_mask_to_image(out_stab.stabilized_bev_lane_mask, ipm, (h, w))
            if out_stab.stabilized_bev_lane_mask is not None
            else np.zeros((h, w), dtype=bool)
        )
        raw_img_small = cv2.resize(raw_img_mask.astype(np.uint8), flow_hw[::-1], interpolation=cv2.INTER_NEAREST)
        stab_img_small = cv2.resize(stab_img_mask.astype(np.uint8), flow_hw[::-1], interpolation=cv2.INTER_NEAREST)

        if prev_gray_small is not None:
            # Backward remap (_warp_mask_with_flow samples prev at x + flow_x, y + flow_y) requires curr -> prev flow!
            flow_curr_to_prev = cv2.calcOpticalFlowFarneback(
                gray_small, prev_gray_small, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            w_p2, v_p2 = _warp_mask_with_flow(prev_p2_mask_small, flow_curr_to_prev)
            fp2 = compute_lane_flicker_rate(p2_mask_small, w_p2, v_p2, lane_class_id=1)
            if fp2 is not None:
                p2_raw_px_flickers.append(fp2)

            w_ri, v_ri = _warp_mask_with_flow(prev_raw_img_small, flow_curr_to_prev)
            fri = compute_lane_flicker_rate(raw_img_small, w_ri, v_ri, lane_class_id=1)

            w_si, v_si = _warp_mask_with_flow(prev_stab_img_small, flow_curr_to_prev)
            fsi = compute_lane_flicker_rate(stab_img_small, w_si, v_si, lane_class_id=1)

            if fp2 is not None and fri is not None and fsi is not None:
                paired_img_p2.append(fp2)
                paired_img_raw.append(fri)
                paired_img_stab.append(fsi)

        prev_gray_small = gray_small
        prev_p2_mask_small = p2_mask_small
        prev_raw_img_small = raw_img_small
        prev_stab_img_small = stab_img_small

    def _m(vals):
        return round(float(np.mean(vals)), 4) if vals else None

    bev_raw_m = _m(paired_bev_raw)
    bev_stab_m = _m(paired_bev_stab)
    bev_rel_red = round(100.0 * (bev_raw_m - bev_stab_m) / bev_raw_m, 2) if (bev_raw_m and bev_stab_m is not None and bev_raw_m > 0) else None

    img_raw_m = _m(paired_img_raw)
    img_stab_m = _m(paired_img_stab)
    img_rel_red = round(100.0 * (img_raw_m - img_stab_m) / img_raw_m, 2) if (img_raw_m and img_stab_m is not None and img_raw_m > 0) else None

    p2_raw_m = _m(paired_img_p2) if paired_img_p2 else _m(p2_raw_px_flickers)
    p2_vs_stab_rel_red = round(100.0 * (p2_raw_m - img_stab_m) / p2_raw_m, 2) if (p2_raw_m and img_stab_m is not None and p2_raw_m > 0) else None

    return {
        "clip": clip_name,
        "frames": total_frames,
        "is_metric_geometry": is_metric_geometry,
        "ego_motion_source": (
            ego_motion_provider.source.value if hasattr(ego_motion_provider, "source") else "unavailable"
        ),
        "motion_compensated_frames": motion_comp_frames,
        "paired_bev_flicker_frame_pairs": len(paired_bev_raw),
        "paired_image_flicker_frame_pairs": len(paired_img_raw),
        "paired_jitter_frame_pairs": len(raw_lat_jitters),
        "optical_flow_direction_verified": "curr_to_prev_backward_remap",
        "fresh_lane_observation_availability_ratio": round(frames_with_obs_lanes / max(1, total_frames), 4),
        "stabilized_lane_availability_ratio": round(frames_with_stab_lanes / max(1, total_frames), 4),
        "mean_observed_lanes_per_frame": round(float(np.mean(obs_lane_counts)), 3) if obs_lane_counts else 0.0,
        "mean_predicted_coasted_lanes_per_frame": round(float(np.mean(pred_lane_counts)), 3) if pred_lane_counts else 0.0,
        "phase02_raw_pixel_warped_lane_flicker": p2_raw_m,
        "phase02_raw_pixel_warped_lane_iou": round(1.0 - p2_raw_m, 4) if p2_raw_m is not None else None,
        "bev_fitted_raw_flicker": bev_raw_m,
        "bev_fitted_stabilized_flicker": bev_stab_m,
        "bev_flicker_relative_reduction_pct": bev_rel_red,
        "image_backproj_raw_fitted_flicker": img_raw_m,
        "image_backproj_stabilized_flicker": img_stab_m,
        "image_backproj_stabilized_warped_lane_iou": round(1.0 - img_stab_m, 4) if img_stab_m is not None else None,
        "image_backproj_relative_reduction_vs_raw_fitted_pct": img_rel_red,
        "image_backproj_relative_reduction_vs_phase02_raw_px_pct": p2_vs_stab_rel_red,
        "lateral_jitter_raw_mean": _m(raw_lat_jitters),
        "lateral_jitter_stabilized_mean": _m(stab_lat_jitters),
        "fit_residual_rmse_raw_mean": _m(raw_fit_rmses),
        "fit_residual_rmse_stabilized_mean": _m(stab_fit_rmses),
    }


def _video_frame_iter(video_path: Path, max_frames: int, fps: float, frame_times: np.ndarray | None = None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    t0 = float(frame_times[0]) if frame_times is not None and len(frame_times) else 0.0
    try:
        for fid in range(max_frames):
            ok, bgr = cap.read()
            if not ok:
                break
            ts = float(frame_times[fid] - t0) if frame_times is not None and fid < len(frame_times) else fid / fps
            yield fid, ts, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _kitti_frame_iter(frames_dir: Path, fps: float = 10.0):
    for fpath in sorted(frames_dir.glob("*.png")):
        fid = int(fpath.stem)
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        yield fid, fid / fps, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _plot_temporal_comparison(real_res: dict[str, Any], syn_res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=140)
    fig.patch.set_facecolor("#0f141c")
    for ax in axes:
        ax.set_facecolor("#161d28")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color="#283548", alpha=0.5, axis="y")

    clips = ["comma2k19_day_highway", "comma2k19_dawn_highway"]
    labels = ["comma2k19 Day\n(w/ Recorded Pose)", "comma2k19 Dawn\n(No Pose Fallback)"]
    p2_vals = [100.0 * (real_res[c]["phase02_raw_pixel_warped_lane_flicker"] or 0.0) for c in clips]
    raw_bev = [100.0 * (real_res[c]["bev_fitted_raw_flicker"] or 0.0) for c in clips]
    stb_bev = [100.0 * (real_res[c]["bev_fitted_stabilized_flicker"] or 0.0) for c in clips]
    stb_img = [100.0 * (real_res[c]["image_backproj_stabilized_flicker"] or 0.0) for c in clips]

    x = np.arange(len(clips))
    w = 0.20
    axes[0].bar(x - 1.5 * w, p2_vals, w, color="#f87171", label="Phase 02 Raw Pixel Flicker")
    axes[0].bar(x - 0.5 * w, raw_bev, w, color="#fb923c", label="Raw BEV Fitted Flicker")
    axes[0].bar(x + 0.5 * w, stb_bev, w, color="#38bdf8", label="Causal Stabilized BEV Flicker")
    axes[0].bar(x + 1.5 * w, stb_img, w, color="#34d399", label="Stabilized Backproj. Image Flicker")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, color="#f1f5f9")
    axes[0].set_ylabel("Lane Flicker Rate = 1 - Warped IoU (%)", color="#cbd5e1")
    axes[0].set_title("Real-Road Lane Flicker Before vs After Causal BEV Stabilization", color="#f1f5f9", fontsize=10)
    axes[0].legend(facecolor="#0f141c", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=7.5)

    modes = ["raw_passthrough", "confidence_ema", "kalman", "adaptive_kalman_ema"]
    short = ["Raw", "Conf EMA", "Kalman", "Adaptive\nKalman-EMA"]
    maes = [syn_res[m]["gt_lateral_mae_at_15m_m"] or 0.0 for m in modes]
    jits = [syn_res[m]["lateral_jitter_mean_m"] or 0.0 for m in modes]
    x2 = np.arange(len(modes))
    axes[1].bar(x2 - 0.18, maes, 0.35, color="#38bdf8", label="GT Lateral MAE @ 15m (m)")
    axes[1].bar(x2 + 0.18, jits, 0.35, color="#f59e0b", label="Frame-to-Frame Jitter (m)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(short, color="#f1f5f9")
    axes[1].set_ylabel("Meters (lower is better)", color="#cbd5e1")
    axes[1].set_title("Synthetic Curved-Road Ablation: Accuracy vs Jitter", color="#f1f5f9", fontsize=10)
    axes[1].legend(facecolor="#0f141c", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 03 Protocols F (temporal lanes) & G (calibration).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reuse-sidecar", action="store_true", help="Reuse verified temperature sidecar fitted on val.json.")
    parser.add_argument("--protocol-f-only", action="store_true", help="Skip Protocol G if already freshly evaluated.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spatial_cfg = _load_spatial_cfg()
    adapter = load_trusted_phase01_adapter(DEFAULT_CHECKPOINT_PATH, device=args.device)

    if not args.protocol_f_only:
        print("=== Protocol G: Post-Hoc Confidence Calibration (Val Fit -> Untouched Test Eval) ===")
        cal_payload = run_protocol_g_calibration(adapter, spatial_cfg, reuse_sidecar=args.reuse_sidecar)
        print(
            "Full 988 test Global ECE:",
            round(cal_payload["test_full_988_before"]["global"]["ece"], 5),
            "->",
            round(cal_payload["test_full_988_after"]["global"]["ece"], 5),
            "| Phase02 strided 250 ECE:",
            round(cal_payload["test_250_phase02_slice_before"]["global"]["ece"], 5),
            "->",
            round(cal_payload["test_250_phase02_slice_after"]["global"]["ece"], 5),
            "| Boundary ECE:",
            round(cal_payload["test_full_988_before"]["boundary"]["ece"], 5),
            "->",
            round(cal_payload["test_full_988_after"]["boundary"]["ece"], 5),
        )

    print("=== Protocol F: Lane Reconstruction & Causal Temporal BEV Stabilization ===")
    registry = load_camera_registry(CAMERAS_YAML)
    bg = spatial_cfg["bev_grid"]
    grid = BEVGridSpec(float(bg["x_min_m"]), float(bg["x_max_m"]), float(bg["y_min_m"]), float(bg["y_max_m"]), float(bg["resolution_m_per_cell"]))
    syn_res = run_synthetic_temporal_benchmark(grid, spatial_cfg)
    print("Synthetic benchmark:", json.dumps(syn_res, indent=2))

    c2k_pose_dir = REPO_ROOT / "data/raw/phase03/comma2k19_pose/comma2k19_day_highway"
    c2k_poses = load_comma2k19_global_poses(c2k_pose_dir)
    c2k_provider = RecordedPoseEgoMotionProvider(c2k_poses, EgoMotionSource.RECORDED_POSE_COMMA2K19)
    c2k_times = np.load(c2k_pose_dir / "frame_times", allow_pickle=False)

    day_res = eval_real_clip_temporal_lanes(
        "comma2k19_day_highway",
        _video_frame_iter(REPO_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4", 300, 20.0, c2k_times),
        registry["comma2k19_eon_nominal"],
        c2k_provider,
        adapter,
        grid,
        spatial_cfg,
        fps=20.0,
    )
    print("comma2k19_day lanes:", json.dumps(day_res, indent=2))

    dawn_res = eval_real_clip_temporal_lanes(
        "comma2k19_dawn_highway",
        _video_frame_iter(REPO_ROOT / "data/raw/phase02/videos/comma2k19_dawn_highway/video.mp4", 200, 20.0),
        registry["comma2k19_eon_nominal"],
        UnavailableEgoMotionProvider(),
        adapter,
        grid,
        spatial_cfg,
        fps=20.0,
    )
    print("comma2k19_dawn lanes:", json.dumps(dawn_res, indent=2))

    kitti0000_poses_veh = _transform_kitti_oxts_to_bev_vehicle_frame(
        load_kitti_oxts_poses(REPO_ROOT / "data/raw/phase03/kitti_official/oxts/training/oxts/0000.txt", fps=10.0),
        REPO_ROOT / "data/raw/phase03/kitti_official/calib/training/calib/0000.txt",
    )
    kitti0000_res = eval_real_clip_temporal_lanes(
        "kitti_0000",
        _kitti_frame_iter(REPO_ROOT / "data/raw/phase02/kitti_tracking/seq_0000_frames/0000", fps=10.0),
        registry["kitti_tracking_0000"],
        RecordedPoseEgoMotionProvider(kitti0000_poses_veh, EgoMotionSource.RECORDED_POSE_KITTI_OXTS),
        adapter,
        grid,
        spatial_cfg,
        fps=10.0,
    )
    print("kitti_0000 lanes:", json.dumps(kitti0000_res, indent=2))

    kitti0002_poses_veh = _transform_kitti_oxts_to_bev_vehicle_frame(
        load_kitti_oxts_poses(REPO_ROOT / "data/raw/phase03/kitti_official/oxts/training/oxts/0002.txt", fps=10.0),
        REPO_ROOT / "data/raw/phase03/kitti_official/calib/training/calib/0002.txt",
    )
    kitti0002_res = eval_real_clip_temporal_lanes(
        "kitti_0002",
        _kitti_frame_iter(REPO_ROOT / "data/raw/phase03/kitti_disjoint_eval/seq_0002_frames/0002", fps=10.0),
        registry["kitti_tracking_0002"],
        RecordedPoseEgoMotionProvider(kitti0002_poses_veh, EgoMotionSource.RECORDED_POSE_KITTI_OXTS),
        adapter,
        grid,
        spatial_cfg,
        fps=10.0,
    )
    print("kitti_0002 lanes:", json.dumps(kitti0002_res, indent=2))

    real_map = {
        "comma2k19_day_highway": day_res,
        "comma2k19_dawn_highway": dawn_res,
        "kitti_0000": kitti0000_res,
        "kitti_0002": kitti0002_res,
    }
    _plot_temporal_comparison(real_map, syn_res, OUT_DIR / "temporal_lane_comparison.png")

    temp_payload = {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "resolved_spatial_config": {
            "bev_grid": spatial_cfg["bev_grid"],
            "lane_reconstruction": spatial_cfg["lane_reconstruction"],
            "temporal_bev": spatial_cfg["temporal_bev"],
        },
        "kitti_oxts_frame_note": "KITTI OXTS IMU poses transformed into BEV vehicle frame via official Tr_imu_velo before computing frame-to-frame deltas.",
        "synthetic_ground_truth_ablation": syn_res,
        "real_road_sequences": real_map,
    }
    (OUT_DIR / "temporal_stabilization_results.json").write_text(json.dumps(temp_payload, indent=2), encoding="utf-8")
    print("Saved temporal_stabilization_results.json, calibration_eval_results.json, and plots!")

    del adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
