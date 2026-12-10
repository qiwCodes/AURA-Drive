"""AURA Drive — Phase 03 Independent Geometry, Localization & Uncertainty Evaluation (Protocols A, B, C, H).

Evaluates:
- Protocol A: Analytical synthetic known-coordinate camera projection round-trips, horizon rejection,
  and controlled pitch/slope perturbation verification.
- Protocol B: Real calibrated ground-plane projection against independent KITTI Raw Velodyne LiDAR
  road points across dev (20 frames / 5 drives) and eval (60 frames / 15 drives).
- Protocol C: Ground-plane spatial object localization against independent official KITTI 3D ground
  truth across dev (0014, contact-point method comparison ONLY), Phase 02 regression (0000), and
  untouched drive-disjoint final evaluation sequences (0012 + 0002), reporting both oracle-box
  geometry error and end-to-end RT-DETRv2-R18 + Phase 01 segmentation localization error stratified
  by near (<15m), mid (15-30m), and far (>30m) distance bins.
- Protocol H: Empirical coverage of propagated spatial uncertainty bounds (bound_x_m, bound_y_m,
  2D box, and 95% Mahalanobis ellipse) against independent KITTI 3D ground truth.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from collections import defaultdict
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
from src.contracts.perception import BoundingBoxXYXY, Detection
from src.detection.adapters import build_detector
from src.fusion.localization import ContactPointMethod, LocalizationConfig, SpatialLocalizer
from src.geometry import (
    CameraProfile,
    GroundPlane,
    UncertaintyConfig,
    compute_empirical_coverage,
    compute_valid_projection_mask,
    load_camera_registry,
    project_pixel_to_ground,
    project_pixels_to_ground_batch,
    project_vehicle_to_image,
    propagate_ground_projection_uncertainty,
)
from tools.temporal_consistency import load_trusted_phase01_adapter

CAMERAS_YAML = REPO_ROOT / "configs/phase03_cameras.yaml"
SPATIAL_YAML = REPO_ROOT / "configs/phase03_spatial.yaml"
OUT_DIR = REPO_ROOT / "reports/assets/phase03"


def _load_spatial_cfg() -> dict[str, Any]:
    return yaml.safe_load(SPATIAL_YAML.read_text(encoding="utf-8"))


def _build_localizer_cfg(spatial_cfg: dict[str, Any], method: ContactPointMethod) -> LocalizationConfig:
    lc = spatial_cfg["localization"]
    uc = spatial_cfg["uncertainty"]
    return LocalizationConfig(
        contact_method=method,
        min_x_m=float(lc["min_valid_x_m"]),
        max_x_m=float(lc["max_valid_x_m"]),
        max_abs_y_m=float(lc["max_abs_y_m"]),
        min_horizon_margin_px=8.0,
        elevated_classes=tuple(lc["elevated_image_plane_only_classes"]),
        uncertainty_config=UncertaintyConfig(
            pixel_sigma_u=float(lc["default_contact_pixel_sigma_u"]),
            pixel_sigma_v=float(lc["default_contact_pixel_sigma_v"]),
            camera_height_sigma_m=float(uc["default_height_sigma_m"]),
            pitch_sigma_rad=float(uc["default_pitch_sigma_rad"]),
            roll_sigma_rad=float(uc["default_roll_sigma_rad"]),
            ground_slope_sigma_rad=float(uc["default_ground_slope_sigma_rad"]),
            staleness_x_growth_m_per_s=float(uc["staleness_x_growth_m_per_s"]),
            staleness_y_growth_m_per_s=float(uc["staleness_y_growth_m_per_s"]),
            max_reliable_sigma_x_m=float(lc["max_reliable_uncertainty_x_m"]),
            max_reliable_sigma_y_m=float(lc["max_reliable_uncertainty_y_m"]),
            coverage_z_score=float(uc["coverage_z_score"]),
        ),
    )

KITTI_SEQ_META = {
    "0014": {
        "split": "dev",
        "frames_dir": REPO_ROOT / "data/raw/phase02/kitti_tracking/seq_0014_frames/0014",
        "label_path": REPO_ROOT / "data/raw/phase03/kitti_official/label_2/training/label_02/0014.txt",
        "camera_id": "kitti_tracking_0014",
    },
    "0000": {
        "split": "phase02_regression",
        "frames_dir": REPO_ROOT / "data/raw/phase02/kitti_tracking/seq_0000_frames/0000",
        "label_path": REPO_ROOT / "data/raw/phase03/kitti_official/label_2/training/label_02/0000.txt",
        "camera_id": "kitti_tracking_0000",
    },
    "0012": {
        "split": "untouched_disjoint_final_eval",
        "frames_dir": REPO_ROOT / "data/raw/phase03/kitti_disjoint_eval/seq_0012_frames/0012",
        "label_path": REPO_ROOT / "data/raw/phase03/kitti_official/label_2/training/label_02/0012.txt",
        "camera_id": "kitti_tracking_0012",
    },
    "0002": {
        "split": "untouched_disjoint_final_eval",
        "frames_dir": REPO_ROOT / "data/raw/phase03/kitti_disjoint_eval/seq_0002_frames/0002",
        "label_path": REPO_ROOT / "data/raw/phase03/kitti_official/label_2/training/label_02/0002.txt",
        "camera_id": "kitti_tracking_0002",
    },
}

_KITTI_TO_CANONICAL = {
    "Car": "car",
    "Van": "car",
    "Truck": "truck",
    "Pedestrian": "person",
    "Cyclist": "cyclist",
}


def _err_stats(errs_x: list[float], errs_y: list[float], errs_2d: list[float]) -> dict[str, Any]:
    if not errs_x:
        return {
            "count": 0,
            "longitudinal_mae_m": None,
            "longitudinal_rmse_m": None,
            "longitudinal_bias_m": None,
            "lateral_mae_m": None,
            "lateral_rmse_m": None,
            "lateral_bias_m": None,
            "euclidean_median_m": None,
            "euclidean_p95_m": None,
        }
    ex = np.asarray(errs_x, dtype=np.float64)
    ey = np.asarray(errs_y, dtype=np.float64)
    e2 = np.asarray(errs_2d, dtype=np.float64)
    return {
        "count": int(ex.size),
        "longitudinal_mae_m": round(float(np.mean(np.abs(ex))), 4),
        "longitudinal_rmse_m": round(float(np.sqrt(np.mean(ex**2))), 4),
        "longitudinal_bias_m": round(float(np.mean(ex)), 4),
        "lateral_mae_m": round(float(np.mean(np.abs(ey))), 4),
        "lateral_rmse_m": round(float(np.sqrt(np.mean(ey**2))), 4),
        "lateral_bias_m": round(float(np.mean(ey)), 4),
        "euclidean_median_m": round(float(np.median(e2)), 4),
        "euclidean_p95_m": round(float(np.percentile(e2, 95)), 4),
    }


def run_protocol_a_analytical(registry: dict[str, CameraProfile]) -> dict[str, Any]:
    """Protocol A: Analytical synthetic ground-plane projection verification."""
    profile = registry["synthetic_pinhole_benchmark"]
    xs = np.linspace(5.0, 50.0, 19)
    ys = np.linspace(-10.0, 10.0, 11)
    gx, gy = np.meshgrid(xs, ys)
    pts_veh = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(gx.size, dtype=np.float64)))

    uv, valid_fwd, _ = project_vehicle_to_image(pts_veh, profile)
    w, h = profile.native_resolution_wh
    in_img = valid_fwd & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    uv_in = uv[in_img]
    pts_in = pts_veh[in_img]

    xyz_back, valid_back, reasons = project_pixels_to_ground_batch(
        uv_in, profile, min_horizon_margin_px=4.0, min_x_m=1.0, max_x_m=80.0, max_abs_y_m=30.0
    )
    ok = valid_back
    pos_err = np.linalg.norm(xyz_back[ok, :2] - pts_in[ok, :2], axis=1)
    uv_reproj, _, _ = project_vehicle_to_image(xyz_back[ok], profile)
    reproj_err = np.linalg.norm(uv_reproj - uv_in[ok], axis=1)

    # Valid projection mask coverage on 1280x720
    valid_mask = compute_valid_projection_mask(
        profile, min_horizon_margin_px=12.0, x_min_m=0.0, x_max_m=50.0, y_min_m=-12.0, y_max_m=12.0
    )

    # Controlled perturbation sensitivity (+1.0 deg uphill slope at 10m, 25m, 40m)
    sloped = GroundPlane.from_vehicle_plane().perturb_slope(pitch_delta_rad=-math.radians(1.0), roll_delta_rad=0.0)
    slope_sensitivity = {}
    for x_true in (10.0, 25.0, 40.0):
        uv_p, v_p, _ = project_vehicle_to_image(np.array([[x_true, 0.0, 0.0]]), profile)
        if v_p[0]:
            # True point sits on sloped road z = x * tan(1 deg)
            z_slope = x_true * math.tan(math.radians(1.0))
            uv_s, _, _ = project_vehicle_to_image(np.array([[x_true, 0.0, z_slope]]), profile)
            proj_flat = project_pixel_to_ground(float(uv_s[0, 0]), float(uv_s[0, 1]), profile)
            slope_sensitivity[f"{int(x_true)}m"] = {
                "true_x_m": x_true,
                "flat_assumption_pred_x_m": round(proj_flat.x_forward_m, 3) if proj_flat.valid else None,
                "longitudinal_error_m": round(proj_flat.x_forward_m - x_true, 3) if proj_flat.valid else None,
            }

    return {
        "camera_id": profile.camera_id,
        "tested_in_fov_points": int(pts_in.shape[0]),
        "valid_round_trip_points": int(np.count_nonzero(ok)),
        "max_round_trip_xy_error_m": float(np.max(pos_err)) if pos_err.size else None,
        "mean_round_trip_xy_error_m": float(np.mean(pos_err)) if pos_err.size else None,
        "max_reprojection_error_px": float(np.max(reproj_err)) if reproj_err.size else None,
        "valid_projection_mask_ratio": round(float(np.mean(valid_mask)), 4),
        "sky_row_0_valid_pixels": int(np.count_nonzero(valid_mask[0, :])),
        "uphill_1deg_slope_error_under_flat_assumption": slope_sensitivity,
    }


def run_protocol_b_kitti_lidar(registry: dict[str, CameraProfile]) -> dict[str, Any]:
    """Protocol B: Real calibrated ground-plane projection vs independent KITTI Raw annotated LiDAR depth PNGs.

    Independent of Phase 01 segmentation: selects LiDAR points strictly inside a fixed geometric
    lower-center road corridor (v >= 0.58*H, 0.25*W <= u <= 0.75*W, depth in [3, 50] m) and applies
    a broad +-0.60 m ground-surface height filter (explicitly reporting retention/rejection rates
    so real road slopes are preserved rather than filtered out by the evaluated model).
    """
    out: dict[str, Any] = {}
    for split_name in ("dev", "eval"):
        pairs_path = REPO_ROOT / f"data/raw/phase02/kitti_depth_eval/{split_name}_pairs.json"
        pairs = json.loads(pairs_path.read_text(encoding="utf-8"))

        all_ex, all_ey, all_e2 = [], [], []
        bins: dict[str, tuple[list[float], list[float], list[float]]] = {
            "near_lt_15m": ([], [], []),
            "mid_15_30m": ([], [], []),
            "far_gt_30m": ([], [], []),
        }
        roundtrip_reproj_errs: list[float] = []
        valid_proj_ratios: list[float] = []
        total_corridor_lidar = 0
        total_road_lidar = 0
        rejected_non_ground = 0
        invalid_proj_count = 0

        for pair in pairs:
            date_str = pair["rgb_rel"].split("/")[0]
            cam_id = f"kitti_raw_{date_str}"
            if cam_id not in registry:
                continue
            profile = registry[cam_id]
            if not profile.is_metric_valid:
                raise ValueError(f"Protocol B requires verified metric calibration profile, got {profile.camera_id}")
            rgb_path = REPO_ROOT / pair["rgb_path"]
            gt_path = REPO_ROOT / pair["gt_path"]
            bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            gt_u16 = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
            if bgr is None or gt_u16 is None:
                continue
            h, w = bgr.shape[:2]
            if profile.native_resolution_wh != (w, h):
                profile = profile.for_image_resolution(w, h)

            valid_mask = compute_valid_projection_mask(
                profile, (h, w), min_horizon_margin_px=12.0, x_min_m=2.0, x_max_m=55.0, y_min_m=-15.0, y_max_m=15.0
            )
            valid_proj_ratios.append(float(np.mean(valid_mask)))

            gt_depth_m = gt_u16.astype(np.float64) / 256.0
            corridor = np.zeros((h, w), dtype=bool)
            corridor[int(round(0.58 * h)) :, int(round(0.25 * w)) : int(round(0.75 * w))] = True
            cand = corridor & (gt_depth_m >= 3.0) & (gt_depth_m <= 50.0)
            ys_idx, xs_idx = np.nonzero(cand)
            if ys_idx.size == 0:
                continue
            step = max(1, ys_idx.size // 800)
            ys_idx = ys_idx[::step]
            xs_idx = xs_idx[::step]
            zs_cam = gt_depth_m[ys_idx, xs_idx]
            uv = np.column_stack((xs_idx.astype(np.float64), ys_idx.astype(np.float64)))
            total_corridor_lidar += len(uv)

            k_inv = profile.intrinsics.K_inv
            hom = np.column_stack((uv, np.ones(len(uv), dtype=np.float64)))
            pts_cam = (hom @ k_inv.T) * zs_cam[:, None]
            pts_veh_gt = profile.extrinsics_vehicle_from_cam.transform_points(pts_cam)

            # Broad independent ground-band filter excluding clearly elevated structures/vehicles (|z| > 0.60 m)
            on_ground = (pts_veh_gt[:, 2] >= -0.60) & (pts_veh_gt[:, 2] <= 0.60)
            rejected_non_ground += int(np.count_nonzero(~on_ground))
            uv = uv[on_ground]
            pts_veh_gt = pts_veh_gt[on_ground]
            if len(uv) == 0:
                continue
            total_road_lidar += len(uv)

            uv_gt_proj, v_gt_proj, _ = project_vehicle_to_image(pts_veh_gt, profile)
            if np.any(v_gt_proj):
                roundtrip_reproj_errs.extend(np.linalg.norm(uv_gt_proj[v_gt_proj] - uv[v_gt_proj], axis=1).tolist())

            xyz_pred, valid_p, _ = project_pixels_to_ground_batch(
                uv, profile, min_horizon_margin_px=8.0, min_x_m=1.5, max_x_m=80.0, max_abs_y_m=30.0
            )
            invalid_proj_count += int(np.count_nonzero(~valid_p))
            if not np.any(valid_p):
                continue

            dx = xyz_pred[valid_p, 0] - pts_veh_gt[valid_p, 0]
            dy = xyz_pred[valid_p, 1] - pts_veh_gt[valid_p, 1]
            d2 = np.hypot(dx, dy)
            x_gt = pts_veh_gt[valid_p, 0]

            all_ex.extend(dx.tolist())
            all_ey.extend(dy.tolist())
            all_e2.extend(d2.tolist())
            for bname, lo, hi in (("near_lt_15m", 0.0, 15.0), ("mid_15_30m", 15.0, 30.0), ("far_gt_30m", 30.0, 1e9)):
                m = (x_gt >= lo) & (x_gt < hi)
                if np.any(m):
                    bins[bname][0].extend(dx[m].tolist())
                    bins[bname][1].extend(dy[m].tolist())
                    bins[bname][2].extend(d2[m].tolist())

        out[split_name] = {
            "frames_evaluated": len(pairs),
            "ground_selection_protocol": "independent_lower_center_corridor_and_z_in_[-0.60,0.60]m_no_seg_model",
            "candidate_corridor_lidar_points": total_corridor_lidar,
            "retained_ground_lidar_points": total_road_lidar,
            "rejected_non_ground_points": rejected_non_ground,
            "ground_retention_ratio": round(total_road_lidar / max(1, total_corridor_lidar), 4),
            "invalid_projection_rate": round(invalid_proj_count / max(1, total_road_lidar), 5),
            "valid_projection_coverage_mean": round(float(np.mean(valid_proj_ratios)), 4) if valid_proj_ratios else None,
            "roundtrip_reprojection_check_mean_px": round(float(np.mean(roundtrip_reproj_errs)), 6) if roundtrip_reproj_errs else None,
            "overall": _err_stats(all_ex, all_ey, all_e2),
            "distance_bins": {k: _err_stats(*v) for k, v in bins.items()},
        }
    return out


def _load_kitti_3d_labels(label_path: Path, profile: CameraProfile) -> dict[int, list[dict[str, Any]]]:
    """Load KITTI Tracking 3D GT boxes and transform ground-contact bottom centers into vehicle frame."""
    p2 = profile.projection_matrix_P2
    k_mat = profile.intrinsics.K
    t_cam2_from_cam0 = np.linalg.solve(k_mat, p2[:, 3])
    t_v_c = profile.extrinsics_vehicle_from_cam

    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 17:
            continue
        cls_raw = parts[2]
        if cls_raw not in _KITTI_TO_CANONICAL:
            continue
        frame_id = int(parts[0])
        track_id = int(parts[1])
        truncated = float(parts[3])
        occluded = int(parts[4])
        x1, y1, x2, y2 = map(float, parts[6:10])
        h_m, w_m, l_m = map(float, parts[10:13])
        tx, ty, tz = map(float, parts[13:16])
        if tz <= 1.0 or x2 <= x1 or y2 <= y1:
            continue
        # KITTI label_2 (tx, ty, tz) is the 3D bounding-box bottom-center in rectified cam0 frame
        p_cam2 = np.array([tx, ty, tz], dtype=np.float64) + t_cam2_from_cam0
        p_veh = t_v_c.transform_points(p_cam2)
        # Reproject GT bottom-center to image_02 via P2 for pixel-level contact verification
        proj = p2 @ np.array([tx, ty, tz, 1.0], dtype=np.float64)
        u_gt, v_gt = float(proj[0] / proj[2]), float(proj[1] / proj[2])
        by_frame[frame_id].append(
            {
                "frame_id": frame_id,
                "track_id": track_id,
                "raw_class": cls_raw,
                "canonical_class": _KITTI_TO_CANONICAL[cls_raw],
                "truncated": truncated,
                "occluded": occluded,
                "bbox": BoundingBoxXYXY(x1, y1, x2, y2),
                "gt_x_fwd_m": float(p_veh[0]),
                "gt_y_left_m": float(p_veh[1]),
                "gt_z_up_m": float(p_veh[2]),
                "gt_contact_uv": (u_gt, v_gt),
                "dims_hwl_m": (h_m, w_m, l_m),
            }
        )
    return by_frame


def _eval_kitti_sequence_localization(
    seq_id: str,
    profile: CameraProfile,
    seg_adapter: Any,
    detector: Any | None,
    contact_method: ContactPointMethod,
    *,
    run_e2e_detector: bool = True,
    collect_raw_arrays: bool = False,
) -> dict[str, Any]:
    meta = KITTI_SEQ_META[seq_id]
    if not profile.is_metric_valid:
        raise ValueError(f"Protocol C requires verified metric calibration profile, got {profile.camera_id}")
    frames_dir: Path = meta["frames_dir"]
    gt_by_frame = _load_kitti_3d_labels(meta["label_path"], profile)
    frame_files = sorted(frames_dir.glob("*.png"))

    spatial_cfg = _load_spatial_cfg()
    localizer = SpatialLocalizer(_build_localizer_cfg(spatial_cfg, contact_method))

    oracle_ex, oracle_ey, oracle_e2 = [], [], []
    oracle_by_key: dict[tuple[int, int], tuple[float, float, float]] = {}
    oracle_bins: dict[str, tuple[list[float], list[float], list[float]]] = {
        "near_lt_15m": ([], [], []),
        "mid_15_30m": ([], [], []),
        "far_gt_30m": ([], [], []),
    }
    oracle_gt_xy, oracle_pred_xy, oracle_bx, oracle_by, oracle_covs = [], [], [], [], []
    contact_px_errs = []
    oracle_total = 0
    oracle_valid = 0
    oracle_invalid = 0

    e2e_ex, e2e_ey, e2e_e2 = [], [], []
    e2e_bins: dict[str, tuple[list[float], list[float], list[float]]] = {
        "near_lt_15m": ([], [], []),
        "mid_15_30m": ([], [], []),
        "far_gt_30m": ([], [], []),
    }
    e2e_gt_xy, e2e_pred_xy, e2e_bx, e2e_by, e2e_covs = [], [], [], [], []
    e2e_matched_total = 0
    e2e_valid = 0
    e2e_reproj_px = []

    raw_samples: list[dict[str, float]] = []

    for fpath in frame_files:
        fid = int(fpath.stem)
        gts = gt_by_frame.get(fid, [])
        if not gts:
            continue
        bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        seg_mask = None
        if contact_method == ContactPointMethod.SEG_SUPPORTED_CONTACT:
            seg_res = seg_adapter.predict_frame(rgb, frame_id=fid, timestamp=fid / 10.0, compute_confidence=False)
            seg_mask = seg_res.class_mask

        # 1. Oracle-box evaluation (isolates ground-plane geometry & contact-point accuracy)
        for idx, g in enumerate(gts):
            if g["gt_x_fwd_m"] < 2.0 or g["gt_x_fwd_m"] > 55.0 or g["truncated"] > 0.5:
                continue
            oracle_total += 1
            det = Detection(
                frame_id=fid,
                timestamp=fid / 10.0,
                bbox=g["bbox"],
                canonical_class=g["canonical_class"],
                source_class_id=0,
                source_class_name=g["raw_class"],
                confidence=1.0,
                model_id="kitti_gt_oracle",
            )
            loc = localizer.localize_object(det, profile, (h, w), seg_mask=seg_mask, source_detection_index=idx)
            if loc.contact_uv is not None:
                contact_px_errs.append(math.hypot(loc.contact_uv[0] - g["gt_contact_uv"][0], loc.contact_uv[1] - g["gt_contact_uv"][1]))
            if loc.position_x_forward_m is None or loc.position_y_lateral_m is None:
                oracle_invalid += 1
                continue
            oracle_valid += 1
            dx = loc.position_x_forward_m - g["gt_x_fwd_m"]
            dy = loc.position_y_lateral_m - g["gt_y_left_m"]
            d2 = math.hypot(dx, dy)
            oracle_ex.append(dx)
            oracle_ey.append(dy)
            oracle_e2.append(d2)
            oracle_by_key[(fid, int(g["track_id"]))] = (dx, dy, d2)
            for bname, lo, hi in (("near_lt_15m", 0.0, 15.0), ("mid_15_30m", 15.0, 30.0), ("far_gt_30m", 30.0, 1e9)):
                if lo <= g["gt_x_fwd_m"] < hi:
                    oracle_bins[bname][0].append(dx)
                    oracle_bins[bname][1].append(dy)
                    oracle_bins[bname][2].append(d2)
            if loc.uncertainty is not None and loc.uncertainty.bound_x_m is not None and loc.uncertainty.bound_y_m is not None:
                oracle_gt_xy.append([g["gt_x_fwd_m"], g["gt_y_left_m"]])
                oracle_pred_xy.append([loc.position_x_forward_m, loc.position_y_lateral_m])
                oracle_bx.append(loc.uncertainty.bound_x_m)
                oracle_by.append(loc.uncertainty.bound_y_m)
                oracle_covs.append(loc.uncertainty.cov_xy_m2)
            if collect_raw_arrays:
                raw_samples.append(
                    {
                        "seq": seq_id,
                        "gt_x": g["gt_x_fwd_m"],
                        "gt_y": g["gt_y_left_m"],
                        "pred_x": loc.position_x_forward_m,
                        "pred_y": loc.position_y_lateral_m,
                        "err_x": dx,
                        "err_y": dy,
                        "bound_x": loc.uncertainty.bound_x_m if loc.uncertainty else None,
                    }
                )

        # 2. End-to-end detector evaluation (RT-DETRv2-R18 -> ground-plane localization)
        if run_e2e_detector and detector is not None:
            det_res = detector.detect(rgb, frame_id=fid, timestamp=fid / 10.0)
            used_gt: set[int] = set()
            for d_idx, det in enumerate(sorted(det_res.detections, key=lambda d: d.confidence, reverse=True)):
                if det.canonical_class not in ("car", "truck", "bus", "person", "bicycle"):
                    continue
                best_iou, best_gi = 0.0, -1
                for gi, g in enumerate(gts):
                    if gi in used_gt or g["gt_x_fwd_m"] < 2.0 or g["gt_x_fwd_m"] > 55.0 or g["truncated"] > 0.5:
                        continue
                    # Match car/van/truck to vehicles, person to pedestrian
                    if det.canonical_class in ("car", "truck", "bus") and g["canonical_class"] not in ("car", "truck"):
                        continue
                    if det.canonical_class == "person" and g["canonical_class"] != "person":
                        continue
                    if det.canonical_class == "bicycle" and g["canonical_class"] != "cyclist":
                        continue
                    ov = det.bbox.iou(g["bbox"])
                    if ov > best_iou:
                        best_iou, best_gi = ov, gi
                if best_gi < 0 or best_iou < 0.50:
                    continue
                used_gt.add(best_gi)
                g = gts[best_gi]
                e2e_matched_total += 1
                loc = localizer.localize_object(det, profile, (h, w), seg_mask=seg_mask, source_detection_index=d_idx)
                if loc.position_x_forward_m is None or loc.position_y_lateral_m is None:
                    continue
                e2e_valid += 1
                dx = loc.position_x_forward_m - g["gt_x_fwd_m"]
                dy = loc.position_y_lateral_m - g["gt_y_left_m"]
                d2 = math.hypot(dx, dy)
                e2e_ex.append(dx)
                e2e_ey.append(dy)
                e2e_e2.append(d2)
                for bname, lo, hi in (("near_lt_15m", 0.0, 15.0), ("mid_15_30m", 15.0, 30.0), ("far_gt_30m", 30.0, 1e9)):
                    if lo <= g["gt_x_fwd_m"] < hi:
                        e2e_bins[bname][0].append(dx)
                        e2e_bins[bname][1].append(dy)
                        e2e_bins[bname][2].append(d2)
                if loc.contact_uv is not None:
                    uv_r, v_r, _ = project_vehicle_to_image(
                        np.array([[loc.position_x_forward_m, loc.position_y_lateral_m, 0.0]]), profile
                    )
                    if v_r[0]:
                        e2e_reproj_px.append(math.hypot(uv_r[0, 0] - loc.contact_uv[0], uv_r[0, 1] - loc.contact_uv[1]))
                if loc.uncertainty is not None and loc.uncertainty.bound_x_m is not None and loc.uncertainty.bound_y_m is not None:
                    e2e_gt_xy.append([g["gt_x_fwd_m"], g["gt_y_left_m"]])
                    e2e_pred_xy.append([loc.position_x_forward_m, loc.position_y_lateral_m])
                    e2e_bx.append(loc.uncertainty.bound_x_m)
                    e2e_by.append(loc.uncertainty.bound_y_m)
                    e2e_covs.append(loc.uncertainty.cov_xy_m2)

    oracle_cov_report = (
        compute_empirical_coverage(
            np.asarray(oracle_gt_xy), np.asarray(oracle_pred_xy), np.asarray(oracle_bx), np.asarray(oracle_by),
            cov_xy_m2=np.asarray(oracle_covs),
        )
        if oracle_gt_xy
        else None
    )
    e2e_cov_report = (
        compute_empirical_coverage(
            np.asarray(e2e_gt_xy), np.asarray(e2e_pred_xy), np.asarray(e2e_bx), np.asarray(e2e_by),
            cov_xy_m2=np.asarray(e2e_covs),
        )
        if e2e_gt_xy
        else None
    )

    res = {
        "sequence": seq_id,
        "split": meta["split"],
        "contact_method": contact_method.value,
        "frames": len(frame_files),
        "oracle_box_localization": {
            "eligible_gt_objects": oracle_total,
            "localized_count": oracle_valid,
            "spatial_estimate_coverage": round(oracle_valid / max(1, oracle_total), 4),
            "invalid_projection_rate": round(oracle_invalid / max(1, oracle_total), 4),
            "contact_point_error_mean_px": round(float(np.mean(contact_px_errs)), 3) if contact_px_errs else None,
            "contact_point_error_median_px": round(float(np.median(contact_px_errs)), 3) if contact_px_errs else None,
            "overall": _err_stats(oracle_ex, oracle_ey, oracle_e2),
            "distance_bins": {k: _err_stats(*v) for k, v in oracle_bins.items()},
            "uncertainty_empirical_coverage": oracle_cov_report,
        },
        "e2e_detector_localization": {
            "matched_tp_objects": e2e_matched_total,
            "localized_count": e2e_valid,
            "spatial_estimate_coverage": round(e2e_valid / max(1, e2e_matched_total), 4),
            "roundtrip_reprojection_check_mean_px": round(float(np.mean(e2e_reproj_px)), 6) if e2e_reproj_px else None,
            "overall": _err_stats(e2e_ex, e2e_ey, e2e_e2),
            "distance_bins": {k: _err_stats(*v) for k, v in e2e_bins.items()},
            "uncertainty_empirical_coverage": e2e_cov_report,
        }
        if run_e2e_detector
        else None,
    }
    res["_oracle_by_key"] = oracle_by_key
    if collect_raw_arrays:
        res["_raw_samples"] = raw_samples
    return res


def _plot_localization_distributions(raw_samples: list[dict[str, float]], out_png: Path) -> None:
    if not raw_samples:
        return
    gt_x = np.array([s["gt_x"] for s in raw_samples])
    err_x = np.array([s["err_x"] for s in raw_samples])
    err_y = np.array([s["err_y"] for s in raw_samples])
    bx = np.array([s["bound_x"] if s["bound_x"] is not None else np.nan for s in raw_samples])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=140)
    fig.patch.set_facecolor("#0f141c")
    for ax in axes:
        ax.set_facecolor("#161d28")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    axes[0].scatter(gt_x, np.abs(err_x), s=9, alpha=0.45, color="#38bdf8", label="|Lon Error|")
    order = np.argsort(gt_x)
    valid_b = np.isfinite(bx[order])
    axes[0].plot(gt_x[order][valid_b], bx[order][valid_b], color="#f59e0b", lw=1.4, alpha=0.85, label="Est. Bound (1.96 sigma)")
    axes[0].set_title("Longitudinal |Error| vs Range (Disjoint Eval)", color="#f1f5f9", fontsize=10)
    axes[0].set_xlabel("GT Forward Distance (m)", color="#cbd5e1")
    axes[0].set_ylabel("Absolute Longitudinal Error (m)", color="#cbd5e1")
    axes[0].set_ylim(0, min(25.0, float(np.percentile(np.abs(err_x), 99)) * 1.4 + 1.0))
    axes[0].legend(facecolor="#0f141c", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)
    axes[0].grid(color="#283548", alpha=0.5)

    axes[1].hist(np.clip(err_x, -12, 12), bins=36, color="#38bdf8", alpha=0.85, edgecolor="#0f141c")
    axes[1].axvline(0.0, color="#f59e0b", ls="--", lw=1.2)
    axes[1].set_title("Longitudinal Error Distribution (Pred - GT)", color="#f1f5f9", fontsize=10)
    axes[1].set_xlabel("Error X (m)", color="#cbd5e1")
    axes[1].set_ylabel("Object Count", color="#cbd5e1")
    axes[1].grid(color="#283548", alpha=0.5)

    axes[2].hist(np.clip(err_y, -3.5, 3.5), bins=36, color="#34d399", alpha=0.85, edgecolor="#0f141c")
    axes[2].axvline(0.0, color="#f59e0b", ls="--", lw=1.2)
    axes[2].set_title("Lateral Error Distribution (Pred - GT)", color="#f1f5f9", fontsize=10)
    axes[2].set_xlabel("Error Y (m)", color="#cbd5e1")
    axes[2].set_ylabel("Object Count", color="#cbd5e1")
    axes[2].grid(color="#283548", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 03 Protocols A, B, C, H geometry & localization evaluation.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spatial_cfg = _load_spatial_cfg()
    registry = load_camera_registry(CAMERAS_YAML)

    print("=== Protocol A: Analytical Synthetic Geometry ===")
    proto_a = run_protocol_a_analytical(registry)
    print(json.dumps(proto_a, indent=2))

    print("=== Protocol B: KITTI Raw Velodyne LiDAR Ground-Plane Projection (Independent Support) ===")
    proto_b = run_protocol_b_kitti_lidar(registry)
    print(json.dumps(proto_b, indent=2))

    seg_adapter = load_trusted_phase01_adapter(DEFAULT_CHECKPOINT_PATH, device=args.device)
    seg_adapter.compute_confidence = False
    detector = build_detector("rt_detr_v2_r18", device=args.device, amp_fp16=True, conf_threshold=0.30)

    # Protocol C (dev 0014 contact-point method comparison ONLY!)
    print("=== Protocol C (DEV 0014): Contact-Point Method Comparison (Common Support + Coverage) ===")
    dev_method_comp = {}
    dev_keys_by_method: dict[str, dict[tuple[int, int], tuple[float, float, float]]] = {}
    for method in (
        ContactPointMethod.BBOX_BOTTOM_CENTER,
        ContactPointMethod.ROBUST_LOWER_REGION,
        ContactPointMethod.SEG_SUPPORTED_CONTACT,
    ):
        r = _eval_kitti_sequence_localization(
            "0014", registry["kitti_tracking_0014"], seg_adapter, detector, method, run_e2e_detector=(method == ContactPointMethod.ROBUST_LOWER_REGION)
        )
        by_key = r.pop("_oracle_by_key")
        if not by_key:
            raise RuntimeError(f"Contact method candidate {method.value} produced zero valid samples on DEV 0014")
        dev_keys_by_method[method.value] = by_key
        dev_method_comp[method.value] = r
        print(f"dev 0014 [{method.value}]:", r["oracle_box_localization"]["overall"])

    common_keys = set.intersection(*(set(v.keys()) for v in dev_keys_by_method.values()))
    if not common_keys:
        raise RuntimeError("Contact method candidates share zero common valid GT objects on DEV 0014")
    for m_name, by_key in dev_keys_by_method.items():
        cex = [by_key[k][0] for k in common_keys]
        cey = [by_key[k][1] for k in common_keys]
        ce2 = [by_key[k][2] for k in common_keys]
        eligible = dev_method_comp[m_name]["oracle_box_localization"]["eligible_gt_objects"]
        n_miss = max(0, eligible - len(by_key))
        penalized_all = [v[2] for v in by_key.values()] + [25.0] * n_miss
        dev_method_comp[m_name]["oracle_box_localization"]["common_support_count"] = len(common_keys)
        dev_method_comp[m_name]["oracle_box_localization"]["common_support_overall"] = _err_stats(cex, cey, ce2)
        dev_method_comp[m_name]["oracle_box_localization"]["penalized_all_eligible_mean_m"] = round(float(np.mean(penalized_all)), 3)

    eligible_methods = [
        m for m in dev_method_comp
        if dev_method_comp[m]["oracle_box_localization"]["spatial_estimate_coverage"] >= 0.30
    ]
    if not eligible_methods:
        raise RuntimeError("No contact method met minimum 30% spatial coverage floor on DEV 0014")
    selected_method_name = min(
        eligible_methods,
        key=lambda m: dev_method_comp[m]["oracle_box_localization"]["common_support_overall"]["euclidean_median_m"],
    )
    selected_method = ContactPointMethod(selected_method_name)
    print(f"Selected contact method strictly from DEV 0014 (common support n={len(common_keys)}): {selected_method.value}")

    # Evaluate on Phase 02 regression (0000) and UNTOUCHED drive-disjoint final eval (0012 + 0002)
    print("=== Protocol C & H: Regression (0000) & Untouched Disjoint Final Eval (0012, 0002) ===")
    seq_results = {}
    disjoint_raw: list[dict[str, float]] = []
    for seq_id in ("0000", "0012", "0002"):
        collect = seq_id in ("0012", "0002")
        r = _eval_kitti_sequence_localization(
            seq_id,
            registry[f"kitti_tracking_{seq_id}"],
            seg_adapter,
            detector,
            selected_method,
            run_e2e_detector=True,
            collect_raw_arrays=collect,
        )
        r.pop("_oracle_by_key", None)
        if collect:
            disjoint_raw.extend(r.pop("_raw_samples", []))
        seq_results[seq_id] = r
        print(f"seq {seq_id} oracle:", r["oracle_box_localization"]["overall"])
        print(f"seq {seq_id} e2e:", r["e2e_detector_localization"]["overall"])
        print(f"seq {seq_id} coverage:", r["oracle_box_localization"]["uncertainty_empirical_coverage"])

    _plot_localization_distributions(disjoint_raw, OUT_DIR / "localization_error_distributions.png")

    payload = {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "resolved_spatial_config": {"localization": spatial_cfg["localization"], "uncertainty": spatial_cfg["uncertainty"]},
        "protocol_A_analytical": proto_a,
        "protocol_B_kitti_raw_lidar_ground_plane": proto_b,
        "protocol_C_dev_contact_method_selection": {
            "dev_sequence": "0014",
            "selected_method": selected_method.value,
            "candidates": dev_method_comp,
        },
        "protocol_C_and_H_kitti_3d_localization": seq_results,
    }
    out_json = OUT_DIR / "geometry_eval_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Separate spatial uncertainty summary JSON artifact as required by deliverables
    unc_summary = {
        "schema_version": "3.0.0",
        "generated_at_utc": payload["generated_at_utc"],
        "selected_contact_method": selected_method.value,
        "is_calibrated_probability_interval": False,
        "assumed_uncertainty_model": "First-order Jacobian propagation over independent Gaussian priors (u, v, camera_height, pitch, roll, ground_slope) + staleness inflation",
        "empirical_coverage_by_sequence": {
            seq_id: {
                "split": seq_results[seq_id]["split"],
                "oracle_box_coverage": seq_results[seq_id]["oracle_box_localization"]["uncertainty_empirical_coverage"],
                "e2e_detector_coverage": seq_results[seq_id]["e2e_detector_localization"]["uncertainty_empirical_coverage"],
            }
            for seq_id in ("0000", "0012", "0002")
        },
    }
    (OUT_DIR / "spatial_uncertainty_results.json").write_text(json.dumps(unc_summary, indent=2), encoding="utf-8")
    print("Saved:", out_json, "and spatial_uncertainty_results.json")

    del detector, seg_adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
