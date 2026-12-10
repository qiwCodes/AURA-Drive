"""Sensitivity and empirical diagnostics for modeled ground-contact positions."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from numbers import Integral
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

from .camera_model import CalibrationStatus, CameraProfile, _mount_angles
from .coordinate_frames import R_VEHICLE_FROM_CAMERA_NOMINAL
from .ground_plane import GroundPlane
from .projection import (
    _MIN_CAMERA_DEPTH, _PARALLEL_EPS, _ray_plane_parameters, _resolve_ground_plane,
    _unit_camera_rays, project_pixel_to_ground,
)


@dataclass(frozen=True)
class UncertaintyConfig:
    pixel_sigma_u: float = 2.5
    pixel_sigma_v: float = 3.5
    camera_height_sigma_m: float = 0.05
    pitch_sigma_rad: float = 0.008727
    roll_sigma_rad: float = 0.008727
    ground_slope_sigma_rad: float = 0.017453
    staleness_x_growth_m_per_s: float = 3.5
    staleness_y_growth_m_per_s: float = 0.8
    pose_drift_x_m_per_s: float = 0.15
    pose_drift_y_m_per_s: float = 0.10
    max_reliable_sigma_x_m: float = 8.0
    max_reliable_sigma_y_m: float = 3.0
    min_horizon_margin_px: float = 12.0
    coverage_z_score: float = 1.96

    def __post_init__(self) -> None:
        for definition in fields(self):
            value = getattr(self, definition.name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{definition.name} must be finite and nonnegative")
        if min(self.max_reliable_sigma_x_m, self.max_reliable_sigma_y_m, self.coverage_z_score) <= 0:
            raise ValueError("reliability limits and coverage_z_score must be positive")


@dataclass(frozen=True)
class SpatialUncertaintyEstimate:
    sigma_x_m: float | None = None
    sigma_y_m: float | None = None
    cov_xy_m2: tuple[tuple[float, float], tuple[float, float]] | None = None
    bound_x_m: float | None = None
    bound_y_m: float | None = None
    method: str = "jacobian_first_order"
    is_calibrated_probability_interval: bool = field(default=False, init=False)
    reliability_status: str = "unknown"
    uncertainty_reasons: list[str] = field(default_factory=list)
    assumed_distributions: dict[str, Any] = field(default_factory=dict)


def _perturbed_ground_xy(
    pixel: NDArray[np.float64], profile: CameraProfile, plane: GroundPlane, deltas: NDArray[np.float64],
) -> NDArray[np.float64]:
    camera_rays = _unit_camera_rays(pixel + deltas[:, :2], profile.intrinsics)
    vehicle_from_cam = profile.extrinsics_vehicle_from_cam
    roll, pitch, yaw = _mount_angles(vehicle_from_cam)
    angles = np.column_stack((np.full(len(deltas), yaw), pitch + deltas[:, 3], roll + deltas[:, 4]))
    rotation = Rotation.from_euler("ZYX", angles).as_matrix() @ R_VEHICLE_FROM_CAMERA_NOMINAL
    rays = np.einsum("nij,nj->ni", rotation, camera_rays)
    origins = np.tile(vehicle_from_cam.translation, (len(deltas), 1))
    origins[:, 2] += deltas[:, 2]
    normals = Rotation.from_euler("Y", deltas[:, 5:6]).apply(plane.normal)
    incidence, along = _ray_plane_parameters(rays, origins, normals, plane.offset_d)
    with np.errstate(over="ignore", invalid="ignore"):
        points = origins[:, :2] + along[:, None] * rays[:, :2]
        valid = (incidence < -_PARALLEL_EPS) & (along * camera_rays[:, 2] > _MIN_CAMERA_DEPTH)
    return np.where(valid[:, None], points, np.nan)


def _jacobian_covariance(
    pixel: NDArray[np.float64], profile: CameraProfile, plane: GroundPlane, sigma: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    steps = np.array([1e-3, 1e-3, 1e-4, 1e-6, 1e-6, 1e-6])
    active = sigma > 0
    if not active.any():
        return np.zeros((2, 2), dtype=np.float64)
    offsets = np.diag(steps)[active]
    samples = _perturbed_ground_xy(pixel, profile, plane, np.vstack((offsets, -offsets)))
    if not np.isfinite(samples).all():
        return None
    plus, minus = np.split(samples, 2)
    jacobian = (plus - minus).T / (2 * steps[active])
    weighted = jacobian * sigma[active]
    return weighted @ weighted.T


def propagate_ground_projection_uncertainty(
    u: float, v: float, profile: CameraProfile, config: UncertaintyConfig | None = None, *,
    detection_confidence: float = 1.0, staleness_sec: float = 0.0, occluded_contact: bool = False,
    pose_available: bool = True, ground_plane_consistent: bool = True, method: str = "jacobian_first_order",
    mc_samples: int = 128, seed: int = 42,
) -> SpatialUncertaintyEstimate:
    """Propagate independent Gaussian priors into heuristic vehicle XY bounds.

    Height perturbs the camera origin along vehicle z. Ground slope perturbs
    road grade about vehicle +y. Confidence scales contact-pixel standard
    deviations by 2 - confidence; staleness and pose drift add independent
    XY variances. A Monte Carlo run fails closed if samples cross the horizon.
    """
    if method not in {"jacobian_first_order", "monte_carlo"}:
        raise ValueError(f"unknown uncertainty propagation method: {method!r}")
    if not np.isfinite(detection_confidence) or not 0 <= detection_confidence <= 1:
        raise ValueError("detection_confidence must be in [0, 1]")
    if not np.isfinite(staleness_sec) or staleness_sec < 0:
        raise ValueError("staleness_sec must be finite and nonnegative")
    if method == "monte_carlo" and (not isinstance(mc_samples, Integral) or mc_samples < 2):
        raise ValueError("Monte Carlo requires at least two samples")
    config = UncertaintyConfig() if config is None else config
    confidence_scale = 2 - detection_confidence
    sigma = np.array([config.pixel_sigma_u * confidence_scale, config.pixel_sigma_v * confidence_scale,
                      config.camera_height_sigma_m, config.pitch_sigma_rad, config.roll_sigma_rad,
                      config.ground_slope_sigma_rad])
    growth = np.array([config.staleness_x_growth_m_per_s, config.staleness_y_growth_m_per_s])
    drift = np.array([config.pose_drift_x_m_per_s, config.pose_drift_y_m_per_s])
    with np.errstate(over="ignore", invalid="ignore"):
        age_sigma = np.hypot(growth, drift) * staleness_sec
    assumptions: dict[str, Any] = {
        "perturbations": "independent_zero_mean_gaussians",
        "input_sigma": dict(zip(("u_px", "v_px", "height_m", "pitch_rad", "roll_rad", "ground_slope_rad"), map(float, sigma))),
        "detection_confidence": detection_confidence,
        "pixel_confidence_scale": confidence_scale,
        "staleness_sec": staleness_sec,
        "staleness_and_drift_sigma_xy_m": age_sigma.tolist(),
        "coverage_z_score": config.coverage_z_score,
    }
    if method == "monte_carlo":
        assumptions.update(mc_samples=int(mc_samples), seed=int(seed))

    reasons = []
    if profile.calibration_status == CalibrationStatus.ESTIMATED:
        reasons.append("estimated_calibration")
    elif profile.is_projectable and not profile.is_metric_valid:
        reasons.append("non_metric_calibration")
    if occluded_contact:
        reasons.append("occluded_ground_contact")
    if not ground_plane_consistent:
        reasons.append("inconsistent_ground_plane")
    if staleness_sec > 0:
        reasons.append("stale_input")
    if not pose_available:
        reasons.append("pose_unavailable")

    def unavailable(reason: str, status: str) -> SpatialUncertaintyEstimate:
        return SpatialUncertaintyEstimate(method=method, reliability_status=status,
                                          uncertainty_reasons=[*reasons, reason], assumed_distributions=assumptions)

    nominal = project_pixel_to_ground(u, v, profile, min_horizon_margin_px=config.min_horizon_margin_px)
    if not nominal.valid:
        unknown = {"missing_calibration", "invalid_calibration", "unsupported_distortion", "singular_transform",
                   "invalid_ground_plane", "non_finite_input", "distortion_inversion_failed"}
        return unavailable(nominal.reason, "unknown" if nominal.reason in unknown else "unreliable")
    if not np.isfinite(sigma).all() or not np.isfinite(age_sigma).all():
        return unavailable("uncertainty_numerical_failure", "unreliable")

    pixel = np.array([u, v], dtype=np.float64)
    plane = _resolve_ground_plane(profile)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if method == "jacobian_first_order":
            covariance = _jacobian_covariance(pixel, profile, plane, sigma)
            if covariance is None:
                return unavailable("jacobian_perturbation_outside_projection", "unreliable")
        else:
            offsets = np.random.default_rng(seed).standard_normal((mc_samples, len(sigma))) * sigma
            samples = _perturbed_ground_xy(pixel, profile, plane, offsets)
            valid_samples = np.isfinite(samples).all(axis=1)
            assumptions["mc_valid_samples"] = int(valid_samples.sum())
            if not valid_samples.all():
                return unavailable("monte_carlo_samples_outside_projection", "unreliable")
            covariance = np.cov(samples, rowvar=False, ddof=1)
        covariance = covariance + np.diag(age_sigma**2)
        std_x, std_y = map(float, np.sqrt(np.diag(covariance)))
        bound_x, bound_y = config.coverage_z_score * std_x, config.coverage_z_score * std_y
    if not np.isfinite(covariance).all() or not np.isfinite([bound_x, bound_y]).all():
        return unavailable("uncertainty_numerical_failure", "unreliable")

    excessive = std_x > config.max_reliable_sigma_x_m or std_y > config.max_reliable_sigma_y_m
    if excessive:
        reasons.append("uncertainty_exceeds_threshold")
    status = "degraded" if reasons else "reliable"
    if excessive or occluded_contact or not ground_plane_consistent:
        status = "unreliable"
    return SpatialUncertaintyEstimate(
        sigma_x_m=std_x, sigma_y_m=std_y,
        cov_xy_m2=(tuple(map(float, covariance[0])), tuple(map(float, covariance[1]))),
        bound_x_m=bound_x, bound_y_m=bound_y, method=method,
        reliability_status=status, uncertainty_reasons=reasons, assumed_distributions=assumptions,
    )


def compute_empirical_coverage(
    gt_xy: ArrayLike, pred_xy: ArrayLike, bound_x: ArrayLike, bound_y: ArrayLike,
    cov_xy_m2: ArrayLike | None = None, *, ellipse_probability: float = 0.95,
) -> dict[str, float]:
    """Report inclusive per-axis and box coverage, optionally with a 2-DOF ellipse.

    Supply one bound per axis or one per sample, and a single (2, 2) covariance
    or one per sample. Inputs are paired finite, nonempty XY samples.
    """
    gt = np.asarray(gt_xy, dtype=np.float64)
    pred = np.asarray(pred_xy, dtype=np.float64)
    if (gt.ndim != 2 or gt.shape[1] != 2 or len(gt) == 0 or pred.shape != gt.shape
            or not np.isfinite(gt).all() or not np.isfinite(pred).all()):
        raise ValueError("coverage requires paired, nonempty, finite (N, 2) inputs")

    def bounds(values: ArrayLike) -> NDArray[np.float64]:
        values = np.broadcast_to(np.asarray(values, dtype=np.float64), (len(gt),))
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("coverage bounds must be finite and nonnegative")
        return values

    with np.errstate(over="ignore"):
        errors = gt - pred
    covered_x = np.abs(errors[:, 0]) <= bounds(bound_x)
    covered_y = np.abs(errors[:, 1]) <= bounds(bound_y)
    result = {"coverage_x": float(covered_x.mean()), "coverage_y": float(covered_y.mean()),
              "coverage_joint_box": float((covered_x & covered_y).mean())}
    if cov_xy_m2 is not None:
        if not 0 < ellipse_probability < 1:
            raise ValueError("ellipse_probability must lie in (0, 1)")
        covariance = np.broadcast_to(np.asarray(cov_xy_m2, dtype=np.float64), (len(gt), 2, 2))
        if not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.swapaxes(1, 2), atol=1e-12):
            raise ValueError("coverage covariance must be finite and symmetric")
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        tolerance = 32 * np.finfo(np.float64).eps * np.max(np.abs(eigenvalues), axis=1, keepdims=True)
        if (eigenvalues < -tolerance).any():
            raise ValueError("coverage covariance must be positive semidefinite")
        positive = eigenvalues > tolerance
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            coordinates = np.einsum("nki,nk->ni", eigenvectors, errors)
            terms = np.divide(coordinates**2, eigenvalues, out=np.zeros_like(coordinates), where=positive)
        # Zero-variance directions constrain errors to the covariance support.
        on_support = (positive | (np.abs(coordinates) <= 1e-12)).all(axis=1)
        threshold = -2 * np.log1p(-ellipse_probability)
        result["coverage_mahalanobis_ellipse"] = float((on_support & (terms.sum(axis=1) <= threshold)).mean())
    return result
