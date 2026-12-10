"""Presentation helpers for observed simulation state and recorded replay state."""

from collections.abc import Sequence
from datetime import UTC, datetime
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulation.sensors.virtual_camera import PerspectiveVirtualCamera
from src.contracts.planning import BehaviorState

from .contracts import ControlTelemetry, PlanningTelemetry, TimingStats
from .security import ApiError

DEPTH_WARNING = "RELATIVE DEPTH — NON-METRIC (Depth Anything V2)"
FRAME_KINDS = ("camera", "overlay", "detection", "segmentation", "depth")
OBSERVED_ACTORS = "OBSERVED ACTORS (NON-NEURAL)"
REPLAY_CANDIDATES_UNAVAILABLE = "Replay v5.0.0 stores planning summaries and preview paths, without full candidate evaluations."
_WATERMARK_FONT = ImageFont.load_default(size=14)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def timings(values: Sequence[float]) -> TimingStats:
    p50, p95, p99 = np.percentile(values, [50, 95, 99]).tolist() if len(values) else (None, None, None)
    return TimingStats(p50=p50, p95=p95, p99=p99)


def finite_or_none(number: float | None) -> float | None:
    return number if number is not None and math.isfinite(number) else None


def ego_payload(state: dict) -> dict:
    return {**state, "v_mps": state["speed_mps"], "a_mps2": state["accel_mps2"],
            "steering_rad": state.get("steering_angle_rad"), "yaw_rate_radps": state["yaw_rate_rad_s"]}


def planning_telemetry(plan: dict, control: dict, deadline_ms: float, candidate_count: int,
                       feasible_candidate_count: int) -> PlanningTelemetry:
    state = plan.get("planner_state", BehaviorState.INITIALIZING.value)
    acceptance = plan.get("acceptance_status")
    return PlanningTelemetry(
        planner_state=state, behavior_state=plan.get("behavior_state", state), acceptance_status=acceptance,
        selected_candidate_id=plan.get("selected_candidate_id"), selected_trajectory_xy=plan.get("selected_trajectory_xy", []),
        candidate_paths_xy=plan.get("candidate_paths_xy", [])[:12], candidate_count=candidate_count,
        feasible_candidate_count=feasible_candidate_count, is_fallback=plan.get("is_fallback", False),
        is_no_valid_plan=state == BehaviorState.NO_VALID_PLAN.value,
        is_no_metric_planning=state == BehaviorState.NO_METRIC_PLANNING.value,
        is_retained_plan=control.get("status") == "retained_previous_plan" or acceptance == "retained_previous_plan",
        is_plan_expired=acceptance == "rejected_expired_plan" or control.get("reason") == "retained_plan_expired",
        late_plan_discarded=control.get("late_plan_discarded", False) or acceptance == "rejected_late_plan",
        plan_age_sec=control.get("plan_age_sec"), compute_latency_ms=plan.get("compute_latency_ms"),
        measured_latency_ms=plan.get("measured_latency_ms"), deadline_ms=deadline_ms,
        deadline_missed=plan.get("deadline_missed", False), reason=plan.get("reason"),
    )


def control_telemetry(control: dict, params: dict, lateral: str, longitudinal: str) -> ControlTelemetry:
    accel = control.get("target_accel_mps2", 0.0)
    return ControlTelemetry(
        status=control.get("status", "unavailable"), steering_rad=control.get("target_steering_rad", 0.0),
        throttle=min(1.0, max(0.0, accel) / params["max_accel_mps2"]),
        brake=min(1.0, max(0.0, -accel) / abs(params["max_decel_mps2"])),
        lateral_controller=lateral, longitudinal_controller=longitudinal,
        **{key: control.get(key) for key in (
            "target_speed_mps", "cross_track_error_m", "heading_error_rad", "speed_error_mps", "compute_latency_ms", "reason",
        )},
    )


def preview_road(road) -> dict:
    width = road.spec.corridor_half_width_m
    ribbon = road.ribbon_polygon_world(-width, width)
    mid = len(ribbon) // 2
    return {**road.to_metadata_dict(), "centerline_xy": road.centerline_xy.tolist(),
            "left_boundary_xy": ribbon[:mid], "right_boundary_xy": ribbon[mid:][::-1],
            "unknown_regions_xy": road.spec.unknown_regions_xy}


def label_image(rgb: np.ndarray, label: str = "", *, own_line: bool = False) -> np.ndarray:
    display = PerspectiveVirtualCamera.label_display_copy(rgb, "" if own_line else label)
    if own_line:
        image = Image.fromarray(display)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 24, image.width, 47), fill=(16, 20, 26))
        draw.text((8, 27), label, font=_WATERMARK_FONT, fill=(56, 212, 224))
        return np.asarray(image)
    return display


def encode_png(rgb: np.ndarray) -> bytes:
    if rgb.shape[:2] != (480, 640):
        rgb = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_LINEAR)
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ApiError(500, "FRAME_ENCODING_FAILED", "The frame could not be encoded.")
    return png.tobytes()


def unavailable_frame(kind: str, reason: str) -> ApiError:
    return ApiError(404, "FRAME_LAYER_UNAVAILABLE", reason, {"kind": kind})
