"""AURA Drive — Phase 02 Optimized Multi-Model Perception Visualizer (Workstreams I & J).

Addresses the Phase 01 CPU rendering bottleneck (PIL Image.blend + repeated full-res
allocations) using vectorized OpenCV SIMD alpha blending, precomputed LUTs, cached
UTF-8 typography stamps, and configurable preview resolutions while keeping exact
epistemic separation between ground truth, direct observations, tracker predictions,
stale/invalid results, and non-metric relative depth.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.contracts import (
    Detection,
    ObservationStatus,
    PerceptionFrame,
    TrackLifecycleState,
    TrackState,
    TrafficLightState,
    ValidityStatus,
)
from src.perception.comma10k import DRIVER_CLASS_RGB, UNKNOWN_CLASS_ID

PHASE02_STAMP = "EXPERIMENTAL OFFLINE PERCEPTION — NOT DRIVING GUIDANCE"
VIZ_MODES = (
    "original",
    "segmentation",
    "detection",
    "tracking",
    "depth",
    "combined",
    "research_grid",
)

# Precomputed class LUTs (RGB & BGR) to avoid per-frame allocations
_SEG_PALETTE_RGB = np.zeros((UNKNOWN_CLASS_ID + 1, 3), dtype=np.uint8)
for _cid, _rgb in DRIVER_CLASS_RGB.items():
    _SEG_PALETTE_RGB[_cid] = _rgb
_SEG_PALETTE_RGB[UNKNOWN_CLASS_ID] = (255, 255, 0)
_SEG_PALETTE_BGR = _SEG_PALETTE_RGB[:, ::-1].copy()

# Distinct high-contrast class colors in RGB
_CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "car": (56, 189, 248),
    "truck": (251, 146, 60),
    "bus": (244, 114, 182),
    "motorcycle": (167, 139, 250),
    "bicycle": (52, 211, 153),
    "person": (250, 204, 21),
    "traffic_light": (248, 113, 113),
    "stop_sign": (239, 68, 68),
}

# Distinct per-track-ID palette (RGB)
_TRACK_PALETTE_RGB: tuple[tuple[int, int, int], ...] = (
    (0, 229, 255),
    (52, 211, 153),
    (251, 191, 36),
    (244, 114, 182),
    (129, 140, 248),
    (251, 146, 60),
    (163, 230, 53),
    (56, 189, 248),
    (232, 121, 249),
    (45, 212, 191),
    (248, 113, 113),
    (192, 132, 252),
)

_TL_STATE_COLORS_RGB: dict[TrafficLightState, tuple[int, int, int]] = {
    TrafficLightState.RED: (239, 68, 68),
    TrafficLightState.YELLOW: (250, 204, 21),
    TrafficLightState.GREEN: (34, 197, 94),
    TrafficLightState.OFF: (148, 163, 184),
    TrafficLightState.UNKNOWN: (100, 116, 139),
}

_STATUS_COLORS_RGB: dict[ValidityStatus, tuple[int, int, int]] = {
    ValidityStatus.VALID: (34, 197, 94),
    ValidityStatus.STALE: (251, 191, 36),
    ValidityStatus.MISSING: (148, 163, 184),
    ValidityStatus.INVALID: (248, 113, 113),
    ValidityStatus.DISABLED: (100, 116, 139),
    ValidityStatus.ERROR: (239, 68, 68),
}

_BG_DARK = (15, 20, 28)
_PANEL_BG = (22, 29, 40)
_TEXT_LIGHT = (236, 242, 248)
_TEXT_MUTED = (158, 172, 190)
_STAMP_GOLD = (255, 214, 102)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _load_ttf_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def fast_render_segmentation_overlay(
    image_rgb: np.ndarray,
    class_ids: np.ndarray,
    alpha: float = 0.45,
    *,
    out_buf: np.ndarray | None = None,
    color_buf: np.ndarray | None = None,
    bgr_mode: bool = False,
) -> np.ndarray:
    """SIMD-accelerated vectorized segmentation overlay matching Phase 01 semantics.

    Replaces PIL Image.fromarray + Image.blend with OpenCV cv2.addWeighted + precomputed
    palette lookup and optional scratch buffer reuse. Preserves solid-yellow rendering
    for UNKNOWN_CLASS_ID (255) pixels when present.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("image_rgb must be (H, W, 3) uint8")
    if class_ids.ndim != 2 or class_ids.shape != image_rgb.shape[:2]:
        raise ValueError("class_ids must be (H, W) matching image_rgb")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")

    palette = _SEG_PALETTE_BGR if bgr_mode else _SEG_PALETTE_RGB
    if color_buf is not None and color_buf.shape == image_rgb.shape and color_buf.dtype == np.uint8:
        np.take(palette, class_ids, axis=0, out=color_buf)
        colored = color_buf
    else:
        colored = palette[class_ids]

    if out_buf is not None and out_buf.shape == image_rgb.shape and out_buf.dtype == np.uint8:
        cv2.addWeighted(image_rgb, 1.0 - alpha, colored, alpha, 0.0, dst=out_buf)
        blended = out_buf
    else:
        blended = cv2.addWeighted(image_rgb, 1.0 - alpha, colored, alpha, 0.0)

    if int(class_ids.max()) >= UNKNOWN_CLASS_ID:
        unknown = class_ids == UNKNOWN_CLASS_ID
        if np.any(unknown):
            blended[unknown] = (0, 255, 255) if bgr_mode else (255, 255, 0)
    return blended


def render_relative_depth_colormap(
    relative_depth_map: np.ndarray | None,
    normalization_metadata: Mapping[str, float] | None = None,
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Render raw relative inverse depth (higher = closer) as RGB INFERNO colormap.

    Strictly visualization-only; never mutates the analytical relative_depth_map.
    """
    if relative_depth_map is None or not relative_depth_map.size:
        h, w = target_hw if target_hw is not None else (360, 480)
        blank = np.full((h, w, 3), _PANEL_BG, dtype=np.uint8)
        cv2.putText(blank, "DEPTH UNAVAILABLE", (max(12, w // 5), h // 2), _FONT, 0.7, (248, 113, 113), 2, cv2.LINE_AA)
        return blank

    finite = np.isfinite(relative_depth_map)
    if not np.any(finite):
        h, w = relative_depth_map.shape[:2]
        blank = np.full((h, w, 3), _PANEL_BG, dtype=np.uint8)
        cv2.putText(blank, "DEPTH NON-FINITE", (max(12, w // 5), h // 2), _FONT, 0.7, (248, 113, 113), 2, cv2.LINE_AA)
        return blank

    if normalization_metadata and "p_low" in normalization_metadata and "p_high" in normalization_metadata:
        lo = float(normalization_metadata["p_low"])
        hi = float(normalization_metadata["p_high"])
    else:
        valid_vals = relative_depth_map[finite]
        lo, hi = float(np.percentile(valid_vals, 2.0)), float(np.percentile(valid_vals, 98.0))
    span = max(hi - lo, 1e-6)
    norm = np.clip((np.where(finite, relative_depth_map, lo) - lo) / span, 0.0, 1.0)
    u8 = np.rint(norm * 255.0).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    if not np.all(finite):
        colored_rgb[~finite] = (40, 40, 48)
    if target_hw is not None and colored_rgb.shape[:2] != target_hw:
        colored_rgb = cv2.resize(colored_rgb, target_hw[::-1], interpolation=cv2.INTER_LINEAR)
    return colored_rgb


def _draw_dashed_rect(
    canvas: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 8,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash_len * 2):
        cv2.line(canvas, (x, y1), (min(x + dash_len, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x, y2), (min(x + dash_len, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash_len * 2):
        cv2.line(canvas, (x1, y), (x1, min(y + dash_len, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (x2, y), (x2, min(y + dash_len, y2)), color, thickness, cv2.LINE_AA)


def _draw_label_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int] = (15, 20, 28),
    scale: float = 0.45,
) -> None:
    (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, 1)
    h, w = canvas.shape[:2]
    px = max(0, min(x, w - tw - 8))
    py = max(th + 6, min(y, h - 2))
    cv2.rectangle(canvas, (px, py - th - 5), (min(w - 1, px + tw + 6), min(h - 1, py + baseline - 1)), bg_color, -1)
    cv2.putText(canvas, text, (px + 3, py - 2), _FONT, scale, fg_color, 1, cv2.LINE_AA)


def _track_color(track_id: int) -> tuple[int, int, int]:
    return _TRACK_PALETTE_RGB[track_id % len(_TRACK_PALETTE_RGB)]


def draw_detections(
    canvas_rgb: np.ndarray,
    detections: Sequence[Detection],
    object_depths: Mapping[str, Any] | None = None,
    stale: bool = False,
) -> np.ndarray:
    """Draw detection bounding boxes, class labels, confidence, TL states, and relative depth."""
    out = canvas_rgb
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox.as_tuple())
        color = _CLASS_COLORS_RGB.get(det.canonical_class, (203, 213, 225))
        if stale:
            _draw_dashed_rect(out, (x1, y1), (x2, y2), (251, 191, 36), thickness=2)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        parts = [f"{det.canonical_class} {det.confidence:.2f}"]
        if det.traffic_light is not None:
            parts.append(f"TL:{det.traffic_light.state.value.upper()}")
        if object_depths:
            od = object_depths.get(f"det:{idx}")
            if od is not None and od.relative_depth is not None:
                parts.append(f"rD:{od.relative_depth:.1f}")
        if stale:
            parts.append("STALE")
        pill_bg = (
            _TL_STATE_COLORS_RGB[det.traffic_light.state]
            if det.traffic_light is not None
            else ((251, 191, 36) if stale else color)
        )
        _draw_label_pill(out, " | ".join(parts), x1, max(16, y1 - 2), pill_bg)
    return out


def draw_tracks(
    canvas_rgb: np.ndarray,
    tracks: Sequence[TrackState],
    object_depths: Mapping[str, Any] | None = None,
    draw_trails: bool = True,
) -> np.ndarray:
    """Draw multi-object tracks distinguishing OBSERVED (solid) vs PREDICTED (dashed)."""
    out = canvas_rgb
    for tr in tracks:
        x1, y1, x2, y2 = (int(round(v)) for v in tr.bbox.as_tuple())
        color = _track_color(tr.track_id)
        is_pred = tr.observation_status == ObservationStatus.PREDICTED
        is_tentative = tr.lifecycle_state == TrackLifecycleState.TENTATIVE
        if is_pred or is_tentative:
            _draw_dashed_rect(out, (x1, y1), (x2, y2), (251, 191, 36) if is_pred else color, thickness=2)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        if draw_trails and len(tr.history_centers) >= 2:
            pts = np.asarray(tr.history_centers, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        tag = "PRED" if is_pred else "OBS"
        parts = [f"#{tr.track_id} {tr.canonical_class} {tr.detection_confidence:.2f} [{tag}]"]
        if tr.traffic_light is not None:
            parts.append(f"TL:{tr.traffic_light.state.value.upper()}")
        od = tr.relative_depth
        if od is None and object_depths:
            od = object_depths.get(f"track:{tr.track_id}")
        if od is not None and od.relative_depth is not None:
            parts.append(f"rD:{od.relative_depth:.1f}")
        pill_bg = (251, 191, 36) if is_pred else color
        _draw_label_pill(out, " | ".join(parts), x1, max(16, y1 - 2), pill_bg)
    return out


@dataclass
class _BannerCacheEntry:
    width: int
    height: int
    strip_rgb: np.ndarray


class PerceptionVisualizerV2:
    """Stateful, buffer-reusing Phase 02 multi-model perception visualizer."""

    def __init__(
        self,
        overlay_alpha: float = 0.40,
        preview_hw: tuple[int, int] | None = None,
        stamp_text: str = PHASE02_STAMP,
    ) -> None:
        if not 0.0 <= overlay_alpha <= 1.0:
            raise ValueError("overlay_alpha must be in [0, 1]")
        self.overlay_alpha = overlay_alpha
        self.preview_hw = preview_hw
        self.stamp_text = stamp_text
        self._seg_color_buf: np.ndarray | None = None
        self._seg_out_buf: np.ndarray | None = None
        self._banner_cache: dict[tuple[int, int], _BannerCacheEntry] = {}

    def _get_stamp_banner(self, width: int, height: int = 28) -> np.ndarray:
        key = (width, height)
        cached = self._banner_cache.get(key)
        if cached is not None:
            return cached.strip_rgb
        max_text_w = max(40, width - 16)
        chosen_font = _load_ttf_font(11)
        lines: list[str] = [self.stamp_text]
        probe = ImageDraw.Draw(Image.new("RGB", (width, 80)))
        fitted = False
        for fsize in range(max(11, min(17, int(width / 54))), 7, -1):
            font = _load_ttf_font(fsize)
            bbox = probe.textbbox((0, 0), self.stamp_text, font=font)
            if (bbox[2] - bbox[0]) <= max_text_w:
                chosen_font = font
                lines = [self.stamp_text]
                fitted = True
                break
        if not fitted:
            # Wrap cleanly onto multiple lines so the full mandatory warning never clips
            for fsize in (11, 10, 9, 8):
                font = _load_ttf_font(fsize)
                words = self.stamp_text.split()
                wrapped: list[str] = []
                cur = ""
                for word in words:
                    cand = f"{cur} {word}".strip()
                    bbox = probe.textbbox((0, 0), cand, font=font)
                    if (bbox[2] - bbox[0]) <= max_text_w or not cur:
                        cur = cand
                    else:
                        wrapped.append(cur)
                        cur = word
                if cur:
                    wrapped.append(cur)
                if all((probe.textbbox((0, 0), ln, font=font)[2] - probe.textbbox((0, 0), ln, font=font)[0]) <= max_text_w for ln in wrapped):
                    chosen_font = font
                    lines = wrapped
                    fitted = True
                    break
            if not fitted:
                chosen_font = ImageFont.load_default()
                lines = wrapped

        line_heights = [
            max(10, probe.textbbox((0, 0), ln, font=chosen_font)[3] - probe.textbbox((0, 0), ln, font=chosen_font)[1])
            for ln in lines
        ]
        line_gap = 3
        total_text_h = sum(line_heights) + line_gap * max(0, len(lines) - 1)
        banner_h = max(height, total_text_h + 10)
        img = Image.new("RGB", (width, banner_h), color=(14, 18, 25))
        draw = ImageDraw.Draw(img)
        draw.line([(0, banner_h - 1), (width, banner_h - 1)], fill=(65, 80, 102), width=1)
        y_cursor = max(3, (banner_h - total_text_h) // 2 - 1)
        for ln, lh in zip(lines, line_heights):
            draw.text((8, y_cursor), ln, fill=_STAMP_GOLD, font=chosen_font)
            y_cursor += lh + line_gap
        strip = np.asarray(img, dtype=np.uint8)
        self._banner_cache[key] = _BannerCacheEntry(width=width, height=banner_h, strip_rgb=strip)
        return strip

    def _apply_stamp(self, canvas: np.ndarray, *, bgr_mode: bool = False) -> np.ndarray:
        banner = self._get_stamp_banner(canvas.shape[1], height=28)
        if bgr_mode:
            banner = banner[:, :, ::-1]
        return np.vstack((banner, canvas))

    def _ensure_seg_buffers(self, shape: tuple[int, int, int]) -> None:
        if self._seg_color_buf is None or self._seg_color_buf.shape != shape:
            self._seg_color_buf = np.empty(shape, dtype=np.uint8)
            self._seg_out_buf = np.empty(shape, dtype=np.uint8)

    def render_segmentation_only(
        self,
        image_rgb: np.ndarray,
        class_mask: np.ndarray,
        alpha: float | None = None,
        *,
        bgr_mode: bool = False,
        stamp: bool = False,
    ) -> np.ndarray:
        """Fast segmentation overlay path with reusable scratch buffers."""
        self._ensure_seg_buffers(image_rgb.shape)
        out = fast_render_segmentation_overlay(
            image_rgb,
            class_mask,
            self.overlay_alpha if alpha is None else alpha,
            out_buf=self._seg_out_buf,
            color_buf=self._seg_color_buf,
            bgr_mode=bgr_mode,
        )
        if stamp:
            return self._apply_stamp(out, bgr_mode=bgr_mode)
        return out.copy()

    def _draw_telemetry_strip(
        self,
        width: int,
        frame: PerceptionFrame,
        telemetry: Mapping[str, Any] | None = None,
    ) -> np.ndarray:
        tel = telemetry or {}
        strip_h = 84
        panel = np.full((strip_h, width, 3), _BG_DARK, dtype=np.uint8)
        cv2.line(panel, (0, 0), (width, 0), (52, 65, 84), 1)

        pkt = frame.frame_packet
        e2e_fps = tel.get("end_to_end_fps")
        vram_alloc = tel.get("cuda_allocated_mib")
        vram_resv = tel.get("cuda_reserved_mib")
        dropped = tel.get("dropped_frames", 0)
        models_str = ", ".join(f"{k}:{v}" for k, v in sorted(frame.model_versions.items())) or "none"

        tr_obs = frame.tracking.observed_track_count if frame.tracking is not None else 0
        tr_pred = frame.tracking.predicted_track_count if frame.tracking is not None else 0
        det_n = len(frame.detection.detections) if frame.detection is not None else 0

        total_ms = frame.timing_ms.get("total_ms")
        seg_ms = frame.timing_ms.get("segmentation_ms")
        det_ms = frame.timing_ms.get("detection_ms")
        trk_ms = frame.timing_ms.get("tracking_ms")
        dep_ms = frame.timing_ms.get("depth_ms")

        def _fmt(val: Any, unit: str = "", prec: int = 1) -> str:
            if val is None:
                return "N/A"
            return f"{float(val):.{prec}f}{unit}"

        line1 = (
            f"Stream:{pkt.stream_id} | Frame #{pkt.frame_id} | t={pkt.source_timestamp:.2f}s | "
            f"E2E FPS:{_fmt(e2e_fps)} | Pipeline:{_fmt(total_ms, 'ms')} | "
            f"Mode:{frame.degraded_mode_status.value.upper()} | Dropped:{dropped}"
        )
        line2 = (
            f"Latencies -> Seg:{_fmt(seg_ms, 'ms')} Det:{_fmt(det_ms, 'ms')} "
            f"Trk:{_fmt(trk_ms, 'ms')} Depth:{_fmt(dep_ms, 'ms')} | "
            f"Det:{det_n} | Tracks:{tr_obs} OBS / {tr_pred} PRED | "
            f"VRAM:{_fmt(vram_alloc, 'MiB')}/{_fmt(vram_resv, 'MiB')}"
        )
        line3 = f"Models: {models_str}"

        scale = max(0.38, min(0.50, width / 2100.0))
        cv2.putText(panel, line1[:155], (10, 20), _FONT, scale, _TEXT_LIGHT, 1, cv2.LINE_AA)
        cv2.putText(panel, line2[:155], (10, 42), _FONT, scale, _TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(panel, line3[:155], (10, 62), _FONT, scale * 0.92, _TEXT_MUTED, 1, cv2.LINE_AA)

        # Freshness badges along bottom row
        x_cursor = 10
        for comp in ("segmentation", "detection", "tracking", "depth"):
            fr = frame.freshness.get(comp)
            if fr is None:
                badge = f"{comp[:3].upper()}:OFF"
                col = _STATUS_COLORS_RGB[ValidityStatus.DISABLED]
            else:
                lag_s = f"lag={fr.frame_lag}" if fr.frame_lag is not None else "lag=-"
                st = "STALE" if fr.is_stale else fr.validity_status.value.upper()
                badge = f"{comp[:3].upper()}:{st}({lag_s})"
                col = _STATUS_COLORS_RGB[ValidityStatus.STALE if fr.is_stale else fr.validity_status]
            _draw_label_pill(panel, badge, x_cursor, strip_h - 4, col, scale=0.38)
            x_cursor += cv2.getTextSize(badge, _FONT, 0.38, 1)[0][0] + 16
        return panel

    def render_frame(
        self,
        frame: PerceptionFrame,
        mode: str = "combined",
        telemetry: Mapping[str, Any] | None = None,
        stamp: bool = True,
    ) -> np.ndarray:
        """Render a unified PerceptionFrame in the requested visualization mode (RGB uint8)."""
        if mode not in VIZ_MODES:
            raise ValueError(f"Unknown visualization mode {mode!r}. Choose from {', '.join(VIZ_MODES)}")
        image_rgb = frame.frame_packet.image_rgb
        if image_rgb is None:
            raise ValueError("PerceptionFrame.frame_packet.image_rgb is required for visualization")
        h, w = image_rgb.shape[:2]

        if mode == "original":
            out = image_rgb.copy()
        elif mode == "segmentation":
            if frame.segmentation is not None and frame.segmentation.class_mask is not None:
                out = self.render_segmentation_only(image_rgb, frame.segmentation.class_mask, stamp=False)
            else:
                out = image_rgb.copy()
                _draw_label_pill(out, "SEG UNAVAILABLE", 12, 28, (239, 68, 68))
        elif mode == "detection":
            out = image_rgb.copy()
            if frame.detection is not None:
                stale = frame.freshness.get("detection") is not None and frame.freshness["detection"].is_stale
                draw_detections(out, frame.detection.detections, frame.object_depths, stale=stale)
        elif mode == "tracking":
            out = image_rgb.copy()
            if frame.tracking is not None:
                draw_tracks(out, frame.tracking.active_tracks, frame.object_depths, draw_trails=True)
        elif mode == "depth":
            if frame.depth is not None and frame.depth.relative_depth_map is not None:
                out = render_relative_depth_colormap(frame.depth.relative_depth_map, frame.depth.normalization_metadata)
                dep_fr = frame.freshness.get("depth")
                dep_suffix = (
                    f" [STALE lag={dep_fr.frame_lag}]"
                    if dep_fr is not None and dep_fr.is_stale
                    else ""
                )
                pill_col = (251, 191, 36) if dep_fr is not None and dep_fr.is_stale else (255, 214, 102)
                _draw_label_pill(out, f"RELATIVE INVERSE DEPTH (HIGHER=CLOSER, NOT METERS){dep_suffix}", 10, 24, pill_col)
            else:
                out = render_relative_depth_colormap(None, target_hw=(h, w))
        elif mode == "combined":
            if frame.segmentation is not None and frame.segmentation.class_mask is not None:
                out = self.render_segmentation_only(image_rgb, frame.segmentation.class_mask, stamp=False)
            else:
                out = image_rgb.copy()
            if frame.tracking is not None and frame.tracking.active_tracks:
                draw_tracks(out, frame.tracking.active_tracks, frame.object_depths, draw_trails=True)
            elif frame.detection is not None and frame.detection.detections:
                stale = frame.freshness.get("detection") is not None and frame.freshness["detection"].is_stale
                draw_detections(out, frame.detection.detections, frame.object_depths, stale=stale)
            if self.preview_hw is not None and out.shape[:2] != self.preview_hw:
                out = cv2.resize(out, self.preview_hw[::-1], interpolation=cv2.INTER_LINEAR)
            out = np.vstack((out, self._draw_telemetry_strip(out.shape[1], frame, telemetry)))
        else:  # research_grid (2x2 console)
            tile_h, tile_w = (self.preview_hw[0] // 2, self.preview_hw[1] // 2) if self.preview_hw else (360, 480)
            tile_hw = (max(180, tile_h), max(240, tile_w))

            # Tile 1: Combined overlay
            if frame.segmentation is not None and frame.segmentation.class_mask is not None:
                comb = self.render_segmentation_only(image_rgb, frame.segmentation.class_mask, stamp=False)
            else:
                comb = image_rgb.copy()
            if frame.tracking is not None and frame.tracking.active_tracks:
                draw_tracks(comb, frame.tracking.active_tracks, frame.object_depths, draw_trails=True)
            elif frame.detection is not None and frame.detection.detections:
                draw_detections(comb, frame.detection.detections, frame.object_depths)
            t1 = cv2.resize(comb, tile_hw[::-1], interpolation=cv2.INTER_LINEAR)
            _draw_label_pill(t1, "COMBINED PERCEPTION (SEG + DET + TRACKS + relD)", 8, 22, (56, 189, 248))

            # Tile 2: Road & lane segmentation
            if frame.segmentation is not None and frame.segmentation.class_mask is not None:
                seg_img = self.render_segmentation_only(image_rgb, frame.segmentation.class_mask, alpha=0.52, stamp=False)
            else:
                seg_img = image_rgb.copy()
            t2 = cv2.resize(seg_img, tile_hw[::-1], interpolation=cv2.INTER_LINEAR)
            seg_fr = frame.freshness.get("segmentation")
            seg_lbl = "PHASE 01 ROAD & LANE SEG" + (" [STALE]" if seg_fr and seg_fr.is_stale else "")
            _draw_label_pill(t2, seg_lbl, 8, 22, (52, 211, 153))

            # Tile 3: Relative inverse depth map
            dep_img = render_relative_depth_colormap(
                frame.depth.relative_depth_map if frame.depth is not None else None,
                frame.depth.normalization_metadata if frame.depth is not None else None,
                target_hw=tile_hw,
            )
            dep_fr = frame.freshness.get("depth")
            dep_lbl = "RELATIVE INVERSE DEPTH (NOT METERS)" + (" [STALE]" if dep_fr and dep_fr.is_stale else "")
            _draw_label_pill(dep_img, dep_lbl, 8, 22, (251, 146, 60))

            # Tile 4: Original + detections with explicit freshness semantics
            orig_det = image_rgb.copy()
            det_fr = frame.freshness.get("detection")
            det_stale = det_fr is not None and det_fr.is_stale
            if frame.detection is not None:
                draw_detections(orig_det, frame.detection.detections, frame.object_depths, stale=det_stale)
            t4 = cv2.resize(orig_det, tile_hw[::-1], interpolation=cv2.INTER_LINEAR)
            if det_fr is None or det_fr.validity_status in (ValidityStatus.MISSING, ValidityStatus.ERROR, ValidityStatus.INVALID, ValidityStatus.DISABLED):
                det_status_txt = det_fr.validity_status.value.upper() if det_fr is not None else "OFF"
                t4_lbl = f"RAW CAMERA + DETECTIONS [{det_status_txt}]"
                t4_col = _STATUS_COLORS_RGB.get(det_fr.validity_status, (148, 163, 184)) if det_fr is not None else (148, 163, 184)
            elif det_stale:
                t4_lbl = f"RAW CAMERA + CACHED DETECTIONS [STALE lag={det_fr.frame_lag}]"
                t4_col = (251, 191, 36)
            else:
                t4_lbl = "RAW CAMERA + DIRECT DETECTIONS (OBSERVED)"
                t4_col = (250, 204, 21)
            _draw_label_pill(t4, t4_lbl, 8, 22, t4_col)

            grid = np.vstack((np.hstack((t1, t2)), np.hstack((dep_img, t4))))
            out = np.vstack((grid, self._draw_telemetry_strip(grid.shape[1], frame, telemetry)))

        if mode not in ("combined", "research_grid") and self.preview_hw is not None and out.shape[:2] != self.preview_hw:
            out = cv2.resize(out, self.preview_hw[::-1], interpolation=cv2.INTER_LINEAR)

        if stamp:
            out = self._apply_stamp(out)
        return out
