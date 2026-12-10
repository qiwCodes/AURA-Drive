"""Separately versioned sustained memory stability interpretation (F-03).

CRITICAL EPISTEMIC RULES:
- Preserves historical Phase 05 raw JSON (`reports/assets/phase05/sustained_sim_10min.json`) untouched.
- Explicitly distinguishes:
    1. Positive memory growth
    2. Negative memory drift
    3. Peak RSS above baseline
    4. Warmup allocation changes
    5. Sustained post-warmup memory trend (MiB/min)
- NEVER automatically classifies negative memory drift as proof of memory stability:
  a large negative net change (e.g. from prior-stage RSS reclamation) can mask a genuine leak
  unless post-warmup time-series samples independently prove a flat/bounded steady-state trend.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

import numpy as np

MEMORY_INTERPRETATION_VERSION = "6.0.0-memory-semantics"


class MemoryStabilityStatus(str, Enum):
    STABLE_BOUNDED = "stable_bounded"
    UNSTABLE_POSITIVE_GROWTH = "unstable_positive_growth"
    UNSTABLE_TRANSIENT_PEAK = "unstable_transient_peak"
    INCONCLUSIVE_NEGATIVE_DRIFT = "inconclusive_negative_drift"
    INCONCLUSIVE_SUMMARY_ONLY = "inconclusive_summary_only"


@dataclass(frozen=True)
class MemoryStabilityAssessment:
    interpretation_version: str
    status: MemoryStabilityStatus
    proven_stable: bool
    has_time_series: bool
    sample_count: int
    duration_sec: float
    ram_start_mb: float
    ram_end_mb: float
    ram_peak_mb: float
    net_drift_mb: float
    positive_growth_mb: float
    negative_drift_mb: float
    peak_above_baseline_mb: float
    warmup_allocation_delta_mb: float | None
    post_warmup_net_growth_mb: float | None
    post_warmup_peak_above_steady_mb: float | None
    sustained_trend_mb_per_min: float | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "interpretation_version": self.interpretation_version,
            "status": self.status.value,
            "proven_stable": self.proven_stable,
            "has_time_series": self.has_time_series,
            "sample_count": self.sample_count,
            "duration_sec": round(self.duration_sec, 3),
            "ram_start_mb": round(self.ram_start_mb, 3),
            "ram_end_mb": round(self.ram_end_mb, 3),
            "ram_peak_mb": round(self.ram_peak_mb, 3),
            "net_drift_mb": round(self.net_drift_mb, 3),
            "positive_growth_mb": round(self.positive_growth_mb, 3),
            "negative_drift_mb": round(self.negative_drift_mb, 3),
            "peak_above_baseline_mb": round(self.peak_above_baseline_mb, 3),
            "warmup_allocation_delta_mb": (
                round(self.warmup_allocation_delta_mb, 3) if self.warmup_allocation_delta_mb is not None else None
            ),
            "post_warmup_net_growth_mb": (
                round(self.post_warmup_net_growth_mb, 3) if self.post_warmup_net_growth_mb is not None else None
            ),
            "post_warmup_peak_above_steady_mb": (
                round(self.post_warmup_peak_above_steady_mb, 3)
                if self.post_warmup_peak_above_steady_mb is not None
                else None
            ),
            "sustained_trend_mb_per_min": (
                round(self.sustained_trend_mb_per_min, 4) if self.sustained_trend_mb_per_min is not None else None
            ),
            "reasons": list(self.reasons),
        }


def _require_finite(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def interpret_sustained_memory(
    *,
    ram_start_mb: float,
    ram_end_mb: float,
    ram_peak_mb: float,
    duration_sec: float,
    samples_mb: Sequence[float] | None = None,
    sample_times_sec: Sequence[float] | None = None,
    warmup_fraction: float = 0.15,
    max_positive_growth_mb: float = 100.0,
    max_peak_above_baseline_mb: float = 150.0,
    max_post_warmup_slope_mb_per_min: float = 5.0,
    negative_drift_contamination_mb: float = 0.0,
) -> MemoryStabilityAssessment:
    """Interpret sustained process RSS behavior without equating negative drift with proven stability."""
    start_mb = _require_finite("ram_start_mb", ram_start_mb)
    end_mb = _require_finite("ram_end_mb", ram_end_mb)
    peak_mb = _require_finite("ram_peak_mb", ram_peak_mb)
    dur_sec = _require_finite("duration_sec", duration_sec)
    if dur_sec <= 0.0:
        raise ValueError("duration_sec must be positive")
    if peak_mb + 1e-6 < max(start_mb, end_mb):
        raise ValueError("ram_peak_mb cannot be lower than ram_start_mb or ram_end_mb")

    net_drift = end_mb - start_mb
    pos_growth = max(0.0, net_drift)
    neg_drift = min(0.0, net_drift)
    peak_above_base = max(0.0, peak_mb - start_mb)

    reasons: list[str] = []
    warmup_delta: float | None = None
    post_growth: float | None = None
    post_peak_above: float | None = None
    slope_mb_min: float | None = None

    has_ts = samples_mb is not None and len(samples_mb) >= 4
    sample_count = len(samples_mb) if samples_mb is not None else 0

    # Validate supplied samples/timestamps unconditionally — even for < 4 samples (R-602 P1-3)
    validated_vals: np.ndarray | None = None
    validated_ts: np.ndarray | None = None
    if samples_mb is not None:
        validated_vals = np.asarray([_require_finite("sample_mb", x) for x in samples_mb], dtype=np.float64)
        if sample_times_sec is not None:
            if len(sample_times_sec) != len(validated_vals):
                raise ValueError("sample_times_sec must match samples_mb length")
            validated_ts = np.asarray([_require_finite("sample_t_sec", t) for t in sample_times_sec], dtype=np.float64)
            if len(validated_ts) >= 2 and np.any(np.diff(validated_ts) <= 0.0):
                raise ValueError("sample_times_sec must be strictly increasing (duplicate or decreasing timestamps rejected)")
    elif sample_times_sec is not None:
        raise ValueError("sample_times_sec cannot be provided without samples_mb")

    if has_ts:
        assert validated_vals is not None
        vals = validated_vals
        ts = validated_ts if validated_ts is not None else np.linspace(0.0, dur_sec, num=len(vals), dtype=np.float64)

        peak_mb = max(peak_mb, float(np.max(vals)))
        peak_above_base = max(0.0, peak_mb - start_mb)

        # Separate warmup window from steady-state sustained window
        w_idx = max(1, min(len(vals) - 3, int(round(len(vals) * max(0.05, min(0.4, warmup_fraction))))))
        steady_base = float(vals[w_idx])
        warmup_delta = steady_base - start_mb
        steady_vals = vals[w_idx:]
        steady_ts_min = (ts[w_idx:] - ts[w_idx]) / 60.0

        post_growth = float(steady_vals[-1] - steady_base)
        post_peak_above = float(np.max(steady_vals) - steady_base)

        if float(steady_ts_min[-1] - steady_ts_min[0]) > 1e-9:
            t_mean = float(np.mean(steady_ts_min))
            y_mean = float(np.mean(steady_vals))
            denom = float(np.sum((steady_ts_min - t_mean) ** 2))
            slope_mb_min = float(np.sum((steady_ts_min - t_mean) * (steady_vals - y_mean)) / denom) if denom > 1e-12 else 0.0
        else:
            slope_mb_min = 0.0

        # Also check for hidden growth after a mid-run minimum (catches leak masked by initial drop!)
        min_idx = int(np.argmin(steady_vals))
        post_min_rebound_mb = float(steady_vals[-1] - steady_vals[min_idx])

        # Classification priority:
        # 1. Genuine positive growth / upward sustained trend (including hidden post-drop rebound!)
        if (
            post_growth > max_positive_growth_mb
            or slope_mb_min > max_post_warmup_slope_mb_per_min
            or post_min_rebound_mb > max_positive_growth_mb
            or (pos_growth > max_positive_growth_mb and (warmup_delta <= 0.0 or post_growth > 0.25 * max_positive_growth_mb))
        ):
            status = MemoryStabilityStatus.UNSTABLE_POSITIVE_GROWTH
            proven_stable = False
            if post_growth > max_positive_growth_mb:
                reasons.append(f"Post-warmup positive RSS growth {post_growth:+.2f} MiB exceeds {max_positive_growth_mb:.1f} MiB")
            if slope_mb_min > max_post_warmup_slope_mb_per_min:
                reasons.append(f"Sustained post-warmup slope {slope_mb_min:+.3f} MiB/min exceeds {max_post_warmup_slope_mb_per_min:.2f} MiB/min")
            if post_min_rebound_mb > max_positive_growth_mb:
                reasons.append(
                    f"Post-trough positive RSS growth {post_min_rebound_mb:+.2f} MiB reveals upward growth masked by earlier drop"
                )
        # 2. Transient peak spike exceeding allowed envelope (even if end RSS returned near start)
        elif peak_above_base > max_peak_above_baseline_mb or post_peak_above > max_peak_above_baseline_mb:
            status = MemoryStabilityStatus.UNSTABLE_TRANSIENT_PEAK
            proven_stable = False
            reasons.append(
                f"Transient RSS peak exceeded bound (peak_above_baseline={peak_above_base:+.2f} MiB, "
                f"post_warmup_peak={post_peak_above:+.2f} MiB > {max_peak_above_baseline_mb:.1f} MiB)"
            )
        # 3. Any negative net drift (baseline reclamation / OS working-set trim) is NEVER automatically proven stable
        elif net_drift < negative_drift_contamination_mb or net_drift < 0.0:
            status = MemoryStabilityStatus.INCONCLUSIVE_NEGATIVE_DRIFT
            proven_stable = False
            reasons.append(
                f"Net RSS drift is negative ({net_drift:+.2f} MiB); negative drift can mask allocation changes or "
                "prior-stage reclamation and is NEVER automatically accepted as proof of memory stability."
            )
            if abs(slope_mb_min) <= max_post_warmup_slope_mb_per_min:
                reasons.append(
                    f"Post-warmup steady-state slope ({slope_mb_min:+.3f} MiB/min) shows no upward leak, "
                    "but a clean non-negative isolated-process rerun is required for STABLE_BOUNDED certification."
                )
        else:
            status = MemoryStabilityStatus.STABLE_BOUNDED
            proven_stable = True
            reasons.append(
                f"Time-series RSS remained bounded (post-warmup growth {post_growth:+.2f} MiB, "
                f"slope {slope_mb_min:+.3f} MiB/min, peak above baseline {peak_above_base:+.2f} MiB)."
            )
    else:
        # Summary-only record (e.g. historical Workload 2 raw JSON without per-interval RSS array)
        if pos_growth > max_positive_growth_mb:
            status = MemoryStabilityStatus.UNSTABLE_POSITIVE_GROWTH
            proven_stable = False
            reasons.append(f"Summary positive RSS growth {pos_growth:+.2f} MiB exceeds {max_positive_growth_mb:.1f} MiB")
        elif peak_above_base > max_peak_above_baseline_mb:
            status = MemoryStabilityStatus.UNSTABLE_TRANSIENT_PEAK
            proven_stable = False
            reasons.append(f"Summary peak RSS above baseline {peak_above_base:+.2f} MiB exceeds {max_peak_above_baseline_mb:.1f} MiB")
        elif net_drift < negative_drift_contamination_mb or net_drift < 0.0:
            status = MemoryStabilityStatus.INCONCLUSIVE_NEGATIVE_DRIFT
            proven_stable = False
            reasons.append(
                f"Summary-only record exhibits negative net drift ({net_drift:+.2f} MiB) with peak above "
                f"start ({peak_above_base:+.2f} MiB). Because per-interval RSS samples were not archived, post-drop "
                "positive growth cannot be ruled out; negative drift is NOT treated as proof of memory stability."
            )
        else:
            status = MemoryStabilityStatus.INCONCLUSIVE_SUMMARY_ONLY
            proven_stable = False
            reasons.append(
                f"Summary RSS scalars appear bounded (net {net_drift:+.2f} MiB, peak +{peak_above_base:.2f} MiB), "
                "but per-interval time-series samples are absent so post-warmup slope cannot be certified."
            )

    return MemoryStabilityAssessment(
        interpretation_version=MEMORY_INTERPRETATION_VERSION,
        status=status,
        proven_stable=proven_stable,
        has_time_series=has_ts,
        sample_count=sample_count,
        duration_sec=dur_sec,
        ram_start_mb=start_mb,
        ram_end_mb=end_mb,
        ram_peak_mb=peak_mb,
        net_drift_mb=net_drift,
        positive_growth_mb=pos_growth,
        negative_drift_mb=neg_drift,
        peak_above_baseline_mb=peak_above_base,
        warmup_allocation_delta_mb=warmup_delta,
        post_warmup_net_growth_mb=post_growth,
        post_warmup_peak_above_steady_mb=post_peak_above,
        sustained_trend_mb_per_min=slope_mb_min,
        reasons=tuple(reasons),
    )
