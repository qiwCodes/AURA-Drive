"""Additive Phase 06 evaluation, reconciliation, and scientific metadata modules.

Preserves all Phase 01-05 contracts, frozen configurations, and historical evaluation results untouched.
"""

from .detection_metrics import (
    DETECTION_METRIC_DEFINITIONS,
    DETECTION_METRIC_SCHEMA_VERSION,
    DetectionAggregationReport,
    reconcile_detection_metrics,
)
from .known_limitations import (
    KNOWN_LIMITATIONS_SCHEMA_VERSION,
    REQUIRED_NEURAL_LIMITATION_IDS,
    build_known_limitations_ledger,
)
from .maneuver_acceptance import (
    MANEUVER_PROTOCOL_VERSION,
    ManeuverAwareEvaluation,
    ManeuverClass,
    evaluate_maneuver_aware_acceptance,
)
from .memory_stability import (
    MEMORY_INTERPRETATION_VERSION,
    MemoryStabilityAssessment,
    MemoryStabilityStatus,
    interpret_sustained_memory,
)

__all__ = [
    "DETECTION_METRIC_DEFINITIONS",
    "DETECTION_METRIC_SCHEMA_VERSION",
    "DetectionAggregationReport",
    "KNOWN_LIMITATIONS_SCHEMA_VERSION",
    "MANEUVER_PROTOCOL_VERSION",
    "MEMORY_INTERPRETATION_VERSION",
    "ManeuverAwareEvaluation",
    "ManeuverClass",
    "MemoryStabilityAssessment",
    "MemoryStabilityStatus",
    "REQUIRED_NEURAL_LIMITATION_IDS",
    "build_known_limitations_ledger",
    "evaluate_maneuver_aware_acceptance",
    "interpret_sustained_memory",
    "reconcile_detection_metrics",
]
