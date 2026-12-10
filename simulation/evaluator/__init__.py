"""Independent ground-truth simulation evaluator (Workstream N — shares zero planner collision code)."""

from .independent_evaluator import (
    CollisionEventRecord,
    ExecutedTickRecord,
    IndependentEvaluationReport,
    IndependentGroundTruthEvaluator,
    ThresholdCheckResult,
    compute_polygon_distance_m,
    oriented_box_corners,
    point_in_polygon,
)

__all__ = [
    "CollisionEventRecord",
    "ExecutedTickRecord",
    "IndependentEvaluationReport",
    "IndependentGroundTruthEvaluator",
    "ThresholdCheckResult",
    "compute_polygon_distance_m",
    "oriented_box_corners",
    "point_in_polygon",
]
