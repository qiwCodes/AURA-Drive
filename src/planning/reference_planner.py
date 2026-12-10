"""Simple deterministic centerline-only reference baseline planner for architectural comparison."""

from __future__ import annotations

from src.contracts.planning import RouteIntent, VehicleDimensions
from src.planning.trajectory_generator import LatticeTrajectoryGenerator


class ReferenceBaselineGenerator(LatticeTrajectoryGenerator):
    """Run the shared longitudinal policy with a single centerline lateral target."""

    _family = "reference_baseline"
    _planner = "centerline_reference_baseline"
    _id_prefix = "baseline"

    def _lateral_targets(self, route: RouteIntent, vehicle: VehicleDimensions) -> list[tuple[float, float]]:
        return [(0.0, 3.0)]
