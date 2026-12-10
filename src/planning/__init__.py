"""AURA Drive Phase 04 Uncertainty-Aware Research Planning Engine (Simulation-Only)."""

from .behavior import BehaviorConfig, BehaviorDecision, BehaviorPlanner
from .engine import PlanningArtifacts, PlanningEngine, PlanningEngineConfig
from .fallback import FallbackConfig, FallbackManager, FallbackOutcome
from .feasibility_and_collision import (
    CandidateEvaluator,
    CostWeights,
    FeasibilityConfig,
    compute_metric_ttc,
)
from .occupancy import CODE_TO_STATE, STATE_TO_CODE, OccupancyBuilder, OccupancyConfig, OccupancyGrid2D
from .reference_path import ReferencePath
from .reference_planner import ReferenceBaselineGenerator
from .scene_adapter import Phase03SceneAdapter, bev_scene_frame_from_dict
from .trajectory_generator import LatticeConfig, LatticeTrajectoryGenerator, RawCandidate

__all__ = [
    "BehaviorConfig",
    "BehaviorDecision",
    "BehaviorPlanner",
    "PlanningArtifacts",
    "PlanningEngine",
    "PlanningEngineConfig",
    "FallbackConfig",
    "FallbackManager",
    "FallbackOutcome",
    "CandidateEvaluator",
    "CostWeights",
    "FeasibilityConfig",
    "compute_metric_ttc",
    "CODE_TO_STATE",
    "STATE_TO_CODE",
    "OccupancyBuilder",
    "OccupancyConfig",
    "OccupancyGrid2D",
    "ReferencePath",
    "ReferenceBaselineGenerator",
    "Phase03SceneAdapter",
    "LatticeConfig",
    "LatticeTrajectoryGenerator",
    "RawCandidate",
]
