"""Deterministic traffic actors & 2D visibility/occlusion analyzer (Workstream G)."""

from .occlusion import ActorVisibilityReport, OcclusionAnalyzer
from .traffic import ActorKinematics, TrafficActorSpec

__all__ = ["ActorKinematics", "ActorVisibilityReport", "OcclusionAnalyzer", "TrafficActorSpec"]
