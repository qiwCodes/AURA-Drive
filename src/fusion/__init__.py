"""Public spatial fusion interfaces for offline perception and simulation."""

from .ego_mask import (
    EgoMaskConfig,
    EgoMaskEvaluator,
    EgoMaskResult,
    SuppressionDecision,
    compute_ego_excluded_depth_normalization,
)
from .ego_motion import (
    EgoMotionDelta,
    EgoMotionSource,
    EgoPoseRecord,
    OpticalFlowEgoMotionProvider,
    RecordedPoseEgoMotionProvider,
    UnavailableEgoMotionProvider,
    load_comma2k19_global_poses,
    load_kitti_oxts_poses,
    warp_bev_points_2d,
)
from .lane_geometry import (
    LaneBoundaryEstimate,
    LaneEvidenceStatus,
    LaneReconstructionConfig,
    LaneReconstructionResult,
    LaneReconstructor,
    LaneTopologyStatus,
)
from .localization import (
    CLASS_FOOTPRINT_TEMPLATES_M,
    ContactPointMethod,
    LocalizationConfig,
    LocalizedObject,
    SpatialLocalizer,
)
from .rider_association import AssociatedEntity, RiderAssociationConfig, RiderAssociationStatus, RiderAssociator
from .scene_fusion import SpatialFusionConfig, SpatialSceneFuser
from .temporal_bev import TemporalBEVConfig, TemporalBEVStabilizer, TemporalStabilizationResult, non_causal_offline_smooth_lane_series

__all__ = [
    "EgoMaskConfig", "EgoMaskEvaluator", "EgoMaskResult", "SuppressionDecision", "compute_ego_excluded_depth_normalization",
    "EgoMotionDelta", "EgoMotionSource", "EgoPoseRecord", "OpticalFlowEgoMotionProvider", "RecordedPoseEgoMotionProvider",
    "UnavailableEgoMotionProvider", "load_comma2k19_global_poses", "load_kitti_oxts_poses", "warp_bev_points_2d",
    "LaneBoundaryEstimate", "LaneEvidenceStatus", "LaneReconstructionConfig", "LaneReconstructionResult", "LaneReconstructor",
    "LaneTopologyStatus", "CLASS_FOOTPRINT_TEMPLATES_M", "ContactPointMethod", "LocalizationConfig", "LocalizedObject",
    "SpatialLocalizer", "AssociatedEntity", "RiderAssociationConfig", "RiderAssociationStatus", "RiderAssociator",
    "SpatialFusionConfig", "SpatialSceneFuser", "TemporalBEVConfig", "TemporalBEVStabilizer", "TemporalStabilizationResult",
    "non_causal_offline_smooth_lane_series",
]
