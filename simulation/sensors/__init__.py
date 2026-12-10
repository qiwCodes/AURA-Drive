"""Virtual camera & synthetic sensor rendering package (Workstream H)."""

from .virtual_camera import (
    SEG_LANE_MARKINGS,
    SEG_MOVABLE,
    SEG_MY_CAR,
    SEG_ROAD,
    SEG_UNDRIVABLE,
    CameraGroundTruthBundle,
    GroundTruthObjectAnnotation,
    PerspectiveVirtualCamera,
    VirtualCameraConfig,
    VirtualCameraFrame,
)

__all__ = [
    "SEG_LANE_MARKINGS",
    "SEG_MOVABLE",
    "SEG_MY_CAR",
    "SEG_ROAD",
    "SEG_UNDRIVABLE",
    "CameraGroundTruthBundle",
    "GroundTruthObjectAnnotation",
    "PerspectiveVirtualCamera",
    "VirtualCameraConfig",
    "VirtualCameraFrame",
]
