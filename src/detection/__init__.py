"""Phase 02 detection. Import model adapters and metrics from their submodules."""

from .taxonomy import CANONICAL_ROAD_CLASSES, map_to_canonical

__all__ = ["CANONICAL_ROAD_CLASSES", "map_to_canonical"]
