"""Clean-room single-stage Kalman/IoU association and tracker factory."""

from __future__ import annotations

from src.contracts import Detection

from .bytetrack import BaseMultiObjectTracker, ByteTrackTracker, _Track


class KalmanIoUTracker(BaseMultiObjectTracker):
    """Associate tracks in one Hungarian pass over high-confidence detections."""

    tracker_id = "kalman_iou"

    def _match_detections(
        self, tracks: list[_Track], detections: list[Detection],
    ) -> tuple[list[tuple[_Track, Detection]], list[Detection]]:
        high = [detection for detection in detections if detection.confidence >= self.high_thresh]
        matches, _, remaining = self._associate(tracks, high)
        return matches, remaining


def build_tracker(name: str, **kwargs) -> BaseMultiObjectTracker:
    """Build a tracker by name, forwarding its configuration as keyword arguments."""
    if name == "bytetrack":
        return ByteTrackTracker(**kwargs)
    if name in ("kalman_iou", "sort"):
        return KalmanIoUTracker(**kwargs)
    raise ValueError(f"Unknown tracker {name!r}. Use 'bytetrack', 'kalman_iou', or 'sort'.")
