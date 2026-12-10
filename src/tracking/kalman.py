"""Constant-velocity Kalman filtering of continuous image-plane XYXY boxes."""

from __future__ import annotations

from math import inf, nextafter
from numbers import Real
from sys import float_info

import numpy as np

from src.contracts import BoundingBoxXYXY

# Numerical limits are well outside image sizes and ordinary inter-frame times.
_MAX_COORDINATE = 1e12
_MIN_DIMENSION = 1e-6
_MAX_COVARIANCE_STEP = 10.0
_MAX_VARIANCE = 1e12
_IDENTITY = np.eye(8)


def _validate_image_box(bbox: BoundingBoxXYXY) -> None:
    if not isinstance(bbox, BoundingBoxXYXY) or max(map(abs, bbox.as_tuple())) > _MAX_COORDINATE:
        raise ValueError("bbox must be a BoundingBoxXYXY with coordinates within ±1e12 pixels")


def _validated_min_size(size: float) -> float:
    if not isinstance(size, Real) or isinstance(size, bool) or not 0 < size <= _MAX_COORDINATE:
        raise ValueError("min_box_size must be in (0, 1e12] pixels")
    return max(float(size), _MIN_DIMENSION)


def _edges(center: float, size: float, minimum: float) -> tuple[float, float]:
    lower, upper = center - size / 2, center + size / 2
    if upper - lower < minimum:
        # Round outward when a small size falls between representable edges.
        upper = nextafter(lower + minimum, inf)
    return lower, upper


class KalmanBoxFilter:
    """Filter state ``[cx, cy, w, h, vx, vy, vw, vh]`` in pixels and pixels/s.

    Positive ``dt`` advances the mean by the elapsed seconds. Long steps cap
    covariance propagation and constrain the state to a finite pixel range.
    Zero time leaves the state and covariance unchanged.
    """

    def __init__(self, bbox: BoundingBoxXYXY, *, min_box_size: float = 1.0) -> None:
        _validate_image_box(bbox)
        self._min_size = _validated_min_size(min_box_size)
        measurement = self._measurement(bbox)
        self._state = np.zeros(8)
        self._state[:4] = measurement

        # Pixel noise scales with the initial box; a new track has uncertain rates.
        noise = np.maximum(0.5, 0.05 * measurement[[2, 3, 2, 3]])
        self._measurement_noise = np.diag(noise**2)
        self._acceleration_noise = np.diag((10 * noise)**2)
        self._set_covariance(np.diag(np.concatenate((2 * noise, 100 * noise))**2))

    @property
    def bbox(self) -> BoundingBoxXYXY:
        cx, cy, w, h = map(float, self._state[:4])
        x1, x2 = _edges(cx, w, self._min_size)
        y1, y2 = _edges(cy, h, self._min_size)
        return BoundingBoxXYXY(x1, y1, x2, y2)

    @property
    def velocity_px_per_s(self) -> tuple[float, float]:
        return float(self._state[4]), float(self._state[5])

    def predict(self, dt: float) -> BoundingBoxXYXY:
        """Advance by elapsed seconds and return a finite, positive-area box."""
        if not isinstance(dt, Real) or isinstance(dt, bool) or not 0 <= dt <= float_info.max:
            raise ValueError("dt must be finite and non-negative seconds")
        dt = float(dt)
        if dt == 0:
            return self.bbox

        # The state clamp below also handles overflow of a very large finite dt.
        with np.errstate(over="ignore"):
            self._state[:4] += self._state[4:] * dt
        self._constrain_state()

        step = min(dt, _MAX_COVARIANCE_STEP)
        transition = _IDENTITY.copy()
        transition[:4, 4:] = step * _IDENTITY[:4, :4]
        # Integrate continuous white acceleration noise for each position/rate pair.
        cross = step**2 / 2
        process = np.kron([[step**3 / 3, cross], [cross, step]], self._acceleration_noise)
        self._set_covariance(transition @ self._covariance @ transition.T + process)
        return self.bbox

    def update(self, bbox: BoundingBoxXYXY) -> BoundingBoxXYXY:
        """Correct the state with a fresh XYXY measurement and return the posterior."""
        _validate_image_box(bbox)
        innovation = self._measurement(bbox) - self._state[:4]
        innovation_covariance = self._covariance[:4, :4] + self._measurement_noise
        gain = np.linalg.solve(innovation_covariance, self._covariance[:4, :]).T
        self._state += gain @ innovation
        self._constrain_state()

        # The Joseph update preserves positive semidefiniteness under rounding.
        correction = _IDENTITY.copy()
        correction[:, :4] -= gain
        covariance = (correction @ self._covariance @ correction.T
                      + gain @ self._measurement_noise @ gain.T)
        self._set_covariance(covariance)
        return self.bbox

    def _measurement(self, bbox: BoundingBoxXYXY) -> np.ndarray:
        return np.array((*bbox.center, max(bbox.width, self._min_size), max(bbox.height, self._min_size)))

    def _constrain_state(self) -> None:
        np.clip(self._state[:2], -_MAX_COORDINATE, _MAX_COORDINATE, out=self._state[:2])
        np.clip(self._state[4:], -_MAX_COORDINATE, _MAX_COORDINATE, out=self._state[4:])
        sizes, rates = self._state[2:4], self._state[6:]
        ceiling = 2 * _MAX_COORDINATE
        rates[((sizes <= self._min_size) & (rates < 0)) | ((sizes >= ceiling) & (rates > 0))] = 0.0
        np.clip(sizes, self._min_size, ceiling, out=sizes)

    def _set_covariance(self, covariance: np.ndarray) -> None:
        variance = float(covariance.diagonal().max())
        if variance > _MAX_VARIANCE:
            covariance *= _MAX_VARIANCE / variance
        self._covariance = (covariance + covariance.T) * 0.5
