"""Mutable simulation state with immutable, provenance-stamped snapshots."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal
from math import remainder, tau
from typing import Literal

from src.contracts.simulation import (
    ComponentTimestampRecord,
    ObservedEgoState,
    SimActorSnapshot,
    SimulationMode,
    SimulationOutcomeCategory,
    SimVehicleState,
    WorldSnapshot,
    _finite,
    _finite_fields,
    _require_bool,
)

from .clock import ClockTickEvents, SimulationClock

_Component = Literal["sensor", "perception", "planner", "controller", "render"]
_COMPONENTS = {"sensor", "perception", "planner", "controller", "render"}


@dataclass(frozen=True)
class EgoLocalizationConfig:
    is_ground_truth: bool = True
    position_noise_std_m: float = 0.0
    heading_noise_std_rad: float = 0.0
    speed_noise_std_mps: float = 0.0
    delay_sec: float = 0.0

    def __post_init__(self) -> None:
        _require_bool("is_ground_truth", self.is_ground_truth)
        _finite_fields(self, "position_noise_std_m", "heading_noise_std_rad", "speed_noise_std_mps", "delay_sec", min_val=0.0)
        if self.is_ground_truth and (self.delay_sec or any(self.noise_std)):
            raise ValueError("localization noise or delay requires is_ground_truth=False")

    @property
    def noise_std(self) -> tuple[float, float, float, float]:
        return self.position_noise_std_m, self.position_noise_std_m, self.heading_noise_std_rad, self.speed_noise_std_mps


def _observation(
    source: SimVehicleState, current_time_sec: float, localization: EgoLocalizationConfig,
    noise: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> ObservedEgoState:
    dx, dy, dyaw, dv = noise
    return ObservedEgoState(
        x_m=source.x_m + dx, y_m=source.y_m + dy,
        yaw_rad=remainder(source.yaw_rad + dyaw, tau) if dyaw else source.yaw_rad,
        speed_mps=max(0.0, source.speed_mps + dv), accel_mps2=source.accel_mps2,
        yaw_rate_rad_s=source.yaw_rate_rad_s, timestamp_sec=current_time_sec,
        source_timestamp_sec=source.timestamp_sec, is_ground_truth=localization.is_ground_truth,
        position_noise_std_m=localization.position_noise_std_m,
        heading_noise_std_rad=localization.heading_noise_std_rad,
        speed_noise_std_mps=localization.speed_noise_std_mps,
    )


class DeterministicWorldState:
    """Publish ego localization every physics tick, separate from the camera schedule.

    Delayed localization uses the newest source tick available by the configured
    cutoff and bootstraps from the scenario's initial pose until that cutoff is
    reached. Both the source and publication timestamps are recorded.
    """

    def __init__(self, clock: SimulationClock | None = None, *, localization_config: EgoLocalizationConfig | None = None) -> None:
        self.clock = clock if clock is not None else SimulationClock()
        self._configured_localization = localization_config
        self.reset()

    @property
    def ego_true(self) -> SimVehicleState:
        return self._state.ego_true

    @property
    def ego_observed(self) -> ObservedEgoState:
        return self._state.ego_observed

    def reset(
        self, *, simulation_run_id: str = "simulation", scenario_id: str = "default",
        seed: int | None = None, simulation_mode: SimulationMode = SimulationMode.SIM_ORACLE,
        initial_ego_state: SimVehicleState | None = None, actors: Iterable[SimActorSnapshot] = (),
        traffic_light_state: str | None = None, stop_line_s_m: float | None = None,
    ) -> WorldSnapshot:
        """Start a new timeline and reseed it from the supplied or configured seed."""
        ego = initial_ego_state if initial_ego_state is not None else SimVehicleState(
            x_m=0.0, y_m=0.0, yaw_rad=0.0, speed_mps=0.0, accel_mps2=0.0,
            steering_angle_rad=0.0, steering_rate_rad_s=0.0, yaw_rate_rad_s=0.0, timestamp_sec=0.0,
        )
        if not isinstance(ego, SimVehicleState) or ego.timestamp_sec != 0.0:
            raise ValueError("initial_ego_state must be a SimVehicleState at simulation time zero")
        mode = SimulationMode(simulation_mode)
        localization = self._configured_localization or EgoLocalizationConfig(is_ground_truth=mode is SimulationMode.SIM_ORACLE)
        initial = WorldSnapshot(
            simulation_run_id=simulation_run_id, scenario_id=scenario_id, step_index=0,
            sim_time_sec=0.0, wall_time_sec=0.0, seed=self.clock.config.seed if seed is None else seed,
            execution_policy=self.clock.config.execution_policy, simulation_mode=mode,
            ego_true=ego, ego_observed=_observation(ego, 0.0, localization), actors=tuple(actors),
            traffic_light_state=traffic_light_state, stop_line_s_m=stop_line_s_m,
            timestamps=ComponentTimestampRecord(0.0), paused=False, outcome=SimulationOutcomeCategory.RUNNING,
        )
        self.clock.reset(seed=initial.seed)
        self._localization = localization
        self._localization_delay = Decimal(str(localization.delay_sec))
        self._ego_history: deque[SimVehicleState] = deque()
        self._state = replace(initial, ego_observed=self._observe(ego))
        return self._state

    def _observe(self, ego: SimVehicleState) -> ObservedEgoState:
        cfg = self._localization
        source = ego
        if self._localization_delay:
            now = Decimal(str(ego.timestamp_sec))
            self._ego_history.append(ego)
            while len(self._ego_history) > 1:
                next_source_time = Decimal(str(self._ego_history[1].timestamp_sec))
                if now - next_source_time < self._localization_delay:
                    break
                self._ego_history.popleft()
            source = self._ego_history[0]
        std = cfg.noise_std
        if any(std):
            dx, dy, dyaw, dv = self.clock.sensor_rng.normal(scale=std)
            return _observation(source, ego.timestamp_sec, cfg, (dx, dy, dyaw, dv))
        return _observation(source, ego.timestamp_sec, cfg)

    def apply_tick(self, tick: ClockTickEvents, ego_true: SimVehicleState | None = None) -> None:
        """Commit physics and wall timestamps. Other components report completion explicitly."""
        if tick.step_index != self._state.step_index + int(tick.run_physics):
            raise ValueError("world ticks must be applied in clock order")
        if tick.run_physics:
            if not isinstance(ego_true, SimVehicleState):
                raise ValueError("an advancing tick requires a SimVehicleState")
            ego_true = replace(ego_true, timestamp_sec=tick.sim_time_sec)
            ego_observed = self._observe(ego_true)
        else:
            ego_true, ego_observed = self._state.ego_true, self._state.ego_observed
        timestamps = replace(
            self._state.timestamps, physics_t_sec=tick.sim_time_sec, wall_clock_elapsed_sec=tick.wall_elapsed_sec,
        )
        self._state = replace(
            self._state, step_index=tick.step_index, sim_time_sec=tick.sim_time_sec, wall_time_sec=tick.wall_elapsed_sec,
            ego_true=ego_true, ego_observed=ego_observed, timestamps=timestamps,
        )

    def update_scene(
        self, actors: Iterable[SimActorSnapshot], *, traffic_light_state: str | None = None,
        stop_line_s_m: float | None = None,
    ) -> None:
        """Replace actor and traffic-control data as one scene update."""
        self._state = replace(
            self._state, actors=tuple(actors), traffic_light_state=traffic_light_state, stop_line_s_m=stop_line_s_m,
        )

    def record_component_timestamp(self, component: _Component, timestamp_sec: float | None = None) -> None:
        if component not in _COMPONENTS:
            raise ValueError(f"unknown simulation component {component!r}")
        now = self._state.sim_time_sec
        stamp = now if timestamp_sec is None else _finite("timestamp_sec", timestamp_sec, min_val=0.0, max_val=now)
        field = f"{component}_t_sec"
        previous = getattr(self._state.timestamps, field)
        if previous is not None and stamp < previous:
            raise ValueError(f"{component} timestamps must advance chronologically")
        self._state = replace(self._state, timestamps=replace(self._state.timestamps, **{field: stamp}))

    def set_outcome(self, outcome: SimulationOutcomeCategory) -> None:
        self._state = replace(self._state, outcome=outcome)

    def snapshot(self) -> WorldSnapshot:
        if not self.clock.is_paused:
            return self._state
        outcome = self._state.outcome
        if outcome is SimulationOutcomeCategory.RUNNING:
            outcome = SimulationOutcomeCategory.SIMULATOR_PAUSED
        return replace(self._state, paused=True, outcome=outcome)
