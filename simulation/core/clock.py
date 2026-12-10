"""Fixed-step simulation time, independent component schedules, and wall pacing."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from time import perf_counter, sleep

import numpy as np

from src.contracts.planning import _require_nonneg_int
from src.contracts.simulation import ExecutionPolicy, _finite, _finite_fields


@dataclass(frozen=True)
class SimulationClockConfig:
    physics_dt_sec: float = 0.02
    sensor_hz: float = 10.0
    planner_hz: float = 5.0
    controller_hz: float = 50.0
    render_hz: float = 30.0
    execution_policy: ExecutionPolicy = ExecutionPolicy.DETERMINISTIC_SIM_TIME
    seed: int = 42
    modeled_sensor_delay_sec: float = 0.0
    modeled_planner_delay_sec: float = 0.0
    modeled_controller_delay_sec: float = 0.0
    speed_multiplier: float = 1.0

    def __post_init__(self) -> None:
        _finite_fields(self, "physics_dt_sec", "sensor_hz", "planner_hz", "controller_hz", "render_hz", "speed_multiplier", positive=True)
        _finite_fields(self, "modeled_sensor_delay_sec", "modeled_planner_delay_sec", "modeled_controller_delay_sec", min_val=0.0)
        object.__setattr__(self, "seed", _require_nonneg_int("seed", self.seed))
        object.__setattr__(self, "execution_policy", ExecutionPolicy(self.execution_policy))
        if self.execution_policy is ExecutionPolicy.WALL_CLOCK_PACED:
            _finite("paced wall interval", self.physics_dt_sec / self.speed_multiplier)


@dataclass(frozen=True)
class ClockTickEvents:
    step_index: int
    sim_time_sec: float
    wall_elapsed_sec: float
    dt_sec: float
    run_physics: bool
    run_sensor: bool
    run_planner: bool
    run_controller: bool
    run_render: bool
    real_time_factor: float


@dataclass(frozen=True)
class _Schedule:
    stride: int
    delay: int
    period: int

    @classmethod
    def from_seconds(cls, dt_sec: float, rate_hz: float, delay_sec: float) -> _Schedule:
        rate = Fraction(str(rate_hz))
        stride = Fraction(str(dt_sec)) * rate
        delay = Fraction(str(delay_sec)) * rate
        period = lcm(stride.denominator, delay.denominator)
        return cls(int(stride * period), int(delay * period), period)

    def due(self, step_index: int) -> bool:
        phase = step_index * self.stride - self.delay
        return phase >= self.period and phase // self.period > (phase - self.stride) // self.period


class SimulationClock:
    """Release each component period on the first physics tick at or after it is due.

    Modeled delays shift the corresponding release times in simulation seconds.
    A boolean event coalesces multiple releases in the same physics interval.
    Wall time and real-time factor include pauses; pacing discards pause backlog.
    """

    physics_rng: np.random.Generator
    sensor_rng: np.random.Generator
    world_rng: np.random.Generator
    render_rng: np.random.Generator

    def __init__(self, config: SimulationClockConfig | None = None) -> None:
        self.config = config if config is not None else SimulationClockConfig()
        cfg = self.config
        self._sensor = _Schedule.from_seconds(cfg.physics_dt_sec, cfg.sensor_hz, cfg.modeled_sensor_delay_sec)
        self._planner = _Schedule.from_seconds(cfg.physics_dt_sec, cfg.planner_hz, cfg.modeled_planner_delay_sec)
        self._controller = _Schedule.from_seconds(cfg.physics_dt_sec, cfg.controller_hz, cfg.modeled_controller_delay_sec)
        self._render = _Schedule.from_seconds(cfg.physics_dt_sec, cfg.render_hz, 0.0)
        self.reset()

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def sim_time_sec(self) -> float:
        return round(self._step_index * self.config.physics_dt_sec, 9)

    @property
    def is_paused(self) -> bool:
        return self._paused

    def reset(self, seed: int | None = None) -> None:
        """Restore step zero, the active state, and four fresh deterministic streams."""
        seed = self.config.seed if seed is None else _require_nonneg_int("seed", seed)
        seeds = np.random.SeedSequence(seed).spawn(4)
        self.physics_rng, self.sensor_rng, self.world_rng, self.render_rng = map(np.random.default_rng, seeds)
        self._seed = seed
        self._step_index = 0
        self._paused = False
        self._wall_start = self._pace_start = perf_counter()
        self._pace_step = 0

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        if self._paused:
            self._pace_start = perf_counter()
            self._pace_step = self._step_index
            self._paused = False

    def step(self, allow_when_paused: bool = False) -> ClockTickEvents:
        advance = not self._paused or allow_when_paused
        if advance:
            next_step = self._step_index + 1
            if self.config.execution_policy is ExecutionPolicy.WALL_CLOCK_PACED and not self._paused:
                interval = self.config.physics_dt_sec / self.config.speed_multiplier
                target = self._pace_start + (next_step - self._pace_step) * interval
                remaining = target - perf_counter()
                if remaining > 0.0:
                    sleep(remaining)
            self._step_index = next_step

        index = self._step_index
        sim_time = self.sim_time_sec
        wall_elapsed = perf_counter() - self._wall_start
        return ClockTickEvents(
            step_index=index,
            sim_time_sec=sim_time,
            wall_elapsed_sec=wall_elapsed,
            dt_sec=self.config.physics_dt_sec if advance else 0.0,
            run_physics=advance,
            run_sensor=advance and self._sensor.due(index),
            run_planner=advance and self._planner.due(index),
            run_controller=advance and self._controller.due(index),
            run_render=advance and self._render.due(index),
            real_time_factor=sim_time / wall_elapsed if wall_elapsed > 0.0 else 0.0,
        )

    def step_once(self) -> ClockTickEvents:
        """Advance exactly one physics tick, preserving the pause state."""
        return self.step(allow_when_paused=True)
