"""Software-only simulator backend API and its lightweight 2D implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from simulation.dynamics.vehicle_models import KinematicBicycleModel, KinematicVehicleModel
from src.contracts.simulation import (
    ObservedEgoState,
    SimActorSnapshot,
    SimControlCommand,
    SimulationMode,
    SimVehicleState,
    VehicleParameters,
    WorldSnapshot,
)

from .clock import ClockTickEvents, SimulationClock, SimulationClockConfig
from .world_state import DeterministicWorldState, EgoLocalizationConfig


class SimulatorBackend(ABC):
    @abstractmethod
    def reset(
        self, *, simulation_run_id: str = "simulation", scenario_id: str = "default",
        seed: int | None = None, simulation_mode: SimulationMode = SimulationMode.SIM_ORACLE,
        initial_ego_state: SimVehicleState | None = None, actors: Iterable[SimActorSnapshot] = (),
        traffic_light_state: str | None = None, stop_line_s_m: float | None = None,
    ) -> WorldSnapshot: ...

    @abstractmethod
    def step_physics(self) -> ClockTickEvents: ...

    @abstractmethod
    def set_control_command(self, command: SimControlCommand) -> None: ...

    @abstractmethod
    def get_world_snapshot(self) -> WorldSnapshot: ...

    @abstractmethod
    def get_true_ego_state(self) -> SimVehicleState: ...

    @abstractmethod
    def get_observed_ego_state(self) -> ObservedEgoState: ...

    @abstractmethod
    def pause(self) -> None: ...

    @abstractmethod
    def resume(self) -> None: ...

    @abstractmethod
    def single_step(self) -> ClockTickEvents: ...

    def is_simulation_only(self) -> bool:
        return True


class LightweightKinematicBackend(SimulatorBackend):
    """Apply the last accepted control each physics tick, and publish tick events."""

    def __init__(
        self, clock_config: SimulationClockConfig | None = None, vehicle_parameters: VehicleParameters | None = None,
        *, vehicle_model: KinematicVehicleModel | None = None, localization_config: EgoLocalizationConfig | None = None,
    ) -> None:
        if vehicle_model is not None and vehicle_parameters is not None:
            raise ValueError("provide vehicle_parameters or an initialized vehicle_model")
        if vehicle_model is not None and not isinstance(vehicle_model, KinematicVehicleModel):
            raise ValueError("vehicle_model must be a KinematicVehicleModel")
        self.vehicle_model = vehicle_model if vehicle_model is not None else KinematicBicycleModel(vehicle_parameters)
        self.clock = SimulationClock(clock_config)
        self.world = DeterministicWorldState(self.clock, localization_config=localization_config)
        self.vehicle_model.reset()
        self._command = self._neutral_command(self.world.snapshot())

    @staticmethod
    def _neutral_command(snapshot: WorldSnapshot) -> SimControlCommand:
        return SimControlCommand(0.0, 0.0, 0.0, None, "simulator_neutral", snapshot.simulation_run_id, snapshot.scenario_id)

    def reset(
        self, *, simulation_run_id: str = "simulation", scenario_id: str = "default",
        seed: int | None = None, simulation_mode: SimulationMode = SimulationMode.SIM_ORACLE,
        initial_ego_state: SimVehicleState | None = None, actors: Iterable[SimActorSnapshot] = (),
        traffic_light_state: str | None = None, stop_line_s_m: float | None = None,
    ) -> WorldSnapshot:
        snapshot = self.world.reset(
            simulation_run_id=simulation_run_id, scenario_id=scenario_id, seed=seed,
            simulation_mode=simulation_mode, initial_ego_state=initial_ego_state, actors=actors,
            traffic_light_state=traffic_light_state, stop_line_s_m=stop_line_s_m,
        )
        self.vehicle_model.reset()
        self._command = self._neutral_command(snapshot)
        return snapshot

    def set_control_command(self, command: SimControlCommand) -> None:
        if not isinstance(command, SimControlCommand) or command.simulation_only is not True:
            raise ValueError("backend requires a simulation-only SimControlCommand")
        if (command.simulation_run_id, command.scenario_id) != (self._command.simulation_run_id, self._command.scenario_id):
            raise ValueError("control command must belong to the active simulation run and scenario")
        if not self._command.timestamp_sec <= command.timestamp_sec <= self.clock.sim_time_sec:
            raise ValueError("control command must be chronological and at or before current simulation time")
        self._command = command

    def _step(self, allow_when_paused: bool) -> ClockTickEvents:
        ego = None
        if not self.clock.is_paused or allow_when_paused:
            ego = self.vehicle_model.step(self.world.ego_true, self._command, self.clock.config.physics_dt_sec)
        tick = self.clock.step(allow_when_paused=allow_when_paused)
        self.world.apply_tick(tick, ego)
        return tick

    def step_physics(self) -> ClockTickEvents:
        return self._step(allow_when_paused=False)

    def get_world_snapshot(self) -> WorldSnapshot:
        return self.world.snapshot()

    def get_true_ego_state(self) -> SimVehicleState:
        return self.world.ego_true

    def get_observed_ego_state(self) -> ObservedEgoState:
        return self.world.ego_observed

    def pause(self) -> None:
        self.clock.pause()

    def resume(self) -> None:
        self.clock.resume()

    def single_step(self) -> ClockTickEvents:
        return self._step(allow_when_paused=True)
