# Planning and simulation

The planner combines a reference path, behavior state, predicted actor motion and uncertainty-inflated occupancy. It evaluates candidate trajectories against feasibility, collision and occupancy constraints. The simulated handoff carries plan status, observation age, publication deadline and fallback information. Failed planning can retain a prior plan within its bound or enter a simulated fallback, according to the active policy.

The software world includes a kinematic vehicle, traffic actors, occlusions and a virtual camera. Oracle, fault-injected synthetic perception and experimental neural-camera runs share the simulation harness. The scenario evaluator tracks route outcomes and the Phase 07R instrumentation distinguishes an initially unknown footprint from entry out of measured clear space and from indeterminate intervals.

The frozen evaluator checks route progress alongside the scenario’s remaining criteria. Deadline observation and enforcement are distinct operating modes. The 40 ms enforced profile tracks all attempts and misses. See the [preregistered remediation protocol](../configs/phase07r_evaluation.yaml), [planner](../src/planning/) and [simulator](../simulation/).
