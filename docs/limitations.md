# Known limitations and failure analysis

| Observation | Consequence |
| --- | --- |
| Relative depth and camera-domain mismatch | Depth scale may drift. Synthetic renderings, dusk and glare can degrade neural perception. Geometry needs calibrated camera parameters and explicit validity limits. |
| Near-field blind zone and host-vehicle occlusion | Missing or occluded evidence limits the planner’s ability to infer free space. Initial footprint overlap and entry from known clear space answer different questions. |
| Neural routes start conservative | Unknown or occluded candidates can be rejected at frame zero, leading to simulated controller braking. The tested temporal memory did not improve the Phase 07 route-progress count. |
| Overlapping boxes can have incorrect labels | Class-aware scoring exposed a recall regression with robustness enabled. That profile remains experimental and opt-in. |
| Sparse localization matches | All 45 common matched instances fall in the 15–30 m bin. Error estimates provide little evidence about the remaining range or unlocalized objects. |
| High obstacle density and timing variation | At 50 obstacles, both tested planners rejected all late attempts at the 40 ms gate. Internal test timing and the 5% inspection-overhead target vary by workload. |
| Holdout design | Four base scenarios appear in both development and holdout at different conditions. Route-family-disjoint evaluation remains proposed. |
| Sensor, dynamics and scenario fidelity | A synthetic world and kinematic vehicle cannot establish automotive capability or safety. |

See [experimental results](results.md) and the [simulation-only safety scope](../SAFETY_SCOPE.md).
