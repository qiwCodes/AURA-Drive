# System architecture

The offline perception path accepts recorded input. Closed-loop evaluation accepts sensor observations from a software simulator. Both use versioned contracts for output validity, origin and timing.

```mermaid
flowchart LR
    Video[Offline images or video] --> P[Perception]
    Sensors[Synthetic camera and observations] --> P
    P --> F[Camera geometry and temporal BEV]
    F --> Plan[Planning and fallback checks]
    Plan --> Control[Simulated controllers]
    Control --> World[Software world and vehicle dynamics]
    World --> Sensors
    World -. evaluator ground truth .-> Eval[Scenario evaluator]
    Plan --> Evidence[Versioned evidence and replay]
    Eval --> Evidence
    Evidence --> API[FastAPI and WebSocket]
    API --> Studio[Next.js and Three.js Research Studio]
```

| Layer | Entry points |
| --- | --- |
| Perception and inference | [Perception orchestrator](../src/perception/orchestrator.py), [model implementations](../src/models/), [backend profiles](../src/inference_backends/) |
| Spatial fusion | [Geometry](../src/geometry/), [fusion](../src/fusion/), [spatial contracts](../src/contracts/spatial.py) |
| Simulation and evaluation | [Closed loop](../simulation/core/closed_loop.py), [scenario runner](../simulation/scenario_runner/), [evaluator](../simulation/evaluator/) |
| Local interface | [ASGI app](../backend/main.py), [WebSocket routes](../backend/routes/websocket.py), [Research Studio](../dashboard/src/) |

The local backend manages simulation sessions, stores replay and experiment metadata locally, and sends versioned telemetry to Studio. Replay playback is read-only. Simulation modes identify oracle observations, synthetic perception or neural camera observations. The UI labels simulator ground truth separately and reports unavailable evidence when a historical replay lacks a field.
