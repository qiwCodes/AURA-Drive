# AURA Drive — Camera-First Autonomous Driving Research Platform

**SIMULATION ONLY · EXPERIMENTAL RESEARCH**

AURA Drive studies how camera-derived perception, temporal spatial estimates and uncertainty affect planning in closed-loop software simulation. Research Studio lets you inspect the camera feed, inferred scene, candidate trajectories, simulated vehicle state and replay evidence together.

![Research Studio showing a synthetic road, trajectory and simulated camera feed](docs/images/research-studio.png)

Historical Research Studio capture of a synthetic scenario.

## Research status

**Phase 07 remains PARTIAL PASS.** Phase 07R engineering remediation is complete. R-708 independent verification is outstanding, and R-709 independent review and owner acceptance are pending. Phase 08 is proposed and awaits authorization. Neural driving remains experimental.

On an RTX 2060, the Phase 07 parity-selected neural loop measured **7.515 all-models-fresh FPS** at **0.7515× real time** in the matched closed-loop workload. Each of four neural profiles met the Phase 07 route-progress criterion in **1 of 9** cases. The corrected Phase 07R audit reports that case separately from the full evaluator outcome. See the [experimental results](docs/results.md) for denominators, workloads and missed targets.

## What it includes

- Five-class MobileNetV3-Large U-Net segmentation, RT-DETR-style detection, ByteTrack-style tracking and Depth Anything V2 relative depth.
- Camera calibration, inverse perspective mapping, uncertainty-aware bird’s-eye-view (BEV) fusion, temporal road memory and experimental BEV localization.
- Uncertainty-aware lattice planning, simulated fallback behavior, deterministic scenarios, vehicle dynamics and closed-loop evaluation.
- PyTorch, ONNX Runtime and optional TensorRT backend paths with artifact verification and backend parity tooling.
- A local FastAPI and WebSocket service, plus a Next.js, TypeScript, React and Three.js workbench for live simulation, diagnostics, replay and experiment comparison.

## Run the synthetic Research Studio

The tested setup uses Windows, Python 3.12, uv, Node.js 24 and npm. The synthetic simulation needs a CPU and a WebGL-capable browser. The supplied Windows research lock also installs CUDA-related packages. Reproducing the neural experiments requires an NVIDIA CUDA GPU and licensed local assets. The reference workstation used a 6 GiB RTX 2060. See the [reproducibility guide](docs/reproducibility.md) for prerequisites and asset verification.

```powershell
uv sync --locked
npm --prefix dashboard ci
uv run --locked python -m tools.launch_research_studio
```

Open [Research Studio](http://127.0.0.1:3000). In **Command Center**, step the scenario and toggle **GT Layer** to inspect the evaluator overlay. In **Simulation Studio**, select a synthetic scenario and enable **Evaluation diagnostics**. Use **Planning Lab** to inspect publication timing and **Experiment Hub** to compare archived evaluation rows.

[Ground-truth overlay demonstration](docs/images/ground-truth-overlay.png) · [Research Studio workflow and browser tests](docs/reproducibility.md#browser-checks)

## Research documentation

| Document | Contents |
| --- | --- |
| [System architecture](docs/architecture.md) | Dataflow, contracts and Research Studio |
| [Perception and inference](docs/perception.md) | Models, tracking, depth and backend selection |
| [Spatial intelligence](docs/spatial.md) | Camera geometry, BEV, temporal memory and localization |
| [Planning and simulation](docs/planning.md) | Controls, fallback paths, timing and evaluation |
| [Research methodology](docs/methodology.md) | Splits, paired scoring, metrics and evidence |
| [Experimental results](docs/results.md) | Historical measurements, research verdicts and denominators |
| [Known limitations](docs/limitations.md) | Failure analysis and unresolved targets |
| [Reproducibility](docs/reproducibility.md) | Installation, checks, data sources and SHA-256 |
| [Roadmap](ROADMAP.md) | Proposed research and approval gates |

## Safety, attribution and citation

All steering, braking and throttle commands stay within software simulation. Road imagery, where separately acquired, is used for offline perception research. Monocular depth is relative unless a metric calibration is explicitly validated. Ground truth is identified separately from model predictions. See the [safety scope](SAFETY_SCOPE.md).

AI coding assistants contributed to implementation, testing and documentation. The recorded evaluation status distinguishes implementation-side engineering evidence from independent review.

For citations, use [CITATION.cff](CITATION.cff). See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and asset terms. Original AURA Drive source code is licensed under [Apache-2.0](LICENSE).
