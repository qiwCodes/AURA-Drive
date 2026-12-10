# AURA Drive — Safety Scope & Boundaries (`SAFETY_SCOPE.md`)

## 1. Research-Only Classification

**AURA Drive is an educational and research prototype. It is NOT a production ADAS or autonomous driving system, and it must NEVER be described or deployed as production-ready or road-safe.**

## 2. Hard Prohibitions

The following integrations and actions are **strictly prohibited** across all phases:

1. **No physical vehicle control:** Do not connect AURA Drive to any physical steering rack, brake actuator, throttle controller, or drive-by-wire interface.
2. **No live CAN / OBD-II / Panda actuation:** Do not transmit control frames over CAN bus, FlexRay, LIN, or vehicle hardware harnesses (e.g., comma Panda) to a physical car.
3. **No road-safety guidance claims:** Do not present experimental segmentation masks, bounding boxes, depth maps, or planned trajectories as safe real-world driving advice.

## 3. Permitted Scope

- **Offline real-world video/image perception:** Recorded driving images and videos (e.g., `comma10k`, recorded dashcam clips) may be used exclusively for offline perception training, benchmarking, visualization, and failure-case research.
- **Closed-loop control strictly in simulation:** All trajectory execution, lane centering, adaptive cruise control, collision avoidance, and emergency-stop experiments MUST run exclusively against software simulation backends.

## 4. Mandatory Safety & Epistemic Design Requirements

Every phase from Phase 01 onward must uphold:

- **Estimated Depth ≠ Measured Distance:** Monocular depth outputs are relative/scale-ambiguous estimates unless explicitly calibrated and validated against metric ground truth; UI and APIs must label them as estimates with error bounds.
- **Ground Truth ≠ Model Predictions:** Simulator ground-truth state (lane center, exact object distance, TTC) must always be visually and structurally separated from noisy model predictions.
- **Explicit Uncertainty & Fallback States:** Perception and planning outputs must carry confidence/uncertainty metadata, stale-frame/timeout flags, and deterministic simulated fallback actions (e.g., simulated safe deceleration / emergency stop when confidence drops or perception fails).
- **Adverse Scenario Testing:** Models must be evaluated under low-light, glare, rain/weather, occlusion, dropped frames, and out-of-distribution inputs, with failure modes documented transparently.

## 5. Reference Inspiration vs. Safety Boundary

While AURA Drive studies the architectural separation of concerns in `commaai/openpilot` (perception `modeld` → planning `plannerd` → control `controlsd` → safety gate), AURA Drive implements **only a software-simulated safety monitor** and intentionally omits all vehicle-bus actuation layers.
