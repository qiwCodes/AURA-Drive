# Experimental results

These are historical engineering measurements from the RTX 2060 reference workstation, except where a different protocol is stated. Phase 07 remains **PARTIAL PASS**. Phase 07R engineering remediation is complete. R-708 independent verification remains outstanding, and R-709 and owner acceptance are pending.

## Perception and throughput

| Metric | Measured result | Boundary |
| --- | --- | --- |
| Semantic segmentation | 0.8866 held-out mIoU | Phase 01, five classes, 988 test images |
| Model-only inference | 57.56 FPS | Warm RTX 2060 FP16 segmentation model, trained 384×512 input |
| Offline video end-to-end | 12.73 FPS | Phase 01 overlay workload, including the video pipeline |
| All-models-fresh closed-loop inference | 7.515 FPS, up from 5.472 FPS | Matched Phase 07 moving-lead probe, every model fresh, 0.7515× real time |
| Browser rendering | 143 FPS | Phase 06 client-side Three.js/WebGL on RTX 2060 D3D11 |
| Class-agnostic detection | 61.39% precision, 94.46% recall | Phase 07 robustness and localization, box-only pooled micro evaluation |
| Class-aware detection | Reference 112/441/159 TP/FP/FN (41.33% recall), experimental 45/372/226 (16.61% recall) | Phase 07R across 271 visible instances |
| Localization | 1.7997 m mean error on 45/271 visible instances | Common matched support, all within 15–30 m, rear-face compensation and noisy odometry smoothing |

The model-only and offline-video rows are separate Phase 01 benchmarks. The closed-loop run missed the 10 FPS and 1.0× real-time targets. The class-agnostic Phase 07 precision missed the 80% target. See the [class-aware archive](../reports/assets/phase07r/class_aware_evaluation.json) and [localization archive](../reports/assets/phase07r/localization_evaluation.json).

## Planning and robustness

- Phase 07 reported 1/9 neural routes meeting its progress criterion per profile. Phase 07R measured 11.013 m on the moving-lead case against a 12 m target. Its progress criterion was met and its full frozen evaluator failed. The occluded-obstacle case passed its evaluator checks without meeting the progress criterion. [Executed-occupancy and route archive](../reports/assets/phase07r/executed_occupancy_evaluation.json)
- Phase 07R recorded zero late accepts across 660 enforced publication attempts, with 318 deadline misses. The matched Lightweight median degradation was 2.21% with a 0.22–5.82% interval. The 5% target remains inconclusive.
- The original Phase 07R implementation-side full rerun recorded 1,125 passing Python tests and 16 browser cases. An earlier Python run failed the 40 ms feasibility timing assertion at a measured 68.03 ms P95. The instrumentation and workload can exhibit run-to-run timing variation.

See [known limitations](limitations.md) and [methodology](methodology.md) for the failure analysis and interpretation.
