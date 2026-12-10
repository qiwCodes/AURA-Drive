# Research methodology

- Group comma10k splits by driving route/dongle ID, normalize palette and RGBA masks to RGB, and track per-class IoU, macro mIoU and pixel counts. Preserve the declared split and seed when comparing models.
- Record device, precision, input size, software versions, warmup, measured frames and timing boundaries. Keep model-call FPS, video end-to-end FPS, all-models-fresh neural closed-loop FPS and browser rendering FPS in separate measurement series.
- Evaluate semantic detection under one-to-one assignment at IoU ≥ 0.30. Keep box-only and class-aware matches separate. Include unmatched predictions in empty scenes and report TP, FP and FN with the visible annotation count.
- Report localization error on common matched support with its coverage, range distribution and matching protocol. Report the Phase 07 progress criterion and full frozen evaluator outcome separately.
- Use matched seeds and scenario inputs for ablations. The adverse split holds out conditions and reuses four base scenarios across development and holdout. Route-family generalization remains unevaluated under a disjoint protocol.
- Preserve implementation-side failures and timing variation. Independent R-708 and R-709 verification has separate status from engineering execution.

See the [Phase 07 preregistration](../configs/phase07_preregistration.yaml), [Phase 07R protocol](../configs/phase07r_evaluation.yaml) and [semantic scorer](../src/evaluation/semantic_metrics.py).
