"""Machine-readable known-limitations ledger for AURA Drive (F-07).

Preserves honest scientific disclosure across all 8 mandatory neural perception limitations
without altering frozen model weights, safety caps, uncertainty bounds, or historical results.
Consumed by both Report 44 and the Phase 06 Research Studio Backend / Failure Inspector.
"""

from __future__ import annotations

from typing import Any, Mapping

KNOWN_LIMITATIONS_SCHEMA_VERSION = "6.0.0-known-limitations"

REQUIRED_NEURAL_LIMITATION_IDS: tuple[str, ...] = (
    "NL-01_near_field_blind_zone",
    "NL-02_my_car_hood_hallucination",
    "NL-03_synthetic_to_training_domain_mismatch",
    "NL-04_conservative_unknown_space_handling",
    "NL-05_glare_and_curved_road_false_positives",
    "NL-06_dusk_detection_recall_degradation",
    "NL-07_monocular_bev_position_error",
    "NL-08_neural_real_time_factor_limitations",
)


def build_known_limitations_ledger(
    *,
    reproduced_evidence: Mapping[str, Any],
    frozen_hashes: Mapping[str, str],
    git_commit: str,
    weights_or_safety_caps_modified: bool,
    live_neural_reproduction_executed: bool,
) -> dict[str, Any]:
    """Assemble the machine-readable known-limitations ledger backed by measured evidence."""
    items = [
        {
            "id": "NL-01_near_field_blind_zone",
            "title": "Single-Front-Camera Near-Field Ground Blind Zone",
            "category": "geometry_and_observability",
            "severity": "high",
            "affected_modes": ["sim_neural_camera"],
            "affected_components": ["PerspectiveVirtualCamera", "SpatialSceneFuser", "OccupancyBuilder"],
            "frozen_policy": "Do NOT fabricate ground-truth near-field road occupancy or alter camera geometry to hide blind zone.",
            "evidence": reproduced_evidence["near_field_blind_zone"],
            "representative_scenarios": ["p5_nom_01_straight_follow", "p5_nom_06_moving_lead_follow"],
            "reference_artifacts": [
                "docs/limitations.md",
                "docs/limitations.md",
            ],
            "future_phase_mitigation": "Phase 07 temporal ego-motion road-history accumulation (non-GT memory of previously observed drivable surface).",
        },
        {
            "id": "NL-02_my_car_hood_hallucination",
            "title": "comma10k Lower-Frame my_car Hood Hallucination on Clear Virtual Camera",
            "category": "segmentation_domain_shift",
            "severity": "high",
            "affected_modes": ["sim_neural_camera"],
            "affected_components": ["MobileNetV3-Large U-Net (frozen Phase 01 best.pt)", "EgoMaskSuppressor"],
            "frozen_policy": "Keep frozen Phase 01 checkpoint (b3f3aa45...) untouched; do not retrain in Phase 06.",
            "evidence": reproduced_evidence["my_car_hood_hallucination"],
            "representative_scenarios": ["p5_nom_01_straight_follow", "p5_nom_06_moving_lead_follow"],
            "reference_artifacts": [
                "docs/limitations.md",
                "docs/limitations.md",
            ],
            "future_phase_mitigation": "Phase 07 domain-robust segmentation fine-tuning / simulator-aware hood masking research.",
        },
        {
            "id": "NL-03_synthetic_to_training_domain_mismatch",
            "title": "Synthetic-to-Real Training Domain Mismatch",
            "category": "sim_to_real_gap",
            "severity": "high",
            "affected_modes": ["sim_neural_camera"],
            "affected_components": ["MobileNetV3-Large U-Net", "RT-DETRv2-R18", "Depth Anything V2 Small"],
            "frozen_policy": "Preserve zero-shot evaluation of frozen real-world weights without synthetic retraining or GT fallback.",
            "evidence": reproduced_evidence["synthetic_domain_mismatch"],
            "representative_scenarios": [
                "p5_nom_01_straight_follow",
                "p5_nom_02_curved_follow",
                "p5_chal_03_crossing_pedestrian",
            ],
            "reference_artifacts": [
                "docs/limitations.md",
                "docs/limitations.md",
            ],
            "future_phase_mitigation": "Phase 07 adverse-condition & domain-generalization evaluation with explicit calibration checks.",
        },
        {
            "id": "NL-04_conservative_unknown_space_handling",
            "title": "Conservative Unknown-Space Handling & 5.0 m/s Semantic Road Safety Cap",
            "category": "planning_safety_conservatism",
            "severity": "medium",
            "affected_modes": ["sim_neural_camera", "sim_perception_synthetic"],
            "affected_components": ["Phase03SceneAdapter", "OccupancyBuilder", "PlanningEngine"],
            "frozen_policy": "Preserve OBSERVED_SEMANTIC_ROAD != KNOWN_FREE_SIMULATION, <= 5.0 m/s semantic-road cap, and frozen Phase 04 config (d83eefd0...).",
            "evidence": reproduced_evidence["conservative_unknown_space"],
            "representative_scenarios": [
                "p5_nom_01_straight_follow",
                "p5_nom_06_moving_lead_follow",
                "p5_chal_05_occluded_obstacle",
            ],
            "reference_artifacts": [
                "docs/limitations.md",
                "docs/limitations.md",
            ],
            "future_phase_mitigation": "Phase 07 temporal road-surface persistence with bounded decay and explicit confidence aging.",
        },
        {
            "id": "NL-05_glare_and_curved_road_false_positives",
            "title": "Glare and Curved-Road Empty-Scene False Positives",
            "category": "object_detection_false_positives",
            "severity": "high",
            "affected_modes": ["sim_neural_camera"],
            "affected_components": ["RT-DETRv2-R18 (frozen Phase 02)", "ByteTrackTracker"],
            "frozen_policy": "Preserve detector thresholds and report FP detection counts separately from frames containing FPs.",
            "evidence": reproduced_evidence["glare_and_curved_road_fps"],
            "representative_scenarios": [
                "p5_nom_01_straight_follow__neural_glare",
                "p5_nom_02_curved_follow__neural_daylight",
            ],
            "reference_artifacts": [
                "docs/limitations.md",
                "docs/limitations.md",
            ],
            "future_phase_mitigation": "Phase 07 glare/curve detector robustness study and multi-frame confirmation filtering.",
        },
        {
            "id": "NL-06_dusk_detection_recall_degradation",
            "title": "Dusk Lighting Object Detection Recall Degradation",
            "category": "adverse_lighting_recall",
            "severity": "high",
            "affected_modes": ["sim_neural_camera"],
            "affected_components": ["RT-DETRv2-R18 (frozen Phase 02)"],
            "frozen_policy": "Never brighten dusk synthetic scenes or lower safety thresholds to mask low-light recall drops.",
            "evidence": reproduced_evidence["dusk_recall_degradation"],
            "representative_scenarios": ["p5_nom_05_stationary_lead_stop__neural_dusk"],
            "reference_artifacts": [
                "docs/limitations.md",
                "docs/limitations.md",
            ],
            "future_phase_mitigation": "Phase 07 comprehensive low-light / adverse-weather perception stress suite.",
        },
        {
            "id": "NL-07_monocular_bev_position_error",
            "title": "Monocular Ground-Contact IPM BEV Range Bias",
            "category": "spatial_localization_error",
            "severity": "medium",
            "affected_modes": ["sim_neural_camera"],
            "affected_components": ["GroundContactLocalizer", "SpatialSceneFuser"],
            "frozen_policy": "Keep relative depth explicitly non-metric and retain Jacobian/pixel-sensitivity uncertainty bounds.",
            "evidence": reproduced_evidence["monocular_bev_position_error"],
            "representative_scenarios": [
                "p5_nom_06_moving_lead_follow__neural_daylight",
                "p5_nom_05_stationary_lead_stop__neural_daylight",
                "p5_nom_05_stationary_lead_stop__neural_dusk",
                "p5_chal_05_occluded_obstacle__neural_daylight",
            ],
            "reference_artifacts": [
                "docs/limitations.md",
                "docs/limitations.md",
            ],
            "future_phase_mitigation": "Phase 07 calibrated scale-aware depth fusion and sub-pixel ground-contact keypoint estimation.",
        },
        {
            "id": "NL-08_neural_real_time_factor_limitations",
            "title": "Neural Closed-Loop Real-Time-Factor (< 1.0x RTF) on RTX 2060 6 GB",
            "category": "runtime_performance",
            "severity": "medium",
            "affected_modes": ["sim_neural_camera"],
            "affected_components": ["PerceptionOrchestrator", "PerspectiveVirtualCamera", "NeuralCameraPerceptionBridge"],
            "frozen_policy": "Do not start Phase 07 ONNX/TensorRT export or quantization in Phase 06; report measured RTF honestly.",
            "evidence": reproduced_evidence["neural_rtf_limitations"],
            "representative_scenarios": [
                "p5_nom_01_straight_follow",
                "p5_nom_02_curved_follow",
                "p5_nom_06_moving_lead_follow",
                "p5_nom_05_stationary_lead_stop",
            ],
            "reference_artifacts": [
                "docs/limitations.md",
                "docs/limitations.md",
            ],
            "future_phase_mitigation": "Phase 07 ONNX Runtime / FP16 optimization, batching, and scheduled-stride latency engineering.",
        },
    ]

    ids = [item["id"] for item in items]
    assert tuple(ids) == REQUIRED_NEURAL_LIMITATION_IDS
    return {
        "schema_version": KNOWN_LIMITATIONS_SCHEMA_VERSION,
        "provenance": "SIMULATION_ONLY_EXPERIMENTAL_RESEARCH",
        "baseline_git_commit": git_commit,
        "frozen_asset_hashes": dict(frozen_hashes),
        "weights_or_safety_caps_modified": bool(weights_or_safety_caps_modified),
        "live_neural_reproduction_executed": bool(live_neural_reproduction_executed),
        "limitation_count": len(items),
        "limitations": items,
    }
