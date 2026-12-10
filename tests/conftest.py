"""Mark historical checks whose required data are acquired separately."""

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt"
SAMPLES = "data/samples/comma10k/manifest.json"
DETECTOR = "checkpoints/phase02/rtdetr-v2-r18vd/preprocessor_config.json"
KITTI = "configs/phase03_cameras.yaml"
REQUIRED_ASSET = {
    "test_neural_weights_are_lazy_shared_and_real_layers_are_available": CHECKPOINT,
    "test_phase03_adapter_real_replay_audit_and_strict_zero_trajectory_containment": "reports/assets/phase03/sample_bev_scene_frame_kitti0002.json",
    "test_generic_kitti_bev_ingress_is_passive_even_with_ego_and_route": "reports/assets/phase03/sample_bev_scene_frame_kitti0002.json",
    "test_external_bev_cannot_be_wrapped_or_adapted_as_synthetic_input": "reports/assets/phase03/sample_bev_scene_frame_kitti0002.json",
    "test_real_sample_pair_loads_and_overlays": SAMPLES,
    "test_seeded_dataloader_on_bundled_pairs": SAMPLES,
    "test_kitti_my_car_hallucinations_are_audited_and_never_excluded": KITTI,
    "test_detection_rgb_override_does_not_change_other_model_inputs": DETECTOR,
    "test_gpu_backend_fails_loudly_or_records_cpu_fallback": CHECKPOINT,
    "test_host_preprocessing_and_results_match_frozen_adapters": CHECKPOINT,
    "test_shared_gpu_rgb_shapes_normalization_and_fp32_retry": DETECTOR,
    "test_depth_stride_preserves_source_timestamp_and_stale_status": DETECTOR,
    "test_async_drop_oldest_and_exact_observation_age": DETECTOR,
    "test_phase03_offline_verify_and_frozen_checkpoint": CHECKPOINT,
    "test_end_to_end_fusion_and_rendering_all_three_modes": KITTI,
    "test_failure_injection_suite_all_phase03_scenarios": KITTI,
    "test_orchestrator_oom_isolation_and_corrupted_video_guard": KITTI,
    "test_reconciliation_ledger_findings_a_through_f": "reports/assets/phase04/reconciliation_ledger.json",
    "test_finding_e_neutralized_my_car_never_becomes_free_space_and_overlay_distinguishes": KITTI,
    "test_reconciliation_enforces_mandatory_checks_and_explicit_object_range_arg": "reports/assets/phase04/reconciliation_ledger.json",
    "test_demo_phase03_dynamic_object_reliable_range_helper_matches_ledger": "reports/assets/phase04/reconciliation_ledger.json",
    "test_f01_frozen_baseline_hashes_intact": CHECKPOINT,
    "test_f03_negative_drift_never_automatically_proven_stable": "reports/assets/phase05/sustained_neural_sim_10min.json",
    "test_f07_known_limitations_ledger_present_and_complete": "reports/assets/phase06/known_limitations_ledger.json",
    "test_strict_promotion_recovers_historical_choices": "reports/assets/phase07r/preregistered_parity_inputs.json",
    "test_strict_promotion_rejects_mutations": "reports/assets/phase07r/preregistered_parity_inputs.json",
}


def pytest_collection_modifyitems(items):
    camera_registry = (ROOT / KITTI).read_text(encoding="utf-8")
    for item in items:
        name = getattr(item, "originalname", item.name)
        asset = REQUIRED_ASSET.get(name)
        if "kitti_tracking_" in item.name:
            asset = KITTI
        if item.path.name == "test_training_and_inference.py" and "sample_splits" in item.fixturenames:
            asset = SAMPLES
        if asset == KITTI:
            if "kitti_tracking_" not in camera_registry:
                item.add_marker(pytest.mark.skip(reason="requires separately acquired KITTI camera profiles"))
        elif asset and not (ROOT / asset).is_file():
            item.add_marker(pytest.mark.skip(reason=f"requires local asset: {asset}"))
