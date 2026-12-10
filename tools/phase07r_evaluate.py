"""Produce additive Phase 07R route, semantic and diagnostic evidence."""

from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from math import hypot
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.contracts.perception import BoundingBoxXYXY
from src.evaluation.semantic_metrics import LabeledBox, canonical_label, detection_summary, match_boxes, spatial_summary
from src.geometry import GroundPlane, horizon_row_for_column, project_pixel_to_ground
from tools import eval_phase07_intelligence_and_scenarios as previous
from tools.phase07r_promotion import digest, load_validated_selection

ASSETS = ROOT / "reports/assets/phase07r"
HISTORICAL = ROOT / "reports/assets/phase07"
LOGS = ROOT / "experiments/phase07r"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def truth_boxes(objects):
    return [LabeledBox(o.canonical_class, BoundingBoxXYXY(*o.bbox_xyxy),
                       hypot(o.ground_x_ego_m, o.ground_y_ego_m), o.visibility_ratio) for o in objects]


def boxes(result):
    return [LabeledBox(d.canonical_class, d.bbox) for d in result.detections] if result else []


def model_config(name, selections, **flags):
    value = previous.InferenceBackendKind
    return previous.NeuralProfileV7Config(
        profile_id=name, seg_backend=value(selections["segmentation"]), det_backend=value(selections["detection"]),
        depth_backend=value(selections["depth"]), **flags,
    )


def frame_trace(frame, out, gt, profile):
    raw = out.raw_perception_frame
    cooked = out.perception_frame
    def dets(pf):
        return [{"model_class_id": d.source_class_id, "source_label": d.source_class_name, "canonical": d.canonical_class,
                 "confidence": d.confidence, "bbox": d.bbox.as_tuple()} for d in pf.detection.detections] if pf.detection else []
    def segmentation(pf):
        if pf.segmentation is None or pf.segmentation.class_mask is None:
            return None
        mask = pf.segmentation.class_mask
        return {"road_lane_fraction": float(np.mean(mask <= 1)), "near_image_road_lane_fraction": float(np.mean(mask[-80:] <= 1)),
                "my_car_fraction": float(np.mean(mask == 4))}
    context = out.planning_context
    evidence = context.occupancy_evidence
    projection = out.bev_scene_frame.valid_projection_region
    center_col = profile.intrinsics.cx
    horizon = horizon_row_for_column(center_col, profile.intrinsics, profile.extrinsics_cam_from_vehicle, GroundPlane.from_vehicle_plane())
    return {
        "frame": frame.frame_id, "timestamp_sec": frame.timestamp_sec,
        "evaluation_only_gt": [{"id": g.actor_id, "class": g.canonical_class, "box": g.bbox_xyxy,
                                "distance_m": hypot(g.ground_x_ego_m, g.ground_y_ego_m), "visibility": g.visibility_ratio} for g in gt],
        "decoded_before_suppression": dets(raw), "after_suppression": dets(cooked),
        "tracking": [{"id": t.track_id, "class": t.canonical_class, "status": t.observation_status.value, "bbox": t.bbox.as_tuple()}
                     for t in cooked.tracking.active_tracks] if cooked.tracking else [],
        "raw_semantics": segmentation(raw), "processed_semantics": segmentation(cooked),
        "camera_fov": {"width": profile.intrinsics.width, "height": profile.intrinsics.height, "fx": profile.intrinsics.fx,
                       "fy": profile.intrinsics.fy, "center_horizon_row": horizon},
        "projection": {"max_reliable_x_m": projection.max_reliable_x_m,
                       "observed_road": out.bev_scene_frame.observed_road_region.polygon_xy},
        "raster_evidence": {"resolution_m": evidence.resolution_m, "cells": evidence.state_counts,
                            "road_polygons": evidence.observed_semantic_road_polygons_xy} if evidence else None,
        "memory": out.temporal_memory_summary, "robustness": out.robustness_report,
        "localization": out.localization_v7_report,
        "spatial": [{"id": o.object_id, "class": o.canonical_class, "position": [o.x_m, o.y_m],
                     "uncertainty_bounds_m": [o.bound_x_m, o.bound_y_m]} for o in context.obstacles],
        "unresolved_objects": context.unresolved_image_plane_objects,
    }


def localization(frames):
    methods = {
        "baseline_robust_lower": (previous.LocalizationV7Method.BASELINE_ROBUST_LOWER, False),
        "exact_bottom_contact": (previous.LocalizationV7Method.EXACT_BOTTOM_CONTACT, False),
        "rear_face_center_compensated": (previous.LocalizationV7Method.REAR_FACE_CENTER_COMPENSATED, False),
        "rear_face_center_compensated_temporal": (previous.LocalizationV7Method.REAR_FACE_CENTER_COMPENSATED, True),
        "seg_contact_center_compensated": (previous.LocalizationV7Method.SEG_CONTACT_CENTER_COMPENSATED, False),
    }
    visible, matches, resolved = {}, {}, {}
    for method, (name, temporal) in methods.items():
        cfg = previous.LocalizationV7Config(method=name, enable_temporal_smoothing=temporal)
        localizer = previous.SpatialLocalizerV7(cfg)
        smoother = previous.TemporalObjectLocalizerV7(cfg)
        rng = np.random.default_rng(707)
        previous_packet = prior_ego = None
        matched, valid = set(), {}
        for index, (pf, gt, ego, camera) in enumerate(frames):
            packet = pf.frame_packet
            tracks = pf.tracking.active_tracks if pf.tracking and pf.tracking.active_tracks else []
            objects = tracks or (pf.detection.detections if pf.detection else [])
            mask = pf.segmentation.class_mask if pf.segmentation else None
            predictions = [localizer.localize_object(
                obj, camera, packet.original_image_shape[:2], seg_mask=mask,
                frame_id=packet.frame_id, timestamp=packet.source_timestamp,
            ) for obj in objects]
            if temporal:
                motion = None
                if previous_packet is not None and previous_packet.stream_id == packet.stream_id:
                    motion, _, _ = previous._ego_motion_from_states(prior_ego, ego, packet.source_timestamp - previous_packet.source_timestamp,
                                                                   noisy=True, rng=rng)
                predictions = smoother.update(predictions, stream_id=packet.stream_id,
                                              timestamp=packet.source_timestamp, ego_motion=motion)
                previous_packet, prior_ego = packet, ego
            truths = truth_boxes(gt)
            pred_boxes = [LabeledBox(p.canonical_class, p.bbox) for p in predictions]
            for j, observed in enumerate(truths):
                visible[(index, j)] = canonical_label(observed.label), observed.distance_m
            assert not any(p.depth_is_metric for p in predictions)
            for i, j in match_boxes(pred_boxes, truths, class_aware=True, descending_iou=True):
                identity = index, j
                matched.add(identity)
                p, truth = predictions[i], gt[j]
                if p.is_unresolved:
                    continue
                dx, dy = p.position_x_forward_m - truth.ground_x_ego_m, p.position_y_lateral_m - truth.ground_y_ego_m
                has_bounds = p.sigma_x_m is not None and p.sigma_y_m is not None
                valid[identity] = (
                    dx, dy, abs(dx) <= p.sigma_x_m and abs(dy) <= p.sigma_y_m if has_bounds else None,
                    abs(dx) <= p.bound_x_95_m and abs(dy) <= p.bound_y_95_m if has_bounds else None,
                )
        matches[method], resolved[method] = matched, valid
    support = set.intersection(*(set(items) for items in resolved.values()))
    return {"schema_version": "7.1.0-localization-evaluation", "metric_depth": False,
            "matched_support": sorted(support),
            "historical_nearest_xy_error_m": 5.5847, "historical_v7_visible_resolved": [271, 45],
            "methods": {method: spatial_summary(visible, matches[method], items, support) for method, items in resolved.items()}}


def routes(selections):
    history = read(HISTORICAL / "workstream_d_temporal_road_memory.json")
    specs = previous._load_spec_map()
    outcomes, semantic, spatial_frames = {}, {}, []
    attribution = {"schema_version": "7.1.0-neural-failure-attribution", "profiles": {},
                   "previous_evidence": "reports/assets/phase07/neural_failure_attribution.json"}
    for profile, provenance in history["profile_provenance"].items():
        flags = {k: v for k, v in provenance["experimental_toggles"].items() if v is not None}
        bridge = previous.NeuralCameraPerceptionBridgeV7(previous.PerspectiveVirtualCamera(), model_config(profile, selections, **flags))
        profile_raw, profile_processed = [], []
        outcomes[profile], semantic[profile], attribution["profiles"][profile] = [], {}, []
        try:
            for sid, lighting, duration in previous.FROZEN_9_NEURAL_SCENARIOS:
                tag = f"{sid}__neural_{lighting}"
                base = specs[sid]
                spec = replace(base, duration_sec=duration, min_expected_progress_m=min(base.min_expected_progress_m, 12.0))
                frame_rows, raw, processed = [], [], []
                earliest = {}

                def collect(frame, result, gt, ego, camera):
                    truths = truth_boxes(gt)
                    raw.append((boxes(result.raw_perception_frame.detection), truths))
                    processed.append((boxes(result.perception_frame.detection), truths))
                    if profile.startswith("D2"):
                        spatial_frames.append((result.perception_frame, gt, ego, camera))
                    frame_rows.append(frame_trace(frame, result, gt, camera))

                def capture_run(sim, run):
                    result = sim.export_replay_record(evaluation=run.evaluation)
                    replay = {f.step_index: f for f in result.frames}
                    ticks = []
                    for tick in run.ticks:
                        frame = replay.get(tick.step_index)
                        ticks.append({"step": tick.step_index, "sim_time_sec": tick.sim_time_sec,
                                      "occupancy": tick.executed_occupancy, "publication": tick.publication_attempt,
                                      "fallback_control": tick.fallback_control_active,
                                      "controller": frame.control_summary if frame else None})
                        if not earliest and tick.planner_null:
                            earliest.update(ticks[-1])
                    write(LOGS / "routes" / f"{profile}--{tag}.json", {"frames": frame_rows, "ticks": ticks})

                result = previous._eval_one_neural_scenario(
                    spec, tag, lighting, bridge, phase07r_evaluation=True, diagnostic_frame_hook=collect, diagnostic_run_hook=capture_run,
                )
                result.pop("_raw_vs_corr")
                result.pop("_loc_eval")
                profile_raw.extend(raw)
                profile_processed.extend(processed)
                semantic[profile][tag] = {"raw": detection_summary(raw), "processed": detection_summary(processed)}
                outcomes[profile].append(result)
                attribution["profiles"][profile].append({"scenario": tag, "first_unavailable_plan": earliest,
                    "route_metrics": result["route_metrics"], "occupancy": result["executed_occupancy"],
                    "trace": f"experiments/phase07r/routes/{profile}--{tag}.json"})
                print(profile, tag, result["route_metrics"]["outcome"], result["executed_occupancy"]["metrics"]["entered_unknown"], flush=True)
        finally:
            bridge.close()
        semantic[profile]["pooled"] = {"raw": detection_summary(profile_raw), "processed": detection_summary(profile_processed)}
        write(ASSETS / "class_aware_evaluation.json", {"schema_version": "7.1.0-semantic-evaluation", "profiles": semantic})
        write(ASSETS / "neural_failure_attribution.json", attribution)
        write(ASSETS / "executed_occupancy_evaluation.json", {
            "schema_version": "7.1.0-executed-occupancy", "profiles": outcomes,
            "generated_utc": datetime.now(UTC).isoformat(), "gpu_name": torch.cuda.get_device_name(0),
            "execution_policy": "deterministic_sim_time", "evaluator_version": "7.1.0-executed-occupancy",
            "config_sha256": {"simulation": digest(ROOT / "configs/phase05_simulator.yaml"),
                              "planner": digest(ROOT / "configs/phase04_planning.yaml")},
            "model_selection_sha256": digest(ASSETS / "backend_promotion_validation.json"),
            "historical_zero_flags": "reports/assets/phase07/workstream_d_temporal_road_memory.json",
        })
    write(ASSETS / "localization_evaluation.json", localization(spatial_frames))


def ablations(selections):
    specs = previous._load_spec_map()
    manifest = yaml.safe_load(previous.ADVERSE_CFG_PATH.read_text(encoding="utf-8"))
    dev = {row["scenario_id"]: row for row in manifest["scenarios"] if row["split"] == "dev"}
    outcomes = {}
    for ablation, flag in (("full", None), ("no_photometric", "enable_dusk_photometric_norm"),
                           ("no_cross_class_nms", "enable_cross_class_vehicle_nms"),
                           ("no_temporal_confirmation", "enable_temporal_confirmation"), ("no_hood_recovery", "enable_ego_hood_recovery")):
        robustness = previous.PerceptionRobustnessConfig(**({flag: False} if flag else {}))
        bridge = previous.NeuralCameraPerceptionBridgeV7(previous.PerspectiveVirtualCamera(), model_config(
            ablation, selections, enable_robustness_v7=True, enable_localization_v7=True, diagnostic_robustness_config=robustness))
        backend = bridge.pipeline.backends["detection"]
        infer = backend._infer
        logits = {}

        def capture_logits(*args, **kwargs):
            result = infer(*args, **kwargs)
            scores = result[0][0].float().sigmoid()
            confidence, indices = scores.flatten().topk(12)
            logits["top_query_classes"] = [[int(i // scores.shape[1]), int(i % scores.shape[1]), float(s)]
                                          for i, s in zip(indices.tolist(), confidence.tolist(), strict=True)]
            return result

        outcomes[ablation] = {}
        try:
            with patch.object(backend, "_infer", capture_logits):
                for name, entry in dev.items():
                    if "dusk" not in name and "curved" not in name:
                        continue
                    spec = replace(previous._adverse_spec(entry, specs), duration_sec=4.5)
                    raw, processed, frames = [], [], []

                    def collect(frame, out, gt, _ego, camera):
                        truth = truth_boxes(gt)
                        raw.append((boxes(out.raw_perception_frame.detection), truth))
                        processed.append((boxes(out.perception_frame.detection), truth))
                        sample = {**frame_trace(frame, out, gt, camera), **logits}
                        if not frames:
                            intrinsics = camera.intrinsics
                            ground = project_pixel_to_ground(intrinsics.cx, intrinsics.height - 1, camera, min_x_m=0.)
                            sample["nearest_center_ground_ray"] = {
                                "valid": ground.valid, "reason": ground.reason,
                                "longitudinal_m": ground.x_forward_m, "lateral_m": ground.y_lateral_m,
                            }
                        frames.append(sample)

                    result = previous._eval_one_neural_scenario(
                        spec, name, entry["lighting_preset"], bridge, phase07r_evaluation=True,
                        diagnostic_frame_hook=collect,
                    )
                    path = LOGS / "ablations" / f"{ablation}--{name}.json"
                    write(path, frames)
                    outcomes[ablation][name] = {"before_suppression": detection_summary(raw), "after_suppression": detection_summary(processed),
                                                "route": result["route_metrics"], "frame_zero": frames[0], "trace": path.relative_to(ROOT).as_posix()}
                    print(ablation, name, flush=True)
        finally:
            bridge.close()
        write(ASSETS / "detection_ablation.json", {"schema_version": "7.1.0-detection-ablation", "dev_only": True, "variants": outcomes})


def main():
    selections = load_validated_selection()
    task = sys.argv[1]
    if task == "routes":
        routes(selections)
    elif task == "ablations":
        ablations(selections)
    elif task == "scenarios":
        result = previous._run_workstream_i_comprehensive(
            previous._load_spec_map(), *(previous.InferenceBackendKind(selections[role]) for role in ("segmentation", "detection", "depth")),
            phase07r_evaluation=True,
        )
        write(ASSETS / "comprehensive_scenario_reevaluation.json", result)
    elif task == "weather":
        write(ASSETS / "weather_probes_reevaluation.json", previous.run_weather_probes(phase07r_evaluation=True))
    elif task == "soak":
        import tools.profile_phase07_pipeline as performance

        spec = previous._load_spec_map()["p5_nom_06_moving_lead_follow"]
        report = performance._profile_sustained(spec, model_config("phase07r_validated_every_frame", selections), 600,
                                                phase07r_evaluation=True)
        write(ASSETS / "sustained_neural_profile.json", report)
    else:
        raise ValueError(f"Unknown task {task}")


if __name__ == "__main__":
    main()
