"""Build and validate the versioned Phase 07R backend promotion evidence."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "reports/assets/phase07r"
PREREG = ROOT / "configs/phase07_preregistration.yaml"
MODEL_ROLES = ("segmentation", "detection", "depth")
CANDIDATES = ("pytorch_optimized", "onnxruntime_cuda", "tensorrt_fp16")
FROZEN = "pytorch_frozen_baseline"
SUPPORT = {"segmentation": ["comma10k_val", "virtual_camera"],
           "detection": ["kitti_0014", "virtual_camera"], "depth": ["kitti_0014", "virtual_camera"]}
HEX = re.compile(r"[0-9a-f]{64}")
PINNED_INVENTORY_SHA256 = "f6ed6ccd52de6acb2fc75954dbd4ab37fa043636b5afa118c0f12c01b1dce181"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(path):
    from hashlib import file_digest

    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def model_environment():
    import torch
    from src.inference_backends.exporters import DEFAULT_EXPORT_DIR, MODEL_IDS, CHECKPOINTS, artifact_path, checkpoint_weights

    runtime = {
        "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "compute_capability": list(torch.cuda.get_device_capability(0)),
        "cudnn": torch.backends.cudnn.version(), "onnxruntime_gpu": version("onnxruntime-gpu"),
        "tensorrt_bindings": version("tensorrt-cu12-bindings"),
        "backend_code_sha256": digest(ROOT / "src/inference_backends/backends.py"),
        "lock_sha256": digest(ROOT / "uv.lock"),
        "ort_provider": "CUDAExecutionProvider", "ort_cpu_fallback": False, "trt_provider": "TensorRT",
    }
    models = {role: {
        "model_id": MODEL_IDS[role], "source_sha256": digest(checkpoint_weights(role, CHECKPOINTS[role])),
        "artifacts": {kind: digest(artifact_path(DEFAULT_EXPORT_DIR, role, kind)) for kind in ("onnx", "tensorrt_fp16")},
    } for role in MODEL_ROLES}
    return runtime, models


def _check_frames(frames, prereg, pinned):
    _require(frames == pinned, "frame IDs or fingerprints differ from the pinned inventory")
    _require(len(frames) == 726 and len({(r["dataset"], r["frame"]) for r in frames}) == 726, "incomplete frame IDs")
    expected = Counter({"comma10k_val": 60, "kitti_0014": 60, "virtual_camera": 606})
    _require(Counter(r["dataset"] for r in frames) == expected, "wrong dataset support")
    _require(all(HEX.fullmatch(row["rgb_sha256"]) for row in frames), "invalid fingerprint")
    scenario = prereg["pinned_parity_inputs"]["virtual_camera_parity_suite"]
    labels = {f"{sid}__daylight" for sid in scenario["scenarios"]}
    labels.update(f"{r['scenario_id']}__{r['lighting']}" for r in scenario["lighting_overrides"])
    virtual = [r for r in frames if r["dataset"] == "virtual_camera"]
    _require(Counter(r["run"] for r in virtual) == Counter({label: 101 for label in labels}), "missing virtual-camera run")
    for label in labels:
        _require([round(r["timestamp_sec"] * 10) for r in virtual if r["run"] == label] == list(range(101)), "wrong virtual clock support")
    _require([r["frame"] for r in frames if r["dataset"] == "kitti_0014"] == list(range(60)), "wrong KITTI IDs")


def _gate_checks(role, row, limits):
    checks = {
        "segmentation": {
            "max_miou_drop": lambda: max(row["miou_drop_comma10k"], row["miou_drop_virtual_camera"]),
            "max_road_iou_drop": lambda: row["road_iou_drop_max"], "max_lane_iou_drop": lambda: row["lane_iou_drop_max"],
            "max_rare_class_iou_drop": lambda: row["rare_class_iou_drop_max"],
            "min_pixel_agreement": lambda: min(row["pixel_agreement_comma10k"], row["pixel_agreement_virtual_camera"]),
            "max_my_car_fp_area_increase_pp": lambda: row["my_car_fp_area_increase_pp"],
        },
        "detection": {
            "max_precision_drop": lambda: row["precision_drop_max"], "max_recall_drop": lambda: row["recall_drop_max"],
            "min_matched_box_mean_iou": lambda: row["matched_box_mean_iou_vs_baseline"],
            "max_mean_confidence_shift": lambda: row["mean_confidence_shift_vs_baseline"],
            "max_empty_scene_fp_increase": lambda: row["empty_scene_fp_increase"],
        },
        "depth": {
            "min_spearman_rank_corr": lambda: row["spearman_rank_corr_mean"],
            "min_pairwise_ordering_agreement": lambda: row["pairwise_ordering_agreement"],
            "max_temporal_stability_degradation_pct": lambda: row["temporal_stability_degradation_pct"],
        },
    }[role]
    checks["max_non_finite_outputs"] = lambda: row["non_finite_count"]
    _require(set(checks) == set(limits), "gate key mismatch")
    values = {key: get() for key, get in checks.items()}
    for key, value in values.items():
        _require(type(value) in (float, int) and abs(value) <= 1.e6, f"invalid metric {key}")
        if key.startswith("min_"):
            _require(-1 <= value <= 1 if key == "min_spearman_rank_corr" else 0 <= value <= 1, f"invalid score {key}")
        if key in ("max_non_finite_outputs", "max_empty_scene_fp_increase"):
            _require(type(value) is int and (key != "max_non_finite_outputs" or value >= 0), f"invalid count {key}")
    return {key: val >= limits[key] if key.startswith("min_") else val <= limits[key] for key, val in values.items()}


def _check_detector_counts(row):
    for dataset in ("kitti_0014", "virtual_camera"):
        value = row[dataset]
        tp, fp, fn, empty = (value[k] for k in ("tp", "fp", "fn", "empty_scene_fp"))
        _require(all(type(n) is int and n >= 0 for n in (tp, fp, fn, empty)) and empty <= fp, "invalid detector counts")
        precision = tp / (tp + fp) if tp + fp else 1.
        recall = tp / (tp + fn) if tp + fn else 1.
        _require(abs(value["precision"] - precision) <= 1e-6 and abs(value["recall"] - recall) <= 1e-6,
                 "detector counts disagree with rates")


def _check_detector_comparison(row, base):
    _check_detector_counts(row)
    datasets = ("kitti_0014", "virtual_camera")
    _require(sum(row[k]["empty_scene_fp"] - base[k]["empty_scene_fp"] for k in datasets) == row["empty_scene_fp_increase"],
             "incorrect empty-scene delta")
    for dataset in datasets:
        _require(row[dataset]["tp"] + row[dataset]["fn"] == base[dataset]["tp"] + base[dataset]["fn"],
                 "candidate and baseline annotation counts differ")
    for metric in ("precision", "recall"):
        expected = max(base[k][metric] - row[k][metric] for k in datasets)
        _require(abs(expected - row[f"{metric}_drop_max"]) <= 1e-6, f"inconsistent {metric} drop")


def validate(document, pinned, prereg, prereg_digest, runtime, models):
    """Gate on the complete on-disk protocol, identity, scope and recomputed thresholds."""
    checksum = document["manifest_sha256"]
    unsigned = {key: value for key, value in document.items() if key != "manifest_sha256"}
    _require(sha256(canonical(unsigned)).hexdigest() == checksum, "manifest integrity mismatch")
    _require(document["schema_version"] == "7.1.0-backend-promotion" and document["gate_logic"] == "phase07-parity-v1", "unsupported protocol")
    _require(document["preregistration_sha256"] == prereg_digest, "preregistration mismatch")
    _require(document["runtime"] == runtime and document["models"] == models, "incompatible runtime or artifacts")
    _require(runtime["ort_provider"] == "CUDAExecutionProvider" and runtime["ort_cpu_fallback"] is False
             and runtime["trt_provider"] == "TensorRT", "unsupported provider")
    _require(document["virtual_seed"] == prereg["pinned_parity_inputs"]["virtual_camera_parity_suite"]["seed"], "seed mismatch")
    _require(document["role_support"] == SUPPORT, "wrong model-role dataset")
    _check_frames(document["frames"], prereg, pinned)
    promoted = {}
    for role in MODEL_ROLES:
        limits = {k: v for k, v in prereg["model_export_parity_gates"][models[role]["model_id"]].items() if k != "eval_inputs"}
        metric_rows = document["metrics"][role]
        _require(set(metric_rows) == {*CANDIDATES, "frozen_phase01_02_baseline"}, "missing backend metrics")
        base = metric_rows["frozen_phase01_02_baseline"]
        if role == "detection":
            _check_detector_counts(base)
        baseline_nonfinite = base.get("non_finite_count", 0) + sum(
            base.get(key, {}).get("non_finite_count", 0) for key in ("kitti_0014", "virtual_camera")
        )
        passing = []
        for backend in CANDIDATES:
            row = metric_rows[backend]
            if role == "detection":
                _check_detector_comparison(row, base)
            gates = _gate_checks(role, row, {k: v for k, v in limits.items() if k != "metric_interpretation"})
            if role == "depth":
                _require(row["metric_interpretation"] == limits["metric_interpretation"], "depth provenance mismatch")
            _require(gates == row["gate_checks"] and all(type(v) is bool for v in row["gate_checks"].values())
                     and row["all_gates_passed"] is all(gates.values()), "inconsistent gate flag")
            latency = document["warm_mean_ms"][role][backend]
            _require(type(latency) in (int, float) and 0 < latency < 1.e6, "invalid latency")
            if not baseline_nonfinite and all(gates.values()):
                passing.append((latency, backend))
        promoted[role] = min(passing)[1] if passing else FROZEN
    _require(document["selections"] == promoted, "published selections do not match measurements")
    return promoted


def load_validated_selection():
    path = OUTPUT / "backend_promotion_validation.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    pinned_path = OUTPUT / "preregistered_parity_inputs.json"
    _require(digest(pinned_path) == PINNED_INVENTORY_SHA256, "pinned input inventory digest mismatch")
    pinned = json.loads(pinned_path.read_text(encoding="utf-8"))
    return validate(manifest, pinned, yaml.safe_load(PREREG.read_text(encoding="utf-8")), digest(PREREG), *model_environment())


def main():
    from tools import eval_phase07_backends_and_export as runner

    destination = ROOT / "experiments/phase07r/parity"
    pinned_path = OUTPUT / "preregistered_parity_inputs.json"
    pinned = json.loads(pinned_path.read_text(encoding="utf-8"))
    frames = []

    def fingerprint(loader, dataset):
        def wrapped(*args, **kwargs):
            samples = loader(*args, **kwargs)
            for item in samples:
                frames.append({"dataset": dataset, "frame": item.get("filename", item.get("frame_id")),
                               "run": item.get("tag"), "timestamp_sec": item.get("timestamp"),
                               "rgb_sha256": sha256(item["rgb"].tobytes()).hexdigest()})
            return samples
        return wrapped

    with patch.object(runner, "ASSETS_DIR", destination), patch.object(sys, "argv", [sys.argv[0], "--skip-export"]), (
        patch.object(runner, "_load_comma10k_val_subset", fingerprint(runner._load_comma10k_val_subset, "comma10k_val"))
    ), patch.object(runner, "_load_kitti_dev_0014", fingerprint(runner._load_kitti_dev_0014, "kitti_0014")), (
        patch.object(runner, "_load_virtual_camera_parity_suite", fingerprint(runner._load_virtual_camera_parity_suite, "virtual_camera"))
    ):
        runner.main()
    runtime, models = model_environment()
    parity = json.loads((destination / "workstream_b_parity_results.json").read_text(encoding="utf-8"))
    bench = json.loads((destination / "workstream_b_model_benchmarks.json").read_text(encoding="utf-8"))["benchmarks"]
    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    payload = {
        "schema_version": "7.1.0-backend-promotion", "gate_logic": "phase07-parity-v1",
        "preregistration_sha256": digest(PREREG), "runtime": runtime, "models": models,
        "virtual_seed": prereg["pinned_parity_inputs"]["virtual_camera_parity_suite"]["seed"],
        "role_support": SUPPORT, "frames": frames, "metrics": {role: parity[role] for role in MODEL_ROLES},
        "warm_mean_ms": {role: {r["backend"]: r["warm_latency_ms"]["mean"] for r in bench[role] if r["backend"] in CANDIDATES} for role in MODEL_ROLES},
        "selections": {role: parity["promotion_decisions"][role]["promoted_backend"] for role in MODEL_ROLES},
    }
    payload["manifest_sha256"] = sha256(canonical(payload)).hexdigest()
    validate(payload, pinned, prereg, digest(PREREG), runtime, models)
    (OUTPUT / "backend_promotion_validation.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload["selections"]))


if __name__ == "__main__":
    main()
