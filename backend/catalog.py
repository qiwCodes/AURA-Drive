"""Frozen model and reconciliation metadata for the Research Studio."""

import json
from pathlib import Path

import yaml

from src.evaluation.detection_metrics import DETECTION_METRIC_DEFINITIONS
from src.evaluation.known_limitations import build_known_limitations_ledger

from .config import PHASE06_ASSETS, PROJECT_ROOT, sha256_file
from .contracts import ModelRegistryResponse
from .presentation import DEPTH_WARNING

RECONCILIATION = PHASE06_ASSETS / "phase05_reconciliation_ledger.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def known_limitations(reconciliation: dict, hashes: dict) -> list[dict]:
    try:
        return read_json(PHASE06_ASSETS / "known_limitations_ledger.json")["limitations"]
    except (OSError, ValueError, KeyError):
        evidence = {
            key: {"status": "unavailable", "reason": "The archived limitations ledger is unavailable."}
            for key in ("near_field_blind_zone", "my_car_hood_hallucination", "synthetic_domain_mismatch",
                        "conservative_unknown_space", "glare_and_curved_road_fps", "dusk_recall_degradation",
                        "monocular_bev_position_error", "neural_rtf_limitations")
        }
        return build_known_limitations_ledger(
            reproduced_evidence=evidence, frozen_hashes={path: info["actual"] for path, info in hashes.items() if info["match"]},
            git_commit=reconciliation.get("f01_provenance", {}).get("final_r516_phase05_commit", "unavailable"),
            weights_or_safety_caps_modified=False, live_neural_reproduction_executed=False,
        )["limitations"]


def model_catalog(hashes: dict, reconciliation: dict, limitations: list[dict]) -> ModelRegistryResponse:
    config = yaml.safe_load((PROJECT_ROOT / "configs/phase02_models.yaml").read_text(encoding="utf8"))
    seg = config["phase01_baseline"]
    seg_status = hashes[seg["checkpoint_path"]]
    models = [{"model_id": seg["id"], "name": "MobileNetV3-Large U-Net", "phase": "phase01",
               "role": "semantic_segmentation", "checkpoint_or_source": seg["checkpoint_path"],
               "sha256": seg_status["expected"], "verified": seg_status["match"],
               "status": _checkpoint_status(seg_status["actual"], seg_status["expected"])}]
    for entry, name, role, warning in (
        (config["detectors"]["rt_detr_v2_r18"], "RT-DETRv2 R18", "object_detection", None),
        (config["depth_models"]["depth_anything_v2_small"], "Depth Anything V2 Small", "relative_depth", DEPTH_WARNING),
    ):
        weight = next(f for f in entry["files"] if f["path"] == "model.safetensors")
        relative = f"{entry['local_dir']}/{weight['path']}"
        expected = weight["expected_sha256"]
        try:
            actual = sha256_file(PROJECT_ROOT / relative)
        except OSError:
            actual = None
        models.append({"model_id": entry["id"], "name": name, "phase": "phase02", "role": role,
                       "checkpoint_or_source": relative, "sha256": expected, "verified": actual == expected,
                       "status": _checkpoint_status(actual, expected), "non_metric_warning": warning})
    models.append({"model_id": "bytetrack", "name": "Clean-room ByteTrack", "phase": "phase02", "role": "tracking",
                   "checkpoint_or_source": "src/tracking/bytetrack.py", "sha256": None, "verified": False,
                   "status": "local_source"})
    return ModelRegistryResponse(
        models=models, known_limitations=limitations, reconciliation_summary=reconciliation,
        detection_metric_definitions=DETECTION_METRIC_DEFINITIONS,
        frozen_configs=[{"name": Path(path).stem, "path": path, "sha256": status["expected"], "verified": status["match"]}
                        for path, status in hashes.items() if path.startswith("configs/")],
    )


def _checkpoint_status(actual: str | None, expected: str) -> str:
    if actual is None:
        return "missing"
    return "verified" if actual == expected else "digest_mismatch"
