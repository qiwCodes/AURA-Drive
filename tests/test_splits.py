"""Tests for deterministic, leakage-resistant comma10k manifests."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from src.perception.comma10k import ROAD_CLASS_NAMES
from src.perception.splits import (
    create_leakage_resistant_splits,
    save_split_manifests,
    verify_split_manifest,
)


def _record(number: int, dongle: str | None = None, day: int = 1, **overrides) -> dict:
    filename = f"{number:04d}_{dongle or f'unit{number}'}_2018-07-{day:02d}--12-00-00_0_{number}.png"
    return {
        "filename": filename,
        "image_relpath": f"imgs/{filename}",
        "mask_relpath": f"masks/{filename}",
        **overrides,
    }


def test_dongle_mode_keeps_transitive_relations_together() -> None:
    records = [_record(i) for i in range(20)]
    records[0] = _record(0, dongle="shared")
    records[1] = _record(1, dongle="shared", day=2, image_sha256="ABCD")
    records[2]["image_sha256"] = "abcd"
    # Also enforce a known route ID when its dongle metadata differs.
    records[3]["route_id"] = records[4]["route_id"] = "shared-route"
    records[5] = _record(5, filename="legacy.png", image_sha256="abcd")
    records[6]["is_valid"] = False
    bridge = records[6]["filename"]
    clusters = [[records[2]["filename"], bridge], [bridge, records[3]["filename"]]]

    result = create_leakage_resistant_splits(records, near_dup_clusters=clusters)
    membership = {row["filename"]: name for name, rows in result["splits"].items() for row in rows}
    assert len({membership[row["filename"]] for row in records[:6]}) == 1
    assert bridge not in membership
    audit = result["leakage_audit"]
    assert audit["excluded_invalid_count"] == 1
    assert audit["unparsed_count"] == 1
    assert sum(audit[f"{split}_count"] for split in result["splits"]) == 19
    assert verify_split_manifest(result)["valid"]
    for key in ("filename", "dongle", "route", "exact_hash", "near_dup_cluster"):
        assert audit[f"{key}_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}


def test_route_mode_reports_shared_dongles() -> None:
    records = [_record(i, dongle="shared", day=i + 1) for i in range(10)]
    result = create_leakage_resistant_splits(records, group_mode="route")
    assert result["leakage_audit"]["achieved_ratios"] == {"train": 0.8, "val": 0.1, "test": 0.1}
    report = verify_split_manifest(result, require_dongle_disjoint=False)
    assert report["route_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert report["dongle_overlap"] == {"train_val": 1, "train_test": 1, "val_test": 1}
    with pytest.raises(ValueError, match="dongle_overlap"):
        verify_split_manifest(result)


def test_coverage_with_complementary_rare_class_groups() -> None:
    class_patterns = [(0, 1, 2, 3, 4), (2, 4), (0, 1, 2), (3,), (4,), (0, 1, 3, 4)]
    records = [
        _record(i, class_pixel_counts={ROAD_CLASS_NAMES[j]: 11 * (j + 1) for j in pattern})
        for i, pattern in enumerate(class_patterns)
    ]
    audit = create_leakage_resistant_splits(records)["leakage_audit"]
    for split in ("train", "val", "test"):
        counts = audit["per_split_class_pixel_counts"][split]
        assert set(counts) == set(ROAD_CLASS_NAMES)
        assert all(count > 0 for count in counts.values())
        assert audit["per_split_class_ratios"][split] == pytest.approx(
            {name: count / sum(counts.values()) for name, count in counts.items()}
        )


def test_seeded_split_is_stable_under_record_and_cluster_shuffles() -> None:
    records = [_record(i, class_pixel_counts=dict.fromkeys(ROAD_CLASS_NAMES, 7)) for i in range(30)]
    clusters = [[records[0]["filename"], records[1]["filename"]], [records[2]["filename"], records[3]["filename"]]]
    result = create_leakage_resistant_splits(records, seed=1984, near_dup_clusters=clusters)
    assert result["leakage_audit"]["achieved_ratios"] == {"train": 0.8, "val": 0.1, "test": 0.1}
    random.Random(74).shuffle(records)
    assert result == create_leakage_resistant_splits(
        records, seed=1984, near_dup_clusters=[cluster[::-1] for cluster in reversed(clusters)]
    )


@pytest.mark.parametrize(("kind", "field"), [
    ("filename", "filename"), ("route", "route_id"), ("dongle", "dongle_id"),
    ("exact_hash", "image_sha256"), ("near_dup_cluster", None),
])
def test_verifier_recomputes_overlap_from_manifest(kind: str, field: str | None) -> None:
    records = [_record(i, image_sha256=f"digest{i}") for i in range(10)]
    result = create_leakage_resistant_splits(records)
    train = result["splits"]["train"][0]
    val = result["splits"]["val"][0]
    if field is None:
        result["leakage_audit"]["near_duplicate_clusters"] = [
            [train["filename"], "filtered.png"], ["filtered.png", val["filename"]],
        ]
    else:
        val[field] = train[field]
    assert result["leakage_audit"][f"{kind}_overlap"]["train_val"] == 0
    with pytest.raises(ValueError, match=rf"{kind}_overlap\.train_val=1"):
        verify_split_manifest(result)


def test_empty_input_zero_holdouts_and_invalid_ratios() -> None:
    empty = create_leakage_resistant_splits([])
    assert empty["leakage_audit"]["achieved_ratios"] == {"train": 0, "val": 0, "test": 0}
    assert verify_split_manifest(empty)["valid"]
    result = create_leakage_resistant_splits([_record(0)], train_ratio=1, val_ratio=0, test_ratio=0)
    assert len(result["splits"]["train"]) == 1
    assert result["splits"]["val"] == result["splits"]["test"] == []
    with pytest.raises(ValueError, match="ratios"):
        create_leakage_resistant_splits([], train_ratio=0.5)


def test_manifest_cli_and_staged_saves(tmp_path: Path) -> None:
    records = [_record(i) for i in range(12)]
    clusters = [[records[0]["filename"], records[1]["filename"]]]
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"records": records, "near_duplicate_clusters": clusters}), encoding="utf-8")
    output = tmp_path / "splits"
    subprocess.run(
        [sys.executable, "-m", "src.perception.splits", "--audit-json", str(audit), "--out-dir", str(output),
         "--seed", "17", "--group-mode", "route", "--train-ratio", "0.5", "--val-ratio", "0.25",
         "--test-ratio", "0.25"],
        cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True, text=True,
    )
    result = create_leakage_resistant_splits(records, 0.5, 0.25, 0.25, 17, "route", clusters)
    paths = {split: output / f"{split}.json" for split in result["splits"]}
    paths["summary"] = output / "split_summary.json"
    restored = {
        "splits": {split: json.loads(paths[split].read_text(encoding="utf-8")) for split in result["splits"]},
        "leakage_audit": json.loads(paths["summary"].read_text(encoding="utf-8")),
    }
    assert restored == result
    assert verify_split_manifest(restored)["valid"]
    assert save_split_manifests(result, output) == paths
    previous = {path: path.read_bytes() for path in paths.values()}
    result["leakage_audit"]["unserializable"] = object()
    with pytest.raises(TypeError, match="JSON serializable"):
        save_split_manifests(result, output)
    assert {path: path.read_bytes() for path in output.iterdir()} == previous
