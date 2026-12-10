"""Build comma10k splits without separating related images."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

from src.perception.comma10k import ROAD_CLASS_NAMES, parse_comma10k_filename

_SPLIT_NAMES = ("train", "val", "test")
_IDENTITY_KINDS = ("filename", "route", "dongle", "exact_hash", "near_dup_cluster")


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parents = list(range(size))
        self.sizes = [1] * size

    def find(self, item: int) -> int:
        while self.parents[item] != item:
            self.parents[item] = self.parents[self.parents[item]]
            item = self.parents[item]
        return item

    def union(self, first: int, second: int) -> None:
        first, second = self.find(first), self.find(second)
        if first == second:
            return
        if self.sizes[first] < self.sizes[second]:
            first, second = second, first
        self.parents[second] = first
        self.sizes[first] += self.sizes[second]


@dataclass
class _Group:
    entries: list[dict]
    pixels: tuple[int, ...]
    classes: frozenset[int]


def _route_ids(entry: dict) -> tuple[str | None, str | None]:
    dongle, route = entry.get("dongle_id"), entry.get("route_id")
    if not dongle or not route:
        parsed = parse_comma10k_filename(entry["filename"])
        dongle = dongle or parsed["dongle_id"]
        route = route or parsed["route_id"]
    return dongle, route


def _record_ids(entry: dict) -> dict[str, str]:
    dongle, route = _route_ids(entry)
    fields = {
        "filename": entry["filename"],
        "route": route,
        "dongle": dongle,
        "exact_hash": entry.get("image_sha256"),
    }
    return {kind: value.casefold() for kind, value in fields.items() if value}


def _merge_near_duplicates(clusters: list[list[str]]) -> list[list[str]]:
    # Keep cluster members outside the manifest as links between overlapping clusters.
    memberships = [sorted({name.casefold() for name in cluster}) for cluster in clusters]
    filenames = sorted({name for cluster in memberships for name in cluster})
    indices = {name: i for i, name in enumerate(filenames)}
    components = _UnionFind(len(filenames))
    for cluster in memberships:
        for name in cluster[1:]:
            components.union(indices[cluster[0]], indices[name])
    merged: dict[int, list[str]] = defaultdict(list)
    for name in filenames:
        merged[components.find(indices[name])].append(name)
    return sorted(merged.values())


def _connected_groups(
    entries: list[dict], group_mode: str, near_clusters: list[list[str]]
) -> list[_Group]:
    components = _UnionFind(len(entries))
    first_seen: dict[tuple[str, str], int] = {}
    for i, entry in enumerate(entries):
        for kind, value in _record_ids(entry).items():
            if kind != "dongle" or group_mode == "dongle":
                components.union(i, first_seen.setdefault((kind, value), i))
    for cluster in near_clusters:
        keys = [("filename", name) for name in cluster]
        members = [first_seen[key] for key in keys if key in first_seen]
        for member in members[1:]:
            components.union(members[0], member)

    grouped: dict[int, list[dict]] = defaultdict(list)
    for i, entry in enumerate(entries):
        grouped[components.find(i)].append(entry)

    groups = []
    for members in grouped.values():
        counts = dict.fromkeys(ROAD_CLASS_NAMES, 0)
        for entry in members:
            stats = entry.get("class_pixel_counts") or {}
            for name in ROAD_CLASS_NAMES:
                count = index(stats.get(name, 0))
                if count < 0:
                    raise ValueError(f"Negative {name} pixel count for {entry['filename']}")
                counts[name] += count
        pixels = tuple(counts.values())
        groups.append(_Group(members, pixels, frozenset(i for i, n in enumerate(pixels) if n)))
    return groups


def _pixel_totals(groups: list[_Group]) -> tuple[int, ...]:
    return tuple(sum(group.pixels[i] for group in groups) for i in range(len(ROAD_CLASS_NAMES)))


def _coverage_anchors(
    groups: list[_Group], active_splits: tuple[str, ...], required: frozenset[int]
) -> dict[int, str]:
    """Find coverage reservations if greedy assignment misses a feasible class."""
    pools: dict[frozenset[int], list[int]] = defaultdict(list)
    for i in sorted(range(len(groups)), key=lambda i: -len(groups[i].entries)):
        pattern = groups[i].classes & required
        if pattern:
            pools[pattern].append(i)
    # Only 32 class patterns exist. A split needs at most one group of each pattern.
    patterns = tuple(pools)
    capacities = tuple(min(len(pools[pattern]), len(active_splits)) for pattern in patterns)

    @cache
    def reserve(
        missing: tuple[frozenset[int], ...], available: tuple[int, ...]
    ) -> tuple[tuple[int, int], ...] | None:
        if not any(missing):
            return ()
        needed = []
        for label in sorted(frozenset().union(*missing)):
            splits = [i for i, labels in enumerate(missing) if label in labels]
            options = [i for i, pattern in enumerate(patterns) if label in pattern and available[i]]
            if sum(available[i] for i in options) < len(splits):
                return None
            needed.append((options, splits[0]))

        options, split = min(needed, key=lambda need: len(need[0]))
        for option in sorted(options, key=lambda i: -len(patterns[i] & missing[split])):
            remaining = list(available)
            remaining[option] -= 1
            uncovered = list(missing)
            uncovered[split] -= patterns[option]
            rest = reserve(tuple(uncovered), tuple(remaining))
            if rest is not None:
                return ((split, option), *rest)
        return None

    reservations = reserve((required,) * len(active_splits), capacities)
    reserve.cache_clear()
    return {
        pools[patterns[option]].pop(): active_splits[split] for split, option in reservations or ()
    }


def _assign_groups(
    groups: list[_Group], ratios: dict[str, float], seed: int
) -> dict[str, list[_Group]]:
    active = tuple(split for split, ratio in ratios.items() if ratio > 0)
    support = tuple(sum(i in group.classes for group in groups) for i in range(len(ROAD_CLASS_NAMES)))
    all_pixels = _pixel_totals(groups)
    total_size = sum(len(group.entries) for group in groups)
    random.Random(seed).shuffle(groups)
    groups.sort(key=lambda g: (min((support[i] for i in g.classes), default=math.inf), -len(g.entries)))

    def assign(anchors: dict[int, str]) -> dict[str, list[_Group]]:
        assigned: dict[str, list[_Group]] = {split: [] for split in ratios}
        sizes = dict.fromkeys(active, 0)
        pixels = {split: [0] * len(ROAD_CLASS_NAMES) for split in active}

        def add(group: _Group, split: str) -> None:
            assigned[split].append(group)
            sizes[split] += len(group.entries)
            for i in group.classes:
                pixels[split][i] += group.pixels[i]

        for group_id, split in anchors.items():
            add(groups[group_id], split)

        remaining = len(groups) - len(anchors)
        for group_id, group in enumerate(groups):
            if group_id in anchors:
                continue
            size_fraction = len(group.entries) / total_size
            pixel_fractions = {i: group.pixels[i] / all_pixels[i] for i in group.classes}

            def score(split: str) -> tuple[float, float]:
                ratio = ratios[split]
                coverage_gain = sum(1 / support[i] for i in group.classes if not pixels[split][i])
                # Change in squared error for sample and class-pixel fractions.
                size_error = size_fraction * (2 * (sizes[split] / total_size - ratio) + size_fraction)
                pixel_error = sum(
                    part * (2 * (pixels[split][i] / all_pixels[i] - ratio) + part)
                    for i, part in pixel_fractions.items()
                )
                return -coverage_gain, size_error + pixel_error / len(ROAD_CLASS_NAMES)

            empty = [split for split in active if not sizes[split]]
            add(group, min(empty if remaining == len(empty) else active, key=score))
            remaining -= 1
        return assigned

    assigned = assign({})
    required = frozenset(i for i, count in enumerate(support) if count >= len(active))
    if any(any(not totals[i] for i in required) for totals in map(_pixel_totals, (assigned[s] for s in active))):
        anchors = _coverage_anchors(groups, active, required)
        if anchors:
            assigned = assign(anchors)
    return assigned


def _overlaps(splits: dict[str, list[dict]], near_clusters: list[list[str]]) -> dict[str, dict[str, int]]:
    near_ids = {name: i for i, cluster in enumerate(near_clusters) for name in cluster}
    split_ids = {split: {kind: set() for kind in _IDENTITY_KINDS} for split in _SPLIT_NAMES}
    for split, ids in split_ids.items():
        for entry in splits[split]:
            record_ids = _record_ids(entry)
            for kind, value in record_ids.items():
                ids[kind].add(value)
            cluster = near_ids.get(record_ids["filename"])
            if cluster is not None:
                ids["near_dup_cluster"].add(cluster)
    return {
        f"{kind}_overlap": {
            f"{first}_{second}": len(split_ids[first][kind] & split_ids[second][kind])
            for first, second in combinations(_SPLIT_NAMES, 2)
        }
        for kind in _IDENTITY_KINDS
    }


def create_leakage_resistant_splits(
    records: list[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    group_mode: str = "dongle",
    near_dup_clusters: list[list[str]] | None = None,
) -> dict:
    """Assign connected groups, prioritizing class coverage over exact sample ratios.

    Route mode permits shared dongles across different routes and audits them.
    Rows with unresolved IDs keep their known links and otherwise form singletons.
    Their count reports where route or dongle disjointness cannot be established.
    Class ratios use the sum of known road-class pixels as the denominator.
    """
    ratios = dict(zip(_SPLIT_NAMES, (train_ratio, val_ratio, test_ratio), strict=True))
    if any(not 0 <= ratio <= 1 for ratio in ratios.values()) or not math.isclose(math.fsum(ratios.values()), 1.0):
        raise ValueError("Split ratios must be in [0, 1] and sum to 1")
    if group_mode not in {"dongle", "route"}:
        raise ValueError("group_mode must be 'dongle' or 'route'")

    entries = []
    excluded = unparsed = 0
    for record in records:
        if record.get("is_valid") is False:
            excluded += 1
            continue
        entry = dict(record)
        for field in ("filename", "image_relpath", "mask_relpath"):
            if not isinstance(entry.get(field), str) or not entry[field]:
                raise ValueError(f"Split record requires a non-empty {field}: {record!r}")
        entry["dongle_id"], entry["route_id"] = _route_ids(entry)
        unparsed += not (entry["dongle_id"] and entry["route_id"])
        entries.append(entry)

    # Sort before the seeded shuffle. The final key also orders repeated filenames/paths.
    entries.sort(key=lambda r: (r["filename"], r["image_relpath"], r["mask_relpath"], json.dumps(r, sort_keys=True)))
    clusters = _merge_near_duplicates(near_dup_clusters or [])
    assigned = _assign_groups(_connected_groups(entries, group_mode, clusters), ratios, seed)
    splits = {split: [entry for group in groups for entry in group.entries] for split, groups in assigned.items()}
    pixel_counts = {
        split: dict(zip(ROAD_CLASS_NAMES, _pixel_totals(groups), strict=True))
        for split, groups in assigned.items()
    }
    pixel_ratios = {}
    for split, counts in pixel_counts.items():
        total = sum(counts.values())
        pixel_ratios[split] = {name: count / total if total else 0.0 for name, count in counts.items()}

    return {
        "splits": splits,
        "leakage_audit": {
            "group_mode": group_mode,
            "seed": seed,
            **{f"{name}_count": len(split) for name, split in splits.items()},
            "achieved_ratios": {name: len(split) / len(entries) if entries else 0.0 for name, split in splits.items()},
            **_overlaps(splits, clusters),
            "near_duplicate_clusters": clusters,
            "per_split_class_pixel_counts": pixel_counts,
            "per_split_class_ratios": pixel_ratios,
            "unparsed_count": unparsed,
            "excluded_invalid_count": excluded,
        },
    }


def verify_split_manifest(split_result: dict, require_dongle_disjoint: bool = True) -> dict:
    """Recompute identity intersections from the entries and stored near-duplicate groups."""
    audit = split_result.get("leakage_audit", {})
    clusters = _merge_near_duplicates(audit.get("near_duplicate_clusters", []))
    overlaps = _overlaps(split_result["splits"], clusters)
    violations = [
        f"{kind}.{pair}={count}"
        for kind, pairs in overlaps.items()
        if require_dongle_disjoint or kind != "dongle_overlap"
        for pair, count in pairs.items()
        if count
    ]
    if violations:
        raise ValueError("Split leakage detected: " + ", ".join(violations))
    return {"valid": True, **overlaps}


def save_split_manifests(split_result: dict, out_dir: Path) -> dict[str, Path]:
    """Stage JSON in the destination filesystem, then atomically replace each file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {split: out_dir / f"{split}.json" for split in _SPLIT_NAMES}
    paths["summary"] = out_dir / "split_summary.json"
    payloads = {split: split_result["splits"][split] for split in _SPLIT_NAMES}
    payloads["summary"] = split_result["leakage_audit"]
    with TemporaryDirectory(prefix=".splits-", dir=out_dir) as staging_dir:
        staging = Path(staging_dir)
        for key, path in paths.items():
            (staging / path.name).write_text(json.dumps(payloads[key], indent=2) + "\n", encoding="utf-8")
        for path in paths.values():
            (staging / path.name).replace(path)
    return paths


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-json", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-mode", choices=("dongle", "route"), default="dongle")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()
    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    result = create_leakage_resistant_splits(
        audit["records"],
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        group_mode=args.group_mode,
        near_dup_clusters=audit.get("near_duplicate_clusters"),
    )
    verify_split_manifest(result, require_dongle_disjoint=args.group_mode == "dongle")
    save_split_manifests(result, args.out_dir)


if __name__ == "__main__":
    _main()
