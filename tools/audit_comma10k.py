"""AURA Drive — Phase 01 Full Dataset Integrity, Duplicate & Leakage Auditor.

Audits every acquired image-mask pair in `data/raw/comma10k/` using
multiprocessing across CPU cores, verifying:
- File existence & 1:1 image-mask correspondence
- Exact dimensions, PIL modes (RGB, RGBA, palette 'P', other), image readability
- Exact 5-class palette mapping & unknown-pixel counts (never silently remapped)
- Empty/single-class/corrupted/invalid mask detection & quarantine list
- Exact SHA-256 duplicates + perceptual 64-bit dHash near-duplicate scene clusters
- Route ID and Dongle ID cardinality & naive `9.png` leakage quantification
- Full-dataset class pixel distribution & true class imbalance ratio
- Visual artifacts under `reports/assets/phase01/` (class chart, sample contact
  sheets, overlays, and anomaly gallery if any exist).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.perception.comma10k import (
    ROAD_CLASS_NAMES,
    ROAD_CLASS_RGB,
    UNKNOWN_CLASS_ID,
    decode_mask_rgb,
    load_image_with_meta,
    parse_comma10k_filename,
    render_overlay,
)
from tools.download_comma10k import atomic_write_bytes, file_hashes_and_size, safe_manifest_path


def compute_dhash_64(image_rgb: np.ndarray) -> int:
    """Compute a 64-bit difference hash (9x8 grayscale) for near-duplicate detection."""
    gray = Image.fromarray(image_rgb).convert("L").resize((9, 8), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(bool(b))
    return bits


def _audit_one_entry(args: tuple[str, dict[str, Any], tuple[int, int]]) -> dict[str, Any]:
    data_root_str, entry, expected_hw = args
    data_root = Path(data_root_str)
    fname = entry["filename"]
    img_rel = entry.get("image_relpath", f"imgs/{fname}")
    msk_rel = entry.get("mask_relpath", f"masks/{fname}")

    errors: list[str] = []
    warnings: list[str] = []
    route_meta = parse_comma10k_filename(fname)

    img_path: Path | None = None
    msk_path: Path | None = None
    try:
        img_path = safe_manifest_path(data_root, img_rel)
    except ValueError as exc:
        errors.append(f"Unsafe image path: {exc}")
    try:
        msk_path = safe_manifest_path(data_root, msk_rel)
    except ValueError as exc:
        errors.append(f"Unsafe mask path: {exc}")

    img_rgb: np.ndarray | None = None
    msk_rgb: np.ndarray | None = None
    img_meta: dict[str, Any] = {}
    msk_meta: dict[str, Any] = {}
    dhash_hex: str | None = None
    measured_img_bytes = 0
    measured_msk_bytes = 0
    measured_img_sha256: str | None = None
    measured_msk_sha256: str | None = None

    if img_path is not None:
        try:
            measured_img_bytes, measured_img_git_sha1, measured_img_sha256 = file_hashes_and_size(img_path)
            if entry.get("image_bytes") is not None and measured_img_bytes != int(entry["image_bytes"]):
                errors.append(f"Image size mismatch vs manifest: disk={measured_img_bytes}, manifest={entry['image_bytes']}")
            if entry.get("image_sha256") and measured_img_sha256 != str(entry["image_sha256"]).lower():
                errors.append(f"Image SHA-256 mismatch vs manifest: disk={measured_img_sha256}")
            if entry.get("image_git_sha1") and measured_img_git_sha1 != str(entry["image_git_sha1"]).lower():
                errors.append(f"Image Git SHA-1 mismatch vs manifest: disk={measured_img_git_sha1}")
            img_rgb, img_meta = load_image_with_meta(img_path)
            dhash_hex = f"{compute_dhash_64(img_rgb):016x}"
        except Exception as exc:
            errors.append(f"Image load error: {exc}")

    if msk_path is not None:
        try:
            measured_msk_bytes, measured_msk_git_sha1, measured_msk_sha256 = file_hashes_and_size(msk_path)
            if entry.get("mask_bytes") is not None and measured_msk_bytes != int(entry["mask_bytes"]):
                errors.append(f"Mask size mismatch vs manifest: disk={measured_msk_bytes}, manifest={entry['mask_bytes']}")
            if entry.get("mask_sha256") and measured_msk_sha256 != str(entry["mask_sha256"]).lower():
                errors.append(f"Mask SHA-256 mismatch vs manifest: disk={measured_msk_sha256}")
            if entry.get("mask_git_sha1") and measured_msk_git_sha1 != str(entry["mask_git_sha1"]).lower():
                errors.append(f"Mask Git SHA-1 mismatch vs manifest: disk={measured_msk_git_sha1}")
            msk_rgb, msk_meta = load_image_with_meta(msk_path)
        except Exception as exc:
            errors.append(f"Mask load error: {exc}")

    img_hw = (img_meta["height"], img_meta["width"]) if img_meta else None
    msk_hw = (msk_meta["height"], msk_meta["width"]) if msk_meta else None

    if img_hw and msk_hw and img_hw != msk_hw:
        errors.append(f"Dimension mismatch: image={img_hw}, mask={msk_hw}")
    if img_hw and img_hw != expected_hw:
        errors.append(f"Unexpected image dimensions: {img_hw} != {expected_hw}")
    if msk_hw and msk_hw != expected_hw:
        errors.append(f"Unexpected mask dimensions: {msk_hw} != {expected_hw}")

    decode_stats: dict[str, Any] = {}
    if msk_rgb is not None:
        if msk_meta.get("pil_mode") != "RGB":
            warnings.append(f"Mask PIL mode {msk_meta.get('pil_mode')} normalized to RGB")
        _, decode_stats = decode_mask_rgb(msk_rgb, allow_driver_class=False)
        unknown_cnt = int(decode_stats["unknown_pixel_count"])
        total_px = int(decode_stats["total_pixels"])
        if total_px == 0:
            errors.append("Empty mask (0 pixels)")
        if unknown_cnt > 0:
            unknown_ratio = float(decode_stats["unknown_pixel_ratio"])
            # Policy: small anti-aliased edge corruption (<1%) gets explicit ignore_index=255 warning;
            # severe corruption (>=1% unknown pixels) quarantines the sample!
            if unknown_ratio >= 0.01:
                errors.append(
                    f"Severe unknown color corruption: {unknown_cnt} px ({unknown_ratio*100:.2f}%)"
                )
            else:
                warnings.append(
                    f"Minor unknown RGB pixels ({unknown_cnt} px, {unknown_ratio*100:.4f}%) mapped to ignore_index=255"
                )
        nonzero_classes = sum(1 for v in decode_stats["class_pixel_counts"].values() if v > 0)
        if nonzero_classes <= 1:
            warnings.append(f"Degenerate mask with only {nonzero_classes} active class(es)")
        if decode_stats["class_pixel_counts"].get("road", 0) == 0:
            warnings.append("Zero road pixels in mask")

    return {
        "filename": fname,
        "image_relpath": img_rel,
        "mask_relpath": msk_rel,
        "image_sha256": measured_img_sha256,
        "mask_sha256": measured_msk_sha256,
        "image_bytes": measured_img_bytes,
        "mask_bytes": measured_msk_bytes,
        "dhash": dhash_hex,
        "image_pil_mode": img_meta.get("pil_mode"),
        "mask_pil_mode": msk_meta.get("pil_mode"),
        "image_hw": list(img_hw) if img_hw else None,
        "mask_hw": list(msk_hw) if msk_hw else None,
        "dongle_id": route_meta.get("dongle_id"),
        "route_id": route_meta.get("route_id"),
        "route_timestamp": route_meta.get("route_timestamp"),
        "segment": route_meta.get("segment"),
        "frame": route_meta.get("frame"),
        "is_official_val9": route_meta.get("is_official_val9"),
        "route_matched": route_meta.get("matched"),
        "total_pixels": decode_stats.get("total_pixels", 0),
        "unknown_pixel_count": decode_stats.get("unknown_pixel_count", 0),
        "unknown_pixel_ratio": decode_stats.get("unknown_pixel_ratio", 0.0),
        "unique_unknown_rgbs": decode_stats.get("unique_unknown_rgbs", []),
        "class_pixel_counts": decode_stats.get("class_pixel_counts", {}),
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }


def find_near_duplicate_clusters(
    records: list[dict[str, Any]],
    max_hamming: int = 4,
    data_root: Path | None = None,
    max_rgb_mae: float | None = 6.0,
) -> list[list[str]]:
    """Find near-duplicate image clusters via 4x16-bit dHash banding + optional RGB MAE check.

    Coarse 64-bit dHash alone can collide unrelated dark nighttime frames that share a
    simple brightness gradient; when `data_root` and `max_rgb_mae` are provided, candidate
    pairs are verified with a 32x24 RGB thumbnail MAE threshold so only genuine near-duplicates
    are clustered together.
    """
    valid = [(r["filename"], int(r["dhash"], 16), r.get("image_relpath")) for r in records if r.get("dhash")]
    n = len(valid)
    if n < 2:
        return []

    # Use (max_hamming + 1) disjoint bit bands covering all 64 bits so pigeonhole guarantees
    # 100% exact recall for any pair with Hamming distance <= max_hamming.
    n_bands = max(1, min(max_hamming + 1, 64))
    band_slices: list[tuple[int, int]] = []
    base_w, rem = divmod(64, n_bands)
    shift = 0
    for b in range(n_bands):
        w = base_w + (1 if b < rem else 0)
        band_slices.append((shift, (1 << w) - 1))
        shift += w

    candidate_pairs: set[tuple[int, int]] = set()
    buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(n_bands)]
    for idx, (_, h, _) in enumerate(valid):
        for band, (bit_shift, mask) in enumerate(band_slices):
            key = (h >> bit_shift) & mask
            for other in buckets[band].get(key, ()):
                if (h ^ valid[other][1]).bit_count() <= max_hamming:
                    a, b = (other, idx) if other < idx else (idx, other)
                    candidate_pairs.add((a, b))
            buckets[band][key].append(idx)

    if not candidate_pairs:
        return []

    thumbs: dict[int, np.ndarray] = {}
    if data_root is not None and max_rgb_mae is not None:
        needed = {i for pair in candidate_pairs for i in pair}
        for idx in needed:
            rel = valid[idx][2] or f"imgs/{valid[idx][0]}"
            img_p = safe_manifest_path(data_root, rel)
            with Image.open(img_p) as im:
                thumb = im.convert("RGB").resize((32, 24), resample=Image.Resampling.BILINEAR)
                thumbs[idx] = np.asarray(thumb, dtype=np.float32)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in sorted(candidate_pairs):
        if thumbs:
            mae = float(np.mean(np.abs(thumbs[a] - thumbs[b])))
            if mae > float(max_rgb_mae):
                continue
        union(a, b)

    groups: dict[int, list[str]] = defaultdict(list)
    for idx, (fname, _, _) in enumerate(valid):
        groups[find(idx)].append(fname)

    clusters = [sorted(fnames) for fnames in groups.values() if len(fnames) > 1]
    clusters.sort(key=lambda c: (-len(c), c[0]))
    return clusters


def _colorize_mask(mask_ids: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask_ids.shape, 3), dtype=np.uint8)
    for cid, rgb in ROAD_CLASS_RGB.items():
        out[mask_ids == cid] = rgb
    out[mask_ids == UNKNOWN_CLASS_ID] = (255, 255, 0)
    return out


def _save_contact_sheet(
    data_root: Path,
    entries: list[tuple[str, str]],
    out_path: Path,
    title: str,
    alpha: float = 0.45,
) -> None:
    if not entries:
        return
    n_rows = len(entries)
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 3.4 * n_rows), dpi=120, layout="constrained")
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = ["Original Image", "Decoded 5-Class Mask", f"Overlay (alpha={alpha})"]
    for row_idx, (fname, label) in enumerate(entries):
        img_rgb, _ = load_image_with_meta(data_root / "imgs" / fname)
        msk_rgb, _ = load_image_with_meta(data_root / "masks" / fname)
        mask_ids, _ = decode_mask_rgb(msk_rgb, allow_driver_class=False)
        msk_vis = _colorize_mask(mask_ids)
        overlay = render_overlay(img_rgb, mask_ids, alpha=alpha)
        for col_idx, arr in enumerate((img_rgb, msk_vis, overlay)):
            ax = axes[row_idx, col_idx]
            ax.imshow(arr)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.text(
                    0.02,
                    0.96,
                    label,
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    color="white",
                    fontsize=8.5,
                    bbox={"facecolor": "black", "alpha": 0.65, "pad": 3},
                )
    fig.suptitle(title, fontsize=13, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_full_audit(
    data_root: Path,
    out_json: Path,
    assets_dir: Path,
    expected_hw: tuple[int, int] = (874, 1164),
    workers: int | None = None,
    near_dup_hamming: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest_path = data_root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("is_complete") is False or manifest.get("limit") is not None:
        raise ValueError(f"Refusing to run full audit on incomplete/partial manifest: {manifest_path}")
    entries = manifest.get("entries", [])
    if not entries:
        raise ValueError(f"No entries found in manifest: {manifest_path}")

    # Reconcile disk directory contents vs manifest
    disk_imgs = sorted(p.name for p in (data_root / "imgs").glob("*.png"))
    disk_masks = sorted(p.name for p in (data_root / "masks").glob("*.png"))
    manifest_names = {e["filename"] for e in entries}
    extra_imgs_on_disk = sorted(set(disk_imgs) - manifest_names)
    extra_masks_on_disk = sorted(set(disk_masks) - manifest_names)

    n_workers = workers or min(max((os.cpu_count() or 4) - 2, 2), 10)
    tasks = [(str(data_root), e, expected_hw) for e in entries]
    records: list[dict[str, Any]] = []
    if n_workers == 1 or len(tasks) < 16:
        records = [_audit_one_entry(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            for idx, rec in enumerate(pool.map(_audit_one_entry, tasks, chunksize=32), start=1):
                records.append(rec)
                if idx % 2000 == 0 or idx == len(tasks):
                    print(f"[audit] {idx}/{len(tasks)} pairs inspected ({time.perf_counter()-t0:.1f}s)", flush=True)

    records.sort(key=lambda r: r["filename"])

    # Aggregate statistics
    valid_records = [r for r in records if r["is_valid"]]
    invalid_records = [r for r in records if not r["is_valid"]]
    records_with_unknown = [r for r in records if r["unknown_pixel_count"] > 0]
    records_with_warnings = [r for r in records if r["warnings"]]

    img_modes = Counter(r["image_pil_mode"] for r in records)
    msk_modes = Counter(r["mask_pil_mode"] for r in records)
    img_dims = Counter(tuple(r["image_hw"]) if r["image_hw"] else None for r in records)
    msk_dims = Counter(tuple(r["mask_hw"]) if r["mask_hw"] else None for r in records)

    agg_class_counts: dict[str, int] = {c: 0 for c in ROAD_CLASS_NAMES}
    class_absent_frames: dict[str, int] = {c: 0 for c in ROAD_CLASS_NAMES}
    total_pixels = 0
    total_unknown_pixels = 0
    for r in valid_records:
        total_pixels += int(r["total_pixels"])
        total_unknown_pixels += int(r["unknown_pixel_count"])
        for c in ROAD_CLASS_NAMES:
            cnt = int(r["class_pixel_counts"].get(c, 0))
            agg_class_counts[c] += cnt
            if cnt == 0:
                class_absent_frames[c] += 1

    valid_known_pixels = sum(agg_class_counts.values())
    agg_class_ratios = {
        c: round(cnt / valid_known_pixels, 6) if valid_known_pixels > 0 else 0.0
        for c, cnt in agg_class_counts.items()
    }
    nonzero = [c for c in agg_class_counts.values() if c > 0]
    imbalance_ratio = round(max(nonzero) / min(nonzero), 2) if len(nonzero) >= 2 else None

    # Exact SHA-256 duplicates
    sha_groups: dict[str, list[str]] = defaultdict(list)
    for r in valid_records:
        if r.get("image_sha256"):
            sha_groups[r["image_sha256"]].append(r["filename"])
    exact_dup_clusters = sorted(
        [sorted(v) for v in sha_groups.values() if len(v) > 1], key=lambda c: (-len(c), c[0])
    )

    # Near-duplicate dHash + RGB thumbnail MAE clusters
    near_dup_clusters = find_near_duplicate_clusters(
        valid_records, max_hamming=near_dup_hamming, data_root=data_root, max_rgb_mae=6.0
    )

    # Route & Dongle distribution + naive 9.png leakage audit
    dongles_all = Counter(r["dongle_id"] for r in valid_records if r["dongle_id"])
    routes_all = Counter(r["route_id"] for r in valid_records if r["route_id"])
    unparsed_records = [r["filename"] for r in valid_records if not r["route_matched"]]

    val9_routes = {r["route_id"] for r in valid_records if r["is_official_val9"] and r["route_id"]}
    train9_routes = {r["route_id"] for r in valid_records if not r["is_official_val9"] and r["route_id"]}
    val9_dongles = {r["dongle_id"] for r in valid_records if r["is_official_val9"] and r["dongle_id"]}
    train9_dongles = {r["dongle_id"] for r in valid_records if not r["is_official_val9"] and r["dongle_id"]}

    # Visual artifacts
    assets_dir.mkdir(parents=True, exist_ok=True)
    chart_path = assets_dir / "full_class_distribution.png"
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=130)
    names = list(ROAD_CLASS_NAMES)
    pcts = [agg_class_ratios[n] * 100.0 for n in names]
    colors = [tuple(v / 255.0 for v in ROAD_CLASS_RGB[i]) for i in range(len(ROAD_CLASS_NAMES))]
    bars = ax.barh(names, pcts, color=colors, edgecolor="#222222", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Share of Valid Labeled Pixels Across Full Dataset (%)")
    ax.set_title(
        f"comma10k Full Audited Dataset (n={len(valid_records):,} valid pairs) — Pixel Class Distribution"
    )
    ax.set_xlim(0, max(pcts) * 1.32 if pcts and max(pcts) > 0 else 100)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, pct, n in zip(bars, pcts, names):
        ax.text(
            bar.get_width() + 0.6,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.2f}% ({agg_class_counts[n]/1e6:.1f}M px)",
            va="center",
            fontsize=8.5,
        )
    fig.tight_layout()
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)

    # Diverse representative contact sheet (high lane, high movable, zero lane, night/random)
    contact_path = assets_dir / "full_audit_sample_overlays.png"
    if valid_records:
        by_lane = sorted(valid_records, key=lambda r: r["class_pixel_counts"].get("lane_markings", 0), reverse=True)
        by_mov = sorted(valid_records, key=lambda r: r["class_pixel_counts"].get("movable", 0), reverse=True)
        zero_lane = [r for r in valid_records if r["class_pixel_counts"].get("lane_markings", 0) == 0]
        picks: list[tuple[str, str]] = []
        seen: set[str] = set()
        candidates = [
            (valid_records[0], "Baseline index 0000"),
            (by_lane[0], f"High lane_markings ({by_lane[0]['class_pixel_counts']['lane_markings']:,} px)"),
            (by_mov[0], f"High movable ({by_mov[0]['class_pixel_counts']['movable']:,} px)"),
            (zero_lane[0] if zero_lane else valid_records[-1], "Zero lane_markings scene" if zero_lane else "Late dataset scene"),
        ]
        for rec, lbl in candidates:
            if rec["filename"] not in seen:
                seen.add(rec["filename"])
                picks.append((rec["filename"], f"{rec['filename'][:18]}... | {lbl}"))
        _save_contact_sheet(
            data_root,
            picks,
            contact_path,
            "AURA Drive Phase 01 — Full Dataset Audit Sample Overlays",
        )

    # Anomaly / unknown-color contact sheet if any exist
    anomaly_path = assets_dir / "full_audit_anomalies.png"
    anomaly_picks: list[tuple[str, str]] = []
    for rec in (invalid_records + records_with_unknown)[:4]:
        if rec["image_hw"] and rec["mask_hw"] and rec["image_hw"] == rec["mask_hw"]:
            anomaly_picks.append(
                (
                    rec["filename"],
                    f"{rec['filename'][:16]}... | unk={rec['unknown_pixel_count']} px | valid={rec['is_valid']}",
                )
            )
    if anomaly_picks:
        _save_contact_sheet(
            data_root,
            anomaly_picks,
            anomaly_path,
            "AURA Drive Phase 01 — Audited Anomalies / Unknown-Color Masks (Yellow = Unknown)",
        )

    elapsed_sec = round(time.perf_counter() - t0, 2)
    audit_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root.resolve()),
        "commit": manifest.get("commit"),
        "elapsed_sec": elapsed_sec,
        "summary": {
            "manifest_pair_count": len(entries),
            "disk_imgs_count": len(disk_imgs),
            "disk_masks_count": len(disk_masks),
            "extra_imgs_on_disk": len(extra_imgs_on_disk),
            "extra_masks_on_disk": len(extra_masks_on_disk),
            "valid_pair_count": len(valid_records),
            "invalid_quarantined_count": len(invalid_records),
            "pairs_with_unknown_pixels": len(records_with_unknown),
            "pairs_with_warnings": len(records_with_warnings),
            "total_pixels_valid_pairs": total_pixels,
            "total_unknown_pixels_valid_pairs": total_unknown_pixels,
            "unknown_pixel_ratio_valid_pairs": round(total_unknown_pixels / total_pixels, 8) if total_pixels else 0.0,
            "aggregate_class_counts": agg_class_counts,
            "aggregate_class_ratios": agg_class_ratios,
            "class_absent_frame_counts": class_absent_frames,
            "max_to_min_imbalance_ratio": imbalance_ratio,
            "image_pil_modes": dict(img_modes),
            "mask_pil_modes": dict(msk_modes),
            "image_dimensions": {str(k): v for k, v in img_dims.items()},
            "mask_dimensions": {str(k): v for k, v in msk_dims.items()},
            "unique_dongles": len(dongles_all),
            "unique_routes": len(routes_all),
            "routes_with_multiple_frames": sum(1 for v in routes_all.values() if v > 1),
            "top10_dongle_frame_counts": dongles_all.most_common(10),
            "unparsed_filename_count": len(unparsed_records),
            "exact_duplicate_cluster_count": len(exact_dup_clusters),
            "exact_duplicate_image_count": sum(len(c) for c in exact_dup_clusters),
            "near_duplicate_hamming_threshold": near_dup_hamming,
            "near_duplicate_cluster_count": len(near_dup_clusters),
            "near_duplicate_image_count": sum(len(c) for c in near_dup_clusters),
            "naive_val9_leakage": {
                "val9_routes": len(val9_routes),
                "overlapping_routes": len(val9_routes & train9_routes),
                "route_leakage_pct": round(len(val9_routes & train9_routes) / max(len(val9_routes), 1) * 100, 2),
                "val9_dongles": len(val9_dongles),
                "overlapping_dongles": len(val9_dongles & train9_dongles),
                "dongle_leakage_pct": round(len(val9_dongles & train9_dongles) / max(len(val9_dongles), 1) * 100, 2),
            },
        },
        "artifacts": {
            "class_distribution_chart": str(chart_path),
            "sample_contact_sheet": str(contact_path),
            "anomaly_contact_sheet": str(anomaly_path) if anomaly_picks else None,
        },
        "quarantined_samples": [
            {
                "filename": r["filename"],
                "errors": r["errors"],
                "warnings": r["warnings"],
                "unknown_pixel_count": r["unknown_pixel_count"],
                "unique_unknown_rgbs": r["unique_unknown_rgbs"],
            }
            for r in invalid_records
        ],
        "unknown_pixel_samples": [
            {
                "filename": r["filename"],
                "is_valid": r["is_valid"],
                "unknown_pixel_count": r["unknown_pixel_count"],
                "unknown_pixel_ratio": r["unknown_pixel_ratio"],
                "unique_unknown_rgbs": r["unique_unknown_rgbs"],
            }
            for r in records_with_unknown
        ],
        "exact_duplicate_clusters": exact_dup_clusters,
        "near_duplicate_clusters": near_dup_clusters,
        "records": records,
    }

    atomic_write_bytes(out_json, (json.dumps(audit_report, indent=2) + "\n").encode("utf-8"))

    # Also write a compact summary JSON without per-record entries for lightweight reading/tracking
    summary_only = {k: v for k, v in audit_report.items() if k != "records"}
    summary_path = assets_dir / "full_audit_summary.json"
    atomic_write_bytes(summary_path, (json.dumps(summary_only, indent=2) + "\n").encode("utf-8"))
    return audit_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Phase 01 comma10k dataset integrity audit")
    parser.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data/raw/comma10k")
    parser.add_argument("--out-json", type=Path, default=_REPO_ROOT / "data/processed/full_dataset_audit.json")
    parser.add_argument("--assets-dir", type=Path, default=_REPO_ROOT / "reports/assets/phase01")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--near-dup-hamming", type=int, default=4)
    args = parser.parse_args()

    report = run_full_audit(
        data_root=args.data_root,
        out_json=args.out_json,
        assets_dir=args.assets_dir,
        workers=args.workers,
        near_dup_hamming=args.near_dup_hamming,
    )
    s = report["summary"]
    print("=== PHASE 01 FULL COMMA10K DATASET AUDIT ===")
    print(f"Valid pairs        : {s['valid_pair_count']}/{s['manifest_pair_count']} (quarantined={s['invalid_quarantined_count']})")
    print(f"Unknown-color imgs : {s['pairs_with_unknown_pixels']} ({s['total_unknown_pixels_valid_pairs']:,} px in valid pairs)")
    print(f"Mask PIL modes     : {s['mask_pil_modes']}")
    print(f"Unique dongles     : {s['unique_dongles']} | Unique routes: {s['unique_routes']}")
    print(f"Exact dup clusters : {s['exact_duplicate_cluster_count']} | Near-dup clusters (H<={s['near_duplicate_hamming_threshold']}): {s['near_duplicate_cluster_count']}")
    print(f"Class imbalance    : {s['max_to_min_imbalance_ratio']}x")
    for cname, ratio in s["aggregate_class_ratios"].items():
        print(f"  {cname:15s}: {ratio*100:6.2f}% ({s['aggregate_class_counts'][cname]:,} px; absent in {s['class_absent_frame_counts'][cname]} frames)")
    print(f"Elapsed            : {report['elapsed_sec']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
