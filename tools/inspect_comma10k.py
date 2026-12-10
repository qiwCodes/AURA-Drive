"""AURA Drive — Phase 00 comma10k Representative Sample Inspector.

Integrates with `src.perception.comma10k` to validate every sample
pair listed in `configs/comma10k_sample.yaml`, audit mask color integrity and
class imbalance, and generate visual triptychs + class distribution charts
under `reports/assets/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed directly as `python tools/inspect_comma10k.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

from src.perception.comma10k import (
    DRIVER_CLASS_NAMES,
    ROAD_CLASS_NAMES,
    UNKNOWN_CLASS_ID,
    decode_mask_rgb,
    group_split_by_route,
    load_image_with_meta,
    render_overlay,
    validate_sample_pair,
)


def _resolve_repo_path(path: Path | str, base_dir: Path = _REPO_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p)


def _colorize_mask_ids(mask_ids: np.ndarray, palette_rgb: dict[int, tuple[int, int, int]]) -> np.ndarray:
    out = np.zeros((*mask_ids.shape, 3), dtype=np.uint8)
    for class_id, rgb in palette_rgb.items():
        out[mask_ids == class_id] = rgb
    out[mask_ids == UNKNOWN_CLASS_ID] = (255, 255, 0)
    return out


def inspect_samples(
    config_path: Path,
    assets_dir: Path,
    alpha: float = 0.45,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    root_dir = base_dir or _REPO_ROOT
    resolved_config = _resolve_repo_path(config_path, root_dir)
    resolved_assets = _resolve_repo_path(assets_dir, root_dir)

    cfg = yaml.safe_load(resolved_config.read_text(encoding="utf-8"))
    subset_dir = _resolve_repo_path(cfg["samples"]["subset_dir"], root_dir)
    pairs = cfg["samples"].get("pairs") or []
    if not pairs:
        raise ValueError("No sample pairs configured under samples.pairs")

    expected_dims = cfg.get("expected_dimensions", {})
    has_driver_samples = any(entry.get("mask_dir") == "masksd" for entry in pairs)
    active_class_names = DRIVER_CLASS_NAMES if has_driver_samples else ROAD_CLASS_NAMES
    allowed_scopes = {"all", "masksd_only"} if has_driver_samples else {"all"}

    palette_rgb: dict[int, tuple[int, int, int]] = {
        int(c["id"]): tuple(int(v) for v in c["rgb"])
        for c in cfg["classes"]
        if c.get("scope") in allowed_scopes
    }
    class_names_by_id: dict[int, str] = {
        int(c["id"]): str(c["name"])
        for c in cfg["classes"]
        if c.get("scope") in allowed_scopes
    }

    resolved_assets.mkdir(parents=True, exist_ok=True)

    per_sample: list[dict[str, Any]] = []
    aggregate_counts: dict[str, int] = {name: 0 for name in active_class_names}
    total_pixels = 0
    total_unknown_pixels = 0
    filenames: list[str] = []
    rendered_panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

    for idx, entry in enumerate(pairs):
        split_dir = entry["split_dir"]
        mask_dir = entry["mask_dir"]
        filename = entry["filename"]
        filenames.append(filename)

        img_path = subset_dir / split_dir / filename
        mask_path = subset_dir / mask_dir / filename
        dim_cfg = expected_dims.get(split_dir)
        expected_hw = (int(dim_cfg["height"]), int(dim_cfg["width"])) if dim_cfg else None

        allow_driver = mask_dir == "masksd"
        validation = validate_sample_pair(
            image_path=img_path,
            mask_path=mask_path,
            expected_hw=expected_hw,
            allow_driver_class=allow_driver,
        )
        validation["note"] = entry.get("note", "")
        per_sample.append(validation)

        stats = validation.get("decode_stats", {})
        counts = stats.get("class_pixel_counts", {})
        for cname in active_class_names:
            aggregate_counts[cname] += int(counts.get(cname, 0))
        sample_pixels = int(stats.get("total_pixels", 0))
        total_pixels += sample_pixels
        total_unknown_pixels += int(stats.get("unknown_pixel_count", 0))

        # Generate visual panels for the first 4 representative samples (and save individual overlays)
        if validation.get("is_valid") and idx < 4:
            img_rgb, _ = load_image_with_meta(img_path)
            mask_rgb, _ = load_image_with_meta(mask_path)
            mask_ids, _ = decode_mask_rgb(mask_rgb, allow_driver_class=allow_driver)
            mask_vis = _colorize_mask_ids(mask_ids, palette_rgb)
            overlay = render_overlay(img_rgb, mask_ids, alpha=alpha)

            prefix = filename.split("_")[0]
            Image.fromarray(overlay).save(resolved_assets / f"overlay_{prefix}.png")
            rendered_panels.append((f"{prefix} ({entry.get('note', '')})", img_rgb, mask_vis, overlay))

    # Build multi-row triptych contact sheet (Original | Mask | Overlay)
    contact_sheet_path = resolved_assets / "comma10k_sample_overlays.png"
    if rendered_panels:
        n_rows = len(rendered_panels)
        fig, axes = plt.subplots(
            n_rows, 3, figsize=(15, 3.6 * n_rows), dpi=130, layout="constrained"
        )
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)
        col_titles = ["Original Road Image", "Decoded Semantic Mask", f"Overlay (alpha={alpha})"]
        for row_idx, (label, img_rgb, mask_vis, overlay) in enumerate(rendered_panels):
            for col_idx, arr in enumerate((img_rgb, mask_vis, overlay)):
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
        fig.suptitle(
            "AURA Drive Phase 00 — comma10k Sample Inspection (Original / Mask / Overlay)",
            fontsize=13,
            fontweight="bold",
        )
        fig.savefig(contact_sheet_path, bbox_inches="tight")
        plt.close(fig)

    # Aggregate class distribution percentages & imbalance metrics
    aggregate_ratios: dict[str, float] = {
        cname: (round(cnt / total_pixels, 6) if total_pixels > 0 else 0.0)
        for cname, cnt in aggregate_counts.items()
    }
    nonzero_counts = [c for c in aggregate_counts.values() if c > 0]
    imbalance_ratio = round(max(nonzero_counts) / min(nonzero_counts), 2) if len(nonzero_counts) >= 2 else None

    # Save class distribution chart
    chart_path = resolved_assets / "comma10k_class_distribution.png"
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=130)
    names = list(active_class_names)
    pcts = [aggregate_ratios[n] * 100.0 for n in names]
    bar_colors = [
        tuple(v / 255.0 for v in palette_rgb[cid])
        for cid in sorted(class_names_by_id.keys())
    ]
    bars = ax.barh(names, pcts, color=bar_colors, edgecolor="#222222", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Share of Pixels Across Sample (%)")
    ax.set_title(f"comma10k Representative Sample (n={len(per_sample)}) — Pixel Class Distribution")
    ax.set_xlim(0, max(pcts) * 1.18 if pcts and max(pcts) > 0 else 100)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, pct in zip(bars, pcts):
        ax.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2.0, f"{pct:.2f}%", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)

    # Verify deterministic route-grouped split on the sample filenames
    route_split = group_split_by_route(filenames, val_ratio=0.2, test_ratio=0.2, seed=42)

    valid_count = sum(1 for s in per_sample if s.get("is_valid"))
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(resolved_config),
        "sample_count": len(per_sample),
        "valid_pair_count": valid_count,
        "invalid_pair_count": len(per_sample) - valid_count,
        "total_pixels": total_pixels,
        "total_unknown_pixels": total_unknown_pixels,
        "unknown_pixel_ratio": round(total_unknown_pixels / total_pixels, 8) if total_pixels > 0 else 0.0,
        "aggregate_class_counts": aggregate_counts,
        "aggregate_class_ratios": aggregate_ratios,
        "max_to_min_nonzero_imbalance_ratio": imbalance_ratio,
        "route_grouped_split_demo": {k: len(v) for k, v in route_split.items()},
        "artifacts": {
            "contact_sheet": str(contact_sheet_path),
            "class_distribution_chart": str(chart_path),
        },
        "samples": per_sample,
    }

    json_out = resolved_assets / "comma10k_inspection.json"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Phase 00 comma10k sample pairs and generate overlays")
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs/comma10k_sample.yaml")
    parser.add_argument("--assets-dir", type=Path, default=_REPO_ROOT / "reports/assets")
    parser.add_argument("--alpha", type=float, default=0.45)
    args = parser.parse_args()

    summary = inspect_samples(args.config, args.assets_dir, alpha=args.alpha)
    print("=== AURA DRIVE COMMA10K SAMPLE INSPECTION ===")
    print(f"Valid pairs   : {summary['valid_pair_count']}/{summary['sample_count']}")
    print(f"Total pixels  : {summary['total_pixels']:,} | Unknown pixels: {summary['total_unknown_pixels']:,}")
    print("Class distribution:")
    for cname, ratio in summary["aggregate_class_ratios"].items():
        print(f"  {cname:16s}: {ratio * 100:6.2f}% ({summary['aggregate_class_counts'][cname]:,} px)")
    print(f"Imbalance ratio (max/min non-zero): {summary['max_to_min_nonzero_imbalance_ratio']}x")
    print(f"Contact sheet : {summary['artifacts']['contact_sheet']}")
    print(f"Class chart   : {summary['artifacts']['class_distribution_chart']}")
    return 0 if (summary["sample_count"] > 0 and summary["invalid_pair_count"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
