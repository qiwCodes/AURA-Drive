"""AURA Drive — Phase 01 Augmentation Visual Verification & SSD DataLoader Benchmark.

Generates side-by-side original vs. augmented image-mask overlays (verifying
synchronized geometric transforms, NEAREST mask interpolation, and ignore_index=255
padding preservation) and measures Windows SSD DataLoader throughput across worker counts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.perception.comma10k import ROAD_CLASS_RGB, UNKNOWN_CLASS_ID, decode_mask_rgb, load_rgb_image, render_overlay
from src.perception.dataset import Comma10kSegmentationDataset, build_dataloader, build_transforms
from tools.download_comma10k import safe_manifest_path


def _colorize_mask(mask_ids: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask_ids.shape, 3), dtype=np.uint8)
    for cid, rgb in ROAD_CLASS_RGB.items():
        out[mask_ids == cid] = rgb
    out[mask_ids == UNKNOWN_CLASS_ID] = (255, 255, 0)
    return out


def generate_augmentation_visuals(
    split_json: Path,
    data_root: Path,
    out_path: Path,
    image_hw: tuple[int, int] = (256, 448),
    num_samples: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    entries = json.loads(split_json.read_text(encoding="utf-8"))
    if isinstance(entries, dict) and "entries" in entries:
        entries = entries["entries"]
    picked = entries[:num_samples]
    if not picked:
        raise ValueError(f"No entries found in {split_json}")

    det_tf = build_transforms(image_hw=image_hw, split="val", normalize=False)
    aug_tf = build_transforms(image_hw=image_hw, split="train", normalize=False)
    aug_tf.set_random_seed(seed)

    np.random.seed(seed)
    n_rows = len(picked)
    fig, axes = plt.subplots(n_rows, 4, figsize=(18, 3.2 * n_rows), dpi=120, layout="constrained")
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    titles = [
        "Original Resized (Det)",
        "Original Overlay (Det)",
        "Augmented Image (Train)",
        "Augmented Overlay (Yellow=Ignore255)",
    ]

    valid_ids = {0, 1, 2, 3, 4, UNKNOWN_CLASS_ID}
    phantom_id_count = 0
    for row_idx, entry in enumerate(picked):
        img_path = safe_manifest_path(data_root, entry["image_relpath"])
        msk_path = safe_manifest_path(data_root, entry["mask_relpath"])
        img = load_rgb_image(img_path)
        mask_ids, _ = decode_mask_rgb(load_rgb_image(msk_path))

        det = det_tf(image=img, mask=mask_ids)
        aug = aug_tf(image=img, mask=mask_ids)

        aug_unique = set(np.unique(aug["mask"]).tolist())
        if not aug_unique.issubset(valid_ids):
            phantom_id_count += 1

        det_ov = render_overlay(det["image"], det["mask"], alpha=0.45)
        aug_ov = render_overlay(aug["image"], aug["mask"], alpha=0.45)

        for col_idx, arr in enumerate((det["image"], det_ov, aug["image"], aug_ov)):
            ax = axes[row_idx, col_idx]
            ax.imshow(arr)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(titles[col_idx], fontsize=10.5, fontweight="bold")
            if col_idx == 0:
                ax.text(
                    0.02,
                    0.96,
                    entry["filename"][:20],
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    color="white",
                    fontsize=8,
                    bbox={"facecolor": "black", "alpha": 0.65, "pad": 2},
                )

    fig.suptitle(
        f"AURA Drive Phase 01 — Synchronized Augmentation Alignment Check ({image_hw[0]}x{image_hw[1]})",
        fontsize=13,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "samples_visualized": len(picked),
        "image_hw": list(image_hw),
        "phantom_id_violations": phantom_id_count,
        "output_path": str(out_path),
    }


def benchmark_dataloader_throughput(
    split_json: Path,
    data_root: Path,
    image_hw: tuple[int, int] = (256, 448),
    batch_size: int = 8,
    max_samples: int = 256,
    worker_counts: tuple[int, ...] = (0, 2, 4),
) -> list[dict[str, Any]]:
    entries = json.loads(split_json.read_text(encoding="utf-8"))
    if isinstance(entries, dict) and "entries" in entries:
        entries = entries["entries"]
    subset = entries[:max_samples]
    results: list[dict[str, Any]] = []
    for nw in worker_counts:
        ds = Comma10kSegmentationDataset(subset, data_root=data_root, image_hw=image_hw, split="train")
        loader = build_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=True)
        # Epoch 1 (includes Windows spawn cold-start when num_workers > 0)
        t0 = time.perf_counter()
        n_imgs = 0
        n_batches = 0
        for batch in loader:
            n_imgs += int(batch["image"].shape[0])
            n_batches += 1
        cold_elapsed = time.perf_counter() - t0
        # Epoch 2 (steady-state persistent_workers throughput)
        t1 = time.perf_counter()
        for _ in loader:
            pass
        warm_elapsed = time.perf_counter() - t1
        results.append(
            {
                "num_workers": nw,
                "batch_size": batch_size,
                "image_hw": list(image_hw),
                "samples": n_imgs,
                "batches": n_batches,
                "cold_elapsed_sec": round(cold_elapsed, 3),
                "cold_images_per_sec": round(n_imgs / max(cold_elapsed, 1e-6), 2),
                "warm_elapsed_sec": round(warm_elapsed, 3),
                "warm_images_per_sec": round(n_imgs / max(warm_elapsed, 1e-6), 2),
                "warm_batches_per_sec": round(n_batches / max(warm_elapsed, 1e-6), 2),
            }
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize Phase 01 augmentations and benchmark DataLoader")
    parser.add_argument("--split-json", type=Path, default=_REPO_ROOT / "data/processed/splits/train.json")
    parser.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data/raw/comma10k")
    parser.add_argument("--out-img", type=Path, default=_REPO_ROOT / "reports/assets/phase01/augmentation_alignment.png")
    parser.add_argument("--out-json", type=Path, default=_REPO_ROOT / "reports/assets/phase01/dataloader_benchmark.json")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--max-samples", type=int, default=256)
    args = parser.parse_args()

    vis = generate_augmentation_visuals(
        split_json=args.split_json,
        data_root=args.data_root,
        out_path=args.out_img,
        image_hw=(args.height, args.width),
    )
    bench = benchmark_dataloader_throughput(
        split_json=args.split_json,
        data_root=args.data_root,
        image_hw=(args.height, args.width),
        max_samples=args.max_samples,
    )
    payload = {"visual_check": vis, "throughput_benchmark": bench}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("=== AUGMENTATION & DATALOADER BENCHMARK ===")
    print(f"Visual check: {vis['samples_visualized']} pairs, phantom_id_violations={vis['phantom_id_violations']}")
    for row in bench:
        print(
            f"  workers={row['num_workers']}: cold={row['cold_images_per_sec']} imgs/s ({row['cold_elapsed_sec']}s) | "
            f"warm={row['warm_images_per_sec']} imgs/s ({row['warm_elapsed_sec']}s)"
        )
    return 0 if vis["phantom_id_violations"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
