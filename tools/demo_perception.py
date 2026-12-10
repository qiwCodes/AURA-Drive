"""AURA Drive — Phase 01 Visual Perception Demonstrator CLI (Workstream I).

Produces readable local visual demonstrations using a genuinely trained Phase 01
checkpoint:
- Held-out test-set screenshot panels across multiple visualization modes
  (`dashboard`, `overlay`, `mask`, `confidence`, `road`, `lanes`, `movable`, `side_by_side`)
- Optional Ground-Truth vs. Predicted separation panels (never substituting GT for predictions)
- Recorded video inference demonstration (and an explicit held-out test-frame sequence
  demonstration reel clearly labeled as held-out test frames when testing video processing
  without an external continuous dashcam video).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import torch
from PIL import Image

from inference.engine import SegmentationInferenceEngine
from inference.visualizer import compose_demo_panel
from src.perception.comma10k import decode_mask_rgb, load_rgb_image
from tools.download_comma10k import safe_manifest_path, validate_safe_filename


def _ensure_heldout_manifest(split_json: Path, allow_non_test: bool = False) -> list[dict[str, Any]]:
    if not allow_non_test and split_json.stem.lower() in {"train", "val"}:
        raise ValueError(
            f"Refusing to label {split_json.name!r} as a held-out test demo. Pass test.json."
        )
    raw = json.loads(split_json.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        entries = raw.get("entries")
    else:
        entries = raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"No entries found in split manifest: {split_json}")
    return entries


def _gpu_memory_snapshot() -> dict[str, float | None]:
    if not torch.cuda.is_available():
        return {"cuda_allocated_mib": None, "cuda_reserved_mib": None}
    return {
        "cuda_allocated_mib": round(torch.cuda.memory_allocated() / (1024**2), 2),
        "cuda_reserved_mib": round(torch.cuda.memory_reserved() / (1024**2), 2),
    }


def run_heldout_image_demo(
    checkpoint: Path,
    split_json: Path,
    data_root: Path,
    out_dir: Path,
    modes: tuple[str, ...] = ("dashboard", "overlay", "lanes", "movable", "confidence"),
    num_images: int = 4,
    alpha: float = 0.45,
    device: str = "auto",
    include_gt_comparison: bool = True,
) -> dict[str, Any]:
    entries = _ensure_heldout_manifest(split_json)

    # Pick evenly spaced held-out test frames for unbiased demonstration
    step = max(len(entries) // max(num_images, 1), 1)
    selected = [entries[i] for i in range(0, len(entries), step)][:num_images]

    engine = SegmentationInferenceEngine(checkpoint_path=checkpoint, device=device)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Warmup once on first image so reported latencies represent steady-state execution
    warm_rgb = load_rgb_image(safe_manifest_path(data_root, selected[0]["image_relpath"]))
    _ = engine.predict_rgb(warm_rgb)

    saved_files: list[dict[str, Any]] = []
    for idx, entry in enumerate(selected):
        fname = validate_safe_filename(entry["filename"])
        img_rgb = load_rgb_image(safe_manifest_path(data_root, entry["image_relpath"]))
        gt_ids = None
        if include_gt_comparison and entry.get("mask_relpath"):
            gt_ids, _ = decode_mask_rgb(load_rgb_image(safe_manifest_path(data_root, entry["mask_relpath"])))

        pred = engine.predict_rgb(img_rgb)
        gpu_mem = _gpu_memory_snapshot()
        telemetry = {
            "latency_ms": round(pred.timings_ms["inference_ms"], 2),
            "total_ms": round(pred.timings_ms["total_ms"], 2),
            "fps": round(1000.0 / max(pred.timings_ms["inference_ms"], 1e-3), 1),
            "cuda_allocated_mib": gpu_mem["cuda_allocated_mib"],
            "model": pred.metadata["arch"],
            "input_hw": pred.metadata["input_hw"],
            "mean_confidence": round(pred.mean_confidence, 4),
            "low_confidence_ratio": round(pred.low_confidence_ratio, 4),
            "source_label": f"Held-out test frame: {fname}",
        }

        prefix = fname.split("_")[0]
        # Primary dashboard screenshot (and GT comparison for first 2 frames)
        for mode in modes if idx == 0 else ("dashboard",):
            panel = compose_demo_panel(
                image_rgb=img_rgb,
                prediction=pred,
                mode=mode,
                overlay_alpha=alpha,
                ground_truth_ids=gt_ids if (mode == "dashboard" and include_gt_comparison) else None,
                telemetry=telemetry,
            )
            out_path = out_dir / f"demo_{idx:02d}_{prefix}_{mode}.png"
            Image.fromarray(panel).save(out_path)
            saved_files.append(
                {
                    "filename": fname,
                    "mode": mode,
                    "output_path": str(out_path),
                    "telemetry": telemetry,
                }
            )

    summary = {
        "checkpoint": str(checkpoint),
        "split_json": str(split_json),
        "device": pred.metadata["device"],
        "arch": pred.metadata["arch"],
        "input_hw": pred.metadata["input_hw"],
        "screenshots_generated": len(saved_files),
        "items": saved_files,
    }
    (out_dir / "demo_screenshots_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_heldout_sequence_video_demo(
    checkpoint: Path,
    split_json: Path,
    data_root: Path,
    out_video_path: Path,
    num_frames: int = 30,
    fps: float = 5.0,
    mode: str = "dashboard",
    alpha: float = 0.45,
    device: str = "auto",
) -> dict[str, Any]:
    """Assemble an MP4 from held-out test frames and run `predict_video` end-to-end.

    Clearly documented as a held-out discrete test-frame sequence (NOT a continuous
    recorded dashcam video) used to verify and demonstrate video decoding, inference,
    HUD composition, and MP4 output encoding when no standalone continuous road video
    is bundled locally.
    """
    entries = _ensure_heldout_manifest(split_json)
    step = max(len(entries) // max(num_frames, 1), 1)
    selected = [entries[i] for i in range(0, len(entries), step)][:num_frames]
    if not selected:
        raise ValueError("No held-out frames available to build test sequence clip")

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    input_clip = out_video_path.parent / "heldout_test_sequence_input.mp4"

    first = load_rgb_image(safe_manifest_path(data_root, selected[0]["image_relpath"]))
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(input_clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {input_clip}")
    try:
        for frame_i, entry in enumerate(selected, start=1):
            validate_safe_filename(entry["filename"])
            rgb = load_rgb_image(safe_manifest_path(data_root, entry["image_relpath"]))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.rectangle(bgr, (0, 0), (w, 30), (16, 16, 16), -1)
            cv2.putText(
                bgr,
                f"HELD-OUT TEST FRAME SEQUENCE ({frame_i}/{len(selected)}) - NOT CONTINUOUS ROAD VIDEO",
                (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )
            writer.write(bgr)
    finally:
        writer.release()

    engine = SegmentationInferenceEngine(checkpoint_path=checkpoint, device=device)
    video_telemetry = engine.predict_video(
        video_path=input_clip,
        output_video_path=out_video_path,
        mode=mode,
        overlay_alpha=alpha,
        fps_override=fps,
    )
    if video_telemetry["frames_processed"] != len(selected):
        raise RuntimeError(
            f"Video demo frame count mismatch: expected {len(selected)}, processed {video_telemetry['frames_processed']}"
        )
    video_telemetry["input_kind"] = "heldout_comma10k_test_frame_sequence_not_continuous_video"
    video_telemetry["source_frame_count"] = len(selected)
    video_telemetry["unique_source_images"] = len(selected)
    video_telemetry["cycled_repeats"] = False
    video_telemetry["input_clip_path"] = str(input_clip)
    return video_telemetry


def main() -> int:
    parser = argparse.ArgumentParser(description="AURA Drive Phase 01 Visual Perception Demonstrator")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, default=_REPO_ROOT / "data/processed/splits/test.json")
    parser.add_argument("--data-root", type=Path, default=_REPO_ROOT / "data/raw/comma10k")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "reports/assets/phase01/demo")
    parser.add_argument("--video-input", type=Path, default=None, help="Optional real local road video MP4")
    parser.add_argument("--video-out", type=Path, default=_REPO_ROOT / "experiments/phase01/demo_video_output.mp4")
    parser.add_argument("--mode", type=str, default="dashboard")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--num-images", type=int, default=4)
    parser.add_argument("--seq-frames", type=int, default=30)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    img_summary = run_heldout_image_demo(
        checkpoint=args.checkpoint,
        split_json=args.split_json,
        data_root=args.data_root,
        out_dir=args.out_dir,
        num_images=args.num_images,
        alpha=args.alpha,
        device=args.device,
    )
    print(f"Generated {img_summary['screenshots_generated']} demonstration screenshots in {args.out_dir}")

    if args.video_input is not None:
        engine = SegmentationInferenceEngine(checkpoint_path=args.checkpoint, device=args.device)
        vid_summary = engine.predict_video(
            video_path=args.video_input,
            output_video_path=args.video_out,
            mode=args.mode,
            overlay_alpha=args.alpha,
        )
        vid_summary["input_kind"] = "local_recorded_video"
    else:
        vid_summary = run_heldout_sequence_video_demo(
            checkpoint=args.checkpoint,
            split_json=args.split_json,
            data_root=args.data_root,
            out_video_path=args.video_out,
            num_frames=args.seq_frames,
            mode=args.mode,
            alpha=args.alpha,
            device=args.device,
        )

    summary_path = args.out_dir / "video_demo_telemetry.json"
    summary_path.write_text(json.dumps(vid_summary, indent=2), encoding="utf-8")
    print(
        f"Video demo OK ({vid_summary['input_kind']}): {vid_summary['frames_processed']} frames | "
        f"model_fps={vid_summary.get('model_only_fps')} | e2e_fps={vid_summary.get('end_to_end_fps')} -> {args.video_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
