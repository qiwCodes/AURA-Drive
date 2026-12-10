"""AURA Drive — Phase 02 Temporal Consistency & Confidence Calibration Evaluation (Workstream K).

Evaluates the frozen Phase 01 semantic segmentation model (mobilenet_v3_large_unet @ 384x512)
without overwriting or retraining it:
1. Motion-compensated temporal consistency across continuous 60-second MIT comma2k19 driving
   clips (daylight highway & early-morning low-sun), separating natural camera motion from
   model flicker via Farneback dense optical flow warping strictly over valid in-frame regions.
2. Lane-marking flicker rate, warped per-class IoU stability, and road-mask discontinuities.
3. Exact confidence calibration (15-bin ECE, MCE, Brier score, NLL, and reliability diagram)
   on the strictly held-out Phase 01 comma10k test set (988 unseen frames).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from inference.segmentation_fast import FastSegmentationAdapter
from src.models import build_segmentation_model
from src.perception.comma10k import ROAD_CLASS_NAMES, decode_mask_rgb, load_rgb_image
from tools.download_comma10k import safe_manifest_path
from training.trainer import cuda_autocast

FROZEN_PHASE01_SHA256 = "b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f"


def load_trusted_phase01_adapter(
    checkpoint_path: Path,
    device: str,
    *,
    expected_sha256: str | None = FROZEN_PHASE01_SHA256,
) -> FastSegmentationAdapter:
    """Load Phase 01 checkpoint using weights_only=True and mandatory SHA-256 verification."""
    ckpt_path = Path(checkpoint_path).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Phase 01 checkpoint not found: {ckpt_path}")
    if expected_sha256 is not None:
        actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        if actual_sha.lower() != expected_sha256.lower():
            raise RuntimeError(
                f"Phase 01 checkpoint SHA-256 mismatch for {ckpt_path}: expected {expected_sha256}, got {actual_sha}"
            )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError("Invalid Phase 01 checkpoint schema")
    arch = str(payload["arch"])
    class_names = tuple(payload["class_names"])
    input_hw = tuple(int(v) for v in payload["image_hw"])
    model = build_segmentation_model(arch, int(payload["num_classes"]), pretrained=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return FastSegmentationAdapter(
        device=device,
        input_hw=input_hw,
        amp_fp16=True,
        compute_confidence=True,
        model=model,
        arch=arch,
        class_names=class_names,
    )


def compute_lane_flicker_rate(
    mask_small: np.ndarray, warped_prev: np.ndarray, valid: np.ndarray, lane_class_id: int = 1, min_union: int = 20
) -> float | None:
    """Compute bounded [0, 1] lane-marking flicker strictly inside valid warp pixels."""
    lane_union = ((mask_small == lane_class_id) | (warped_prev == lane_class_id)) & valid
    lane_union_cnt = int(np.count_nonzero(lane_union))
    if lane_union_cnt < min_union:
        return None
    lane_flip = int(np.count_nonzero(((mask_small == lane_class_id) ^ (warped_prev == lane_class_id)) & valid))
    return lane_flip / lane_union_cnt


def _warp_mask_with_flow(prev_mask: np.ndarray, flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warp prev_mask (t-1) into frame t coordinates using backward flow (t -> t-1)."""
    h, w = prev_mask.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]
    valid = (map_x >= 0.0) & (map_x <= (w - 1.0)) & (map_y >= 0.0) & (map_y <= (h - 1.0))
    warped = cv2.remap(
        prev_mask.astype(np.uint8),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    valid &= warped != 255
    return warped, valid


def evaluate_video_temporal_stability(
    adapter: FastSegmentationAdapter,
    video_path: Path,
    clip_name: str,
    max_frames: int = 300,
    stride: int = 1,
    flow_hw: tuple[int, int] = (240, 320),
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")

    raw_agreements: list[float] = []
    warped_agreements: list[float] = []
    warped_road_ious: list[float] = []
    warped_lane_ious: list[float] = []
    warped_movable_ious: list[float] = []
    lane_flicker_rates: list[float] = []
    road_ratio_deltas: list[float] = []
    mean_confs: list[float] = []
    valid_warp_ratios: list[float] = []

    prev_gray: np.ndarray | None = None
    prev_mask_small: np.ndarray | None = None
    prev_road_ratio: float | None = None
    processed = 0
    frame_idx = 0

    try:
        while processed < max_frames:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pred = adapter.predict_frame(rgb, frame_id=frame_idx, timestamp=frame_idx * 0.05, compute_confidence=True)
            assert pred.class_mask is not None
            mask = pred.class_mask
            mean_confs.append(float(pred.confidence_summary.get("mean_confidence", 0.0)))
            road_ratio = float(np.mean(mask == 0))

            gray = cv2.cvtColor(cv2.resize(rgb, flow_hw[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            mask_small = cv2.resize(mask, flow_hw[::-1], interpolation=cv2.INTER_NEAREST)

            if prev_gray is not None and prev_mask_small is not None and prev_road_ratio is not None:
                # Compute backward optical flow from current gray (t) to previous gray (t-1)
                flow = cv2.calcOpticalFlowFarneback(
                    gray, prev_gray, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                )
                warped_prev, valid = _warp_mask_with_flow(prev_mask_small, flow)
                valid_count = int(np.count_nonzero(valid))
                valid_warp_ratios.append(valid_count / valid.size)

                if valid_count > 0:
                    # Compare raw vs motion-compensated strictly on identical valid pixels and frame pairs
                    raw_agree = float(np.mean(mask_small[valid] == prev_mask_small[valid]))
                    raw_agreements.append(raw_agree)
                    w_agree = float(np.mean(mask_small[valid] == warped_prev[valid]))
                    warped_agreements.append(w_agree)

                    for cid, bucket in ((0, warped_road_ious), (1, warped_lane_ious), (3, warped_movable_ious)):
                        a = (mask_small == cid) & valid
                        b = (warped_prev == cid) & valid
                        union = int(np.count_nonzero(a | b))
                        if union >= 20:
                            inter = int(np.count_nonzero(a & b))
                            bucket.append(inter / union)

                    flicker = compute_lane_flicker_rate(mask_small, warped_prev, valid, lane_class_id=1, min_union=20)
                    if flicker is not None:
                        lane_flicker_rates.append(flicker)

                road_ratio_deltas.append(abs(road_ratio - prev_road_ratio))

            prev_gray = gray
            prev_mask_small = mask_small
            prev_road_ratio = road_ratio
            processed += 1
            frame_idx += 1
    finally:
        cap.release()

    def _stat(vals: list[float]) -> dict[str, float | int]:
        if not vals:
            return {"count": 0, "mean": 0.0, "p50": 0.0, "p05": 0.0, "p95": 0.0}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(vals)),
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "p05": round(float(np.percentile(a, 5)), 4),
            "p50": round(float(np.percentile(a, 50)), 4),
            "p95": round(float(np.percentile(a, 95)), 4),
        }

    road_spikes = sum(1 for d in road_ratio_deltas if d > 0.02)
    return {
        "clip_name": clip_name,
        "video_path": str(video_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
        "frames_evaluated": processed,
        "frame_stride": stride,
        "flow_eval_hw": list(flow_hw),
        "valid_warp_correspondence_ratio": _stat(valid_warp_ratios),
        "raw_unaligned_pixel_agreement": _stat(raw_agreements),
        "motion_compensated_pixel_agreement": _stat(warped_agreements),
        "motion_compensation_gain_pp": round(
            100.0 * (float(np.mean(warped_agreements)) - float(np.mean(raw_agreements))), 3
        ) if warped_agreements else 0.0,
        "warped_road_iou": _stat(warped_road_ious),
        "warped_lane_markings_iou": _stat(warped_lane_ious),
        "warped_movable_iou": _stat(warped_movable_ious),
        "lane_marking_flicker_rate": _stat(lane_flicker_rates),
        "road_mask_area_delta": _stat(road_ratio_deltas),
        "road_discontinuity_spikes_gt_2pp": int(road_spikes),
        "mean_softmax_confidence": _stat(mean_confs),
    }


def _native_softmax_probs(adapter: FastSegmentationAdapter, img_rgb: np.ndarray) -> np.ndarray:
    """Compute native model-resolution softmax probabilities (C, H_model, W_model) with zero resampling."""
    resized = img_rgb
    if img_rgb.shape[:2] != adapter.input_hw:
        resized = cv2.resize(img_rgb, adapter.input_hw[::-1], interpolation=cv2.INTER_LINEAR)
    with torch.inference_mode():
        if adapter.device.type == "cuda":
            if not resized.flags.c_contiguous or not resized.flags.writeable:
                resized = resized.copy(order="C")
            tensor = torch.from_numpy(resized).to(adapter.device, non_blocking=True).permute(2, 0, 1)
            tensor = tensor.float(memory_format=torch.contiguous_format).div_(255.0)
            tensor.sub_(adapter._mean_t).div_(adapter._std_t)
        else:
            norm = resized.astype(np.float32) / np.float32(255.0)
            norm = (norm - adapter._mean) / adapter._std
            tensor = torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1)))
        with cuda_autocast(adapter.amp_fp16):
            logits = adapter.model(tensor.unsqueeze(0))
        probs = logits[0].softmax(dim=0, dtype=torch.float32).cpu().numpy()
    return probs


def evaluate_segmentation_calibration(
    adapter: FastSegmentationAdapter,
    test_split_json: Path,
    data_root: Path,
    max_samples: int = 250,
    num_bins: int = 15,
) -> dict[str, Any]:
    """Compute exact 15-bin ECE, MCE, Brier score, and NLL on native model-resolution softmax outputs."""
    raw = json.loads(test_split_json.read_text(encoding="utf-8"))
    entries = raw["entries"] if isinstance(raw, dict) else raw
    step = max(len(entries) // max_samples, 1)
    selected = entries[::step][:max_samples]

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_counts = np.zeros(num_bins, dtype=np.int64)
    bin_conf_sum = np.zeros(num_bins, dtype=np.float64)
    bin_acc_sum = np.zeros(num_bins, dtype=np.float64)

    total_pixels = 0
    brier_sum = 0.0
    nll_sum = 0.0
    correct_sum = 0

    for entry in selected:
        img_rgb = load_rgb_image(safe_manifest_path(data_root, entry["image_relpath"]))
        gt_mask, _ = decode_mask_rgb(load_rgb_image(safe_manifest_path(data_root, entry["mask_relpath"])))
        probs_native = _native_softmax_probs(adapter, img_rgb)  # (C, H_model, W_model)

        h_eval, w_eval = probs_native.shape[1:]
        gt_small = cv2.resize(gt_mask, (w_eval, h_eval), interpolation=cv2.INTER_NEAREST)

        valid = gt_small < len(ROAD_CLASS_NAMES)
        gt_v = gt_small[valid].astype(np.int64)
        n_px = int(gt_v.size)
        if n_px == 0:
            continue
        p_v = probs_native[:, valid]  # (C, N)
        conf_v = p_v.max(axis=0)
        pred_v = p_v.argmax(axis=0)
        acc_v = (pred_v == gt_v).astype(np.float64)

        total_pixels += n_px
        correct_sum += int(acc_v.sum())

        p_true = p_v[gt_v, np.arange(n_px)]
        brier_sum += float(np.sum(np.sum(p_v * p_v, axis=0) - 2.0 * p_true + 1.0))
        nll_sum += float(np.sum(-np.log(np.clip(p_true, 1e-7, 1.0))))

        bin_idx = np.clip(np.digitize(conf_v, bin_edges[1:-1], right=True), 0, num_bins - 1)
        for b in range(num_bins):
            m = bin_idx == b
            c = int(np.count_nonzero(m))
            if c > 0:
                bin_counts[b] += c
                bin_conf_sum[b] += float(conf_v[m].sum())
                bin_acc_sum[b] += float(acc_v[m].sum())

    if total_pixels == 0:
        return {
            "samples_evaluated": len(selected),
            "total_valid_pixels": 0,
            "overall_accuracy": None,
            "mean_confidence": None,
            "ece_15bin": None,
            "mce_15bin": None,
            "multiclass_brier_score": None,
            "nll": None,
            "bins": [],
        }

    ece = 0.0
    mce = 0.0
    bins_out = []
    for b in range(num_bins):
        cnt = int(bin_counts[b])
        if cnt > 0:
            avg_conf = bin_conf_sum[b] / cnt
            avg_acc = bin_acc_sum[b] / cnt
            gap = abs(avg_acc - avg_conf)
            ece += (cnt / total_pixels) * gap
            mce = max(mce, gap)
        else:
            avg_conf = avg_acc = gap = None
        bins_out.append({
            "bin_index": b,
            "lower": round(float(bin_edges[b]), 4),
            "upper": round(float(bin_edges[b + 1]), 4),
            "count": cnt,
            "avg_confidence": round(avg_conf, 5) if avg_conf is not None else None,
            "empirical_accuracy": round(avg_acc, 5) if avg_acc is not None else None,
            "abs_gap": round(gap, 5) if gap is not None else None,
        })

    return {
        "samples_evaluated": len(selected),
        "total_valid_pixels": total_pixels,
        "overall_accuracy": round(correct_sum / total_pixels, 5),
        "mean_confidence": round(float(bin_conf_sum.sum() / total_pixels), 5),
        "ece_15bin": round(float(ece), 5),
        "mce_15bin": round(float(mce), 5),
        "multiclass_brier_score": round(float(brier_sum / total_pixels), 5),
        "nll": round(float(nll_sum / total_pixels), 5),
        "bins": bins_out,
    }


def _plot_calibration_and_temporal(calib: dict[str, Any], clips: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=140)

    # Reliability diagram
    confs = [b["avg_confidence"] for b in calib["bins"] if b["avg_confidence"] is not None]
    accs = [b["empirical_accuracy"] for b in calib["bins"] if b["empirical_accuracy"] is not None]
    axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfect calibration")
    axes[0].plot(confs, accs, "o-", color="#38bdf8", linewidth=2, label="Phase 01 Seg (Raw Softmax)")
    axes[0].fill_between(confs, accs, confs, color="#f43f5e", alpha=0.18, label=f"ECE={calib['ece_15bin']:.4f}")
    axes[0].set_xlabel("Predicted Max-Softmax Confidence")
    axes[0].set_ylabel("Empirical Pixel Accuracy")
    axes[0].set_title(f"Held-Out comma10k Calibration (Brier={calib['multiclass_brier_score']:.4f})")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Temporal consistency comparison across clips
    names = [c["clip_name"] for c in clips]
    x = np.arange(len(names))
    w = 0.22
    raw_a = [c["raw_unaligned_pixel_agreement"]["mean"] for c in clips]
    warp_a = [c["motion_compensated_pixel_agreement"]["mean"] for c in clips]
    lane_iou = [c["warped_lane_markings_iou"]["mean"] for c in clips]
    flicker = [c["lane_marking_flicker_rate"]["mean"] for c in clips]

    axes[1].bar(x - 1.5 * w, raw_a, w, label="Raw Pixel Agree", color="#94a3b8")
    axes[1].bar(x - 0.5 * w, warp_a, w, label="Flow-Warped Agree", color="#22c55e")
    axes[1].bar(x + 0.5 * w, lane_iou, w, label="Warped Lane IoU", color="#38bdf8")
    axes[1].bar(x + 1.5 * w, flicker, w, label="Lane Flicker Rate", color="#f97316")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Phase 01 Model Temporal Stability (Continuous comma2k19)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("AURA Drive Phase 02 — Segmentation Temporal Consistency & Confidence Calibration", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase 01 segmentation temporal stability and confidence calibration")
    parser.add_argument("--checkpoint", type=Path, default=_REPO_ROOT / "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--calib-samples", type=int, default=250)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "reports/assets/phase02")
    args = parser.parse_args()

    engine = load_trusted_phase01_adapter(args.checkpoint, device=args.device)

    clips_spec = [
        ("comma2k19_day_highway", _REPO_ROOT / "data/raw/phase02/videos/comma2k19_day_highway/video.mp4"),
        ("comma2k19_dawn_highway", _REPO_ROOT / "data/raw/phase02/videos/comma2k19_dawn_highway/video.mp4"),
    ]
    clip_results = []
    for cname, vpath in clips_spec:
        print(f"=== Temporal stability on {cname} ({args.max_frames} frames) ===", flush=True)
        res = evaluate_video_temporal_stability(engine, vpath, cname, max_frames=args.max_frames)
        clip_results.append(res)
        print(
            f"  raw_agree={res['raw_unaligned_pixel_agreement']['mean']:.4f}, "
            f"warped_agree={res['motion_compensated_pixel_agreement']['mean']:.4f} "
            f"(+{res['motion_compensation_gain_pp']} pp), "
            f"warped_lane_iou={res['warped_lane_markings_iou']['mean']:.4f}, "
            f"lane_flicker={res['lane_marking_flicker_rate']['mean']:.4f}",
            flush=True,
        )

    print(f"=== Confidence calibration on held-out comma10k test ({args.calib_samples} frames) ===", flush=True)
    calib = evaluate_segmentation_calibration(
        engine,
        _REPO_ROOT / "data/processed/splits/test.json",
        _REPO_ROOT / "data/raw/comma10k",
        max_samples=args.calib_samples,
    )
    print(
        f"  acc={calib['overall_accuracy']:.4f}, mean_conf={calib['mean_confidence']:.4f}, "
        f"ECE={calib['ece_15bin']:.5f}, MCE={calib['mce_15bin']:.5f}, Brier={calib['multiclass_brier_score']:.5f}",
        flush=True,
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase01_checkpoint": str(args.checkpoint),
        "device": args.device,
        "continuous_video_temporal_stability": clip_results,
        "heldout_comma10k_confidence_calibration": calib,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "temporal_consistency_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _plot_calibration_and_temporal(calib, clip_results, args.out_dir / "temporal_and_calibration.png")
    print(f"Saved temporal & calibration evidence to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
