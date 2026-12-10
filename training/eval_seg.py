"""Evaluate a frozen segmentation checkpoint and render failure analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch import nn
from torch.utils.data import DataLoader, Subset

from inference.visualizer import colorize_mask, render_segmentation_overlay
from src.models import SegmentationMetrics, WeightedCEDiceLoss, build_segmentation_model, compute_majority_baseline, count_parameters
from src.perception.dataset import Comma10kSegmentationDataset, build_dataloader
from training.trainer import cuda_autocast, load_checkpoint, load_checkpoint_weights, load_split_entries, resolve_device, write_json


def _batch_logits(
    model: nn.Module, images: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, amp: bool,
) -> torch.Tensor:
    images = (images.to(mean.device, non_blocking=amp) - mean) / std
    with cuda_autocast(amp):
        return model(images)


def _rank_examples(samples: list[dict], num_examples: int) -> tuple[list[dict], dict[str, list[dict]]]:
    ranked = sorted(samples, key=lambda sample: (-sample["mean_iou"], sample["sample_index"]))
    middle = median(sample["mean_iou"] for sample in ranked)
    typical = sorted(ranked, key=lambda sample: (abs(sample["mean_iou"] - middle), sample["sample_index"]))
    worst = sorted(ranked, key=lambda sample: (sample["mean_iou"], sample["sample_index"]))
    return ranked, {"best": ranked[:num_examples], "typical": typical[:num_examples], "worst": worst[:num_examples]}


@torch.no_grad()
def _score_samples(
    loader: DataLoader,
    model: nn.Module,
    loss_fn: WeightedCEDiceLoss,
    names: tuple[str, ...],
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[dict, list[dict]]:
    amp = mean.device.type == "cuda"
    aggregate = SegmentationMetrics(len(names), names, loss_fn.ignore_index)
    per_sample = SegmentationMetrics(len(names), names, loss_fn.ignore_index)
    samples = []
    total_loss = 0.0
    for batch in loader:
        logits = _batch_logits(model, batch["image"], mean, std, amp)
        loss = loss_fn(logits, batch["mask"].to(mean.device, non_blocking=amp))
        predicted = logits.argmax(dim=1).cpu()
        aggregate.update(predicted, batch["mask"])
        total_loss += loss.item() * len(predicted)
        for ids, target, filename, route_id in zip(
            predicted, batch["mask"], batch["filename"], batch["route_id"], strict=True,
        ):
            per_sample.reset()
            per_sample.update(ids, target)
            scores = per_sample.compute()
            samples.append({
                "sample_index": len(samples),
                "filename": filename,
                "route_id": route_id,
                "mean_iou": scores["mean_iou"],
                "per_class_iou": scores["per_class_iou"],
            })
    result = aggregate.compute()
    result["loss"] = total_loss / len(samples)
    if not np.isfinite(result["loss"]):
        raise FloatingPointError("Non-finite evaluation loss")
    return result, samples


@torch.no_grad()
def _get_example_images(
    loader: DataLoader, indices: list[int], model: nn.Module, mean: torch.Tensor, std: torch.Tensor,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    images = {}
    idx = iter(indices)
    for batch in loader:
        logits = _batch_logits(model, batch["image"], mean, std, mean.device.type == "cuda")
        predicted = logits.argmax(dim=1).to(torch.uint8).cpu().numpy()
        originals = (batch["image"].permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
        for original, target, ids in zip(originals, batch["mask"].numpy(), predicted, strict=True):
            images[next(idx)] = (
                original, colorize_mask(target), colorize_mask(ids), render_segmentation_overlay(original, ids),
            )
    return images


def _plot_confusion_matrix(matrix: list[list[int]], names: tuple[str, ...], path: Path) -> None:
    counts = np.asarray(matrix)
    support = counts.sum(axis=1, keepdims=True)
    ratios = np.divide(counts, support, out=np.zeros(counts.shape, dtype=np.float64), where=support != 0)
    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    heatmap = axis.imshow(ratios, cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(heatmap, ax=axis, format="{x:.0%}", label="Share of ground truth class")
    labels = [name.replace("_", " ") for name in names]
    axis.set_xticks(range(len(names)), labels, rotation=25, ha="right")
    axis.set_yticks(range(len(names)), labels)
    axis.set(xlabel="Predicted class", ylabel="Ground truth class", title="Confusion matrix")
    for row, column in np.ndindex(counts.shape):
        fraction = ratios[row, column]
        axis.text(column, row, f"{fraction:.1%}\n{counts[row, column]:,}",
                  ha="center", va="center", color="white" if fraction >= 0.55 else "black")
    figure.savefig(path, dpi=150)


def _plot_per_class(metrics: dict, names: tuple[str, ...], path: Path) -> None:
    figure = Figure(figsize=(9, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    classes = np.arange(len(names))
    width = 0.19
    for i, (metric, label) in enumerate((
        ("iou", "IoU"), ("dice", "Dice/F1"), ("precision", "Precision"), ("recall", "Recall"),
    )):
        axis.bar(classes + (i - 1.5) * width, [metrics[f"per_class_{metric}"][name] for name in names],
                 width, label=label)
    axis.set_xticks(classes, [name.replace("_", " ") for name in names])
    axis.set(ylabel="Score", ylim=(0, 1.05), title="Segmentation metrics by class")
    axis.legend(ncols=4)
    figure.savefig(path, dpi=150)


def _plot_examples(samples: list[dict], images: dict[int, tuple], title: str, path: Path) -> None:
    figure = Figure(figsize=(12, 2.6 * len(samples) + 0.5), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"{title.title()} examples by per-sample mIoU")
    grid = figure.add_gridspec(2 * len(samples), 4, height_ratios=[0.2, 1] * len(samples))
    headers = ("Original", "Ground truth mask", "Predicted mask", "Prediction overlay")
    for row, sample in enumerate(samples):
        annotation = figure.add_subplot(grid[2 * row, :])
        annotation.set_axis_off()
        iou = sample["per_class_iou"]
        annotation.text(
            0, 0.5, f"{sample['filename']}  |  mIoU {sample['mean_iou']:.3f}  |  "
            f"Lane IoU {iou['lane_markings']:.3f}  |  Movable IoU {iou['movable']:.3f}",
            va="center", fontsize=9,
        )
        for column, (image, label) in enumerate(zip(images[sample["sample_index"]], headers, strict=True)):
            axis = figure.add_subplot(grid[2 * row + 1, column])
            axis.imshow(image, interpolation="nearest")
            axis.set_title(label, fontsize=10)
            axis.set_axis_off()
    figure.savefig(path, dpi=130)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    split_json: str | Path,
    data_root: str | Path,
    out_dir: str | Path,
    split_name: str = "test",
    batch_size: int = 8,
    num_workers: int = 4,
    num_examples: int = 6,
    device: str = "auto",
    max_samples: int | None = None,
) -> dict:
    """Score an explicit data split and save metrics, plots, and ranked example sheets."""
    for name, value, minimum in (("batch_size", batch_size, 1), ("num_workers", num_workers, 0),
                                 ("num_examples", num_examples, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    checkpoint_path = Path(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path)
    target_device = resolve_device(device)
    names = tuple(checkpoint["class_names"])
    model = build_segmentation_model(checkpoint["arch"], checkpoint["num_classes"], pretrained=False)
    load_checkpoint_weights(model, checkpoint)
    model.to(target_device).eval()
    mean = torch.tensor(checkpoint["imagenet_mean"], dtype=torch.float32, device=target_device).reshape(1, 3, 1, 1)
    std = torch.tensor(checkpoint["imagenet_std"], dtype=torch.float32, device=target_device).reshape(1, 3, 1, 1)
    train_config = checkpoint["train_config"]
    loss_fn = WeightedCEDiceLoss(
        len(names), checkpoint["class_weights"], checkpoint["ignore_index"],
        ce_weight=train_config.get("ce_weight", 0.5), dice_weight=train_config.get("dice_weight", 0.5),
    ).to(target_device)
    entries = load_split_entries(split_json, split_name, max_samples)
    dataset = Comma10kSegmentationDataset(entries, data_root, checkpoint["image_hw"], split="test", normalize=False)
    loader = build_dataloader(dataset, batch_size, False, num_workers, target_device.type == "cuda")
    started = perf_counter()
    metrics, samples = _score_samples(loader, model, loss_fn, names, mean, std)
    inference_elapsed = perf_counter() - started
    del loader
    baseline = compute_majority_baseline(metrics["per_class_support"], names)
    ranked, examples = _rank_examples(samples, num_examples)
    result = {
        **metrics,
        "majority_baseline": baseline,
        "baseline_comparison": {
            f"{metric}_delta": metrics[metric] - baseline[metric]
            for metric in ("mean_iou", "mean_dice", "pixel_accuracy")
        },
        "split_name": split_name,
        "checkpoint_path": str(checkpoint_path),
        "device": str(target_device),
        "image_hw": checkpoint["image_hw"],
        "model_parameters": count_parameters(model),
        "checkpoint_size_mb": checkpoint_path.stat().st_size / 1_000_000,
        "eval_elapsed_sec": inference_elapsed,
        "samples_evaluated": len(samples),
        "per_sample_metrics": ranked,
        "examples": examples,
    }
    selected = sorted({sample["sample_index"] for group in examples.values() for sample in group})
    # Keep image memory proportional to the selected examples instead of the entire split.
    example_loader = build_dataloader(Subset(dataset, selected), batch_size, False, num_workers=0, pin_memory=False)
    images = _get_example_images(example_loader, selected, model, mean, std)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_confusion_matrix(metrics["confusion_matrix"], names, out_dir / "confusion_matrix.png")
    _plot_per_class(metrics, names, out_dir / "per_class_metrics.png")
    for kind, group in examples.items():
        _plot_examples(group, images, kind, out_dir / f"examples_{kind}.png")
    write_json(out_dir / "eval_metrics.json", result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", dest="checkpoint_path", type=Path, required=True, help="Trusted local checkpoint")
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split-name", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-examples", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args(argv)
    try:
        result = evaluate_checkpoint(**vars(args))
    except (OSError, ValueError, FloatingPointError) as exc:
        parser.error(str(exc))
    print(f"{result['split_name']} | {result['samples_evaluated']} samples | mIoU {result['mean_iou']:.4f} | "
          f"Majority baseline mIoU {result['majority_baseline']['mean_iou']:.4f}")
    print(f"Evaluation artifacts {args.out_dir}")


if __name__ == "__main__":
    main()
