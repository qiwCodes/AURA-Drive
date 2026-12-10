"""Train comma10k segmentation models and persist versioned checkpoints."""

from __future__ import annotations

import json
import logging
import math
import os
import pickle
import random
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from operator import index
from pathlib import Path
from time import perf_counter
from typing import BinaryIO

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.models import (
    SUPPORTED_ARCHITECTURES,
    SegmentationMetrics,
    WeightedCEDiceLoss,
    build_segmentation_model,
    compute_class_weights_from_counts,
)
from src.perception.comma10k import ROAD_CLASS_NAMES, UNKNOWN_CLASS_ID, decode_mask_rgb, load_rgb_image

CHECKPOINT_SCHEMA_VERSION = "aura_drive_seg_v1"
_CHECKPOINT_KEYS = frozenset({
    "schema_version", "arch", "num_classes", "ignore_index", "image_hw", "class_names",
    "imagenet_mean", "imagenet_std", "pretrained_backbone", "epoch", "best_val_miou",
    "epochs_without_improvement", "class_weights", "train_config", "model_state_dict",
    "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict",
})
_LOG = logging.getLogger(__name__)
_MIB = 1024**2


def validate_image_hw(image_hw: tuple[int, int] | list[int]) -> tuple[int, int]:
    try:
        height, width = map(index, image_hw)
    except (TypeError, ValueError) as exc:
        raise ValueError("image_hw must contain two positive integers (height, width)") from exc
    if height <= 0 or width <= 0:
        raise ValueError("image_hw must contain two positive integers (height, width)")
    return height, width


def resolve_device(device: str) -> torch.device:
    if device not in {"auto", "cuda", "cpu"}:
        raise ValueError("device must be 'auto', 'cuda', or 'cpu'")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch environment")
    return torch.device(device)


def cuda_autocast(enabled: bool) -> torch.amp.autocast:
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=enabled)


def load_checkpoint(path: str | Path) -> dict:
    """Read a trusted local training checkpoint and validate the Phase 01 schema."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except (EOFError, OSError, RuntimeError, ValueError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Could not load checkpoint {path}: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint must contain a dict: {path}")
    version = checkpoint.get("schema_version")
    if not isinstance(version, str) or version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema_version: {version!r}")
    missing = _CHECKPOINT_KEYS - checkpoint.keys()
    if missing:
        raise ValueError(f"Checkpoint is missing required keys: {', '.join(sorted(missing))}")
    if not isinstance(checkpoint["arch"], str) or checkpoint["arch"] not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported checkpoint architecture: {checkpoint['arch']!r}")
    class_names = checkpoint["class_names"]
    if (
        not isinstance(class_names, (tuple, list))
        or any(not isinstance(name, str) for name in class_names)
        or tuple(class_names) != ROAD_CLASS_NAMES
        or type(checkpoint["num_classes"]) is not int
        or checkpoint["num_classes"] != len(ROAD_CLASS_NAMES)
        or type(checkpoint["ignore_index"]) is not int
        or checkpoint["ignore_index"] != UNKNOWN_CLASS_ID
    ):
        raise ValueError("Checkpoint classes and ignore_index must match the comma10k road palette")
    checkpoint["image_hw"] = validate_image_hw(checkpoint["image_hw"])
    for key in ("imagenet_mean", "imagenet_std"):
        values = checkpoint[key]
        if (not isinstance(values, (tuple, list)) or len(values) != 3
                or any(not isinstance(value, (float, int)) or not math.isfinite(value) for value in values)
                or (key == "imagenet_std" and min(values) <= 0)):
            raise ValueError(f"Checkpoint {key} must contain three valid normalization values")
    for key in ("train_config", "model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict"):
        if not isinstance(checkpoint[key], dict):
            raise ValueError(f"Checkpoint {key} must be a dict")
    for key in ("epoch", "epochs_without_improvement"):
        if type(checkpoint[key]) is not int or checkpoint[key] < 0:
            raise ValueError(f"Checkpoint {key} must be a non-negative integer")
    best = checkpoint["best_val_miou"]
    if not isinstance(best, (int, float)) or not 0 <= best <= 1:
        raise ValueError("Checkpoint best_val_miou must be in [0, 1]")
    if not isinstance(checkpoint["pretrained_backbone"], bool):
        raise ValueError("Checkpoint pretrained_backbone must be a boolean")
    try:
        weights = torch.as_tensor(checkpoint["class_weights"], dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("Checkpoint class_weights must contain one weight per class") from exc
    if weights.shape != (len(ROAD_CLASS_NAMES),) or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Checkpoint class_weights must contain one finite non-negative weight per class")
    checkpoint["class_weights"] = weights
    return checkpoint


def load_checkpoint_weights(model: nn.Module, checkpoint: dict) -> None:
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Checkpoint model_state_dict is incompatible with {checkpoint['arch']}") from exc


def load_split_entries(path: str | Path, split_name: str, max_samples: int | None = None) -> list[dict]:
    """Read a per-split manifest or select a split from an aggregate manifest."""
    split_names = {"train", "val", "test"}
    if split_name not in split_names:
        raise ValueError("split_name must be 'train', 'val', or 'test'")
    if max_samples is not None and (type(max_samples) is not int or max_samples <= 0):
        raise ValueError("max_samples must be a positive integer")
    path = Path(path)
    entries = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(entries, dict):
        splits = entries.get("splits", entries)
        entries = splits.get(split_name, entries.get("entries")) if isinstance(splits, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"Expected a list of {split_name} samples in {path}")
    if path.stem in split_names and path.stem != split_name:
        raise ValueError(f"Manifest {path.name} does not match the requested {split_name} split")
    if not entries:
        raise ValueError(f"The {split_name} split is empty: {path}")
    return entries[:max_samples]


def _atomic_write(path: Path, write: Callable[[BinaryIO], object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            write(temp)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_json(path: Path, data: dict | list) -> None:
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(payload))


def _train_class_counts(entries: list[dict], data_root: Path, summary_path: Path) -> dict[str, int]:
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        summary = {}
    split_counts = summary.get("per_split_class_pixel_counts", {}) if isinstance(summary, dict) else None
    if not isinstance(split_counts, dict):
        raise ValueError(f"Expected per-split class pixel counts in {summary_path}")
    train_counts = split_counts.get("train")
    if train_counts is not None:
        if not isinstance(train_counts, dict) or any(type(count) is not int or count < 0 for count in train_counts.values()):
            raise ValueError(f"Invalid training class pixel counts in {summary_path}")
        return {name: train_counts.get(name, 0) for name in ROAD_CLASS_NAMES}

    counts = dict.fromkeys(ROAD_CLASS_NAMES, 0)
    unknown_pixels = 0
    for entry in entries:
        sample_counts = entry.get("class_pixel_counts")
        if sample_counts is None:
            # Dataset construction already confined these paths to data_root.
            _, stats = decode_mask_rgb(load_rgb_image(data_root / entry["mask_relpath"]))
            sample_counts = stats["class_pixel_counts"]
            unknown_pixels += stats["unknown_pixel_count"]
        for name in counts:
            value = sample_counts.get(name, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid {name} pixel count for {entry['filename']}")
            counts[name] += value
    if unknown_pixels:
        _LOG.info("Excluded %d unknown mask pixels from training class weights", unknown_pixels)
    return counts


def _seed_everything(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _gpu_used_mib(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=3,
        )
        ordinal = torch.cuda.current_device()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible and all(part.strip().isdigit() for part in visible.split(",")):
            ordinal = int(visible.split(",")[ordinal])
        return int(result.stdout.splitlines()[ordinal].strip())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


@dataclass(frozen=True)
class TrainingConfig:
    data_root: Path
    splits_dir: Path
    output_dir: Path
    checkpoint_dir: Path
    stage: str = "smoke"
    arch: str = "mobilenet_v3_large_unet"
    num_classes: int = len(ROAD_CLASS_NAMES)
    ignore_index: int = UNKNOWN_CLASS_ID
    pretrained: bool = True
    image_hw: tuple[int, int] = (256, 448)
    batch_size: int = 4
    grad_accum_steps: int = 4
    num_workers: int = 4
    pin_memory: bool = True
    weight_method: str = "sqrt_inv_freq"
    max_class_weight: float = 8.0
    ce_weight: float = 0.5
    dice_weight: float = 0.5
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float | None = 1.0
    min_lr: float = 1e-5
    amp_fp16: bool = True
    epochs: int = 2
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    disable_augmentation: bool = False
    patience: int | None = None
    min_delta_miou: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        for field in ("data_root", "splits_dir", "output_dir", "checkpoint_dir"):
            object.__setattr__(self, field, Path(getattr(self, field)))
        object.__setattr__(self, "image_hw", validate_image_hw(self.image_hw))
        if self.num_classes != len(ROAD_CLASS_NAMES) or self.ignore_index != UNKNOWN_CLASS_ID:
            raise ValueError("Training requires the five comma10k road classes and ignore_index=255")
        for name in ("batch_size", "grad_accum_steps", "epochs", "num_workers", "seed", "patience"):
            value = getattr(self, name)
            minimum = 1 if name in {"batch_size", "grad_accum_steps", "epochs"} else 0
            if name == "patience" and value is None:
                continue
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**32:
            raise ValueError("seed must be smaller than 2**32")
        for name in ("lr", "min_lr", "weight_decay", "min_delta_miou", "grad_clip_norm"):
            value = getattr(self, name)
            if name == "grad_clip_norm" and value is None:
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.lr == 0 or self.min_lr > self.lr:
            raise ValueError("Learning rates must satisfy 0 <= min_lr <= lr and lr > 0")


class SegmentationTrainer:
    """Train or resume a Phase 01 experiment using the existing split manifests."""

    def __init__(self, config: TrainingConfig, device: str = "auto", resume: str | Path | None = None) -> None:
        from src.perception.dataset import IMAGENET_MEAN, IMAGENET_STD, Comma10kSegmentationDataset

        self.device = resolve_device(device)
        resume_path = Path(resume) if resume is not None else None
        checkpoint = load_checkpoint(resume_path) if resume_path is not None else None
        self._imagenet_mean, self._imagenet_std = IMAGENET_MEAN, IMAGENET_STD
        if checkpoint is not None:
            if checkpoint["arch"] != config.arch or checkpoint["image_hw"] != config.image_hw:
                raise ValueError("Resume requires the checkpoint's architecture and image_hw")
            if tuple(checkpoint["imagenet_mean"]) != IMAGENET_MEAN or tuple(checkpoint["imagenet_std"]) != IMAGENET_STD:
                raise ValueError("Resume requires the comma10k dataset's ImageNet normalization")
            config = replace(config, pretrained=checkpoint["pretrained_backbone"])
        self.config = config
        self.amp_fp16 = config.amp_fp16 and self.device.type == "cuda"
        self.pin_memory = config.pin_memory and self.device.type == "cuda"
        _seed_everything(config.seed, self.device)

        train_entries = load_split_entries(config.splits_dir / "train.json", "train", config.max_train_samples)
        val_entries = load_split_entries(config.splits_dir / "val.json", "val", config.max_val_samples)
        self.train_dataset = Comma10kSegmentationDataset(
            train_entries, config.data_root, config.image_hw, split="val" if config.disable_augmentation else "train",
        )
        self.val_dataset = Comma10kSegmentationDataset(val_entries, config.data_root, config.image_hw, split="val")
        if checkpoint is None:
            self.train_class_pixel_counts = _train_class_counts(
                train_entries, config.data_root, config.splits_dir / "split_summary.json",
            )
            self.class_weights = compute_class_weights_from_counts(
                self.train_class_pixel_counts, ROAD_CLASS_NAMES, config.weight_method, config.max_class_weight,
            )
        else:
            self.train_class_pixel_counts = checkpoint.get("train_class_pixel_counts")
            self.class_weights = checkpoint["class_weights"]
        self.model = build_segmentation_model(config.arch, config.num_classes, config.pretrained and checkpoint is None)
        self.model.to(self.device)
        self.loss_fn = WeightedCEDiceLoss(
            config.num_classes, self.class_weights, config.ignore_index, config.ce_weight, config.dice_weight,
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.epochs, eta_min=config.min_lr,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_fp16)
        self._optimizer_stepped = False
        self.optimizer.register_step_post_hook(self._record_optimizer_step)
        self.epoch = 0
        self.best_val_miou = -math.inf
        self.best_epoch: int | None = None
        self.epochs_without_improvement = 0
        self._early_stopping_reference = -math.inf
        self.history: list[dict] = []
        self._best_path: Path | None = None
        self._last_path = resume_path
        if checkpoint is not None and resume_path is not None:
            self._restore(checkpoint, resume_path)

    def _record_optimizer_step(self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        self._optimizer_stepped = True

    def _restore(self, checkpoint: dict, resume_path: Path) -> None:
        load_checkpoint_weights(self.model, checkpoint)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        # Extending the run keeps the restored LR and avoids a cosine restart at the old horizon.
        self.scheduler.T_max = max(self.scheduler.T_max, self.config.epochs)
        if self.scaler.is_enabled() and checkpoint["scaler_state_dict"]:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.best_val_miou = checkpoint["best_val_miou"]
        self.best_epoch = checkpoint.get("best_epoch")
        self.epochs_without_improvement = checkpoint["epochs_without_improvement"]
        self._early_stopping_reference = checkpoint.get("early_stopping_reference_miou", self.best_val_miou)
        self.history = list(checkpoint.get("history", []))
        best_path = resume_path.with_name("best.pt")
        if self.best_epoch == self.epoch:
            self._best_path = best_path if best_path.is_file() else resume_path
        elif best_path.is_file():
            self._best_path = best_path

    def _save_checkpoint(self, path: Path) -> None:
        config = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(self.config).items()}
        checkpoint = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "arch": self.config.arch,
            "num_classes": self.config.num_classes,
            "ignore_index": self.config.ignore_index,
            "image_hw": self.config.image_hw,
            "class_names": ROAD_CLASS_NAMES,
            "imagenet_mean": self._imagenet_mean,
            "imagenet_std": self._imagenet_std,
            "pretrained_backbone": self.config.pretrained,
            "epoch": self.epoch,
            "best_val_miou": self.best_val_miou,
            "epochs_without_improvement": self.epochs_without_improvement,
            "class_weights": self.class_weights,
            "train_class_pixel_counts": self.train_class_pixel_counts,
            "train_config": config,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_epoch": self.best_epoch,
            "early_stopping_reference_miou": self._early_stopping_reference,
            "history": self.history,
        }
        _atomic_write(path, lambda stream: torch.save(checkpoint, stream))

    def _run_epoch(self, loader: DataLoader, training: bool) -> tuple[float, dict]:
        self.model.train(training)
        config = self.config
        metrics = None if training else SegmentationMetrics(config.num_classes, ROAD_CLASS_NAMES, config.ignore_index)
        loss_total = torch.zeros((), device=self.device)
        sample_count = len(loader.dataset)
        accumulation = config.grad_accum_steps
        # With a singleton batch and a 1x1 bottleneck, BatchNorm needs running statistics.
        small_input_norms = (
            [layer for layer in self.model.modules() if isinstance(layer, nn.BatchNorm2d)]
            if training and max(config.image_hw) <= 32 else []
        )
        if training:
            self.optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            for step, batch in enumerate(loader):
                images = batch["image"].to(self.device, non_blocking=self.pin_memory)
                targets = batch["mask"].to(self.device, non_blocking=self.pin_memory)
                size = images.shape[0]
                for layer in small_input_norms:
                    layer.train(size > 1)
                with cuda_autocast(self.amp_fp16):
                    logits = self.model(images)
                    loss = self.loss_fn(logits, targets)
                loss_total += loss.detach() * size
                if metrics is not None:
                    metrics.update(logits, targets)
                    continue
                group_start = (step // accumulation) * accumulation * config.batch_size
                group_size = min(accumulation * config.batch_size, sample_count - group_start)
                self.scaler.scale(loss * (size / group_size)).backward()
                if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                    if config.grad_clip_norm is not None:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.model.parameters(), config.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
        mean_loss = loss_total.item() / sample_count
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"Non-finite {'training' if training else 'validation'} loss")
        return mean_loss, metrics.compute() if metrics is not None else {}

    def fit(self) -> dict:
        """Run the configured total number of epochs and return the run summary."""
        from src.perception.dataset import build_dataloader

        config = self.config
        val_loader = build_dataloader(self.val_dataset, config.batch_size, False, config.num_workers, self.pin_memory)
        using_cuda = self.device.type == "cuda"
        stopped_early = False
        for epoch in range(self.epoch + 1, config.epochs + 1):
            started = perf_counter()
            seed = (config.seed + epoch - 1) % (2**32)
            _seed_everything(seed, self.device)
            train_loader = build_dataloader(
                self.train_dataset, config.batch_size, True, config.num_workers, self.pin_memory, seed=seed,
            )
            if using_cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            lr = self.optimizer.param_groups[0]["lr"]
            self._optimizer_stepped = False
            train_loss, _ = self._run_epoch(train_loader, training=True)
            del train_loader
            val_loss, metrics = self._run_epoch(val_loader, training=False)
            if self._optimizer_stepped:
                self.scheduler.step()
            else:
                _LOG.info("Epoch %d had no optimizer updates; LR held", epoch)

            mean_iou = metrics["mean_iou"]
            improved = mean_iou > self.best_val_miou
            if improved:
                self.best_val_miou = mean_iou
                self.best_epoch = epoch
            if mean_iou > self._early_stopping_reference + config.min_delta_miou:
                self._early_stopping_reference = mean_iou
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
            self.epoch = epoch
            self.history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mean_iou": mean_iou,
                "val_mean_dice": metrics["mean_dice"],
                "val_pixel_accuracy": metrics["pixel_accuracy"],
                "val_per_class_iou": metrics["per_class_iou"],
                "lr": lr,
                "epoch_sec": perf_counter() - started,
                "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(self.device) / _MIB if using_cuda else None,
                "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(self.device) / _MIB if using_cuda else None,
                "total_gpu_used_mib": _gpu_used_mib(self.device),
            })
            if improved:
                self._best_path = config.checkpoint_dir / "best.pt"
                self._save_checkpoint(self._best_path)
            self._last_path = config.checkpoint_dir / "last.pt"
            self._save_checkpoint(self._last_path)
            write_json(config.output_dir / "history.json", self.history)
            _LOG.info(
                "Epoch %d/%d | train loss %.4f | val loss %.4f | val mIoU %.4f | LR %.3g | %.1fs",
                epoch, config.epochs, train_loss, val_loss, mean_iou, lr, self.history[-1]["epoch_sec"],
            )
            if config.patience and self.epochs_without_improvement >= config.patience and epoch < config.epochs:
                stopped_early = True
                break

        summary = {
            "arch": config.arch,
            "stage": config.stage,
            "device": str(self.device),
            "amp_fp16": self.amp_fp16,
            "epoch": self.epoch,
            "best_epoch": self.best_epoch,
            "best_val_miou": self.best_val_miou,
            "epochs_without_improvement": self.epochs_without_improvement,
            "stopped_early": stopped_early,
            "train_samples": len(self.train_dataset),
            "val_samples": len(self.val_dataset),
            "train_class_pixel_counts": self.train_class_pixel_counts,
            "class_weights": dict(zip(ROAD_CLASS_NAMES, self.class_weights.tolist(), strict=True)),
            "best_checkpoint": str(self._best_path) if self._best_path else None,
            "last_checkpoint": str(self._last_path) if self._last_path else None,
        }
        for key in ("peak_cuda_allocated_mib", "peak_cuda_reserved_mib", "total_gpu_used_mib"):
            summary[key] = max((row[key] for row in self.history if row[key] is not None), default=None)
        write_json(config.output_dir / "history.json", self.history)
        if self.history:
            _plot_training_curves(self.history, config.output_dir / "training_curves.png")
        write_json(config.output_dir / "run_summary.json", summary)
        return summary


def _plot_training_curves(history: list[dict], path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 9), layout="constrained")
    FigureCanvasAgg(figure)
    loss_axis, miou_axis, class_axis = figure.subplots(3, 1, sharex=True)
    epochs = [row["epoch"] for row in history]
    loss_axis.plot(epochs, [row["train_loss"] for row in history], marker="o", label="Train")
    loss_axis.plot(epochs, [row["val_loss"] for row in history], marker="o", label="Validation")
    loss_axis.set_ylabel("Loss")
    loss_axis.legend()
    miou_axis.plot(epochs, [row["val_mean_iou"] for row in history], marker="o")
    miou_axis.set(ylabel="Validation mIoU", ylim=(0, 1))
    for name in ROAD_CLASS_NAMES:
        class_axis.plot(epochs, [row["val_per_class_iou"][name] for row in history], marker="o", label=name)
    class_axis.set(xlabel="Epoch", ylabel="Per-class validation IoU", ylim=(0, 1))
    class_axis.legend(ncols=2, fontsize="small")
    for axis in (loss_axis, miou_axis, class_axis):
        axis.grid(alpha=0.25)
    figure.savefig(path, dpi=130)
