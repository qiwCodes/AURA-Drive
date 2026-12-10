"""Run a Phase 01 segmentation training stage from its YAML configuration."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from src.models import SUPPORTED_ARCHITECTURES
from training.trainer import SegmentationTrainer, TrainingConfig

_DEFAULT_CONFIG = Path("configs/phase01_train.yaml")


def load_training_config(path: Path, stage: str, **overrides: object) -> TrainingConfig:
    """Merge the experiment YAML, the chosen stage, and explicit CLI values."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected an experiment mapping in {path}")
    experiment = config["experiment"]
    model = config["model"]
    data = config["data"]
    loss = config["loss"]
    optimizer = config["optimizer"]
    scheduler = config["scheduler"]
    training = config["training"]
    preset = training["stages"][stage]
    arch = overrides.get("arch") or model["primary_arch"]
    run_name = f"{stage}_{arch}"
    settings = {
        "data_root": Path(experiment["data_root"]),
        "splits_dir": Path(experiment["splits_dir"]),
        "output_dir": Path(experiment["experiments_dir"]) / run_name,
        "checkpoint_dir": Path(experiment["checkpoints_dir"]) / run_name,
        "stage": stage,
        "arch": arch,
        "num_classes": model["num_classes"],
        "ignore_index": model["ignore_index"],
        "pretrained": model["pretrained"],
        "image_hw": data["image_hw"],
        "batch_size": data["batch_size"],
        "grad_accum_steps": data["grad_accum_steps"],
        "num_workers": data["num_workers"],
        "pin_memory": data["pin_memory"],
        "weight_method": loss["weight_method"],
        "max_class_weight": loss["max_class_weight"],
        "ce_weight": loss["ce_weight"],
        "dice_weight": loss["dice_weight"],
        "lr": optimizer["lr"],
        "weight_decay": optimizer["weight_decay"],
        "grad_clip_norm": optimizer["grad_clip_norm"],
        "min_lr": scheduler["min_lr"],
        "amp_fp16": training["amp_fp16"],
        "epochs": preset["epochs"],
        "max_train_samples": preset.get("max_train_samples"),
        "max_val_samples": preset.get("max_val_samples"),
        "disable_augmentation": preset.get("disable_augmentation", False),
        "patience": preset.get("early_stopping_patience"),
        "min_delta_miou": preset.get("min_delta_miou", 0.0),
        "seed": experiment["seed"],
    }
    settings.update({key: value for key, value in overrides.items() if value is not None})
    return TrainingConfig(**settings)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("smoke", "overfit", "pilot", "full"), default="smoke")
    parser.add_argument("--arch", choices=SUPPORTED_ARCHITECTURES)
    parser.add_argument("--image-hw", type=int, nargs=2, metavar=("H", "W"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum", dest="grad_accum_steps", type=int)
    parser.add_argument("--epochs", type=int, help="Total epoch target, including any resumed epochs")
    parser.add_argument("--lr", type=float, help="Initial rate for a new optimizer")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--disable-aug", dest="disable_augmentation", action="store_true", default=None)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false", default=None)
    parser.add_argument("--resume", type=Path, help="Trusted last.pt from the same architecture and image size")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--patience", type=int, help="Stop after this many epochs without sufficient mIoU gain (0 disables)")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    values = vars(parser.parse_args(argv))
    config_path = values.pop("config")
    stage = values.pop("stage")
    device = values.pop("device")
    resume = values.pop("resume")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_training_config(config_path, stage, **values)
        summary = SegmentationTrainer(config, device=device, resume=resume).fit()
    except (OSError, ValueError, KeyError, TypeError, FloatingPointError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    peak = summary["peak_cuda_allocated_mib"]
    peak_message = f"{peak:.1f} MiB allocated" if peak is not None else "N/A (CPU)"
    print(f"Best validation mIoU {summary['best_val_miou']:.4f} | Peak VRAM {peak_message}")
    print(f"Best checkpoint {summary['best_checkpoint']}\nLast checkpoint {summary['last_checkpoint']}")


if __name__ == "__main__":
    main()
