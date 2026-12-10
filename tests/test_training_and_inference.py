"""Exercise Phase 01 training, checkpoint evaluation, and offline media inference."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from inference.engine import PredictionResult, SegmentationInferenceEngine
from inference.visualizer import DISCLAIMER, colorize_mask, compose_demo_panel, render_class_focus, render_confidence_map
from src.models import compute_class_weights_from_counts
from src.perception.comma10k import ROAD_CLASS_NAMES, ROAD_CLASS_RGB, decode_mask_rgb, load_rgb_image
from src.perception.splits import create_leakage_resistant_splits
from training.eval_seg import evaluate_checkpoint
from training.train_seg import load_training_config
from training.trainer import CHECKPOINT_SCHEMA_VERSION, SegmentationTrainer, TrainingConfig, load_checkpoint

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SAMPLE_ROOT = _PROJECT_ROOT / "data" / "samples" / "comma10k"
_REQUIRES_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")


@pytest.fixture(scope="module", autouse=True)
def small_cpu_pool():
    threads = torch.get_num_threads()
    deterministic = torch.backends.cudnn.deterministic
    benchmark = torch.backends.cudnn.benchmark
    torch.set_num_threads(min(2, threads))
    yield
    torch.set_num_threads(threads)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark


@pytest.fixture(scope="module")
def sample_splits(tmp_path_factory: pytest.TempPathFactory) -> Path:
    entries = json.loads((_SAMPLE_ROOT / "manifest.json").read_text(encoding="utf-8"))["entries"]
    result = create_leakage_resistant_splits(entries, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    directory = tmp_path_factory.mktemp("comma10k-splits")
    for name, rows in result["splits"].items():
        assert rows
        (directory / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    assert not any(result["leakage_audit"]["dongle_overlap"].values())
    return directory


def _config(splits: Path, directory: Path, **overrides) -> TrainingConfig:
    config = TrainingConfig(
        data_root=_SAMPLE_ROOT,
        splits_dir=splits,
        output_dir=directory / "output",
        checkpoint_dir=directory / "checkpoints",
        pretrained=False,
        image_hw=(64, 96),
        batch_size=2,
        grad_accum_steps=3,
        num_workers=0,
        max_train_samples=3,
        max_val_samples=2,
        epochs=2,
    )
    return replace(config, **overrides)


def _assert_png(path: Path) -> None:
    with Image.open(path) as image:
        assert image.format == "PNG"
        image.verify()


@pytest.fixture(scope="module")
def cpu_run(sample_splits: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[TrainingConfig, dict]:
    config = _config(sample_splits, tmp_path_factory.mktemp("train-cpu"))
    return config, SegmentationTrainer(config, device="cpu").fit()


def _assert_smoke_artifacts(config: TrainingConfig, summary: dict, device: str) -> None:
    assert summary["epoch"] == 2
    assert summary["device"] == device
    history = json.loads((config.output_dir / "history.json").read_text(encoding="utf-8"))
    assert [row["epoch"] for row in history] == [1, 2]
    for row in history:
        for name in ("train_loss", "val_loss", "lr", "epoch_sec"):
            assert math.isfinite(row[name]) and row[name] >= 0
        for name in ("val_mean_iou", "val_mean_dice", "val_pixel_accuracy"):
            assert 0 <= row[name] <= 1
        assert set(row["val_per_class_iou"]) == set(ROAD_CLASS_NAMES)
        gpu_stats = [row[name] for name in ("peak_cuda_allocated_mib", "peak_cuda_reserved_mib", "total_gpu_used_mib")]
        if device == "cuda":
            assert gpu_stats[1] >= gpu_stats[0] > 0
            assert gpu_stats[2] is None or gpu_stats[2] > 0
        else:
            assert gpu_stats == [None, None, None]
    _assert_png(config.output_dir / "training_curves.png")
    assert json.loads((config.output_dir / "run_summary.json").read_text(encoding="utf-8")) == summary
    last = load_checkpoint(config.checkpoint_dir / "last.pt")
    assert last["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert last["epoch"] == history[-1]["epoch"]
    assert bool(last["scaler_state_dict"]) == (device == "cuda")
    best = load_checkpoint(config.checkpoint_dir / "best.pt")
    assert best["best_val_miou"] == max(row["val_mean_iou"] for row in history)
    assert best["epoch"] == summary["best_epoch"]
    assert not list(config.checkpoint_dir.glob("*.tmp"))


def test_stage_one_cpu_smoke(cpu_run: tuple[TrainingConfig, dict]) -> None:
    config, summary = cpu_run
    _assert_smoke_artifacts(config, summary, "cpu")
    entries = json.loads((config.splits_dir / "train.json").read_text(encoding="utf-8"))[:config.max_train_samples]
    totals = dict.fromkeys(ROAD_CLASS_NAMES, 0)
    for entry in entries:
        _, stats = decode_mask_rgb(load_rgb_image(config.data_root / entry["mask_relpath"]))
        for name, count in stats["class_pixel_counts"].items():
            totals[name] += count
    assert summary["train_class_pixel_counts"] == totals
    expected = compute_class_weights_from_counts(totals)
    torch.testing.assert_close(load_checkpoint(config.checkpoint_dir / "last.pt")["class_weights"], expected)


@_REQUIRES_CUDA
def test_stage_one_cuda_smoke(sample_splits: Path, tmp_path: Path) -> None:
    config = _config(sample_splits, tmp_path)
    summary = SegmentationTrainer(config, device="cuda").fit()
    _assert_smoke_artifacts(config, summary, "cuda")
    engine = SegmentationInferenceEngine(config.checkpoint_dir / "last.pt", device="cuda")
    result = engine.predict_rgb(np.zeros((42, 57, 3), dtype=np.uint8))
    assert result.metadata["amp_fp16"] and result.metadata["cuda_allocated_mib"] > 0
    assert result.timings_ms["inference_ms"] > 0


def test_split_summary_uses_only_train_counts(sample_splits: Path, tmp_path: Path) -> None:
    config = _config(tmp_path, tmp_path, epochs=1)
    for name in ("train", "val"):
        (tmp_path / f"{name}.json").write_bytes((sample_splits / f"{name}.json").read_bytes())
    train = dict(zip(ROAD_CLASS_NAMES, [200, 10, 80, 40, 5], strict=True))
    holdout = dict.fromkeys(ROAD_CLASS_NAMES, 100_000)
    summary = {"per_split_class_pixel_counts": {"train": train, "val": holdout, "test": holdout}}
    (tmp_path / "split_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    trainer = SegmentationTrainer(config, device="cpu")
    torch.testing.assert_close(trainer.class_weights, compute_class_weights_from_counts(train))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
def test_checkpoint_resume_round_trip(sample_splits: Path, tmp_path: Path, device: str) -> None:
    config = _config(sample_splits, tmp_path, epochs=1)
    SegmentationTrainer(config, device=device).fit()
    path = config.checkpoint_dir / "last.pt"
    previous = load_checkpoint(path)
    resumed = SegmentationTrainer(replace(config, epochs=2), device=device, resume=path)
    assert resumed.epoch == previous["epoch"] == 1
    assert resumed.best_val_miou == previous["best_val_miou"]
    assert resumed.epochs_without_improvement == previous["epochs_without_improvement"]
    assert resumed.scheduler.last_epoch == previous["scheduler_state_dict"]["last_epoch"]
    torch.testing.assert_close(resumed.model.state_dict(), previous["model_state_dict"], check_device=False, rtol=0, atol=0)
    torch.testing.assert_close(resumed.optimizer.state_dict(), previous["optimizer_state_dict"],
                               check_device=False, rtol=0, atol=0)
    assert resumed.scaler.state_dict() == previous["scaler_state_dict"]
    assert previous["optimizer_state_dict"]["state"]

    summary = resumed.fit()
    latest = load_checkpoint(path)
    assert [row["epoch"] for row in latest["history"]] == [1, 2]
    assert latest["epoch"] == summary["epoch"] == 2
    assert latest["best_val_miou"] >= previous["best_val_miou"]
    assert latest["scheduler_state_dict"]["last_epoch"] == 2
    first_param = next(iter(previous["optimizer_state_dict"]["state"]))
    assert latest["optimizer_state_dict"]["state"][first_param]["step"].item() == 2


def test_patience_tracks_min_delta_and_saves_actual_best(sample_splits: Path, tmp_path: Path, monkeypatch) -> None:
    config = _config(sample_splits, tmp_path, epochs=5, patience=2, min_delta_miou=0.05, arch="efficientnet_b0_unet")
    trainer = SegmentationTrainer(config, device="cpu")
    scores = iter((0.3, 0.32, 0.33))
    run_epoch = trainer._run_epoch

    def epoch_with_val_score(loader, training):
        if training:
            return run_epoch(loader, training)
        miou = next(scores)
        return 0.5, {"mean_iou": miou, "mean_dice": 0.4, "pixel_accuracy": 0.5,
                     "per_class_iou": dict.fromkeys(ROAD_CLASS_NAMES, miou)}

    monkeypatch.setattr(trainer, "_run_epoch", epoch_with_val_score)
    summary = trainer.fit()
    assert summary["stopped_early"] and summary["epoch"] == 3
    assert summary["epochs_without_improvement"] == 2
    assert load_checkpoint(config.checkpoint_dir / "best.pt")["best_val_miou"] == 0.33


def test_stage_config_honors_yaml_and_overrides(tmp_path: Path) -> None:
    path = _PROJECT_ROOT / "configs" / "phase01_train.yaml"
    overfit = load_training_config(path, "overfit", image_hw=[64, 96], pretrained=False, checkpoint_dir=tmp_path)
    assert overfit.epochs == 25 and overfit.disable_augmentation
    assert overfit.image_hw == (64, 96) and not overfit.pretrained and overfit.checkpoint_dir == tmp_path
    full = load_training_config(path, "full")
    assert full.patience == 6 and full.max_train_samples is None


def test_checkpoint_evaluation_artifacts_and_baseline(cpu_run: tuple[TrainingConfig, dict], tmp_path: Path) -> None:
    config, _ = cpu_run
    result = evaluate_checkpoint(
        config.checkpoint_dir / "best.pt", config.splits_dir / "test.json", config.data_root, tmp_path,
        num_workers=0, num_examples=1, batch_size=2, device="cpu", max_samples=2,
    )
    saved = json.loads((tmp_path / "eval_metrics.json").read_text(encoding="utf-8"))
    assert saved["samples_evaluated"] == 2
    assert saved["majority_baseline"]["per_class_support"] == saved["per_class_support"]
    majority = saved["majority_baseline"]["majority_class"]
    assert saved["per_class_support"][majority] == max(saved["per_class_support"].values())
    assert result["baseline_comparison"]["mean_iou_delta"] == pytest.approx(
        result["mean_iou"] - result["majority_baseline"]["mean_iou"],
    )
    assert np.asarray(result["confusion_matrix"]).shape == (5, 5)
    assert result["loss"] >= 0 and result["model_parameters"]["total"] > 0 and result["checkpoint_size_mb"] > 0
    assert result["examples"]["best"][0]["mean_iou"] >= result["examples"]["worst"][0]["mean_iou"]
    for name, rows in result["examples"].items():
        assert rows[0]["filename"].endswith(".png")
        assert set(rows[0]["per_class_iou"]) == set(ROAD_CLASS_NAMES)
        _assert_png(tmp_path / f"examples_{name}.png")
    _assert_png(tmp_path / "confusion_matrix.png")
    _assert_png(tmp_path / "per_class_metrics.png")


@pytest.fixture(scope="module")
def engine(cpu_run: tuple[TrainingConfig, dict]) -> SegmentationInferenceEngine:
    return SegmentationInferenceEngine(cpu_run[0].checkpoint_dir / "best.pt", device="cpu")


def test_image_prediction_sizes_dtypes_and_confidence(engine: SegmentationInferenceEngine) -> None:
    source = next((_SAMPLE_ROOT / "imgs").glob("*.png"))
    image = load_rgb_image(source)[::8, ::8]
    result = engine.predict_rgb(image, input_hw=(48, 80), return_probs=True)
    assert result.class_ids.shape == result.confidence.shape == image.shape[:2]
    assert result.class_ids.dtype == np.uint8 and result.confidence.dtype == np.float32
    assert result.probs.shape == (5, *image.shape[:2]) and result.probs.dtype == np.float32
    np.testing.assert_allclose(result.probs.sum(axis=0), 1, atol=1e-6)
    assert np.isfinite(result.confidence).all() and 0 <= result.confidence.min() <= result.confidence.max() <= 1
    assert result.low_confidence_ratio == np.mean(result.confidence < 0.6)
    assert result.mean_confidence == pytest.approx(float(result.confidence.mean()))
    assert sum(result.class_pixel_ratios.values()) == pytest.approx(1)
    assert set(result.timings_ms) == {"preprocess_ms", "inference_ms", "postprocess_ms", "total_ms"}
    assert result.metadata["input_hw"] == (48, 80) and result.metadata["original_hw"] == image.shape[:2]
    file_result = engine.predict_image_file(source)
    assert file_result.probs is None and file_result.class_ids.shape == load_rgb_image(source).shape[:2]
    with pytest.raises(ValueError, match="non-empty"):
        engine.predict_rgb(np.empty((0, 2, 3), dtype=np.uint8))


def test_folder_inference_mixed_and_empty(engine: SegmentationInferenceEngine, tmp_path: Path) -> None:
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    (source / "a_corrupt.png").write_bytes(b"broken")
    Image.fromarray(np.zeros((32, 64, 3), dtype=np.uint8)).save(source / "b_valid.png")
    Image.fromarray(np.ones((35, 63, 3), dtype=np.uint8)).save(source / "c_valid.jpg")
    result = engine.predict_folder(source, output, mode="mask")
    assert result["processed"] == len(result["outputs"]) == 2 and len(result["errors"]) == 1
    assert "a_corrupt.png" in result["errors"][0]["path"]
    for path in result["outputs"]:
        _assert_png(Path(path))
    empty = tmp_path / "empty"
    empty.mkdir()
    result = engine.predict_folder(empty, output)
    assert result["processed"] == 0 and result["errors"] and result["outputs"] == []


def _write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (96, 64))
    try:
        assert writer.isOpened()
        for value in (25, 70, 150):
            writer.write(np.full((64, 96, 3), value, dtype=np.uint8))
    finally:
        writer.release()


def test_video_mp4_round_trip(engine: SegmentationInferenceEngine, tmp_path: Path) -> None:
    source, output = tmp_path / "input.mp4", tmp_path / "output.mp4"
    _write_video(source)
    result = engine.predict_video(source, output, fps_override=9)
    assert result["frames_processed"] == 3 and result["corrupted_frames"] == 0
    assert result["model_only_fps"] > result["end_to_end_fps"] > 0
    assert result["output_video_path"] == str(output)
    for stage in ("decode_ms", "preprocess_ms", "inference_ms", "postprocess_ms", "render_ms", "encode_ms"):
        assert result["latency_summary"][stage]["p95"] >= 0
        assert all(frame[stage] >= 0 for frame in result["per_frame_timings"])
    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) == 3
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(9)
        ok, frame = capture.read()
        assert ok and frame.shape[0] > 64 and frame.shape[1] > 96
    finally:
        capture.release()


def test_video_skips_empty_decoded_frame(engine: SegmentationInferenceEngine, tmp_path: Path, monkeypatch) -> None:
    source, output = tmp_path / "input.mp4", tmp_path / "output.mp4"
    _write_video(source)
    open_capture = cv2.VideoCapture

    class DroppedFrameCapture:
        def __init__(self, path):
            self.capture = open_capture(path)
            self.frame = 0

        def __getattr__(self, name):
            return getattr(self.capture, name)

        def retrieve(self):
            self.frame += 1
            result = self.capture.retrieve()
            return (True, np.empty((0, 0, 3), dtype=np.uint8)) if self.frame == 2 else result

    monkeypatch.setattr(cv2, "VideoCapture", DroppedFrameCapture)
    result = engine.predict_video(source, output, mode="overlay")
    assert result["frames_processed"] == 2 and result["corrupted_frames"] == 1
    assert [frame["frame_index"] for frame in result["per_frame_timings"]] == [0, 2]


@pytest.mark.parametrize("payload, message", [
    ([], "dict"),
    ({"schema_version": "unsupported"}, "schema_version"),
    ({"schema_version": CHECKPOINT_SCHEMA_VERSION}, "missing required keys"),
])
def test_invalid_checkpoint_metadata(tmp_path: Path, payload, message: str) -> None:
    path = tmp_path / "invalid.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match=message):
        SegmentationInferenceEngine(path, device="cpu")


def test_missing_corrupt_media_and_checkpoint(engine: SegmentationInferenceEngine, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        SegmentationInferenceEngine(tmp_path / "missing.pt", device="cpu")
    with pytest.raises(FileNotFoundError, match="Image file not found"):
        engine.predict_image_file(tmp_path / "missing.png")
    bad_image = tmp_path / "bad.png"
    bad_image.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="decode image"):
        engine.predict_image_file(bad_image)
    bad_video = tmp_path / "broken.mp4"
    bad_video.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="container/codec is unsupported"):
        engine.predict_video(bad_video, tmp_path / "out.mp4")


def test_inference_cuda_oom_clears_cache(engine: SegmentationInferenceEngine, monkeypatch) -> None:
    cleaned = []

    def out_of_memory(*_args, **_kwargs):
        raise torch.cuda.OutOfMemoryError("simulated")

    monkeypatch.setattr(engine.model, "forward", out_of_memory)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleaned.append(True))
    with pytest.raises(RuntimeError, match="CUDA out of memory during inference"):
        engine.predict_rgb(np.zeros((16, 16, 3), dtype=np.uint8))
    assert cleaned == [True]


def test_visualizer_modes_and_ground_truth_separation(monkeypatch) -> None:
    image = np.full((40, 65, 3), 96, dtype=np.uint8)
    ids = np.tile(np.arange(65, dtype=np.uint8) % 5, (40, 1))
    confidence = np.where(ids == 0, 0.35, 0.9).astype(np.float32)
    gt = np.full(ids.shape, fill_value=4, dtype=np.uint8)
    prediction = PredictionResult(
        ids, confidence, None, 0.2, float(confidence.mean()), dict.fromkeys(ROAD_CLASS_NAMES, 0.2),
        {"inference_ms": 2.0, "total_ms": 4.0}, {"input_hw": (64, 96), "arch": "mobilenet_v3_large_unet", "device": "cpu"},
    )
    written_labels = []
    put_text = cv2.putText

    def record_text(canvas, label, *args, **kwargs):
        written_labels.append(label)
        return put_text(canvas, label, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", record_text)
    for mode in ("overlay", "mask", "confidence", "road", "lanes", "movable", "side_by_side", "dashboard"):
        visual = compose_demo_panel(image, prediction, mode=mode)
        assert visual.dtype == np.uint8 and visual.ndim == 3 and visual.shape[-1] == 3
        if mode in {"side_by_side", "dashboard"}:
            assert visual.shape[1] > image.shape[1]
        else:
            assert visual.shape == image.shape

    np.testing.assert_array_equal(colorize_mask(ids)[0, 1], ROAD_CLASS_RGB[1])
    np.testing.assert_array_equal(render_confidence_map(confidence)[0, 0], (255, 72, 51))
    selected = render_class_focus(image, ids, ("lane_markings",), alpha=1)
    np.testing.assert_array_equal(selected[ids != 1], image[ids != 1])
    np.testing.assert_array_equal(selected[0, 1], ROAD_CLASS_RGB[1])
    assert DISCLAIMER in written_labels
    for mode in ("dashboard", "side_by_side", "mask"):
        written_labels.clear()
        panel = compose_demo_panel(image, prediction, mode=mode, ground_truth_ids=gt)
        assert panel.shape[1] > image.shape[1]
        assert "Ground truth mask" in written_labels and "Predicted mask" in written_labels
    written_labels.clear()
    compose_demo_panel(image, prediction, telemetry={"latency_ms": 3, "fps": 300, "cuda_allocated_mib": 9})
    assert any("Inference 3.0 ms" in text and "Model FPS 300.0" in text for text in written_labels)
    assert any("VRAM allocated 9.0 MiB" in text for text in written_labels)
    np.testing.assert_array_equal(ids[0, :5], np.arange(5))
