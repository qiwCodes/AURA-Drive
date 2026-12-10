"""T-702 checks against the local providers and frozen adapter contracts."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from inference.segmentation_fast import FastSegmentationAdapter
from src.contracts import DEPTH_SEMANTICS_RELATIVE_INVERSE, FramePacket, ValidityStatus
from src.depth.depth_anything import DepthAnythingV2Adapter
from src.detection.adapters import HuggingFaceDetectorAdapter
from src.detection.traffic_light import TrafficLightStateClassifier
from src.inference_backends import (
    AsyncBoundedPerceptionWorker, BackendUnavailableError, InferenceBackendKind as Kind, Phase07PerceptionPipeline,
    SchedulingProfile, audit_inference_environment, build_model_backend,
)
from src.inference_backends import backends, exporters, pipeline_v7
from src.inference_backends.compatibility import bootstrap_cuda_and_trt_dlls

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="PyTorch CUDA unavailable")


class _ToySeg(nn.Module):
    def forward(self, pixels):
        self.last_input = pixels.detach().cpu().clone()
        red, green, blue = pixels.unbind(1)
        return torch.stack((red, green, blue, red - green, green - blue), dim=1)


class _ToyDet(nn.Module):
    def __init__(self, *, fail_amp=False):
        super().__init__()
        self.fail_amp = fail_amp
        self.precisions = []

    def forward(self, pixel_values):
        self.last_input = pixel_values.detach().cpu().clone()
        amp = torch.is_autocast_enabled(pixel_values.device.type)
        self.precisions.append(amp)
        logits = pixel_values.new_full((1, 300, 80), -20)
        logits[0, 0, 9] = float("nan") if amp and self.fail_amp else 2.0
        logits[0, 1, 2] = 1.5
        logits[0, 2, 2] = -2.0
        boxes = pixel_values.new_tensor([0.5, 0.5, 0.6, 0.6]).expand(1, 300, 4)
        return SimpleNamespace(logits=logits, pred_boxes=boxes)


class _ToyDepth(nn.Module):
    def forward(self, pixel_values):
        self.last_input = pixel_values.detach().cpu().clone()
        return SimpleNamespace(predicted_depth=pixel_values[:, 0])


@pytest.fixture(scope="module", autouse=True)
def _bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def rgb():
    return np.random.default_rng(702).integers(0, 256, size=(73, 109, 3), dtype=np.uint8)


@pytest.fixture
def artifact_directory():
    with TemporaryDirectory(prefix="aura-phase07-test-") as directory:
        yield Path(directory)


def _pipeline(**kwargs):
    return Phase07PerceptionPipeline(
        build_model_backend("segmentation", Kind.CPU_FALLBACK, model=_ToySeg()),
        build_model_backend("detection", Kind.CPU_FALLBACK, model=_ToyDet()),
        build_model_backend("depth", Kind.CPU_FALLBACK, model=_ToyDepth()),
        **kwargs,
    )


def test_detection_rgb_override_does_not_change_other_model_inputs(rgb):
    pipeline = _pipeline()
    try:
        baseline, _ = pipeline.process_rgb(rgb, stream_id="same", frame_id=0, timestamp=0.0)
        override = np.full_like(rgb, 255)
        detector = pipeline.backends["detection"]
        original = detector.runner.model.model.last_input.clone()
        with pytest.raises(ValueError, match="must match"):
            pipeline.process_rgb(rgb, stream_id="same", frame_id=1, timestamp=0.1, detection_rgb=override[:-1])
        tuned, _ = pipeline.process_rgb(rgb, stream_id="same", frame_id=1, timestamp=0.1, detection_rgb=override)
        np.testing.assert_array_equal(tuned.frame_packet.image_rgb, rgb)
        np.testing.assert_array_equal(tuned.segmentation.class_mask, baseline.segmentation.class_mask)
        np.testing.assert_array_equal(tuned.depth.relative_depth_map, baseline.depth.relative_depth_map)
        assert not torch.equal(detector.runner.model.model.last_input, original)
    finally:
        pipeline.close()


def test_environment_inventory_and_idempotent_bootstrap():
    first = bootstrap_cuda_and_trt_dlls()
    assert bootstrap_cuda_and_trt_dlls() == first
    report = audit_inference_environment(run_live_smoke=False)
    assert set(report) == {"python", "platform", "pytorch", "gpu", "dll_bootstrap",
                           "onnx", "onnxscript", "onnxruntime", "tensorrt"}
    assert report["pytorch"]["cuda_available"] is torch.cuda.is_available()
    assert report["onnxruntime"]["live_smoke"] is report["tensorrt"]["live_smoke"] is None
    json.dumps(report, allow_nan=False)


@CUDA
def test_environment_live_cuda_ort_and_tensorrt():
    report = audit_inference_environment()
    gpu = report["gpu"]
    assert gpu["compute_capability"] == list(torch.cuda.get_device_capability())
    assert gpu["total_vram_mib"] == torch.cuda.get_device_properties(0).total_memory / 1024**2
    assert "CUDAExecutionProvider" in report["onnxruntime"]["available_providers"]
    assert report["tensorrt"]["platform_has_fast_fp16"]
    for key, provider in (("onnxruntime", "CUDAExecutionProvider"), ("tensorrt", "TensorRT")):
        smoke = report[key]["live_smoke"]
        assert smoke["success"], smoke
        assert smoke["actual_provider"] == provider
        assert smoke["max_abs_diff"] < 1e-2


@CUDA
@pytest.mark.parametrize("requested", [Kind.ONNXRUNTIME_CUDA, Kind.TENSORRT_FP16])
@pytest.mark.parametrize("failure", ["missing_artifact", "unavailable_provider"])
def test_gpu_backend_fails_loudly_or_records_cpu_fallback(requested, failure, artifact_directory, monkeypatch, rgb):
    if failure == "unavailable_provider":
        fmt = "onnx" if requested == Kind.ONNXRUNTIME_CUDA else "tensorrt_fp16"
        exporters.artifact_path(artifact_directory, "segmentation", fmt).write_bytes(b"unused")
        if requested == Kind.ONNXRUNTIME_CUDA:
            bootstrap_cuda_and_trt_dlls()
            import onnxruntime

            monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"])
        else:
            monkeypatch.setattr(backends, "load_tensorrt_module", lambda: None)
    with pytest.raises(BackendUnavailableError, match="Missing|unavailable|missing"):
        build_model_backend("segmentation", requested, export_dir=artifact_directory)
    backend = build_model_backend("segmentation", requested, export_dir=artifact_directory, allow_cpu_fallback=True)
    try:
        provenance = backend.provenance
        assert provenance.backend_kind == Kind.CPU_FALLBACK
        assert provenance.requested_backend == requested
        assert provenance.actual_provider == "PyTorch CPU"
        assert provenance.fallback_occurred and provenance.fallback_reason
        assert not provenance.is_gpu_accelerated and provenance.device == "cpu"
        result = backend.predict_frame(rgb, 7, 1.5)
        assert result.validity_status == ValidityStatus.VALID
        assert result.class_mask.shape == rgb.shape[:2]
    finally:
        backend.close()


@CUDA
def test_toy_onnx_and_fp16_engine_parity_and_close(artifact_directory):
    torch.manual_seed(702)
    model = nn.Conv2d(3, 5, 1).eval()
    sample = torch.linspace(-1, 1, 3 * 12 * 16).reshape(1, 3, 12, 16)
    expected = model(sample).detach()
    onnx_path = artifact_directory / "toy.onnx"
    engine_path = artifact_directory / "toy.engine"
    exporters._export_onnx(model, sample, onnx_path, ("logits",), opset=17)
    exporters._build_trt_engine(onnx_path, engine_path, fp16=True)
    device = torch.device("cuda:0")
    ort = backends._OnnxCudaRunner(onnx_path, device)
    trt = backends._TensorRTRunner(engine_path, device)
    try:
        caller = torch.cuda.Stream(device=device)
        with torch.cuda.stream(caller):
            gpu_sample = sample.to(device)
            (ort_output,) = ort(gpu_sample)
            (trt_output,) = trt(gpu_sample)
            for output in (ort_output, trt_output):
                assert output.device == device
                assert float((output.cpu() - expected).abs().max()) < 1e-2
        assert trt.stream.cuda_stream != torch.cuda.default_stream(device).cuda_stream
    finally:
        ort.close()
        trt.close()
    assert ort.session is ort.stream is None
    assert trt.context is trt.engine is trt.runtime is trt.stream is None
    ort.close()
    trt.close()


@CUDA
def test_dynamic_depth_ort_and_trt_keep_cuda_across_sizes(artifact_directory):
    class DynamicDepth(nn.Module):
        def forward(self, pixels):
            patch = torch.nn.functional.avg_pool2d(pixels[:, :1], 14)
            return torch.nn.functional.interpolate(
                patch, size=pixels.shape[-2:], mode="bilinear", align_corners=True,
            ).squeeze(1)

    model = DynamicDepth()
    path = artifact_directory / "dynamic.onnx"
    sample = torch.arange(3 * 42 * 56, dtype=torch.float32).reshape(1, 3, 42, 56) / 4096
    exporters._export_onnx(
        model, sample, path, ("predicted_depth",), opset=17,
        dynamic_axes={"pixel_values": {2: "height", 3: "width"}, "predicted_depth": {1: "height", 2: "width"}},
    )
    engine_path = artifact_directory / "dynamic.engine"
    exporters._build_trt_engine(
        path, engine_path, fp16=True, profile=((1, 3, 28, 42), (1, 3, 42, 56), (1, 3, 56, 70)),
    )
    device = torch.device("cuda:0")
    ort = backends._OnnxCudaRunner(path, device, initial_hw=(42, 56))
    trt = backends._TensorRTRunner(engine_path, device)
    try:
        for image in (sample, sample[:, :, :28, :42].contiguous(), sample):
            gpu_image = image.to(device)
            (ort_output,) = ort(gpu_image)
            (trt_output,) = trt(gpu_image)
            assert ort.session.get_providers()[0] == "CUDAExecutionProvider"
            torch.testing.assert_close(ort_output.cpu(), model(image), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(trt_output.cpu(), model(image), rtol=0, atol=1e-2)
    finally:
        ort.close()
        trt.close()


def test_host_preprocessing_and_results_match_frozen_adapters(rgb):
    from transformers import AutoImageProcessor

    classifier = TrafficLightStateClassifier()
    det_proc = AutoImageProcessor.from_pretrained(exporters.CHECKPOINTS["detection"], local_files_only=True)
    depth_proc = AutoImageProcessor.from_pretrained(exporters.CHECKPOINTS["depth"], local_files_only=True)
    det_config = json.loads((exporters.CHECKPOINTS["detection"] / "preprocessor_config.json").read_text())
    assert det_config["size"] == {"height": 640, "width": 640}
    assert det_config["resample"] == 2 and det_config["rescale_factor"] == 1 / 255
    assert not det_config["do_normalize"] and not det_config["do_pad"]

    seg_model, det_model, depth_model = _ToySeg(), _ToyDet(), _ToyDepth()
    frozen_seg = FastSegmentationAdapter(model=seg_model, device="cpu")
    frozen_det = HuggingFaceDetectorAdapter(
        "rt_detr_v2_r18", model=det_model, processor=det_proc, device="cpu", traffic_light_classifier=classifier,
    )
    frozen_depth = DepthAnythingV2Adapter(model=depth_model, processor=depth_proc, device="cpu")
    frame_id, timestamp = 13, 2.5
    seg_reference = frozen_seg.predict_frame(rgb, frame_id, timestamp, compute_confidence=True)
    det_reference = frozen_det.detect(rgb, frame_id, timestamp)
    depth_reference = frozen_depth.estimate(rgb, frame_id, timestamp)
    assert all(result.validity_status == ValidityStatus.VALID
               for result in (seg_reference, det_reference, depth_reference))

    pipeline = _pipeline(compute_seg_top2=True)
    try:
        frame, timing = pipeline.process_rgb(rgb, stream_id="parity", frame_id=frame_id, timestamp=timestamp)
        actual = pipeline.backends
        torch.testing.assert_close(actual["segmentation"].runner.model.last_input, seg_model.last_input, rtol=0, atol=0)
        torch.testing.assert_close(actual["detection"].runner.model.model.last_input, det_model.last_input, rtol=0, atol=0)
        torch.testing.assert_close(actual["depth"].runner.model.model.last_input, depth_model.last_input, rtol=0, atol=0)
        np.testing.assert_array_equal(frame.segmentation.class_mask, seg_reference.class_mask)
        assert frame.detection.detections == det_reference.detections
        assert any(item.traffic_light for item in frame.detection.detections)
        np.testing.assert_array_equal(frame.depth.relative_depth_map, depth_reference.relative_depth_map)
        assert frame.depth.representation_type == DEPTH_SEMANTICS_RELATIVE_INVERSE
        ids, probabilities = pipeline.last_seg_top2
        assert ids.shape == probabilities.shape == (2, 384, 512)
        assert np.all(probabilities[0] >= probabilities[1])
        assert frame.schema_version == "2.0.0" and timing.depth_fresh
    finally:
        pipeline.close()


@CUDA
def test_shared_gpu_rgb_shapes_normalization_and_fp32_retry(rgb, monkeypatch):
    models = {"segmentation": _ToySeg(), "detection": _ToyDet(fail_amp=True), "depth": _ToyDepth()}
    adapters = {
        role: build_model_backend(role, Kind.PYTORCH_OPTIMIZED, model=model)
        for role, model in models.items()
    }
    pipeline = Phase07PerceptionPipeline(**adapters, compute_seg_top2=True)
    uploads = []
    upload_rgb = pipeline_v7.upload_rgb

    def record_upload(image, device):
        shared = upload_rgb(image, device)
        uploads.append(shared)
        return shared

    monkeypatch.setattr(pipeline_v7, "upload_rgb", record_upload)
    try:
        result, timing = pipeline.process_rgb(rgb, stream_id="cuda", frame_id=2, timestamp=0.125)
        assert len(uploads) == 1 and uploads[0].shape == (1, 3, *rgb.shape[:2])
        assert uploads[0].dtype == torch.uint8 and uploads[0].is_contiguous()
        assert timing.rgb_upload_ms > 0
        assert timing.seg_fresh and timing.det_fresh and timing.depth_fresh, result.warnings
        assert models["detection"].precisions == [True, False]
        for role, adapter in adapters.items():
            expected = adapter._prepare(rgb)
            if role == "depth":
                expected, resized_hw = expected
                assert resized_hw == (347, 518)
                assert expected.shape == (1, 3, 350, 518)
            actual = models[role].last_input
            # OpenCV and the GPU use the same geometry and quantization with
            # independent tie rounding. Permit one RGB level after normalization.
            tolerance = (1 / 255 + 1e-6) if role == "detection" else (1 / (255 * 0.224) + 1e-6)
            torch.testing.assert_close(actual, expected.cpu(), rtol=0, atol=tolerance)
        assert models["detection"].last_input.shape == (1, 3, 640, 640)
        assert models["segmentation"].last_input.shape == (1, 3, 384, 512)
    finally:
        pipeline.close()


@pytest.mark.parametrize("profile,stride", [(SchedulingProfile.DEPTH_STRIDE_2, 2),
                                           (SchedulingProfile.DEPTH_STRIDE_4, 4)])
def test_depth_stride_preserves_source_timestamp_and_stale_status(profile, stride, rgb):
    pipeline = _pipeline(scheduling_profile=profile, sensor_fps=20)
    try:
        for index in range(stride + 1):
            timestamp = 3 + index * 0.125
            frame, timing = pipeline.process_rgb(rgb, stream_id="first", frame_id=index, timestamp=timestamp)
            fresh = index % stride == 0
            expected_source = index if fresh else 0
            assert timing.seg_fresh and timing.det_fresh and timing.depth_fresh is fresh
            assert timing.depth_age_sec == timestamp - (3 + expected_source * 0.125)
            assert frame.depth.source_frame_id == expected_source
            assert frame.depth.source_timestamp == 3 + expected_source * 0.125
            assert frame.freshness["depth"].is_stale is (not fresh)
            expected_status = ValidityStatus.VALID if fresh else ValidityStatus.STALE
            assert frame.freshness["depth"].validity_status == frame.depth.validity_status == expected_status
        summary = pipeline.provenance_summary()
        assert summary["depth"]["stride"] == stride and summary["depth"]["target_update_hz"] == 20 / stride
        frame, timing = pipeline.process_rgb(rgb, stream_id="second", frame_id=1, timestamp=0)
        assert frame.depth is None and not timing.depth_fresh and timing.depth_age_sec is None
        assert frame.freshness["depth"].validity_status == ValidityStatus.MISSING
    finally:
        pipeline.close()


def test_async_drop_oldest_and_exact_observation_age(rgb, monkeypatch):
    pipeline = _pipeline(scheduling_profile=SchedulingProfile.DEPTH_STRIDE_2)
    started, release = Event(), Event()
    process = pipeline.process_frame

    def hold_first(packet):
        if packet.frame_id == 0:
            started.set()
            assert release.wait(10)
        return process(packet)

    monkeypatch.setattr(pipeline, "process_frame", hold_first)
    worker = AsyncBoundedPerceptionWorker(pipeline)
    timestamps = (1.0, 1.25, 1.5, 1.875, 2.5)

    def submit(index):
        return worker.submit_frame(FramePacket("async", index, timestamps[index], rgb.shape, image_rgb=rgb))

    try:
        futures = [submit(0)]
        assert started.wait(10)
        futures.extend(submit(index) for index in range(1, 5))
        assert worker.maxsize == 2 and worker.dropped_frames == 2
        assert futures[1].cancelled() and futures[2].cancelled()
        release.set()
        for index in (0, 3, 4):
            result = futures[index].result(timeout=10)
            packet = result.perception_frame.frame_packet
            assert (packet.frame_id, packet.source_timestamp) == (index, timestamps[index])
            assert (result.timing.frame_id, result.timing.timestamp_sec) == (index, timestamps[index])
            assert result.dropped_frames == 2 and result.observation_age_sec == timestamps[4] - timestamps[index]
            assert result.queue_wait_sec >= 0
        skipped = futures[3].result()
        assert skipped.perception_frame.freshness["depth"].source_frame_id == 0
        assert skipped.timing.depth_age_sec == timestamps[3] - timestamps[0]
        assert not skipped.timing.depth_fresh
    finally:
        release.set()
        worker.close()
    assert not worker._thread.is_alive()
    assert all(backend.runner is None for backend in pipeline.backends.values())
    with pytest.raises(RuntimeError, match="closed"):
        submit(4)
