"""Detector, traffic light, and COCO metric checks with offline fixtures."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.contracts import BoundingBoxXYXY, Detection, TrafficLightState, ValidityStatus
from src.detection.adapters import HuggingFaceDetectorAdapter, build_detector
from src.detection.base import (
    BaseObjectDetector,
    restore_boxes_from_letterbox,
    restore_boxes_from_resize,
    sanitize_detections,
    validate_rgb_frame,
)
from src.detection.metrics import compute_detection_metrics
from src.detection.taxonomy import CANONICAL_ROAD_CLASSES, map_to_canonical
from src.detection.traffic_light import TrafficLightStateClassifier


@pytest.mark.parametrize(
    ("name", "sparse_id", "contiguous_id", "canonical"),
    [
        ("CAR", 3, 2, "car"), ("truck", 8, 7, "truck"), ("bus", 6, 5, "bus"),
        ("motorbike", 4, 3, "motorcycle"), ("bicycle", 2, 1, "bicycle"), ("person", 1, 0, "person"),
        ("Traffic Light", 10, 9, "traffic_light"), (" stop_sign ", 13, 11, "stop_sign"),
    ],
)
def test_coco_names_and_explicit_id_schemes(name, sparse_id, contiguous_id, canonical) -> None:
    assert canonical in CANONICAL_ROAD_CLASSES
    assert map_to_canonical(name) == canonical
    assert map_to_canonical(source_class_id=sparse_id, coco_id_scheme="coco91") == canonical
    assert map_to_canonical(f"LABEL_{contiguous_id}", contiguous_id, coco_id_scheme="coco80") == canonical
    assert map_to_canonical(source_class_id=contiguous_id) is None


@pytest.mark.parametrize(
    ("name", "canonical"),
    [("Car", "car"), ("Van", "car"), ("Truck", "truck"), ("Pedestrian", "person"),
     ("Person_sitting", "person"), ("Cyclist", "bicycle"), ("Tram", "bus"), ("DontCare", None)],
)
def test_kitti_class_mapping(name, canonical) -> None:
    assert map_to_canonical(name) == canonical


def test_named_non_road_classes_and_sparse_id_holes() -> None:
    assert map_to_canonical("dog", 3, coco_id_scheme="coco91") is None
    assert map_to_canonical("__background__", 3, coco_id_scheme="coco91") is None
    assert map_to_canonical("N/A", 12, coco_id_scheme="coco91") is None
    assert map_to_canonical(None, 0, coco_id_scheme="coco91") is None
    assert map_to_canonical("dog", 3, coco_id_scheme="coco91", retain_extra_classes=("DOG",)) == "dog"
    assert map_to_canonical(None, 11, coco_id_scheme="coco91", retain_extra_classes=("fire_hydrant",)) == "fire_hydrant"
    assert map_to_canonical("sofa", retain_extra_classes=("couch",)) == "couch"
    with pytest.raises(ValueError, match="COCO ID scheme"):
        map_to_canonical(None, 3, coco_id_scheme="ambiguous")


def test_resize_and_asymmetric_letterbox_round_trips() -> None:
    original_h, original_w = original_hw = (180, 320)
    target_h, target_w = target_hw = (245, 512)
    boxes = np.array([[7.25, 10.5, 151.25, 170.75], [-3, 160, 321, 180]], dtype=np.float64)
    scale_x, scale_y = target_w / original_w, target_h / original_h
    resized = boxes * (scale_x, scale_y, scale_x, scale_y)
    np.testing.assert_allclose(restore_boxes_from_resize(resized, original_hw, target_hw), boxes)

    padded = boxes * 1.5 + (11.5, 20.0, 11.5, 20.0)
    snapshot = padded.copy()
    restored = restore_boxes_from_letterbox(padded, original_hw, (320, 544), 1.5, (11.5, 20.0))
    np.testing.assert_allclose(restored, boxes)
    np.testing.assert_array_equal(padded, snapshot)
    assert restore_boxes_from_resize([], original_hw, target_hw).shape == (0, 4)
    assert restore_boxes_from_letterbox([], original_hw, (320, 544), 1.5, (11.5, 20.0)).shape == (0, 4)


@pytest.mark.parametrize(
    ("orig_hw", "target_hw", "scale", "pad_xy", "message"),
    [
        ((0, 30), (80, 90), 1.0, (0, 0), "orig_hw"),
        ((20, 30), (80, -1), 1.0, (0, 0), "target_hw"),
        ((20, 30), (80, 90), 0.0, (0, 0), "scale"),
        ((20, 30), (80, 90), float("nan"), (0, 0), "scale"),
        ((20, 30), (80, 90), 1.0, (-1, 0), "pad_xy"),
        ((20, 30), (80, 90), 1.0, (0, float("inf")), "pad_xy"),
        ((20, 30), (80, 90), 2.0, (31, 0), "fit within"),
    ],
)
def test_invalid_letterbox_geometry(orig_hw, target_hw, scale, pad_xy, message) -> None:
    with pytest.raises(ValueError, match=message):
        restore_boxes_from_letterbox([[0, 0, 1, 1]], orig_hw, target_hw, scale, pad_xy)


def test_restore_resize_validates_sizes_and_box_shape() -> None:
    with pytest.raises(ValueError, match="target_hw"):
        restore_boxes_from_resize([[0, 0, 1, 1]], (32, 64), (0, 32))
    with pytest.raises(ValueError, match="shape"):
        restore_boxes_from_resize([[0, 0, 1]], (32, 64), (32, 32))


def test_sanitize_filters_rows_and_preserves_source_labels() -> None:
    boxes = np.array([
        [-3, -2, 65, 37], [1, 1, 12, 12], [0, 0, 10, 10], [np.nan, 0, 10, 10],
        [-np.inf, 0, 10, 10], [12, 0, 5, 10], [0, 10, 10, 10], [65, 1, 70, 5],
        [0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10],
        [0, 0, 10, 10], [1, 1, 12, 12], [0, 0, 10, 10],
    ])
    scores = [0.9, 0.8, 0.99, 0.98, 0.97, 0.96, 0.95, 0.94, np.nan, np.inf, 0.24, 0.99, 0.99, 0.8, 1.1]
    labels = [2, 9, 16, 2, 2, 2, 2, 2, 2, 2, 2, 2.5, np.inf, 0, 2]
    snapshot = boxes.copy()
    detections = sanitize_detections(
        boxes, scores, labels, orig_hw=(32, 64), model_id="fake", frame_id=9, timestamp=0.3,
        id_to_label={2: "CAR", 9: "LABEL_9"}, coco_id_scheme="coco80", max_detections=2,
    )
    assert [(d.canonical_class, d.source_class_id, d.source_class_name) for d in detections] == [
        ("car", 2, "CAR"), ("traffic_light", 9, "LABEL_9"),
    ]
    assert detections[0].bbox == BoundingBoxXYXY(0, 0, 64, 32)
    assert (detections[0].frame_id, detections[0].timestamp, detections[0].model_id) == (9, 0.3, "fake")
    np.testing.assert_array_equal(boxes, snapshot)

    extras = sanitize_detections(
        [[0, 0, 1, 1]], [0.25], [11], orig_hw=(32, 64), model_id="fake",
        coco_id_scheme="coco91", retain_extra_classes=("fire hydrant",),
    )
    assert (extras[0].canonical_class, extras[0].source_class_name) == ("fire_hydrant", "fire hydrant")
    assert sanitize_detections([], [], [], orig_hw=(32, 64), model_id="fake") == []
    with pytest.raises(ValueError, match="aligned"):
        sanitize_detections([[0, 0, 1, 1]], [], [2], orig_hw=(32, 64), model_id="fake")


class _StubDetector(BaseObjectDetector):
    def __init__(self, device: str = "cpu", error: Exception | None = None) -> None:
        super().__init__("fake", device=device)
        self.error = error
        self.calls = 0

    def _predict(self, image_rgb):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return {"boxes": np.empty((0, 4)), "scores": np.empty(0), "labels": np.empty(0, dtype=int)}


@pytest.mark.parametrize(
    ("image", "message"),
    [(np.zeros((0, 20, 3), dtype=np.uint8), "non-empty"), (np.zeros((10, 20, 4), dtype=np.uint8), "shaped"),
     (np.zeros((10, 20, 3), dtype=np.float32), "RGB uint8"), (None, "NumPy")],
)
def test_frame_validation_raises_and_detect_returns_invalid(image, message) -> None:
    with pytest.raises(ValueError, match=message):
        validate_rgb_frame(image)
    detector = _StubDetector()
    result = detector.detect(image, frame_id=8, timestamp=1.25)
    assert result.validity_status == ValidityStatus.INVALID
    assert (result.source_frame_id, result.source_timestamp, result.detections) == (8, 1.25, [])
    assert message in result.error_message
    assert detector.calls == 0


def test_valid_frame_without_detections_and_backend_error() -> None:
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    assert validate_rgb_frame(image) is image
    result = _StubDetector().detect(image)
    assert result.validity_status == ValidityStatus.VALID
    assert result.detections == [] and result.error_message is None
    failed = _StubDetector(error=RuntimeError("backend failure")).detect(image)
    assert failed.validity_status == ValidityStatus.ERROR
    assert "backend failure" in failed.error_message


@pytest.mark.parametrize(
    ("error_type", "message"),
    [(torch.cuda.OutOfMemoryError, "Simulated allocation failure"), (RuntimeError, "CUDA out of memory")],
)
def test_cuda_oom_is_an_error_result_and_clears_cache(monkeypatch, caplog, error_type, message) -> None:
    cleared = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(True))
    detector = _StubDetector("cuda", error_type(message))
    result = detector.detect(np.zeros((10, 20, 3), dtype=np.uint8), 5, 0.2)
    assert result.validity_status == ValidityStatus.ERROR
    assert result.detections == []
    assert "CUDA out of memory during inference" in result.error_message
    assert "frame 5" in caplog.text
    assert cleared == [True]


def _light_crop(*bulbs: tuple[int, tuple[int, int, int]]) -> np.ndarray:
    crop = np.full((48, 16, 3), 22, dtype=np.uint8)
    yy, xx = np.ogrid[:48, :16]
    for position, color in bulbs:
        crop[(yy - (7.5 + 16 * position)) ** 2 + (xx - 7.5) ** 2 <= 4.5**2] = color
    return crop


@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize(
    ("bulbs", "state"),
    [(((0, (255, 0, 0)),), TrafficLightState.RED), (((1, (255, 220, 0)),), TrafficLightState.YELLOW),
     (((2, (0, 255, 32)),), TrafficLightState.GREEN), ((), TrafficLightState.OFF)],
)
def test_traffic_light_clean_crops_in_both_orientations(horizontal, bulbs, state) -> None:
    crop = _light_crop(*bulbs)
    if horizontal:
        crop = crop.transpose(1, 0, 2)
    before = crop.copy()
    crop.setflags(write=False)
    result = TrafficLightStateClassifier().classify(crop)
    assert result.state == state
    assert result.crop_hw == crop.shape[:2]
    assert 0.55 <= result.confidence <= 1
    np.testing.assert_array_equal(crop, before)


@pytest.mark.parametrize(
    ("crop", "reason"),
    [
        (np.zeros((0, 16, 3), dtype=np.uint8), "crop_too_small"),
        (np.zeros((9, 30, 3), dtype=np.uint8), "crop_too_small"),
        (np.zeros((10, 13, 3), dtype=np.uint8), "crop_too_small"),
        (np.full((48, 16, 3), 255, dtype=np.uint8), "overexposed"),
        (np.zeros((12, 72, 3), dtype=np.uint8), "ambiguous_aspect_or_occluded"),
        (_light_crop((0, (255, 0, 0)), (2, (0, 255, 0))), "ambiguous_or_low_confidence"),
        (_light_crop((2, (255, 0, 0))), "ambiguous_or_low_confidence"),
        (np.full((48, 16, 3), 128, dtype=np.uint8), "ambiguous_or_low_confidence"),
        (np.zeros((48, 16), dtype=np.uint8), "invalid_crop"),
    ],
)
def test_traffic_light_unknown_gates(crop, reason) -> None:
    result = TrafficLightStateClassifier().classify(crop)
    assert (result.state, result.reason, result.confidence) == (TrafficLightState.UNKNOWN, reason, 0.0)


def test_traffic_light_thresholds_are_configurable() -> None:
    dim_red = _light_crop((0, (145, 0, 0)))
    assert TrafficLightStateClassifier(min_confidence=0.8).classify(dim_red).state == TrafficLightState.UNKNOWN
    assert TrafficLightStateClassifier(min_confidence=0.4).classify(dim_red).state == TrafficLightState.RED
    glare = np.full((48, 16, 3), 255, dtype=np.uint8)
    glare[:12, :] = _light_crop((0, (255, 0, 0)))[:12, :]
    assert TrafficLightStateClassifier().classify(glare).reason == "overexposed"
    single_pixel = _light_crop()
    single_pixel[8, 8] = (255, 0, 0)
    assert TrafficLightStateClassifier().classify(single_pixel).state == TrafficLightState.UNKNOWN
    with pytest.raises(ValueError, match="min_lit_fraction"):
        TrafficLightStateClassifier(min_lit_fraction=1.5)


def _hf_outputs(boxes, logits, dtype=torch.float16):
    return SimpleNamespace(logits=torch.tensor([logits], dtype=dtype), pred_boxes=torch.tensor([boxes], dtype=dtype))


class _FakeHFModel(torch.nn.Module):
    def __init__(self, outputs, id_to_label=None):
        super().__init__()
        self.outputs = outputs
        self.config = SimpleNamespace(id2label=id_to_label)
        self.calls = 0

    def forward(self, **inputs):
        assert torch.is_inference_mode_enabled()
        output = self.outputs[self.calls]
        self.calls += 1
        return output


class _FakeImageProcessor:
    def __init__(self, labels, *, bad_first_postprocess=False, mock_cuda=False):
        self.labels = torch.tensor(labels)
        self.bad_first_postprocess = bad_first_postprocess
        self.mock_cuda = mock_cuda
        self.targets = []

    def __call__(self, *, images, **kwargs):
        assert images.flags.c_contiguous and images.flags.writeable
        self.input_shape = images.shape
        self.input_options = kwargs
        return {} if self.mock_cuda else {"pixel_values": torch.zeros((1, 3, 4, 4))}

    def post_process_object_detection(self, outputs, *, target_sizes, threshold):
        assert outputs.logits.dtype == outputs.pred_boxes.dtype == torch.float32
        assert threshold < 0  # Confidence filtering is shared with torchvision.
        self.targets.append(target_sizes)
        height, width = target_sizes[0]
        scores = outputs.logits[0].sigmoid()
        if self.bad_first_postprocess and len(self.targets) == 1:
            scores[0] = float("inf")
        boxes = outputs.pred_boxes[0] * torch.tensor([width, height, width, height])
        return [{"boxes": boxes, "scores": scores, "labels": self.labels}]


def test_hf_detector_keeps_original_coordinates_and_classifies_only_traffic_light() -> None:
    image = np.zeros((48, 32, 3), dtype=np.uint8)
    image[:, 16:] = _light_crop((0, (255, 0, 0)))
    image.setflags(write=False)
    snapshot = image.copy()
    model = _FakeHFModel([_hf_outputs([[-0.125, 0, 0.5, 1], [0.5, 0, 1.125, 1]], [3, 4])],
                         {"2": "CAR", "9": "traffic light"})
    processor = _FakeImageProcessor([2, 9])
    detector = HuggingFaceDetectorAdapter(
        "rt_detr_r18", model=model, processor=processor, device="cpu", input_hw=(24, 40),
        traffic_light_classifier=TrafficLightStateClassifier(),
    )
    result = detector.detect(image, frame_id=3, timestamp=0.125)
    assert result.validity_status == ValidityStatus.VALID
    assert result.inference_ms >= 0
    assert processor.input_shape == image.shape
    assert processor.input_options == {
        "input_data_format": "channels_last", "return_tensors": "pt", "do_resize": True,
        "size": {"height": 24, "width": 40},
    }
    assert processor.targets == [[(48, 32)]]
    assert model.calls == 1 and not model.training
    light, car = result.detections
    assert (light.canonical_class, light.source_class_id, light.source_class_name) == ("traffic_light", 9, "traffic light")
    assert light.bbox == BoundingBoxXYXY(16, 0, 32, 48)
    assert light.traffic_light.state == TrafficLightState.RED
    assert (car.bbox, car.source_class_name, car.traffic_light) == (BoundingBoxXYXY(0, 0, 16, 48), "CAR", None)
    np.testing.assert_array_equal(image, snapshot)


@pytest.mark.parametrize("failure", ["logits", "boxes", "postprocess", "persistent"])
def test_hf_cuda_amp_retries_nonfinite_results_in_fp32(monkeypatch, caplog, failure) -> None:
    modes = []

    @contextmanager
    def fake_autocast(*, device_type, enabled, dtype=None):
        assert device_type == "cuda"
        modes.append(enabled)
        yield

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "autocast", fake_autocast)
    clean_box = [0.125, 0.25, 0.75, 0.875]
    bad_box = [0.125, 0.25, float("inf"), 0.875]
    first = _hf_outputs([bad_box if failure == "boxes" else clean_box],
                        [float("nan") if failure in {"logits", "persistent"} else 3.0])
    last = _hf_outputs([clean_box], [float("nan") if failure == "persistent" else 3.0], dtype=torch.float32)
    model = _FakeHFModel([first, last])
    processor = _FakeImageProcessor([3], bad_first_postprocess=failure == "postprocess", mock_cuda=True)
    detector = build_detector("rf_detr_nano", model=model, processor=processor, device="cuda")
    result = detector.detect(np.zeros((16, 32, 3), dtype=np.uint8))
    assert modes[0] is True and all(mode is False for mode in modes[1:])
    assert model.calls == 2
    assert "Retrying in FP32" in caplog.text
    if failure == "persistent":
        assert result.validity_status == ValidityStatus.ERROR and result.detections == []
        assert "non-finite model" in result.error_message
    else:
        assert result.validity_status == ValidityStatus.VALID
        assert result.detections[0].bbox == BoundingBoxXYXY(4, 4, 24, 14)
        assert result.detections[0].source_class_name == "car"


@pytest.mark.parametrize("model_id", ["rf_detr_nano", "rt_detr_v2_r18", "rt_detr_r18"])
def test_hf_factory_loads_only_local_safe_weights(monkeypatch, tmp_path, model_id) -> None:
    calls = []

    def load_model(path, **kwargs):
        calls.append(("model", path, kwargs))
        return _FakeHFModel([])

    def load_processor(path, **kwargs):
        calls.append(("processor", path, kwargs))
        return _FakeImageProcessor([])

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoImageProcessor=SimpleNamespace(from_pretrained=load_processor),
        AutoModelForObjectDetection=SimpleNamespace(from_pretrained=load_model),
    ))
    detector = build_detector(model_id, model_path=tmp_path, device="cpu")
    assert detector.model_id == model_id
    assert calls == [
        ("processor", tmp_path, {"local_files_only": True, "trust_remote_code": False}),
        ("model", tmp_path, {"local_files_only": True, "trust_remote_code": False, "use_safetensors": True}),
    ]
    with pytest.raises(FileNotFoundError, match="checkpoint directory not found"):
        build_detector(model_id, model_path=tmp_path / "missing", device="cpu")


def test_ssdlite_local_state_dict_and_rgb_preprocessing(monkeypatch, tmp_path) -> None:
    import torchvision.models.detection as tv_detection

    class FakeSSD(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("marker", torch.tensor(0))

        def forward(self, images):
            assert torch.is_inference_mode_enabled()
            self.seen = images[0].clone()
            return [{
                "boxes": torch.tensor([[-5, 2, 40, 32], [2, 1, 4, 9], [5, 5, 7, 9], [1, 2, 2, 3]]),
                "scores": torch.tensor([0.9, 0.8, 0.99, 0.9]),
                "labels": torch.tensor([3, 13, 12, 0]),
            }]

    model = FakeSSD()

    def fake_builder(**kwargs):
        assert kwargs == {"weights": None, "weights_backbone": None, "num_classes": 91}
        return model

    weights_path = tmp_path / "ssdlite.pth"
    weights_path.touch()

    def fake_load(path, **kwargs):
        assert path == weights_path
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        return {"marker": torch.tensor(201)}

    monkeypatch.setattr(tv_detection, "ssdlite320_mobilenet_v3_large", fake_builder)
    monkeypatch.setattr(torch, "load", fake_load)
    detector = build_detector("ssdlite320_mobilenet_v3", weights_path=weights_path, device="cpu")
    image = np.full((20, 30, 3), [255, 128, 0], dtype=np.uint8)[:, ::-1]
    image.setflags(write=False)
    result = detector.detect(image)
    assert model.marker.item() == 201 and not model.training
    assert model.seen.shape == (3, 20, 30) and model.seen.dtype == torch.float32
    torch.testing.assert_close(model.seen[:, 0, 0], torch.tensor([1.0, 128.0 / 255, 0.0]))
    assert result.validity_status == ValidityStatus.VALID
    assert [(d.canonical_class, d.source_class_id, d.source_class_name) for d in result.detections] == [
        ("car", 3, "car"), ("stop_sign", 13, "stop sign"),
    ]
    assert result.detections[0].bbox == BoundingBoxXYXY(0, 2, 30, 20)
    np.testing.assert_array_equal(image[0, 0], [255, 128, 0])


def test_factory_rejects_unknown_detector() -> None:
    with pytest.raises(ValueError, match="Unknown detector"):
        build_detector("unregistered_model")


def _gt(box, name="car", **metadata):
    return {"canonical_class": name, "bbox": box, **metadata}


def _pred(box, confidence, name="car"):
    return {"class": name, "bbox": box, "score": confidence}


def test_detection_metrics_exact_ap_operating_point_and_conditions() -> None:
    small = BoundingBoxXYXY(0, 0, 10, 10)
    high_confidence = Detection(0, 0.0, small, "car", 3, "car", 0.8, "fake")
    predictions = {
        "day": [high_confidence, _pred(small.to_dict(), 0.7)],
        "night": [_pred((0, 0, 75, 100), 0.2)],
    }
    ground_truth = {"day": [_gt(small)], "night": [_gt((0, 0, 100, 100))]}
    metrics = compute_detection_metrics(predictions, ground_truth,
                                        image_conditions={"day": "daylight", "night": "low-light", "absent": "rain"})
    ap_with_both_matches = (51 + 50 * 2 / 3) / 101
    ap_with_only_small_match = 51 / 101
    expected_mean = (6 * ap_with_both_matches + 4 * ap_with_only_small_match) / 10
    assert metrics["per_class"]["car"]["ap50"] == metrics["map50"] == pytest.approx(ap_with_both_matches)
    assert metrics["per_class"]["car"]["ap50_95"] == metrics["map50_95"] == pytest.approx(expected_mean)
    assert metrics["per_class"]["truck"]["ap50"] is None
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 1)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.5
    assert metrics["by_size"]["small"] == {"tp": 1, "fp": 1, "fn": 0, "precision": 0.5, "recall": 1.0, "f1": 2 / 3}
    assert metrics["by_size"]["large"]["recall"] == 0.0
    assert metrics["by_condition"]["daylight"]["map50_95"] == 1.0
    assert metrics["by_condition"]["low-light"]["map50_95"] == 0.6
    assert "rain" not in metrics["by_condition"]
    json.dumps(metrics, allow_nan=False)

    custom = compute_detection_metrics(predictions, ground_truth, classes=("car",), iou_thresholds=(0.8,),
                                       conf_threshold=0.2, iou_threshold=0.75)
    assert custom["map50"] == pytest.approx(ap_with_both_matches)
    assert custom["map50_95"] == pytest.approx(ap_with_only_small_match)
    assert (custom["tp"], custom["fp"], custom["fn"]) == (2, 1, 0)


def test_operating_point_size_boundaries_and_class_aware_matching() -> None:
    predictions = {
        "small": [_pred((0, 0, 31, 32), 0.9, name="truck")],
        "medium_min": [_pred((0, 0, 31, 32), 0.8)],
        "large": [_pred((0, 0, 97, 96), 0.6)],
    }
    truth = {
        "small": [_gt((0, 0, 31, 32))], "medium_min": [_gt((0, 0, 32, 32))],
        "medium_max": [_gt((0, 0, 96, 96))], "large": [_gt((0, 0, 97, 96))],
    }
    metrics = compute_detection_metrics(predictions, truth, classes=("car", "truck"))
    bands = metrics["by_size"]
    assert (bands["small"]["tp"], bands["small"]["fp"], bands["small"]["fn"]) == (0, 1, 1)
    assert (bands["medium"]["tp"], bands["medium"]["fp"], bands["medium"]["fn"]) == (1, 0, 1)
    assert (bands["large"]["tp"], bands["large"]["fp"], bands["large"]["fn"]) == (1, 0, 0)
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (2, 1, 2)
    assert metrics["per_class"]["truck"]["ap50_95"] is None


def test_coco_ap_uses_a_stable_top_100_per_class_and_ignores_crowd_matches() -> None:
    truth = {1: [_gt((0, 0, 10, 10)), _gt((0, 0, 40, 40), iscrowd=1)]}
    same_region = _pred((0, 0, 11, 10), 0.9)
    duplicates = compute_detection_metrics({1: [same_region, same_region, _pred((20, 20, 25, 25), 0.8)]}, truth)
    assert duplicates["map50"] == 1.0
    assert (duplicates["tp"], duplicates["fp"], duplicates["fn"]) == (1, 0, 0)

    predictions = {1: [_pred((50, 50, 60, 60), 0.9)] * 100 + [same_region]}
    capped = compute_detection_metrics(predictions, truth)
    assert capped["map50"] == 0.0
    assert (capped["tp"], capped["fp"], capped["fn"]) == (1, 100, 0)


@pytest.mark.parametrize(("predict", "annotate", "counts"), [(False, False, (0, 0, 0)),
                                                          (True, False, (0, 1, 0)), (False, True, (0, 0, 1))])
def test_detection_metrics_empty_gt_and_predictions(predict, annotate, counts) -> None:
    box = (0, 0, 12, 12)
    predictions = {"frame": [_pred(box, 0.7)]} if predict else {}
    truth = {"frame": [_gt(box)]} if annotate else {}
    metrics = compute_detection_metrics(predictions, truth, classes=("car",))
    assert metrics["per_class"]["car"]["ap50"] == (0.0 if annotate else None)
    assert metrics["map50"] == metrics["map50_95"] == 0.0
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.0
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == counts


def test_detection_metrics_rejects_invalid_thresholds_and_scores() -> None:
    with pytest.raises(ValueError, match="iou_thresholds"):
        compute_detection_metrics({}, {}, iou_thresholds=(float("nan"),))
    with pytest.raises(ValueError, match="conf_threshold"):
        compute_detection_metrics({}, {}, conf_threshold=1.1)
    with pytest.raises(ValueError, match="requires a confidence"):
        compute_detection_metrics({"frame": [_pred((0, 0, 1, 1), float("inf"))]}, {})
