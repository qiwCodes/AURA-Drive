"""Map model and evaluation labels to Phase 02 road classes."""

from __future__ import annotations

from typing import Literal

CANONICAL_ROAD_CLASSES = ("car", "truck", "bus", "motorcycle", "bicycle", "person", "traffic_light", "stop_sign")
CocoIdScheme = Literal["coco91", "coco80"]

_COCO_NAMES_IN_ID_ORDER = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

# The sparse scheme uses original COCO category IDs. Index zero is reserved.
_COCO_UNUSED_IDS = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
COCO_91_ID_TO_NAME = dict(zip(
    (category_id for category_id in range(1, 91) if category_id not in _COCO_UNUSED_IDS),
    _COCO_NAMES_IN_ID_ORDER,
    strict=True,
))
COCO_80_ID_TO_NAME = dict(enumerate(_COCO_NAMES_IN_ID_ORDER))
_COCO_NAMES = frozenset(_COCO_NAMES_IN_ID_ORDER)
_ID_SCHEMES = {"coco91": COCO_91_ID_TO_NAME, "coco80": COCO_80_ID_TO_NAME}

_ALIASES = {
    # KITTI labels.
    "van": "car",
    "pedestrian": "person",
    "person sitting": "person",
    "cyclist": "bicycle",
    "tram": "bus",
    # Names found in the RT-DETR checkpoints.
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
    "sofa": "couch",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
    "tvmonitor": "tv",
}


def _normalized_name(name: str) -> str:
    return " ".join(name.lower().replace("_", " ").split())


def _standard_name(name: str) -> str:
    normalized = _normalized_name(name)
    return _ALIASES.get(normalized, normalized)


def coco_name_for_id(source_class_id: int, scheme: CocoIdScheme) -> str | None:
    """Resolve a COCO class ID in the explicitly specified ID scheme."""
    try:
        names = _ID_SCHEMES[scheme]
    except KeyError:
        raise ValueError("COCO ID scheme must be 'coco91' or 'coco80'") from None
    return names.get(source_class_id)


def map_to_canonical(
    source_class_name: str | None = None,
    source_class_id: int | None = None,
    *,
    coco_id_scheme: CocoIdScheme | None = None,
    retain_extra_classes: tuple[str, ...] = (),
) -> str | None:
    """Prefer meaningful label names, with opt-in ID fallback for missing labels.

    Empty names, ``N/A``, and generated ``LABEL_<id>`` labels can use the
    requested COCO ID scheme. Extras use the same underscore-separated form
    as canonical multiword classes.
    """
    name = _standard_name(source_class_name or "")
    is_placeholder = name in {"", "n/a"} or name.removeprefix("label ").isdecimal()
    if is_placeholder and source_class_id is not None and coco_id_scheme is not None:
        name = coco_name_for_id(source_class_id, coco_id_scheme) or ""

    canonical = name.replace(" ", "_")
    if canonical in CANONICAL_ROAD_CLASSES:
        return canonical
    if name in _COCO_NAMES and any(name == _standard_name(extra) for extra in retain_extra_classes):
        return canonical
    return None
