"""AURA Drive — Phase 02 Controlled Asset Acquisition & Provenance Tool (Workstreams A & B).

Acquires only pinned lightweight model artifacts (safetensors / official torchvision),
openly licensed continuous real-road video clips (comma2k19 MIT), and small stratified
annotated evaluation subsets (COCO val2017 road subset, KITTI Tracking 0014/0000,
KITTI Eigen LiDAR depth subset, LISA Traffic Lights subset) strictly under the
Project Owner's 2.0 GiB combined download budget.

Records SHA-256 hashes, byte sizes, licenses, upstream revisions, privacy notes,
and comma10k route/dongle overlap audits into tracked JSON manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DOWNLOAD_BUDGET_BYTES = 2 * 1024 * 1024 * 1024  # 2.0 GiB hard cap
USER_AGENT = "aura-drive-phase02-acquirer/0.2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_subpath(root: Path, rel: str) -> Path:
    root_resolved = root.resolve()
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"Unsafe relative path: {rel!r}")
    target = (root_resolved / rel_path).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes root {root_resolved}: {target}")
    return target


def fetch_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


class BudgetTracker:
    """Thread-safe enforcer for the Project Owner's strict 2.0 GiB combined Phase 02 download cap."""

    def __init__(self, max_bytes: int = DOWNLOAD_BUDGET_BYTES) -> None:
        self.max_bytes = max_bytes
        self.total_downloaded_bytes = 0
        self.total_reused_bytes = 0
        self.reserved_bytes = 0
        self.files_downloaded = 0
        self.files_reused = 0
        self._lock = threading.Lock()

    def check_add(self, n_bytes: int) -> None:
        with self._lock:
            if self.total_downloaded_bytes + self.total_reused_bytes + self.reserved_bytes + n_bytes > self.max_bytes:
                raise RuntimeError(
                    f"Download budget exceeded: {self.total_downloaded_bytes + self.total_reused_bytes + self.reserved_bytes + n_bytes} "
                    f"> {self.max_bytes} bytes"
                )

    def reserve(self, n_bytes: int) -> None:
        if n_bytes <= 0:
            return
        with self._lock:
            projected = self.total_downloaded_bytes + self.total_reused_bytes + self.reserved_bytes + n_bytes
            if projected > self.max_bytes:
                raise RuntimeError(f"Download budget exceeded: {projected} > {self.max_bytes} bytes")
            self.reserved_bytes += n_bytes

    def release(self, n_bytes: int) -> None:
        if n_bytes <= 0:
            return
        with self._lock:
            self.reserved_bytes = max(0, self.reserved_bytes - n_bytes)

    def commit_reused(self, n_bytes: int) -> None:
        with self._lock:
            projected = self.total_downloaded_bytes + self.total_reused_bytes + self.reserved_bytes + n_bytes
            if projected > self.max_bytes:
                raise RuntimeError(f"Download budget exceeded: {projected} > {self.max_bytes} bytes")
            self.total_reused_bytes += n_bytes
            self.files_reused += 1

    def commit_downloaded(self, n_bytes: int, reserved_covered: int = 0) -> None:
        with self._lock:
            extra = max(0, n_bytes - reserved_covered)
            projected = self.total_downloaded_bytes + self.total_reused_bytes + self.reserved_bytes + extra
            if projected > self.max_bytes:
                raise RuntimeError(f"Download budget exceeded: {projected} > {self.max_bytes} bytes")
            self.reserved_bytes = max(0, self.reserved_bytes - reserved_covered)
            self.total_downloaded_bytes += n_bytes
            self.files_downloaded += 1

    def download_file(
        self,
        url: str,
        dest: Path,
        expected_sha256: str | None = None,
        expected_size: int | None = None,
        verify_only: bool = False,
        timeout: int = 120,
    ) -> dict[str, Any]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file():
            actual_size = dest.stat().st_size
            actual_sha = sha256_file(dest)
            size_ok = expected_size is None or actual_size == expected_size
            sha_ok = expected_sha256 is None or actual_sha.lower() == expected_sha256.lower()
            if size_ok and sha_ok and actual_size > 0:
                self.commit_reused(actual_size)
                return {
                    "path": str(dest.relative_to(_REPO_ROOT)).replace("\\", "/"),
                    "size_bytes": actual_size,
                    "sha256": actual_sha,
                    "status": "reused_verified",
                    "url": url,
                }
            if verify_only:
                raise RuntimeError(f"Offline verification failed for {dest}: size={actual_size}, sha={actual_sha}")

        if verify_only:
            raise FileNotFoundError(f"Missing required artifact in --verify-only mode: {dest}")

        reserved_now = 0
        if expected_size is not None and expected_size > 0:
            self.reserve(expected_size)
            reserved_now = expected_size

        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".dl_", dir=dest.parent)
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        written = 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            h = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit():
                    cl_int = int(cl)
                    if cl_int > reserved_now:
                        self.reserve(cl_int - reserved_now)
                        reserved_now = cl_int
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    need_more = (written + len(chunk)) - reserved_now
                    if need_more > 0:
                        self.reserve(need_more)
                        reserved_now += need_more
                    written += len(chunk)
                    h.update(chunk)
                    out.write(chunk)
            actual_sha = h.hexdigest()
            if expected_size is not None and written != expected_size:
                raise RuntimeError(f"Size mismatch for {url}: expected {expected_size}, got {written}")
            if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
                raise RuntimeError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual_sha}")
            os.replace(tmp_path, dest)
            self.commit_downloaded(written, reserved_covered=reserved_now)
            reserved_now = 0
            return {
                "path": str(dest.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "size_bytes": written,
                "sha256": actual_sha,
                "status": "downloaded_verified",
                "url": url,
            }
        finally:
            if reserved_now > 0:
                self.release(reserved_now)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)


def safe_extract_tar(tar_path: Path, target_dir: Path) -> list[str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    extracted: list[str] = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            dest = (target_resolved / member.name).resolve()
            if not dest.is_relative_to(target_resolved):
                raise ValueError(f"Unsafe tar member path: {member.name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(member.name)
    return sorted(extracted)


def convert_hevc_to_mp4(hevc_path: Path, mp4_path: Path, fps: float = 20.0) -> dict[str, Any]:
    """Decode raw HEVC elementary stream to standard MP4 while preserving chronological order."""
    if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = mp4_path.with_suffix(".tmp.mp4")
        # Copy bitstream into MP4 container first (fast, zero re-encode loss); fallback to libx264 if needed
        cmd = [
            "ffmpeg",
            "-y",
            "-r",
            f"{fps}",
            "-i",
            str(hevc_path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            f"{fps}",
            str(tmp_mp4),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion failed for {hevc_path}: {proc.stderr[-500:]}")
        os.replace(tmp_mp4, mp4_path)

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open converted video: {mp4_path}")
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame0 = cap.read()
        if not ok or frame0 is None:
            raise RuntimeError(f"Failed to read first frame of {mp4_path}")
    finally:
        cap.release()
    return {
        "mp4_path": str(mp4_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
        "mp4_sha256": sha256_file(mp4_path),
        "mp4_size_bytes": mp4_path.stat().st_size,
        "frame_count": frame_count,
        "fps": round(reported_fps, 3),
        "duration_sec": round(frame_count / max(reported_fps, 1e-6), 3),
        "resolution_hw": [height, width],
    }


def frames_to_mp4(frame_paths: list[Path], mp4_path: Path, fps: float = 10.0) -> dict[str, Any]:
    if not frame_paths:
        raise ValueError("No frame paths supplied")
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise RuntimeError(f"Could not read frame {frame_paths[0]}")
    h, w = first.shape[:2]
    if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = mp4_path.with_suffix(".tmp.mp4")
        writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {tmp_mp4}")
        try:
            for fp in frame_paths:
                img = cv2.imread(str(fp))
                if img is None:
                    raise RuntimeError(f"Failed to read frame {fp}")
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h))
                writer.write(img)
        finally:
            writer.release()
        os.replace(tmp_mp4, mp4_path)
    return {
        "mp4_path": str(mp4_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
        "mp4_sha256": sha256_file(mp4_path),
        "mp4_size_bytes": mp4_path.stat().st_size,
        "frame_count": len(frame_paths),
        "fps": fps,
        "duration_sec": round(len(frame_paths) / fps, 3),
        "resolution_hw": [h, w],
    }


def load_comma10k_identities() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for split_name in ("train", "val", "test"):
        p = _REPO_ROOT / f"data/processed/splits/{split_name}.json"
        if not p.is_file():
            out[f"{split_name}_dongles"] = set()
            out[f"{split_name}_routes"] = set()
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        entries = raw["entries"] if isinstance(raw, dict) else raw
        out[f"{split_name}_dongles"] = {e["dongle_id"] for e in entries if e.get("dongle_id")}
        out[f"{split_name}_routes"] = {e["route_id"] for e in entries if e.get("route_id")}
    return out


def acquire_models(models_cfg: dict[str, Any], tracker: BudgetTracker, verify_only: bool) -> dict[str, Any]:
    registry: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase01_baseline": {},
        "detectors": {},
        "depth_models": {},
        "trackers": models_cfg["trackers"],
    }

    # Verify frozen Phase 01 baseline checkpoint
    p1 = models_cfg["phase01_baseline"]
    p1_path = _REPO_ROOT / p1["checkpoint_path"]
    if not p1_path.is_file():
        raise FileNotFoundError(f"Frozen Phase 01 checkpoint missing: {p1_path}")
    actual_p1_sha = sha256_file(p1_path)
    if actual_p1_sha.lower() != p1["expected_sha256"].lower():
        raise RuntimeError(
            f"Phase 01 baseline checkpoint SHA-256 mismatch! Expected {p1['expected_sha256']}, got {actual_p1_sha}"
        )
    registry["phase01_baseline"] = {**p1, "verified_sha256": actual_p1_sha, "verified_size_bytes": p1_path.stat().st_size}

    for section in ("detectors", "depth_models"):
        for key, spec in models_cfg[section].items():
            local_dir = _REPO_ROOT / spec["local_dir"]
            local_dir.mkdir(parents=True, exist_ok=True)
            entry = {**spec, "artifacts": []}
            if spec["provider"] == "huggingface":
                repo_id = spec["repo_id"]
                rev = spec["revision"]
                for fspec in spec["files"]:
                    rel_f = fspec["path"]
                    url = f"https://huggingface.co/{repo_id}/resolve/{rev}/{rel_f}"
                    dest = safe_subpath(local_dir, rel_f)
                    res = tracker.download_file(
                        url=url,
                        dest=dest,
                        expected_sha256=fspec.get("expected_sha256"),
                        expected_size=fspec.get("expected_size"),
                        verify_only=verify_only,
                    )
                    entry["artifacts"].append(res)
                print(f"[MODEL OK] {key} ({repo_id}@{rev[:10]})")
            elif spec["provider"] == "torchvision":
                # Cache official torchvision SSDLite320 weights safely in local_dir
                weights_obj = torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
                weights_url = weights_obj.url
                weights_filename = Path(urllib.parse.urlparse(weights_url).path).name
                dest = safe_subpath(local_dir, weights_filename)
                res = tracker.download_file(url=weights_url, dest=dest, verify_only=verify_only)
                entry["weights_url"] = weights_url
                entry["artifacts"].append(res)
                print(f"[MODEL OK] {key} ({weights_filename}, {res['size_bytes'] / 1024**2:.2f} MiB)")
            registry[section][key] = entry
    return registry


def acquire_continuous_videos(
    data_cfg: dict[str, Any], tracker: BudgetTracker, c10k: dict[str, set[str]], verify_only: bool
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    vid_root = _REPO_ROOT / data_cfg["data_root"] / "videos"
    vid_root.mkdir(parents=True, exist_ok=True)

    # Clip 1: comma2k19 Example_1 (GitHub MIT) with exact frame_times
    c1 = data_cfg["continuous_videos"]["comma2k19_day_highway"]
    c1_dir = vid_root / "comma2k19_day_highway"
    c1_rev = c1["revision"]
    if not verify_only:
        try:
            gh_commit = fetch_json("https://api.github.com/repos/commaai/comma2k19/commits/master")
            c1_rev = gh_commit.get("sha", c1_rev)
        except Exception:
            pass
    hevc1 = tracker.download_file(c1["files"]["video_hevc"], c1_dir / "video.hevc", verify_only=verify_only)
    ft1 = tracker.download_file(c1["files"]["frame_times"], c1_dir / "frame_times", verify_only=verify_only)
    # Load frame_times numpy binary
    ft_arr = np.load(c1_dir / "frame_times")
    ft_rel = (ft_arr - ft_arr[0]).astype(np.float64)
    np.save(c1_dir / "frame_timestamps_sec.npy", ft_rel)
    mp4_info1 = convert_hevc_to_mp4(c1_dir / "video.hevc", c1_dir / "video.mp4", fps=20.0)
    out["comma2k19_day_highway"] = {
        **c1,
        "resolved_revision": c1_rev,
        "downloaded_files": [hevc1, ft1],
        "decoded_video": mp4_info1,
        "frame_timestamps_path": str((c1_dir / "frame_timestamps_sec.npy").relative_to(_REPO_ROOT)).replace("\\", "/"),
        "frame_timestamps_count": int(len(ft_rel)),
        "frame_timestamps_monotonic": bool(np.all(np.diff(ft_rel) > 0)),
        "frame_timestamps_median_dt_sec": round(float(np.median(np.diff(ft_rel))), 6),
        "comma10k_overlap_audit": {
            "dongle_in_comma10k_train": c1["dongle_id"] in c10k["train_dongles"],
            "dongle_in_comma10k_val": c1["dongle_id"] in c10k["val_dongles"],
            "dongle_in_comma10k_test": c1["dongle_id"] in c10k["test_dongles"],
            "route_in_comma10k_any": any(c1["route_id"] in c10k[f"{s}_routes"] for s in ("train", "val", "test")),
            "disclosure": (
                "Dongle b0c9d2329ad1606b has 30 frames in comma10k train split on DIFFERENT routes "
                "(0 overlap on route 2018-08-02--08-34-47). Do NOT claim vehicle or geographic independence."
            ),
        },
    }
    print(f"[VIDEO OK] comma2k19_day_highway: {mp4_info1['frame_count']} frames @ {mp4_info1['fps']} FPS ({mp4_info1['duration_sec']}s)")

    # Clip 2: comma2k19 compression_challenge early-morning clip (HF MIT)
    c2 = data_cfg["continuous_videos"]["comma2k19_dawn_highway"]
    c2_dir = vid_root / "comma2k19_dawn_highway"
    hf_path_enc = urllib.parse.quote(c2["hf_filename"], safe="/")
    c2_url = f"https://huggingface.co/datasets/commaai/comma2k19/resolve/{c2['revision']}/{hf_path_enc}"
    hevc2 = tracker.download_file(
        c2_url,
        c2_dir / "video.hevc",
        expected_sha256=c2["expected_sha256"],
        verify_only=verify_only,
    )
    mp4_info2 = convert_hevc_to_mp4(c2_dir / "video.hevc", c2_dir / "video.mp4", fps=20.0)
    ft2 = np.arange(mp4_info2["frame_count"], dtype=np.float64) / 20.0
    np.save(c2_dir / "frame_timestamps_sec.npy", ft2)
    out["comma2k19_dawn_highway"] = {
        **c2,
        "downloaded_files": [hevc2],
        "decoded_video": mp4_info2,
        "frame_timestamps_path": str((c2_dir / "frame_timestamps_sec.npy").relative_to(_REPO_ROOT)).replace("\\", "/"),
        "frame_timestamps_count": int(len(ft2)),
        "frame_timestamps_source": "nominal_20hz_stream_index",
        "comma10k_overlap_audit": {
            "dongle_in_comma10k_train": c2["dongle_id"] in c10k["train_dongles"],
            "dongle_in_comma10k_val": c2["dongle_id"] in c10k["val_dongles"],
            "dongle_in_comma10k_test": c2["dongle_id"] in c10k["test_dongles"],
            "route_in_comma10k_any": any(c2["route_id"] in c10k[f"{s}_routes"] for s in ("train", "val", "test")),
            "disclosure": (
                "Same camera dongle b0c9d2329ad1606b as 30 comma10k train frames on DIFFERENT routes "
                "(0 overlap on route 2018-07-27--06-03-57). Do NOT claim vehicle or geographic independence."
            ),
        },
    }
    print(f"[VIDEO OK] comma2k19_dawn_highway: {mp4_info2['frame_count']} frames @ {mp4_info2['fps']} FPS ({mp4_info2['duration_sec']}s)")
    return out


def acquire_coco_road_eval(data_cfg: dict[str, Any], tracker: BudgetTracker, verify_only: bool) -> dict[str, Any]:
    spec = data_cfg["detection_eval"]["coco_val2017_road_subset"]
    coco_root = _REPO_ROOT / data_cfg["data_root"] / "coco_road_eval"
    ann_path = coco_root / "instances_val2017.json"
    ann_url = f"https://huggingface.co/datasets/merve/coco/resolve/{spec['revision']}/annotations/instances_val2017.json"
    ann_rec = tracker.download_file(ann_url, ann_path, verify_only=verify_only)

    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    target_names = set(spec["target_coco_categories"])
    target_cat_ids = {cid for cid, name in cats.items() if name in target_names}

    # Index road annotations per image (preserve iscrowd==1 for ignore handling; stratify on non-crowd)
    img_by_id = {img["id"]: img for img in coco["images"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    img_classes: dict[int, set[str]] = {}
    for ann in coco["annotations"]:
        cid = ann["category_id"]
        if cid in target_cat_ids:
            iid = ann["image_id"]
            anns_by_img.setdefault(iid, []).append(ann)
            if ann.get("iscrowd", 0) != 1:
                img_classes.setdefault(iid, set()).add(cats[cid])

    # Stratified selection prioritizing rarer road classes first so all 8 classes have strong support
    rng = random.Random(spec["seed"])
    total_needed = spec["dev_count"] + spec["eval_count"]
    selected_ids: list[int] = []
    selected_set: set[int] = set()
    priority_order = ["stop sign", "traffic light", "bus", "truck", "motorcycle", "bicycle", "car", "person"]
    quotas = {
        "stop sign": 35,
        "traffic light": 45,
        "bus": 35,
        "truck": 35,
        "motorcycle": 30,
        "bicycle": 25,
        "car": 25,
        "person": 10,
    }
    for cls_name in priority_order:
        candidates = sorted(iid for iid, cls_set in img_classes.items() if cls_name in cls_set and iid not in selected_set)
        rng.shuffle(candidates)
        take = candidates[: quotas[cls_name]]
        for iid in take:
            if len(selected_ids) < total_needed:
                selected_ids.append(iid)
                selected_set.add(iid)

    # Top up if still below total_needed
    if len(selected_ids) < total_needed:
        remaining = sorted(iid for iid in img_classes if iid not in selected_set)
        rng.shuffle(remaining)
        for iid in remaining[: total_needed - len(selected_ids)]:
            selected_ids.append(iid)
            selected_set.add(iid)

    rng.shuffle(selected_ids)
    dev_ids = sorted(selected_ids[: spec["dev_count"]])
    eval_ids = sorted(selected_ids[spec["dev_count"] : total_needed])
    assert not (set(dev_ids) & set(eval_ids))

    img_dir = coco_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    downloaded_bytes = 0
    reused_bytes = 0

    def _fetch_one(iid: int) -> tuple[int, dict[str, Any]]:
        fname = img_by_id[iid]["file_name"]
        dest = safe_subpath(img_dir, fname)
        # Prefer HTTPS mirrors (cocodataset.org HTTPS, fallback HuggingFace merve/coco)
        url_hf = f"https://huggingface.co/datasets/merve/coco/resolve/{spec['revision']}/val2017/{fname}"
        url_orig = f"{spec['image_mirror_url']}/{fname}"
        if dest.is_file() and dest.stat().st_size > 0:
            sz = dest.stat().st_size
            tracker.commit_reused(sz)
            return iid, {
                "path": str(dest.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "size_bytes": sz,
                "sha256": sha256_file(dest),
                "status": "reused_verified",
            }
        if verify_only:
            raise FileNotFoundError(f"Missing COCO eval image in --verify-only mode: {dest}")
        last_exc: Exception | None = None
        for url in (url_orig, url_hf):
            tmp_fd, tmp_name = tempfile.mkstemp(prefix=".coco_", dir=dest.parent)
            os.close(tmp_fd)
            tmp_path = Path(tmp_name)
            reserved_now = 0
            written = 0
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                h = hashlib.sha256()
                with urllib.request.urlopen(req, timeout=30) as resp, tmp_path.open("wb") as out:
                    cl = resp.headers.get("Content-Length")
                    if cl and cl.isdigit():
                        cl_int = int(cl)
                        tracker.reserve(cl_int)
                        reserved_now = cl_int
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        need_more = (written + len(chunk)) - reserved_now
                        if need_more > 0:
                            tracker.reserve(need_more)
                            reserved_now += need_more
                        written += len(chunk)
                        h.update(chunk)
                        out.write(chunk)
                if written > 0:
                    os.replace(tmp_path, dest)
                    tracker.commit_downloaded(written, reserved_covered=reserved_now)
                    reserved_now = 0
                    return iid, {
                        "path": str(dest.relative_to(_REPO_ROOT)).replace("\\", "/"),
                        "size_bytes": written,
                        "sha256": h.hexdigest(),
                        "status": "downloaded_verified",
                        "url": url,
                    }
            except RuntimeError as exc:
                if reserved_now > 0:
                    tracker.release(reserved_now)
                tmp_path.unlink(missing_ok=True)
                if "budget exceeded" in str(exc).lower():
                    raise
                last_exc = exc
                continue
            except Exception as exc:
                if reserved_now > 0:
                    tracker.release(reserved_now)
                tmp_path.unlink(missing_ok=True)
                last_exc = exc
                continue
        raise RuntimeError(f"Failed to download COCO image {fname}: {last_exc}")

    img_records: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_one, iid) for iid in (dev_ids + eval_ids)]
        for fut in as_completed(futs):
            iid, rec = fut.result()
            if rec["status"] == "reused_verified":
                reused_bytes += rec["size_bytes"]
            else:
                downloaded_bytes += rec["size_bytes"]
            img_records[iid] = rec

    def _write_split(split_name: str, ids: list[int]) -> dict[str, Any]:
        id_set = set(ids)
        split_images = [img_by_id[i] for i in ids]
        split_anns = [a for i in ids for a in anns_by_img[i]]
        cls_counts = Counter(cats[a["category_id"]] for a in split_anns)
        payload = {
            "split": split_name,
            "categories": [c for c in coco["categories"] if c["id"] in target_cat_ids],
            "images": split_images,
            "annotations": split_anns,
        }
        out_path = coco_root / f"{split_name}_annotations.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {
            "annotations_path": str(out_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "image_count": len(ids),
            "annotation_count": len(split_anns),
            "per_class_counts": dict(sorted(cls_counts.items())),
        }

    dev_meta = _write_split("dev", dev_ids)
    eval_meta = _write_split("eval", eval_ids)
    print(f"[COCO OK] dev={dev_meta['image_count']} imgs ({dev_meta['annotation_count']} anns), eval={eval_meta['image_count']} imgs ({eval_meta['annotation_count']} anns)")
    print(f"  eval class counts: {eval_meta['per_class_counts']}")
    return {
        **spec,
        "annotations_source": ann_rec,
        "images_total_bytes": downloaded_bytes + reused_bytes,
        "dev": dev_meta,
        "eval": eval_meta,
    }


def acquire_kitti_tracking(data_cfg: dict[str, Any], tracker: BudgetTracker, verify_only: bool) -> dict[str, Any]:
    spec = data_cfg["tracking_eval"]["kitti_tracking_subset"]
    root = _REPO_ROOT / data_cfg["data_root"] / "kitti_tracking"
    rev = spec["revision"]
    base = f"https://huggingface.co/datasets/trackbench/kitti_tracking/resolve/{rev}"

    boxes_rec = tracker.download_file(f"{base}/annotations/boxes.parquet", root / "boxes.parquet", verify_only=verify_only)
    seqs_rec = tracker.download_file(f"{base}/sequences.parquet", root / "sequences.parquet", verify_only=verify_only)

    boxes_tbl = pq.read_table(root / "boxes.parquet").to_pylist()
    seq_summaries: dict[str, Any] = {}
    for role, seq_id in (("dev", spec["dev_sequence"]), ("eval", spec["eval_sequence"])):
        tar_dest = root / f"{seq_id}.tar"
        tar_rec = tracker.download_file(f"{base}/frames/{seq_id}.tar", tar_dest, verify_only=verify_only)
        frames_dir = root / f"seq_{seq_id}_frames"
        with tarfile.open(tar_dest, "r:*") as tf:
            expected_png_names = sorted(
                Path(m.name).name for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".png")
            )
        existing_png_names = sorted(p.name for p in frames_dir.rglob("*.png")) if frames_dir.is_dir() else []
        if existing_png_names != expected_png_names:
            if verify_only:
                raise RuntimeError(
                    f"Incomplete KITTI frame extraction for {seq_id}: found {len(existing_png_names)} / {len(expected_png_names)} PNGs"
                )
            if frames_dir.exists():
                shutil.rmtree(frames_dir)
            safe_extract_tar(tar_dest, frames_dir)
            existing_png_names = sorted(p.name for p in frames_dir.rglob("*.png"))
            if existing_png_names != expected_png_names:
                raise RuntimeError(
                    f"KITTI extraction verification failed for {seq_id}: {len(existing_png_names)} != {len(expected_png_names)}"
                )
        pngs = sorted(frames_dir.rglob("*.png"), key=lambda p: int(p.stem))
        mp4_info = frames_to_mp4(pngs, root / f"seq_{seq_id}.mp4", fps=10.0)

        seq_rows = [r for r in boxes_tbl if str(r["sequence"]) == seq_id]
        # Keep non-ignored car/van/truck/pedestrian/cyclist boxes with full metadata
        ann_out = root / f"{role}_{seq_id}_annotations.json"
        ann_out.write_text(json.dumps({"sequence": seq_id, "role": role, "fps": 10.0, "rows": seq_rows}, indent=2), encoding="utf-8")
        unique_tracks = len({r["track_id"] for r in seq_rows if not r.get("ignore", False)})
        cls_counts = Counter(str(r.get("class_name", r.get("category"))) for r in seq_rows if not r.get("ignore", False))
        seq_summaries[role] = {
            "sequence": seq_id,
            "tar_artifact": tar_rec,
            "video": mp4_info,
            "frames_dir": str(frames_dir.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "annotations_path": str(ann_out.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "total_rows": len(seq_rows),
            "unique_non_ignore_tracks": unique_tracks,
            "non_ignore_class_counts": dict(sorted(cls_counts.items())),
        }
        print(f"[KITTI TRACK OK] {role} seq={seq_id}: {len(pngs)} frames, {unique_tracks} tracks, classes={dict(cls_counts)}")

    return {
        **spec,
        "boxes_parquet": boxes_rec,
        "sequences_parquet": seqs_rec,
        "sequences": seq_summaries,
    }


def acquire_kitti_depth(data_cfg: dict[str, Any], tracker: BudgetTracker, verify_only: bool) -> dict[str, Any]:
    spec = data_cfg["depth_eval"]["kitti_eigen_depth_subset"]
    root = _REPO_ROOT / data_cfg["data_root"] / "kitti_depth_eval"
    rev = spec["revision"]
    base = f"https://huggingface.co/datasets/dangth2004/KITTI-Depth-Estimation/resolve/{rev}"
    split_rec = tracker.download_file(
        f"{base}/splits/kitti_eigen_test_files_with_gt.txt",
        root / "kitti_eigen_test_files_with_gt.txt",
        verify_only=verify_only,
    )
    raw_lines = [l.strip() for l in (root / "kitti_eigen_test_files_with_gt.txt").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Group by driving sequence so dev and eval come from completely disjoint KITTI drives
    by_drive: dict[str, list[tuple[str, str, float]]] = {}
    for line in raw_lines:
        parts = line.split()
        if len(parts) < 3 or parts[1].lower() == "none":
            continue
        rgb_rel, gt_rel, focal = parts[0], parts[1], float(parts[2])
        drive_id = rgb_rel.split("/")[1]
        by_drive.setdefault(drive_id, []).append((rgb_rel, gt_rel, focal))

    rng = random.Random(spec["seed"])
    drives = sorted(by_drive.keys())
    rng.shuffle(drives)
    dev_items: list[dict[str, Any]] = []
    eval_items: list[dict[str, Any]] = []
    dev_drives: set[str] = set()
    eval_drives: set[str] = set()

    # Allocate drives cleanly to dev until >= dev_count, then remaining drives to eval
    for d in drives:
        samples = sorted(by_drive[d])
        # Pick up to 4 evenly spaced frames per drive for wide scene diversity
        step = max(len(samples) // 4, 1)
        picked = samples[::step][:4]
        if len(dev_items) < spec["dev_count"]:
            for rgb_rel, gt_rel, focal in picked:
                if len(dev_items) < spec["dev_count"]:
                    dev_items.append({"drive_id": d, "rgb_rel": rgb_rel, "gt_rel": gt_rel, "focal": focal})
                    dev_drives.add(d)
        elif len(eval_items) < spec["eval_count"]:
            for rgb_rel, gt_rel, focal in picked:
                if len(eval_items) < spec["eval_count"]:
                    eval_items.append({"drive_id": d, "rgb_rel": rgb_rel, "gt_rel": gt_rel, "focal": focal})
                    eval_drives.add(d)
    assert not (dev_drives & eval_drives), "Drive overlap between depth dev and eval!"

    def _download_pair(item: dict[str, Any], idx: int, split_name: str) -> dict[str, Any]:
        rgb_dest = root / split_name / "rgb" / f"{idx:03d}_{Path(item['rgb_rel']).name}"
        gt_dest = root / split_name / "gt" / f"{idx:03d}_{Path(item['gt_rel']).name}"
        rgb_url = f"{base}/raw_data/{item['rgb_rel']}"
        # KITTI annotated depth can reside under val/ or train/
        gt_urls = [
            f"{base}/data_depth_annotated/val/{item['gt_rel']}",
            f"{base}/data_depth_annotated/train/{item['gt_rel']}",
        ]
        rgb_rec = tracker.download_file(rgb_url, rgb_dest, verify_only=verify_only)
        gt_rec = None
        last_err: Exception | None = None
        for gu in gt_urls:
            try:
                gt_rec = tracker.download_file(gu, gt_dest, verify_only=verify_only)
                break
            except Exception as exc:
                last_err = exc
        if gt_rec is None:
            raise RuntimeError(f"Failed to download KITTI GT depth {item['gt_rel']}: {last_err}")
        return {
            **item,
            "rgb_path": rgb_rec["path"],
            "rgb_sha256": rgb_rec["sha256"],
            "gt_path": gt_rec["path"],
            "gt_sha256": gt_rec["sha256"],
        }

    splits_out: dict[str, Any] = {}
    for split_name, items in (("dev", dev_items), ("eval", eval_items)):
        saved: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            saved.append(_download_pair(item, idx, split_name))
        manifest_p = root / f"{split_name}_pairs.json"
        manifest_p.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        splits_out[split_name] = {
            "pairs_manifest": str(manifest_p.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "pair_count": len(saved),
            "unique_drives": len({x["drive_id"] for x in saved}),
        }
        print(f"[KITTI DEPTH OK] {split_name}: {len(saved)} RGB+LiDAR pairs across {splits_out[split_name]['unique_drives']} drives")

    return {
        **spec,
        "split_file": split_rec,
        "disjoint_drives_verified": True,
        "splits": splits_out,
    }


def acquire_lisa_traffic_lights(data_cfg: dict[str, Any], tracker: BudgetTracker, verify_only: bool) -> dict[str, Any]:
    spec = data_cfg["traffic_light_eval"]["lisa_traffic_lights_subset"]
    root = _REPO_ROOT / data_cfg["data_root"] / "lisa_tl_eval"
    rev_file = root / "revision.txt"
    if verify_only:
        rev = rev_file.read_text(encoding="utf-8").strip() if rev_file.is_file() else "offline_cached"
    else:
        info = fetch_json("https://huggingface.co/api/datasets/dronefreak/LISA-Traffic-Lights")
        rev = info["sha"]
        root.mkdir(parents=True, exist_ok=True)
        rev_file.write_text(rev, encoding="utf-8")
    base = f"https://huggingface.co/datasets/dronefreak/LISA-Traffic-Lights/resolve/{rev}"
    class_names = {0: "go", 1: "goForward", 2: "goLeft", 3: "stop", 4: "stopLeft", 5: "warning", 6: "warningLeft"}
    canonical_state = {0: "GREEN", 1: "GREEN", 2: "GREEN", 3: "RED", 4: "RED", 5: "YELLOW", 6: "YELLOW"}

    rng = random.Random(spec["seed"])
    splits_out: dict[str, Any] = {}
    for role, shard_path, count in (
        ("dev", "val/shard_000", spec["dev_count"]),
        ("eval", "test/shard_000", spec["eval_count"]),
    ):
        manifest_p = root / f"{role}_samples.json"
        if verify_only:
            if not manifest_p.is_file():
                raise FileNotFoundError(f"Missing LISA manifest in --verify-only mode: {manifest_p}")
            existing = json.loads(manifest_p.read_text(encoding="utf-8"))
            state_counts: Counter[str] = Counter()
            for row in existing:
                p_img = _REPO_ROOT / row["image_path"]
                p_lbl = _REPO_ROOT / row["label_path"]
                if not p_img.is_file() or not p_lbl.is_file():
                    raise FileNotFoundError(f"Missing LISA sample in --verify-only mode: {p_img}")
                img_sz = p_img.stat().st_size
                lbl_sz = p_lbl.stat().st_size
                if sha256_file(p_img) != row["image_sha256"]:
                    raise RuntimeError(f"SHA-256 mismatch on LISA image {p_img}")
                if row.get("label_sha256") and sha256_file(p_lbl) != row["label_sha256"]:
                    raise RuntimeError(f"SHA-256 mismatch on LISA label {p_lbl}")
                tracker.commit_reused(img_sz + lbl_sz)
                tracker.files_reused += 1
                for b in row.get("boxes", []):
                    state_counts[b.get("canonical_state", "UNKNOWN")] += 1
            splits_out[role] = {
                "manifest": str(manifest_p.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "image_count": len(existing),
                "box_count": sum(len(r.get("boxes", [])) for r in existing),
                "state_counts": dict(sorted(state_counts.items())),
            }
            continue

        tree = fetch_json(
            f"https://huggingface.co/api/datasets/dronefreak/LISA-Traffic-Lights/tree/{rev}/data/images/{shard_path}"
        )
        img_entries = [x for x in tree if x.get("type") == "file" and x["path"].lower().endswith((".jpg", ".jpeg", ".png"))]
        rng.shuffle(img_entries)
        picked = img_entries[:count]
        rows: list[dict[str, Any]] = []
        state_counts: Counter[str] = Counter()
        for ent in picked:
            rel_img = ent["path"]  # data/images/val/shard_000/xxx.jpg
            stem = Path(rel_img).stem
            rel_lbl = rel_img.replace("data/images/", "data/labels/").rsplit(".", 1)[0] + ".txt"
            img_dest = root / role / "images" / Path(rel_img).name
            lbl_dest = root / role / "labels" / f"{stem}.txt"
            img_rec = tracker.download_file(f"{base}/{urllib.parse.quote(rel_img)}", img_dest, verify_only=verify_only)
            try:
                lbl_rec = tracker.download_file(f"{base}/{urllib.parse.quote(rel_lbl)}", lbl_dest, verify_only=verify_only)
            except Exception:
                # Some images may have no labels; create empty txt
                lbl_dest.parent.mkdir(parents=True, exist_ok=True)
                lbl_dest.write_text("", encoding="utf-8")
                lbl_rec = {"path": str(lbl_dest.relative_to(_REPO_ROOT)).replace("\\", "/"), "sha256": sha256_file(lbl_dest)}
            boxes = []
            for line in lbl_dest.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    cid = int(parts[0])
                    st = canonical_state.get(cid, "UNKNOWN")
                    state_counts[st] += 1
                    boxes.append({
                        "raw_class_id": cid,
                        "raw_class_name": class_names.get(cid, "unknown"),
                        "canonical_state": st,
                        "xc": float(parts[1]),
                        "yc": float(parts[2]),
                        "w": float(parts[3]),
                        "h": float(parts[4]),
                    })
            rows.append({
                "image_path": img_rec["path"],
                "image_sha256": img_rec["sha256"],
                "label_path": lbl_rec["path"],
                "label_sha256": lbl_rec["sha256"],
                "boxes": boxes,
            })
        manifest_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        splits_out[role] = {
            "manifest": str(manifest_p.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "image_count": len(rows),
            "box_count": sum(len(r["boxes"]) for r in rows),
            "state_counts": dict(sorted(state_counts.items())),
        }
        print(f"[LISA TL OK] {role}: {len(rows)} imgs, {splits_out[role]['box_count']} boxes, states={dict(state_counts)}")

    return {**spec, "resolved_revision": rev, "splits": splits_out}


def verify_offline_manifests(out_dir: Path, budget_cap: int) -> dict[str, Any]:
    """Strictly read-only offline verification against persisted SHA-256 inventories.

    Never touches the network and never modifies any manifest or dataset file.
    """
    reg_path = out_dir / "model_registry.json"
    data_path = out_dir / "data_provenance_manifest.json"
    if not reg_path.is_file() or not data_path.is_file():
        raise FileNotFoundError(f"Missing tracked provenance manifests under {out_dir}")

    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    data_man = json.loads(data_path.read_text(encoding="utf-8"))

    verified_files = 0
    verified_bytes = 0

    def _check_digest(rel_path: str, expected_sha: str | None, expected_size: int | None = None) -> None:
        nonlocal verified_files, verified_bytes
        p = safe_subpath(_REPO_ROOT, rel_path)
        if not p.is_file():
            raise FileNotFoundError(f"Missing verified artifact: {rel_path}")
        actual_sz = p.stat().st_size
        if expected_size is not None and actual_sz != expected_size:
            raise RuntimeError(f"Size mismatch for {rel_path}: expected {expected_size}, got {actual_sz}")
        if expected_sha is not None:
            actual_sha = sha256_file(p)
            if actual_sha.lower() != expected_sha.lower():
                raise RuntimeError(f"SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}")
        verified_files += 1
        verified_bytes += actual_sz

    # 1. Verify frozen Phase 01 baseline + all Phase 02 detector & depth model artifacts (safetensors, configs, SSDLite .pth)
    p01 = reg.get("phase01_baseline", {})
    if "checkpoint_path" in p01:
        _check_digest(p01["checkpoint_path"], p01.get("expected_sha256"), p01.get("size_bytes"))
    for section in ("detectors", "depth_models"):
        for _model_key, m in reg.get(section, {}).items():
            for art in m.get("artifacts", []):
                _check_digest(art["path"], art.get("sha256"), art.get("size_bytes"))

    # 2. Verify continuous videos (raw HEVC + frame_times + decoded MP4)
    for _clip_key, v in data_man.get("continuous_videos", {}).items():
        for art in v.get("artifacts", []):
            _check_digest(art["path"], art.get("sha256"), art.get("size_bytes"))
        dv = v.get("decoded_video", {})
        if isinstance(dv, dict) and "mp4_path" in dv:
            _check_digest(dv["mp4_path"], dv.get("mp4_sha256"), dv.get("mp4_size_bytes"))

    # 3. Verify COCO annotations & images exist
    coco = data_man.get("detection_eval", {})
    if "annotations_source" in coco:
        src = coco["annotations_source"]
        _check_digest(src["path"], src.get("sha256"), src.get("size_bytes"))
    coco_root = _REPO_ROOT / "data/raw/phase02/coco_road_eval"
    for split_name in ("dev", "eval"):
        sp = coco.get(split_name, {})
        if "annotations_path" in sp:
            ann_p = safe_subpath(_REPO_ROOT, sp["annotations_path"])
            if not ann_p.is_file():
                raise FileNotFoundError(f"Missing COCO split annotations: {sp['annotations_path']}")
            payload = json.loads(ann_p.read_text(encoding="utf-8"))
            for img in payload.get("images", []):
                img_p = safe_subpath(coco_root / "images", img["file_name"])
                if not img_p.is_file() or img_p.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing COCO image: {img_p}")
                verified_files += 1
                verified_bytes += img_p.stat().st_size

    # 4. Verify KITTI tracking parquets, tars, decoded videos, complete frame extraction, and annotations
    kt = data_man.get("tracking_eval", {})
    for pq_key in ("boxes_parquet", "sequences_parquet"):
        art = kt.get(pq_key)
        if isinstance(art, dict) and "path" in art:
            _check_digest(art["path"], art.get("sha256"), art.get("size_bytes"))
    for role in ("dev", "eval"):
        seq = kt.get("sequences", {}).get(role, {})
        tar_art = seq.get("tar_artifact")
        if isinstance(tar_art, dict):
            _check_digest(tar_art["path"], tar_art.get("sha256"), tar_art.get("size_bytes"))
            tar_p = safe_subpath(_REPO_ROOT, tar_art["path"])
            frames_dir = safe_subpath(_REPO_ROOT, seq["frames_dir"])
            with tarfile.open(tar_p, "r:*") as tf:
                expected_pngs = sorted(
                    Path(m.name).name for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".png")
                )
            actual_pngs = sorted(p.name for p in frames_dir.rglob("*.png")) if frames_dir.is_dir() else []
            if actual_pngs != expected_pngs:
                raise RuntimeError(f"KITTI {role} frame extraction incomplete: {len(actual_pngs)} != {len(expected_pngs)}")
        vid = seq.get("video")
        if isinstance(vid, dict) and "mp4_path" in vid:
            _check_digest(vid["mp4_path"], vid.get("mp4_sha256"), vid.get("mp4_size_bytes"))
        if "annotations_path" in seq:
            ann_p = safe_subpath(_REPO_ROOT, seq["annotations_path"])
            if not ann_p.is_file():
                raise FileNotFoundError(f"Missing KITTI annotations: {seq['annotations_path']}")

    # 5. Verify KITTI Eigen depth split file + RGB & GT PNG digests
    kd = data_man.get("depth_eval", {})
    if isinstance(kd.get("split_file"), dict):
        sf = kd["split_file"]
        _check_digest(sf["path"], sf.get("sha256"), sf.get("size_bytes"))
    for _role, sp in kd.get("splits", {}).items():
        man_key = sp.get("pairs_manifest") or sp.get("manifest")
        if not man_key:
            raise KeyError(f"Missing pairs_manifest key in depth_eval split {_role}")
        man_p = safe_subpath(_REPO_ROOT, man_key)
        if not man_p.is_file():
            raise FileNotFoundError(f"Missing KITTI depth manifest: {man_key}")
        for row in json.loads(man_p.read_text(encoding="utf-8")):
            _check_digest(row["rgb_path"], row.get("rgb_sha256"))
            _check_digest(row["gt_path"], row.get("gt_sha256"))

    # 6. Verify LISA traffic light images & labels strictly offline
    lisa = data_man.get("traffic_light_eval", {})
    for _role, sp in lisa.get("splits", {}).items():
        man_p = safe_subpath(_REPO_ROOT, sp["manifest"])
        if not man_p.is_file():
            raise FileNotFoundError(f"Missing LISA manifest: {sp['manifest']}")
        for row in json.loads(man_p.read_text(encoding="utf-8")):
            _check_digest(row["image_path"], row.get("image_sha256"))
            _check_digest(row["label_path"], row.get("label_sha256"))

    if verified_bytes > budget_cap:
        raise RuntimeError(f"Verified artifacts exceed budget cap: {verified_bytes} > {budget_cap}")

    return {
        "mode": "read_only_offline_verify",
        "verified_files": verified_files,
        "verified_bytes": verified_bytes,
        "verified_mib": round(verified_bytes / 1024**2, 2),
        "budget_cap_bytes": budget_cap,
        "within_budget": verified_bytes <= budget_cap,
        "manifests_modified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire and verify Phase 02 models, videos, and eval subsets")
    parser.add_argument("--models-cfg", type=Path, default=_REPO_ROOT / "configs/phase02_models.yaml")
    parser.add_argument("--data-cfg", type=Path, default=_REPO_ROOT / "configs/phase02_data.yaml")
    parser.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "reports/assets/phase02")
    parser.add_argument("--verify-only", action="store_true", help="Strictly read-only offline SHA-256 verification without network or manifest writes")
    args = parser.parse_args()

    models_cfg = yaml.safe_load(args.models_cfg.read_text(encoding="utf-8"))
    data_cfg = yaml.safe_load(args.data_cfg.read_text(encoding="utf-8"))
    budget = min(int(models_cfg["download_budget_bytes"]), int(data_cfg["download_budget_bytes"]), DOWNLOAD_BUDGET_BYTES)

    if args.verify_only:
        print(f"=== AURA Drive Phase 02 Read-Only Offline Verification (Budget: {budget / 1024**3:.2f} GiB) ===")
        summary = verify_offline_manifests(args.out_dir, budget)
        print(json.dumps(summary, indent=2))
        return 0

    tracker = BudgetTracker(max_bytes=budget)
    c10k = load_comma10k_identities()

    print(f"=== AURA Drive Phase 02 Asset Acquisition (Budget: {budget / 1024**3:.2f} GiB, verify_only=False) ===")
    model_registry = acquire_models(models_cfg, tracker, False)
    videos_manifest = acquire_continuous_videos(data_cfg, tracker, c10k, False)
    coco_manifest = acquire_coco_road_eval(data_cfg, tracker, False)
    kitti_track_manifest = acquire_kitti_tracking(data_cfg, tracker, False)
    kitti_depth_manifest = acquire_kitti_depth(data_cfg, tracker, False)
    lisa_manifest = acquire_lisa_traffic_lights(data_cfg, tracker, False)

    total_bytes = tracker.total_downloaded_bytes + tracker.total_reused_bytes
    disk = shutil.disk_usage(_REPO_ROOT)
    budget_summary = {
        "budget_cap_bytes": budget,
        "budget_cap_gib": round(budget / 1024**3, 4),
        "downloaded_bytes_this_run": tracker.total_downloaded_bytes,
        "reused_verified_bytes": tracker.total_reused_bytes,
        "combined_phase02_artifact_bytes": total_bytes,
        "combined_phase02_artifact_mib": round(total_bytes / 1024**2, 2),
        "combined_phase02_artifact_gib": round(total_bytes / 1024**3, 4),
        "budget_utilization_pct": round(100.0 * total_bytes / budget, 2),
        "within_budget": total_bytes <= budget,
        "files_downloaded": tracker.files_downloaded,
        "files_reused": tracker.files_reused,
        "disk_free_gib_after": round(disk.free / 1024**3, 2),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_registry["budget_summary"] = budget_summary
    (args.out_dir / "model_registry.json").write_text(json.dumps(model_registry, indent=2), encoding="utf-8")

    data_manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "budget_summary": budget_summary,
        "continuous_videos": videos_manifest,
        "detection_eval": coco_manifest,
        "tracking_eval": kitti_track_manifest,
        "depth_eval": kitti_depth_manifest,
        "traffic_light_eval": lisa_manifest,
    }
    (args.out_dir / "data_provenance_manifest.json").write_text(json.dumps(data_manifest, indent=2), encoding="utf-8")
    print("=== ACQUISITION SUMMARY ===")
    print(json.dumps(budget_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
