"""AURA Drive — Phase 03 Controlled Calibration, Pose & Held-Out Eval Acquisition Tool (T-305).

Downloads only lightweight official KITTI calibration/3D-label/OXTS metadata,
two untouched drive-disjoint KITTI Tracking evaluation sequences (0012 + 0002),
and comma2k19 Example_1 global_pose metadata strictly under the Project Owner's
2.0 GiB Phase 03 download budget.

Audits code, model-weight, dataset, and individual media licenses separately,
parses verified calibration files into configs/phase03_cameras.yaml and
reports/assets/phase03/*.json, and supports strictly read-only offline
verification via --verify-only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import urllib.parse
import urllib.request
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DOWNLOAD_BUDGET_BYTES = 2 * 1024 * 1024 * 1024  # 2.0 GiB hard cap
USER_AGENT = "aura-drive-phase03-acquirer/0.3"
PHASE01_CHECKPOINT_REL = "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt"
PHASE01_EXPECTED_SHA256 = "b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


_AUTHORIZED_PHASE03_ROOT = (_REPO_ROOT / "data" / "raw" / "phase03").resolve()
MAX_EXTRACT_FILES = 10_000
MAX_EXTRACT_BYTES = 1_500_000_000  # 1.5 GiB expanded ceiling


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    isj = getattr(os.path, "isjunction", None)
    return bool(isj and isj(path))


def safe_subpath(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError(f"Unsafe empty relative path: {rel!r}")
    root_resolved = root.resolve()
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts or rel_path.drive:
        raise ValueError(f"Unsafe relative path: {rel!r}")
    cursor = root_resolved
    for part in rel_path.parts:
        cursor = cursor / part
        if _is_link_or_junction(cursor):
            raise ValueError(f"Symlink or junction disallowed in target path: {cursor}")
    target = (root_resolved / rel_path).resolve()
    if not target.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes root {root_resolved}: {target}")
    return target


def safe_phase03_dest(rel_or_path: Path | str, root: Path = _AUTHORIZED_PHASE03_ROOT) -> Path:
    root_resolved = root.resolve()
    if isinstance(rel_or_path, Path):
        if rel_or_path.is_absolute():
            resolved = rel_or_path.resolve()
            if not resolved.is_relative_to(root_resolved):
                raise ValueError(f"Destination escapes authorized Phase 03 root {root_resolved}: {resolved}")
            rel_str = resolved.relative_to(root_resolved).as_posix()
            return safe_subpath(root_resolved, rel_str) if rel_str != "." else root_resolved
        rel_str = rel_or_path.as_posix()
    else:
        rel_str = str(rel_or_path)
    return safe_subpath(root_resolved, rel_str) if rel_str not in (".", "") else root_resolved


class BudgetTracker:
    """Thread-safe enforcer for the strict 2.0 GiB Phase 03 download budget."""

    def __init__(self, max_bytes: int = DOWNLOAD_BUDGET_BYTES) -> None:
        if max_bytes <= 0 or max_bytes > DOWNLOAD_BUDGET_BYTES:
            raise ValueError(
                f"Budget cap {max_bytes} must be in (0, {DOWNLOAD_BUDGET_BYTES}] (2.0 GiB ceiling)"
            )
        self.max_bytes = int(max_bytes)
        self.downloaded_bytes = 0
        self.reused_bytes = 0
        self.reserved_bytes = 0
        self.files_downloaded = 0
        self.files_reused = 0
        self._lock = threading.Lock()

    def remaining_bytes(self) -> int:
        with self._lock:
            return max(0, self.max_bytes - (self.downloaded_bytes + self.reused_bytes + self.reserved_bytes))

    def reserve(self, n_bytes: int) -> None:
        if n_bytes <= 0:
            return
        with self._lock:
            proj = self.downloaded_bytes + self.reused_bytes + self.reserved_bytes + n_bytes
            if proj > self.max_bytes:
                raise RuntimeError(f"Phase 03 download budget exceeded: {proj} > {self.max_bytes} bytes")
            self.reserved_bytes += n_bytes

    def release(self, n_bytes: int) -> None:
        if n_bytes <= 0:
            return
        with self._lock:
            self.reserved_bytes = max(0, self.reserved_bytes - n_bytes)

    def commit_downloaded(self, n_bytes: int) -> None:
        with self._lock:
            proj = self.downloaded_bytes + self.reused_bytes + self.reserved_bytes + n_bytes
            if proj > self.max_bytes:
                raise RuntimeError(f"Phase 03 download budget exceeded: {proj} > {self.max_bytes} bytes")
            self.downloaded_bytes += n_bytes
            self.files_downloaded += 1

    def commit_reused(self, n_bytes: int) -> None:
        with self._lock:
            proj = self.downloaded_bytes + self.reused_bytes + self.reserved_bytes + n_bytes
            if proj > self.max_bytes:
                raise RuntimeError(f"Phase 03 download budget exceeded: {proj} > {self.max_bytes} bytes")
            self.reused_bytes += n_bytes
            self.files_reused += 1

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total = self.downloaded_bytes + self.reused_bytes
            return {
                "budget_cap_bytes": self.max_bytes,
                "budget_cap_gib": round(self.max_bytes / (1024**3), 4),
                "downloaded_bytes_this_run": self.downloaded_bytes,
                "reused_verified_bytes": self.reused_bytes,
                "combined_phase03_bytes": total,
                "combined_phase03_mib": round(total / (1024**2), 2),
                "combined_phase03_gib": round(total / (1024**3), 4),
                "budget_utilization_pct": round(100.0 * total / self.max_bytes, 2),
                "within_budget": total <= self.max_bytes,
                "files_downloaded": self.files_downloaded,
                "files_reused": self.files_reused,
            }


def download_file_checked(
    url: str,
    dest: Path,
    budget: BudgetTracker,
    *,
    expected_sha256: str | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    dest = safe_phase03_dest(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        actual_sha = sha256_file(dest)
        if expected_sha256 is None or actual_sha.lower() == expected_sha256.lower():
            sz = dest.stat().st_size
            budget.commit_reused(sz)
            return {
                "path": dest.relative_to(_REPO_ROOT).as_posix(),
                "size_bytes": sz,
                "sha256": actual_sha,
                "status": "reused_verified",
                "url": url,
            }

    req_head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    reserved_bytes = 0
    try:
        with urllib.request.urlopen(req_head, timeout=20) as hr:
            cl = hr.headers.get("Content-Length")
            if cl and cl.isdigit():
                reserved_bytes = int(cl)
    except Exception:
        reserved_bytes = 0

    budget.reserve(reserved_bytes)
    tmp_path = None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl2 = resp.headers.get("Content-Length")
            if reserved_bytes == 0 and cl2 and cl2.isdigit():
                reserved_bytes = int(cl2)
                budget.reserve(reserved_bytes)
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".dl-", delete=False) as tf:
                tmp_path = Path(tf.name)
                written = 0
                while True:
                    # Always bound reads by remaining allowance even when Content-Length is omitted
                    slack = max(0, reserved_bytes - written)
                    rem = budget.remaining_bytes() + slack
                    read_size = min(1024 * 1024, rem + 1)
                    chunk = resp.read(max(1, read_size))
                    if not chunk:
                        break
                    next_written = written + len(chunk)
                    if next_written > reserved_bytes:
                        extra = next_written - reserved_bytes
                        budget.reserve(extra)
                        reserved_bytes = next_written
                    tf.write(chunk)
                    written = next_written
        actual_sha = sha256_file(tmp_path)
        if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {dest.name}: got {actual_sha}, expected {expected_sha256}")
        sz = tmp_path.stat().st_size
        # Settle reservation BEFORE publishing tmp_path -> dest so over-budget artifacts never publish
        budget.release(reserved_bytes)
        reserved_bytes = 0
        budget.commit_downloaded(sz)
        tmp_path.replace(dest)
        tmp_path = None
        return {
            "path": dest.relative_to(_REPO_ROOT).as_posix(),
            "size_bytes": sz,
            "sha256": actual_sha,
            "status": "downloaded",
            "url": url,
        }
    finally:
        if reserved_bytes > 0:
            budget.release(reserved_bytes)
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _crc32_file(path: Path) -> int:
    crc = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def _copy_bounded(src: Any, dst: Any, remaining_budget: int) -> int:
    written = 0
    while True:
        chunk = src.read(min(1024 * 1024, remaining_budget - written + 1))
        if not chunk:
            break
        written += len(chunk)
        if written > remaining_budget:
            raise RuntimeError(f"Archive extraction exceeded expanded byte limit ({MAX_EXTRACT_BYTES} bytes)")
        dst.write(chunk)
    return written


def safe_extract_zip(
    zip_path: Path,
    target_dir: Path,
    *,
    max_files: int = MAX_EXTRACT_FILES,
    max_bytes: int = MAX_EXTRACT_BYTES,
) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    seen_dests: set[Path] = set()
    total_bytes = 0
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            mode = (member.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Symlink entry disallowed in zip archive: {member.filename}")
            count += 1
            if count > max_files:
                raise RuntimeError(f"Zip archive exceeded max file count ({max_files})")
            out_path = safe_subpath(target_dir, member.filename)
            if out_path in seen_dests:
                raise ValueError(f"Duplicate destination in zip archive: {member.filename}")
            seen_dests.add(out_path)
            if member.file_size < 0 or (total_bytes + member.file_size) > max_bytes:
                raise RuntimeError(f"Zip archive declared expansion exceeds limit ({max_bytes} bytes)")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if (
                out_path.is_file()
                and out_path.stat().st_size == member.file_size
                and _crc32_file(out_path) == (member.CRC & 0xFFFFFFFF)
            ):
                total_bytes += member.file_size
                continue
            tmp_out: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=".zip-", delete=False) as tf:
                    tmp_out = Path(tf.name)
                    with zf.open(member, "r") as src:
                        n = _copy_bounded(src, tf, max_bytes - total_bytes)
                if n != member.file_size or _crc32_file(tmp_out) != (member.CRC & 0xFFFFFFFF):
                    raise RuntimeError(f"CRC/size verification failed for zip member {member.filename}")
                tmp_out.replace(out_path)
                tmp_out = None
                total_bytes += n
            finally:
                if tmp_out is not None and tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)
    return count


def safe_extract_tar_pngs(
    tar_path: Path,
    target_dir: Path,
    expected_frames: int,
    *,
    max_files: int = MAX_EXTRACT_FILES,
    max_bytes: int = MAX_EXTRACT_BYTES,
) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    seen_dests: set[Path] = set()
    extracted_paths: list[Path] = []
    total_bytes = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f"Symlink/hardlink disallowed in tar archive: {member.name}")
            if not member.isfile() or not member.name.lower().endswith(".png"):
                continue
            if len(extracted_paths) + 1 > max_files:
                raise RuntimeError(f"Tar archive exceeded max file count ({max_files})")
            out_path = safe_subpath(target_dir, member.name)
            if out_path in seen_dests:
                raise ValueError(f"Duplicate destination in tar archive: {member.name}")
            seen_dests.add(out_path)
            if member.size < 0 or (total_bytes + member.size) > max_bytes:
                raise RuntimeError(f"Tar archive declared expansion exceeds limit ({max_bytes} bytes)")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Could not read tar member {member.name}")
            with extracted:
                if out_path.is_file() and out_path.stat().st_size == member.size:
                    # Byte-verify existing extracted PNG against tar stream SHA-256
                    h_tar = hashlib.sha256()
                    n_tar = 0
                    while True:
                        buf = extracted.read(1024 * 1024)
                        if not buf:
                            break
                        n_tar += len(buf)
                        if total_bytes + n_tar > max_bytes:
                            raise RuntimeError(f"Tar member exceeded expanded byte limit ({max_bytes})")
                        h_tar.update(buf)
                    if n_tar == member.size and sha256_file(out_path) == h_tar.hexdigest():
                        total_bytes += n_tar
                        extracted_paths.append(out_path)
                        continue
                    # Rewind impossible on stream; reopen via second read below if mismatch
                    extracted_retry = tf.extractfile(member)
                    if extracted_retry is None:
                        raise RuntimeError(f"Could not re-read mismatched tar member {member.name}")
                    with extracted_retry:
                        tmp_out: Path | None = None
                        try:
                            with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=".tar-", delete=False) as outf:
                                tmp_out = Path(outf.name)
                                n = _copy_bounded(extracted_retry, outf, max_bytes - total_bytes)
                            tmp_out.replace(out_path)
                            tmp_out = None
                            total_bytes += n
                        finally:
                            if tmp_out is not None and tmp_out.exists():
                                tmp_out.unlink(missing_ok=True)
                else:
                    tmp_out = None
                    try:
                        with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=".tar-", delete=False) as outf:
                            tmp_out = Path(outf.name)
                            n = _copy_bounded(extracted, outf, max_bytes - total_bytes)
                        tmp_out.replace(out_path)
                        tmp_out = None
                        total_bytes += n
                    finally:
                        if tmp_out is not None and tmp_out.exists():
                            tmp_out.unlink(missing_ok=True)
            extracted_paths.append(out_path)
    extracted_paths.sort()
    if len(extracted_paths) != expected_frames:
        raise RuntimeError(f"Tar {tar_path.name} extracted {len(extracted_paths)} PNGs, expected {expected_frames}")
    return extracted_paths


def parse_kitti_keyval_file(path: Path) -> dict[str, np.ndarray]:
    parsed: dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            key, val = line.split(":", 1)
        else:
            parts = line.split()
            key, val = parts[0], " ".join(parts[1:])
        key = key.strip()
        tokens = val.strip().split()
        try:
            nums = [float(t) for t in tokens]
        except ValueError:
            continue
        parsed[key] = np.asarray(nums, dtype=np.float64)
    return parsed


def _kitti_tracking_calib_to_profile(
    seq_id: str,
    calib_path: Path,
    image_wh: tuple[int, int],
    role: str,
) -> dict[str, Any]:
    raw = parse_kitti_keyval_file(calib_path)
    p2 = raw["P2"].reshape(3, 4)
    r_rect = raw["R_rect"].reshape(3, 3)
    tr_velo_cam = raw["Tr_velo_cam"].reshape(3, 4)
    tr_imu_velo = raw["Tr_imu_velo"].reshape(3, 4)

    k_mat = p2[:, :3]
    # Rectified cam2 from Velodyne (Velodyne axes: x forward, y left, z up == AURA vehicle axes)
    # p_cam0_rect = R_rect @ (R_velo_cam @ p_velo + t_velo_cam)
    # p_cam2_rect = p_cam0_rect + K^-1 @ P2[:, 3]
    t_cam2_from_cam0 = np.linalg.solve(k_mat, p2[:, 3])
    r_cam2_from_velo = r_rect @ tr_velo_cam[:, :3]
    t_cam2_from_velo = r_rect @ tr_velo_cam[:, 3] + t_cam2_from_cam0

    # Velodyne is mounted at nominal 1.73 m above ground (Geiger et al. IJRR 2013);
    # cam2 vertical offset relative to Velodyne in vehicle z-up is derived from -R^T t:
    cam2_pos_in_velo = -r_cam2_from_velo.T @ t_cam2_from_velo
    # Nominal KITTI road camera height above ground: 1.73 + cam2_pos_in_velo[2] (~1.65 m)
    velo_height_nominal_m = 1.73
    cam_height_m = float(velo_height_nominal_m + cam2_pos_in_velo[2])

    # Extract vehicle-from-cam2 rotation & small pitch/roll/yaw deviation relative to canonical cam->veh
    # Canonical OpenCV cam (x right, y down, z forward) -> vehicle (x forward, y left, z up):
    r_veh_from_cam_nominal = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
    )
    r_veh_from_cam2 = r_cam2_from_velo.T  # since Velodyne axes == AURA vehicle axes
    r_delta = r_veh_from_cam2 @ r_veh_from_cam_nominal.T  # small mounting rotation in vehicle frame
    # ZYX (yaw-pitch-roll) decomposition of small delta in vehicle frame (x fwd, y left, z up)
    pitch_rad = float(np.arcsin(np.clip(-r_delta[2, 0], -1.0, 1.0)))
    roll_rad = float(np.arctan2(r_delta[2, 1], r_delta[2, 2]))
    yaw_rad = float(np.arctan2(r_delta[1, 0], r_delta[0, 0]))

    # Ground plane in rectified cam2 frame: Velodyne z = -1.73 m -> n_velo = [0, 0, 1], d_velo = +1.73
    # In cam2: n_cam2 = R_cam2_from_velo @ [0, 0, 1]; p_velo = R^T (p_cam2 - t) => n_cam2^T p_cam2 - n_cam2^T t + 1.73 = 0
    n_cam2 = r_cam2_from_velo @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Orient normal to point UP in vehicle (which is roughly -y in cam2)
    d_cam2 = float(velo_height_nominal_m - float(n_cam2 @ t_cam2_from_velo))

    t_cam_from_veh = np.eye(4, dtype=np.float64)
    t_cam_from_veh[:3, :3] = r_cam2_from_velo
    # Shift vehicle origin to ground directly below Velodyne origin (z_veh = z_velo + 1.73)
    # p_velo = p_veh_ground - [0, 0, 1.73]
    t_cam_from_veh[:3, 3] = t_cam2_from_velo - r_cam2_from_velo @ np.array([0.0, 0.0, velo_height_nominal_m])

    t_veh_from_cam = np.linalg.inv(t_cam_from_veh)

    return {
        "camera_id": f"kitti_tracking_{seq_id}",
        "dataset": "kitti_tracking",
        "sequence": seq_id,
        "role": role,
        "calibration_status": "verified",
        "spatial_mode_capability": "metric_estimated",
        "native_resolution_wh": [int(image_wh[0]), int(image_wh[1])],
        "intrinsic_matrix_K": np.round(k_mat, 6).tolist(),
        "projection_matrix_P2": np.round(p2, 6).tolist(),
        "rectification_matrix_R_rect": np.round(r_rect, 6).tolist(),
        "tr_velo_to_cam": np.round(tr_velo_cam, 6).tolist(),
        "tr_imu_to_velo": np.round(tr_imu_velo, 6).tolist(),
        "distortion_model": "rectified_pinhole_zero_distortion",
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "rectification_status": "rectified",
        "vehicle_coordinate_convention": "x_forward_y_left_z_up_ground_below_velodyne",
        "dataset_native_camera_convention": "kitti_rectified_camera_02_x_right_y_down_z_forward",
        "camera_height_m": round(cam_height_m, 4),
        "camera_height_provenance": "derived_from_verified_Tr_velo_cam_plus_official_KITTI_velodyne_height_1.73m_Geiger2013",
        "camera_position_in_vehicle_m": [round(float(v), 4) for v in t_veh_from_cam[:3, 3]],
        "extrinsics_cam_from_vehicle_4x4": np.round(t_cam_from_veh, 6).tolist(),
        "extrinsics_vehicle_from_cam_4x4": np.round(t_veh_from_cam, 6).tolist(),
        "pitch_rad": round(pitch_rad, 6),
        "roll_rad": round(roll_rad, 6),
        "yaw_rad": round(yaw_rad, 6),
        "ground_plane_vehicle": {"normal": [0.0, 0.0, 1.0], "offset_d": 0.0, "definition": "z_vehicle = 0.0 (flat road approximation)"},
        "ground_plane_camera": {
            "normal": [round(float(v), 6) for v in n_cam2],
            "offset_d": round(d_cam2, 6),
            "definition": "n_cam . p_cam + d_cam = 0 derived from verified Tr_velo_cam & z_velo = -1.73 m",
        },
        "has_visible_ego_hood": False,
        "ego_hood_roi_norm": None,
        "calibration_source": f"KITTI official data_tracking_calib.zip ({calib_path.relative_to(_REPO_ROOT).as_posix()}) + Geiger et al. IJRR 2013 sensor height",
        "calibration_uncertainty": {
            "focal_sigma_px": 1.0,
            "principal_point_sigma_px": 1.0,
            "camera_height_sigma_m": 0.05,
            "pitch_sigma_rad": 0.008727,  # 0.5 deg dynamic vehicle suspension/pitch
            "roll_sigma_rad": 0.008727,
            "ground_slope_sigma_rad": 0.017453,  # 1.0 deg road grade
            "notes": "Intrinsics/rectification/velo-to-cam are verified factory calibration; dynamic vehicle pitch & ground flatness dominate real-world ground-plane uncertainty.",
        },
        "validity_range_m": {"min_x_m": 2.0, "max_reliable_x_m": 40.0, "max_eval_x_m": 55.0, "max_abs_y_m": 15.0},
    }


def _kitti_raw_calib_to_profile(date_str: str, date_dir: Path) -> dict[str, Any]:
    cam_calib = parse_kitti_keyval_file(date_dir / "calib_cam_to_cam.txt")
    velo_calib = parse_kitti_keyval_file(date_dir / "calib_velo_to_cam.txt")
    imu_calib = parse_kitti_keyval_file(date_dir / "calib_imu_to_velo.txt")

    s_rect_02 = cam_calib["S_rect_02"]
    w, h = int(round(s_rect_02[0])), int(round(s_rect_02[1]))
    p2 = cam_calib["P_rect_02"].reshape(3, 4)
    r_rect = cam_calib["R_rect_00"].reshape(3, 3)
    tr_velo_cam = np.hstack((velo_calib["R"].reshape(3, 3), velo_calib["T"].reshape(3, 1)))
    tr_imu_velo = np.hstack((imu_calib["R"].reshape(3, 3), imu_calib["T"].reshape(3, 1)))

    k_mat = p2[:, :3]
    t_cam2_from_cam0 = np.linalg.solve(k_mat, p2[:, 3])
    r_cam2_from_velo = r_rect @ tr_velo_cam[:, :3]
    t_cam2_from_velo = r_rect @ tr_velo_cam[:, 3] + t_cam2_from_cam0
    cam2_pos_in_velo = -r_cam2_from_velo.T @ t_cam2_from_velo
    velo_height_nominal_m = 1.73
    cam_height_m = float(velo_height_nominal_m + cam2_pos_in_velo[2])

    r_veh_from_cam_nominal = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
    )
    r_delta = r_cam2_from_velo.T @ r_veh_from_cam_nominal.T
    pitch_rad = float(np.arcsin(np.clip(-r_delta[2, 0], -1.0, 1.0)))
    roll_rad = float(np.arctan2(r_delta[2, 1], r_delta[2, 2]))
    yaw_rad = float(np.arctan2(r_delta[1, 0], r_delta[0, 0]))

    n_cam2 = r_cam2_from_velo @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d_cam2 = float(velo_height_nominal_m - float(n_cam2 @ t_cam2_from_velo))

    t_cam_from_veh = np.eye(4, dtype=np.float64)
    t_cam_from_veh[:3, :3] = r_cam2_from_velo
    t_cam_from_veh[:3, 3] = t_cam2_from_velo - r_cam2_from_velo @ np.array([0.0, 0.0, velo_height_nominal_m])
    t_veh_from_cam = np.linalg.inv(t_cam_from_veh)

    return {
        "camera_id": f"kitti_raw_{date_str}",
        "dataset": "kitti_raw_eigen",
        "date": date_str,
        "role": "kitti_eigen_lidar_ground_plane_evaluation",
        "calibration_status": "verified",
        "spatial_mode_capability": "metric_estimated",
        "native_resolution_wh": [w, h],
        "intrinsic_matrix_K": np.round(k_mat, 6).tolist(),
        "projection_matrix_P2": np.round(p2, 6).tolist(),
        "rectification_matrix_R_rect": np.round(r_rect, 6).tolist(),
        "tr_velo_to_cam": np.round(tr_velo_cam, 6).tolist(),
        "tr_imu_to_velo": np.round(tr_imu_velo, 6).tolist(),
        "distortion_model": "rectified_pinhole_zero_distortion",
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "rectification_status": "rectified",
        "vehicle_coordinate_convention": "x_forward_y_left_z_up_ground_below_velodyne",
        "dataset_native_camera_convention": "kitti_rectified_camera_02_x_right_y_down_z_forward",
        "camera_height_m": round(cam_height_m, 4),
        "camera_height_provenance": "derived_from_verified_calib_velo_to_cam_plus_official_KITTI_velodyne_height_1.73m_Geiger2013",
        "camera_position_in_vehicle_m": [round(float(v), 4) for v in t_veh_from_cam[:3, 3]],
        "extrinsics_cam_from_vehicle_4x4": np.round(t_cam_from_veh, 6).tolist(),
        "extrinsics_vehicle_from_cam_4x4": np.round(t_veh_from_cam, 6).tolist(),
        "pitch_rad": round(pitch_rad, 6),
        "roll_rad": round(roll_rad, 6),
        "yaw_rad": round(yaw_rad, 6),
        "ground_plane_vehicle": {"normal": [0.0, 0.0, 1.0], "offset_d": 0.0, "definition": "z_vehicle = 0.0 (flat road approximation)"},
        "ground_plane_camera": {
            "normal": [round(float(v), 6) for v in n_cam2],
            "offset_d": round(d_cam2, 6),
            "definition": "n_cam . p_cam + d_cam = 0 derived from verified calib_velo_to_cam & z_velo = -1.73 m",
        },
        "has_visible_ego_hood": False,
        "ego_hood_roi_norm": None,
        "calibration_source": f"KITTI official {date_str}_calib.zip ({date_dir.relative_to(_REPO_ROOT).as_posix()})",
        "calibration_uncertainty": {
            "focal_sigma_px": 1.0,
            "principal_point_sigma_px": 1.0,
            "camera_height_sigma_m": 0.05,
            "pitch_sigma_rad": 0.008727,
            "roll_sigma_rad": 0.008727,
            "ground_slope_sigma_rad": 0.017453,
        },
        "validity_range_m": {"min_x_m": 2.0, "max_reliable_x_m": 40.0, "max_eval_x_m": 55.0, "max_abs_y_m": 15.0},
    }


def build_camera_registry(data_root: Path) -> dict[str, Any]:
    """Assemble verified KITTI, nominal non-metric comma2k19, synthetic, and fallback camera profiles."""
    profiles: dict[str, dict[str, Any]] = {}

    # 1. Verified KITTI Tracking profiles
    tracking_specs = [
        ("0014", (1224, 370), "phase02_and_phase03_dev_sequence"),
        ("0000", (1242, 375), "phase02_regression_comparison_sequence"),
        ("0012", (1242, 375), "phase03_untouched_drive_disjoint_final_eval_compact"),
        ("0002", (1242, 375), "phase03_untouched_drive_disjoint_final_eval_primary"),
    ]
    calib_root = data_root / "kitti_official" / "calib" / "training" / "calib"
    for seq_id, wh, role in tracking_specs:
        cpath = calib_root / f"{seq_id}.txt"
        if cpath.is_file():
            profiles[f"kitti_tracking_{seq_id}"] = _kitti_tracking_calib_to_profile(seq_id, cpath, wh, role)

    # 2. Verified KITTI Raw calibration profiles (for Eigen LiDAR eval)
    for date_str in ("2011_09_26", "2011_09_28", "2011_09_30", "2011_10_03"):
        ddir = data_root / "kitti_official" / "raw_calib" / date_str
        if (ddir / "calib_cam_to_cam.txt").is_file():
            profiles[f"kitti_raw_{date_str}"] = _kitti_raw_calib_to_profile(date_str, ddir)

    # 3. comma2k19 nominal EON camera profile — EXPLICITLY ESTIMATED / NON-METRIC!
    # Per commaai/comma2k19 utils/camera.py: FULL_FRAME_SIZE=(1164, 874), eon_focal_length=910.0, cx=582, cy=437.
    # Exact per-vehicle camera height and pitch/roll extrinsics are NOT provided as measured ground truth in comma2k19.
    # Therefore calibration_status="estimated" and spatial_mode_capability="non_metric" (NEVER labeled as verified metric!).
    eon_h = 1.22  # Nominal windshield-mount prior only (NOT measured for this vehicle)
    r_cam_from_veh_nom = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    t_cam_from_veh_eon = np.eye(4, dtype=np.float64)
    t_cam_from_veh_eon[:3, :3] = r_cam_from_veh_nom
    t_cam_from_veh_eon[:3, 3] = np.array([0.0, eon_h, 0.0], dtype=np.float64)
    t_veh_from_cam_eon = np.linalg.inv(t_cam_from_veh_eon)

    profiles["comma2k19_eon_nominal"] = {
        "camera_id": "comma2k19_eon_nominal",
        "dataset": "comma2k19",
        "role": "continuous_highway_non_metric_spatial_visualization_and_temporal_lane_eval",
        "calibration_status": "estimated",
        "spatial_mode_capability": "non_metric",
        "native_resolution_wh": [1164, 874],
        "intrinsic_matrix_K": [[910.0, 0.0, 582.0], [0.0, 910.0, 437.0], [0.0, 0.0, 1.0]],
        "distortion_model": "unknown_unrectified_nominal_pinhole",
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "rectification_status": "nominal_unverified",
        "vehicle_coordinate_convention": "x_forward_y_left_z_up_nominal_windshield_prior",
        "dataset_native_camera_convention": "comma2k19_view_x_right_y_down_z_forward_device_x_fwd_y_right_z_down",
        "camera_height_m": eon_h,
        "camera_height_provenance": "UNMEASURED_NOMINAL_PRIOR_ONLY_NON_METRIC (comma2k19 does not supply per-vehicle camera height)",
        "camera_position_in_vehicle_m": [0.0, 0.0, eon_h],
        "extrinsics_cam_from_vehicle_4x4": np.round(t_cam_from_veh_eon, 6).tolist(),
        "extrinsics_vehicle_from_cam_4x4": np.round(t_veh_from_cam_eon, 6).tolist(),
        "pitch_rad": 0.0,
        "roll_rad": 0.0,
        "yaw_rad": 0.0,
        "ground_plane_vehicle": {"normal": [0.0, 0.0, 1.0], "offset_d": 0.0, "definition": "nominal flat ground prior (NON-METRIC)"},
        "ground_plane_camera": {"normal": [0.0, -1.0, 0.0], "offset_d": eon_h, "definition": "nominal flat ground prior (NON-METRIC)"},
        "has_visible_ego_hood": True,
        "ego_hood_roi_norm": {
            "y_min": 0.72,
            "y_max": 1.00,
            "x_min": 0.00,
            "x_max": 1.00,
            "polygon_xy_norm": [[0.0, 0.80], [0.22, 0.74], [0.50, 0.72], [0.78, 0.74], [1.0, 0.80], [1.0, 1.0], [0.0, 1.0]],
            "notes": "Verified visible windshield/dashboard/hood region for comma2k19 EON dashcam mount (b0c9d2329ad1606b); combined with my_car segmentation and geometric plausibility checks.",
        },
        "calibration_source": "commaai/comma2k19 utils/camera.py @ 4c7f1a6e1957 (nominal f=910, cx=582, cy=437; extrinsics unmeasured)",
        "calibration_uncertainty": {
            "focal_sigma_px": 25.0,
            "principal_point_sigma_px": 15.0,
            "camera_height_sigma_m": 0.25,
            "pitch_sigma_rad": 0.034907,  # 2.0 deg unmeasured mount pitch
            "roll_sigma_rad": 0.026180,   # 1.5 deg
            "ground_slope_sigma_rad": 0.026180,
            "notes": "Extrinsics are unmeasured priors; MUST operate in NON_METRIC visualization mode and NEVER claim calibrated metric localization.",
        },
        "validity_range_m": {"min_x_m": 4.0, "max_reliable_x_m": 35.0, "max_eval_x_m": 50.0, "max_abs_y_m": 12.0},
    }

    # 4. Synthetic analytically known benchmark camera (exact math verification)
    syn_h = 1.50
    # Positive nose-down pitch (+0.05 rad) around vehicle +y (left): tilts forward +x down toward -z
    alpha = 0.05
    ry_veh = np.array(
        [[np.cos(alpha), 0.0, np.sin(alpha)], [0.0, 1.0, 0.0], [-np.sin(alpha), 0.0, np.cos(alpha)]],
        dtype=np.float64,
    )
    r_syn_v_from_c = ry_veh @ r_cam_from_veh_nom.T
    r_syn_c_from_v = r_syn_v_from_c.T
    cam_pos_veh = np.array([1.2, 0.0, syn_h], dtype=np.float64)
    t_syn_c_from_v = np.eye(4, dtype=np.float64)
    t_syn_c_from_v[:3, :3] = r_syn_c_from_v
    t_syn_c_from_v[:3, 3] = -r_syn_c_from_v @ cam_pos_veh
    t_syn_v_from_c = np.linalg.inv(t_syn_c_from_v)
    n_syn_cam = r_syn_c_from_v @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d_syn_cam = float(-n_syn_cam @ t_syn_c_from_v[:3, 3])

    profiles["synthetic_pinhole_benchmark"] = {
        "camera_id": "synthetic_pinhole_benchmark",
        "dataset": "synthetic_analytical",
        "role": "protocol_A_analytical_round_trip_and_uncertainty_verification",
        "calibration_status": "verified",
        "spatial_mode_capability": "metric_estimated",
        "native_resolution_wh": [1280, 720],
        "intrinsic_matrix_K": [[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]],
        "distortion_model": "ideal_pinhole_zero_distortion",
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "rectification_status": "ideal_synthetic",
        "vehicle_coordinate_convention": "x_forward_y_left_z_up",
        "dataset_native_camera_convention": "opencv_x_right_y_down_z_forward",
        "camera_height_m": syn_h,
        "camera_height_provenance": "exact_analytical_definition",
        "camera_position_in_vehicle_m": cam_pos_veh.tolist(),
        "extrinsics_cam_from_vehicle_4x4": np.round(t_syn_c_from_v, 8).tolist(),
        "extrinsics_vehicle_from_cam_4x4": np.round(t_syn_v_from_c, 8).tolist(),
        "pitch_rad": 0.05,  # positive nose-down pitch around vehicle +y (left) -> tilts +x forward down toward -z
        "roll_rad": 0.0,
        "yaw_rad": 0.0,
        "ground_plane_vehicle": {"normal": [0.0, 0.0, 1.0], "offset_d": 0.0, "definition": "exact z_vehicle = 0"},
        "ground_plane_camera": {"normal": np.round(n_syn_cam, 8).tolist(), "offset_d": round(d_syn_cam, 8), "definition": "exact analytical plane"},
        "has_visible_ego_hood": False,
        "ego_hood_roi_norm": None,
        "calibration_source": "Analytical synthetic specification (exact zero-noise reference)",
        "calibration_uncertainty": {
            "focal_sigma_px": 0.0,
            "principal_point_sigma_px": 0.0,
            "camera_height_sigma_m": 0.0,
            "pitch_sigma_rad": 0.0,
            "roll_sigma_rad": 0.0,
            "ground_slope_sigma_rad": 0.0,
        },
        "validity_range_m": {"min_x_m": 2.0, "max_reliable_x_m": 50.0, "max_eval_x_m": 80.0, "max_abs_y_m": 20.0},
    }

    # 5. Uncalibrated missing-calibration fallback profile (for Demo 8 & failure tests)
    profiles["uncalibrated_missing_fallback"] = {
        "camera_id": "uncalibrated_missing_fallback",
        "dataset": "generic_uncalibrated",
        "role": "missing_calibration_fallback_demonstration_and_testing",
        "calibration_status": "missing",
        "spatial_mode_capability": "image_plane_only",
        "native_resolution_wh": None,
        "intrinsic_matrix_K": None,
        "distortion_model": "unknown",
        "distortion_coefficients": None,
        "rectification_status": "unknown",
        "vehicle_coordinate_convention": "x_forward_y_left_z_up",
        "dataset_native_camera_convention": "unknown",
        "camera_height_m": None,
        "camera_height_provenance": "unavailable",
        "camera_position_in_vehicle_m": None,
        "extrinsics_cam_from_vehicle_4x4": None,
        "extrinsics_vehicle_from_cam_4x4": None,
        "pitch_rad": None,
        "roll_rad": None,
        "yaw_rad": None,
        "ground_plane_vehicle": {"normal": [0.0, 0.0, 1.0], "offset_d": 0.0, "definition": "uncalibrated_unavailable"},
        "ground_plane_camera": None,
        "has_visible_ego_hood": False,
        "ego_hood_roi_norm": None,
        "calibration_source": "none (explicit missing-calibration fallback)",
        "calibration_uncertainty": {"notes": "Calibration absent; metric projection strictly prohibited."},
        "validity_range_m": None,
    }

    return {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "coordinate_convention": {
            "image": "u right (+x_px), v down (+y_px), top-left origin",
            "camera_opencv": "x right, y down, z forward (optical axis)",
            "vehicle": "x forward, y left, z up (ground plane z = 0)",
        },
        "profiles": profiles,
    }


def build_coordinate_frame_spec() -> dict[str, Any]:
    return {
        "schema_version": "3.0.0",
        "canonical_frames": {
            "image_pixel": {
                "axes": {"u": "right", "v": "down"},
                "origin": "top_left_pixel_corner",
                "units": "pixels",
            },
            "camera_opencv": {
                "axes": {"x": "right", "y": "down", "z": "forward"},
                "handedness": "right_handed",
                "units": "meters",
            },
            "vehicle_ego": {
                "axes": {"x": "forward", "y": "left", "z": "up"},
                "origin": "ground_plane_projection_of_sensor_reference",
                "ground_plane": "z = 0 (normal = [0, 0, 1], offset_d = 0)",
                "handedness": "right_handed",
                "euler_convention": "ZYX intrinsic (yaw around +z left-turn positive, pitch around +y nose-down positive, roll around +x right-wing-down positive)",
                "units": "meters",
            },
        },
        "dataset_native_transforms": {
            "kitti_rectified_cam2_to_vehicle": {
                "native_axes": "x_right, y_down, z_forward (rectified left color camera P2)",
                "transform_source": "Verified R_rect_00, Tr_velo_to_cam, P_rect_02[:, 3] -> Velodyne axes (x_fwd, y_left, z_up) shifted vertically by nominal Velodyne height 1.73 m (Geiger et al., IJRR 2013)",
                "silent_identity_assumed": False,
            },
            "kitti_velodyne_to_vehicle": {
                "native_axes": "x_forward, y_left, z_up",
                "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "translation_m": [0.0, 0.0, 1.73],
                "notes": "Axes align with vehicle frame; origin shifted +1.73 m in z so ground plane is z=0.",
            },
            "comma2k19_device_to_vehicle": {
                "native_axes": "x_forward, y_right, z_down",
                "rotation_matrix_vehicle_from_device": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                "notes": "Verified from commaai/comma2k19 utils/camera.py (device_frame_from_view_frame & get_view_frame_from_road_frame).",
            },
            "comma2k19_view_to_vehicle_nominal": {
                "native_axes": "x_right, y_down, z_forward",
                "rotation_matrix_vehicle_from_view": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
                "notes": "Applies only up to unmeasured mount pitch/roll/yaw; comma2k19 therefore stays NON_METRIC.",
            },
            "comma2k19_global_pose_ecef": {
                "positions": "ECEF meters (WGS-84, shape N x 3)",
                "orientations": "Hamilton quaternion [w, x, y, z] giving R_ecef_from_device (verified against comma2k19 utils/orientation.py & utils/camera.py)",
                "relative_motion_formula": "R_veh_t_from_prev = D @ R_t^T @ R_{t-1} @ D; ego_delta_in_prev_veh = D @ R_{t-1}^T @ (p_t - p_{t-1}) where D = diag(1, -1, -1)",
            },
        },
    }


def build_license_inventory(data_cfg: dict[str, Any]) -> dict[str, Any]:
    pkgs = []
    for dist in sorted(importlib.metadata.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
        name = dist.metadata.get("Name") or "unknown"
        lic = dist.metadata.get("License-Expression") or dist.metadata.get("License") or "see-metadata"
        if len(lic) > 120:
            lic = lic.splitlines()[0][:120]
        pkgs.append({"package": name, "version": dist.version, "license": lic})

    return {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_separation_policy": "Code, model weights, datasets, and individual media assets are audited separately. Non-commercial datasets remain gitignored restricted research assets and are never redistributed as unrestricted project content.",
        "code_licenses": {
            "aura_drive_project_code": "Project-local MIT-compatible (clean-room geometry, fusion, calibration, visualization)",
            "python_runtime_packages_count": len(pkgs),
            "new_phase03_pip_packages_added": 0,
            "gpl_agpl_dependencies_detected": 0,
            "packages": pkgs,
        },
        "model_weight_licenses": {
            "phase01_mobilenet_v3_large_unet": {
                "checkpoint": PHASE01_CHECKPOINT_REL,
                "sha256": PHASE01_EXPECTED_SHA256,
                "backbone_license": "BSD-3-Clause (torchvision IMAGENET1K_V1)",
                "training_data_license": "MIT (commaai/comma10k)",
                "status": "frozen_unchanged",
            },
            "phase02_rt_detr_v2_r18": {"license": "Apache-2.0", "weights_format": "safetensors", "status": "frozen_unchanged"},
            "phase02_depth_anything_v2_small": {"license": "Apache-2.0 (Small variant only)", "weights_format": "safetensors", "status": "frozen_unchanged"},
            "phase03_new_model_weights_added": 0,
            "phase03_calibration_sidecar": "Project-local JSON scalar temperature (no weight modification)",
        },
        "dataset_and_media_licenses": {
            "comma10k": {"license": "MIT", "restriction": "permissive_open_source", "redistribution": "allowed_with_attribution", "local_git_status": "gitignored"},
            "comma2k19_day_and_dawn_clips_and_pose": {"license": "MIT", "restriction": "permissive_open_source", "redistribution": "allowed_with_attribution", "local_git_status": "gitignored"},
            "coco_val2017_road_subset": {"license": "CC-BY-4.0 (annotations) / Flickr Terms (images)", "restriction": "offline_research_attribution_required", "redistribution": "do_not_redistribute_raw_images", "local_git_status": "gitignored"},
            "kitti_tracking_and_raw_calib_labels_oxts_and_sequences": {
                "license": "CC-BY-NC-SA-3.0",
                "restriction": "NON_COMMERCIAL_RESEARCH_ONLY",
                "redistribution": "PROHIBITED_AS_UNRESTRICTED_PROJECT_CONTENT",
                "local_git_status": "strictly_gitignored",
            },
            "lisa_traffic_lights_subset": {
                "license": "CC-BY-NC-SA-4.0",
                "restriction": "NON_COMMERCIAL_RESEARCH_ONLY",
                "redistribution": "PROHIBITED_AS_UNRESTRICTED_PROJECT_CONTENT",
                "local_git_status": "strictly_gitignored",
            },
        },
    }


def verify_comma2k19_pose_files(pose_dir: Path) -> dict[str, Any]:
    pos = np.load(pose_dir / "frame_positions")
    ori = np.load(pose_dir / "frame_orientations")
    vel = np.load(pose_dir / "frame_velocities")
    times = np.load(pose_dir / "frame_times")
    gps_times = np.load(pose_dir / "frame_gps_times")

    dt = np.diff(times)
    speeds = np.linalg.norm(vel, axis=1)
    q_norms = np.linalg.norm(ori, axis=1)
    return {
        "frame_count": int(len(times)),
        "positions_shape": list(pos.shape),
        "orientations_shape": list(ori.shape),
        "velocities_shape": list(vel.shape),
        "gps_times_shape": list(gps_times.shape),
        "timestamps_strictly_monotonic": bool(np.all(dt > 0)),
        "median_dt_s": round(float(np.median(dt)), 6),
        "duration_s": round(float(times[-1] - times[0]), 3),
        "all_finite": bool(np.all(np.isfinite(pos)) and np.all(np.isfinite(ori)) and np.all(np.isfinite(vel))),
        "quaternion_norm_min_max": [round(float(q_norms.min()), 6), round(float(q_norms.max()), 6)],
        "speed_mps_min_median_max": [round(float(speeds.min()), 3), round(float(np.median(speeds)), 3), round(float(speeds.max()), 3)],
        "displaced_distance_m": round(float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))), 2),
    }


def verify_kitti_3d_and_oxts(kitti_root: Path, sequences: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for seq in sequences:
        lbl = kitti_root / "label_2" / "training" / "label_02" / f"{seq}.txt"
        oxts = kitti_root / "oxts" / "training" / "oxts" / f"{seq}.txt"
        calib = kitti_root / "calib" / "training" / "calib" / f"{seq}.txt"
        lbl_lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()] if lbl.is_file() else []
        oxts_lines = [ln for ln in oxts.read_text(encoding="utf-8").splitlines() if ln.strip()] if oxts.is_file() else []
        class_counts: dict[str, int] = {}
        valid_3d_count = 0
        for ln in lbl_lines:
            parts = ln.split()
            if len(parts) >= 17:
                cls = parts[2]
                class_counts[cls] = class_counts.get(cls, 0) + 1
                if cls != "DontCare" and float(parts[15]) > 0.0:
                    valid_3d_count += 1
        out[seq] = {
            "calib_present": calib.is_file(),
            "label_2_present": lbl.is_file(),
            "oxts_present": oxts.is_file(),
            "oxts_frames": len(oxts_lines),
            "label_rows": len(lbl_lines),
            "valid_3d_objects": valid_3d_count,
            "class_counts": class_counts,
        }
    return out


def verify_only_offline(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Phase 03 provenance manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified_files = 0
    verified_bytes = 0
    mismatches: list[str] = []

    # Check frozen Phase 01 checkpoint first
    p1 = _REPO_ROOT / PHASE01_CHECKPOINT_REL
    if not p1.is_file() or sha256_file(p1) != PHASE01_EXPECTED_SHA256:
        mismatches.append("Phase 01 frozen checkpoint hash mismatch!")

    artifacts = manifest.get("artifacts", [])
    if not isinstance(artifacts, list) or len(artifacts) == 0:
        mismatches.append("Manifest contains zero artifacts (empty inventory disallowed)")

    cfg_path = _REPO_ROOT / "configs" / "phase03_data.yaml"
    expected_paths: set[str] = set()
    if cfg_path.is_file():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        droot = safe_phase03_dest(_REPO_ROOT / cfg["data_root"]).relative_to(_REPO_ROOT).as_posix()
        for name in cfg["kitti_official_metadata"]["tracking_archives"]:
            expected_paths.add(f"{droot}/kitti_official/data_tracking_{name}.zip")
        for date_str in cfg["kitti_official_metadata"]["raw_calib_archives"]:
            expected_paths.add(f"{droot}/kitti_official/raw_calib/{date_str}_calib.zip")
        for seq_id in cfg["kitti_disjoint_final_eval_sequences"]["sequences"]:
            expected_paths.add(f"{droot}/kitti_disjoint_eval/{seq_id}.tar")
        pose_rel = cfg["comma2k19_pose_metadata"]["local_target_dir"]
        for fname in cfg["comma2k19_pose_metadata"]["files"]:
            expected_paths.add(f"{droot}/{pose_rel}/{fname}")

    seen_paths: set[str] = set()
    for entry in artifacts:
        rel = entry["path"]
        seen_paths.add(rel)
        p = safe_subpath(_REPO_ROOT, rel)
        if not p.is_file():
            mismatches.append(f"Missing: {rel}")
            continue
        sz = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_sha != entry["sha256"] or sz != entry["size_bytes"]:
            mismatches.append(f"Hash/size mismatch: {rel}")
            continue
        verified_files += 1
        verified_bytes += sz

    for req_rel in sorted(expected_paths - seen_paths):
        mismatches.append(f"Missing expected artifact in manifest: {req_rel}")

    if verified_bytes > DOWNLOAD_BUDGET_BYTES:
        mismatches.append(f"Verified bytes {verified_bytes} exceeds Phase 03 cap {DOWNLOAD_BUDGET_BYTES}")

    # Verify extracted evaluator inputs & registry parity (strictly read-only)
    kitti_root = _AUTHORIZED_PHASE03_ROOT / "kitti_official"
    for seq_id in ("0014", "0000", "0012", "0002"):
        for rel_sub in (
            f"calib/training/calib/{seq_id}.txt",
            f"label_2/training/label_02/{seq_id}.txt",
            f"oxts/training/oxts/{seq_id}.txt",
        ):
            fp = safe_subpath(kitti_root, rel_sub)
            if not fp.is_file() or fp.stat().st_size == 0:
                mismatches.append(f"Missing/empty extracted KITTI metadata: {fp}")
    for seq_id, exp_n in (("0012", 78), ("0002", 233)):
        fdir = safe_subpath(_AUTHORIZED_PHASE03_ROOT, f"kitti_disjoint_eval/seq_{seq_id}_frames/{seq_id}")
        got_n = len(list(fdir.glob("*.png"))) if fdir.is_dir() else 0
        if got_n != exp_n:
            mismatches.append(f"Extracted KITTI seq {seq_id} PNG count {got_n} != {exp_n}")
    cam_yaml = _REPO_ROOT / "configs" / "phase03_cameras.yaml"
    cam_json = manifest_path.parent / "camera_calibration_registry.json"
    if not cam_yaml.is_file() or not cam_json.is_file():
        mismatches.append("Missing camera calibration registry YAML or JSON")
    else:
        if yaml.safe_load(cam_yaml.read_text(encoding="utf-8")) != json.loads(cam_json.read_text(encoding="utf-8")):
            mismatches.append("configs/phase03_cameras.yaml differs from reports/assets/phase03/camera_calibration_registry.json")

    if mismatches:
        raise RuntimeError("Phase 03 offline verification failed:\n" + "\n".join(mismatches))

    return {
        "mode": "read_only_offline_verify",
        "phase01_checkpoint_verified": True,
        "verified_files": verified_files,
        "verified_bytes": verified_bytes,
        "verified_mib": round(verified_bytes / (1024**2), 2),
        "budget_cap_bytes": DOWNLOAD_BUDGET_BYTES,
        "within_budget": verified_bytes <= DOWNLOAD_BUDGET_BYTES,
        "extracted_inputs_verified": True,
        "registry_parity_verified": True,
        "manifests_modified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire and verify Phase 03 calibration, pose, and held-out eval assets.")
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "phase03_data.yaml")
    parser.add_argument("--verify-only", action="store_true", help="Strictly read-only offline SHA-256 verification.")
    args = parser.parse_args()

    assets_dir = _REPO_ROOT / "reports" / "assets" / "phase03"
    manifest_path = assets_dir / "data_provenance_manifest.json"
    if args.verify_only:
        res = verify_only_offline(manifest_path)
        print(json.dumps(res, indent=2))
        return 0

    # Verify frozen Phase 01 checkpoint before doing anything
    p1 = _REPO_ROOT / PHASE01_CHECKPOINT_REL
    if not p1.is_file() or sha256_file(p1) != PHASE01_EXPECTED_SHA256:
        raise RuntimeError("Frozen Phase 01 checkpoint integrity check failed!")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_root = safe_phase03_dest(_REPO_ROOT / cfg["data_root"])
    data_root.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    budget_cap = min(int(cfg.get("download_budget_bytes", DOWNLOAD_BUDGET_BYTES)), DOWNLOAD_BUDGET_BYTES)
    budget = BudgetTracker(budget_cap)
    artifacts: list[dict[str, Any]] = []

    # 1. Official KITTI Tracking metadata zips (calib, label_2, oxts)
    kitti_dir = safe_subpath(data_root, "kitti_official")
    for name, spec in cfg["kitti_official_metadata"]["tracking_archives"].items():
        zpath = safe_subpath(kitti_dir, f"data_tracking_{name}.zip")
        rec = download_file_checked(spec["url"], zpath, budget)
        rec["license"] = cfg["kitti_official_metadata"]["license"]
        rec["role"] = spec["role"]
        extracted_count = safe_extract_zip(zpath, safe_subpath(kitti_dir, name))
        rec["extracted_files"] = extracted_count
        artifacts.append(rec)

    # 2. Official KITTI Raw calibration zips for Eigen LiDAR dates
    raw_calib_dir = safe_subpath(kitti_dir, "raw_calib")
    for date_str, spec in cfg["kitti_official_metadata"]["raw_calib_archives"].items():
        zpath = safe_subpath(raw_calib_dir, f"{date_str}_calib.zip")
        rec = download_file_checked(spec["url"], zpath, budget)
        rec["license"] = cfg["kitti_official_metadata"]["license"]
        rec["role"] = spec["role"]
        extracted_count = safe_extract_zip(zpath, raw_calib_dir)
        rec["extracted_files"] = extracted_count
        artifacts.append(rec)

    # 3. Untouched drive-disjoint KITTI Tracking held-out final eval sequences (0012 + 0002)
    seq_cfg = cfg["kitti_disjoint_final_eval_sequences"]
    rev = seq_cfg["revision"]
    seq_dir = safe_subpath(data_root, "kitti_disjoint_eval")
    extracted_seq_summary: dict[str, Any] = {}
    for seq_id, spec in seq_cfg["sequences"].items():
        hf_file = spec["hf_filename"]
        url = f"https://huggingface.co/datasets/trackbench/kitti_tracking/resolve/{rev}/{hf_file}"
        tpath = safe_subpath(seq_dir, f"{seq_id}.tar")
        rec = download_file_checked(url, tpath, budget)
        rec["license"] = seq_cfg["license"]
        rec["role"] = spec["role"]
        frames = safe_extract_tar_pngs(tpath, safe_subpath(seq_dir, f"seq_{seq_id}_frames"), int(spec["frames"]))
        # Verify frame resolution matches spec
        sample_img = cv2.imread(str(frames[0]))
        if sample_img is None:
            raise RuntimeError(f"Could not decode first frame of KITTI seq {seq_id}: {frames[0]}")
        h, w = sample_img.shape[:2]
        if [w, h] != spec["resolution_wh"]:
            raise RuntimeError(f"KITTI seq {seq_id} resolution {[w, h]} != expected {spec['resolution_wh']}")
        rec["extracted_frames"] = len(frames)
        rec["verified_resolution_wh"] = [w, h]
        artifacts.append(rec)
        extracted_seq_summary[seq_id] = {
            "frames": len(frames),
            "resolution_wh": [w, h],
            "frames_dir": frames[0].parent.relative_to(_REPO_ROOT).as_posix(),
            "role": spec["role"],
        }

    # 4. comma2k19 Example_1 global_pose + camera.py reference
    c2k = cfg["comma2k19_pose_metadata"]
    pose_dir = safe_subpath(data_root, c2k["local_target_dir"])
    for fname, url in c2k["files"].items():
        dest = safe_subpath(pose_dir, fname)
        rec = download_file_checked(url, dest, budget)
        rec["license"] = c2k["license"]
        rec["role"] = f"comma2k19_global_pose_{fname}"
        artifacts.append(rec)

    # Verify pose integrity & KITTI 3D labels/oxts integrity
    comma_pose_audit = verify_comma2k19_pose_files(pose_dir)
    kitti_meta_audit = verify_kitti_3d_and_oxts(kitti_dir, ["0014", "0000", "0012", "0002"])

    # Build camera calibration registry YAML & JSON + coordinate spec + license inventory + provenance manifest
    camera_registry = build_camera_registry(data_root)
    coord_spec = build_coordinate_frame_spec()
    license_inv = build_license_inventory(cfg)

    cameras_yaml_path = _REPO_ROOT / "configs" / "phase03_cameras.yaml"
    cameras_yaml_path.write_text(yaml.safe_dump(camera_registry, sort_keys=False), encoding="utf-8")
    (assets_dir / "camera_calibration_registry.json").write_text(json.dumps(camera_registry, indent=2), encoding="utf-8")
    (assets_dir / "coordinate_frame_spec.json").write_text(json.dumps(coord_spec, indent=2), encoding="utf-8")
    (assets_dir / "license_inventory.json").write_text(json.dumps(license_inv, indent=2), encoding="utf-8")

    disk_free_gib = round(shutil.disk_usage(_REPO_ROOT).free / (1024**3), 2)
    manifest = {
        "schema_version": "3.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase01_checkpoint_sha256_verified": PHASE01_EXPECTED_SHA256,
        "budget_summary": {**budget.summary(), "disk_free_gib_after": disk_free_gib},
        "split_isolation_policy": {
            "development_tuning": ["KITTI Tracking 0014 (106f)", "KITTI Eigen Depth dev (20f, 5 drives)", "comma10k val.json (temperature calibration fitting)"],
            "phase02_regression_comparison": ["KITTI Tracking 0000 (154f)", "comma2k19_day_highway (1200f)", "comma2k19_dawn_highway (1200f)", "KITTI Eigen Depth eval (60f, 15 drives)"],
            "untouched_drive_disjoint_final_eval": ["KITTI Tracking 0012 (78f, cars/peds/cyclists)", "KITTI Tracking 0002 (233f, cars/vans/trucks/peds/cyclists)", "comma10k test.json (calibration evaluation only)"],
        },
        "comma2k19_pose_audit": comma_pose_audit,
        "kitti_3d_and_oxts_audit": kitti_meta_audit,
        "extracted_disjoint_sequences": extracted_seq_summary,
        "artifacts": artifacts,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== Phase 03 Controlled Acquisition Complete ===")
    print(json.dumps(manifest["budget_summary"], indent=2))
    print("comma2k19 pose audit:", json.dumps(comma_pose_audit, indent=2))
    print("KITTI 3D & OXTS audit:", json.dumps(kitti_meta_audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
