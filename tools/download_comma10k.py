"""AURA Drive — Phase 01 Selective, Resumable, Integrity-Verified comma10k Downloader.

Downloads ONLY the original road-facing trainable `imgs/` and
`masks/` pairs from pinned commit `6c205fe4c43cc53b2b1befafb1060d0606555027`
into `<PROJECT_ROOT>/data/raw/comma10k/`, verifying every file against its
upstream Git blob SHA-1 and byte size, writing atomically, and maintaining a
local SHA-256 `manifest.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import urllib3
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}\.png$")


def _resolve_repo_path(path: Path | str, base_dir: Path = _REPO_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p)


def validate_safe_filename(filename: str) -> str:
    """Validate basename strictly to prevent path traversal or unexpected characters."""
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"Invalid empty filename: {filename!r}")
    if "/" in filename or "\\" in filename or ".." in filename or Path(filename).is_absolute():
        raise ValueError(f"Path traversal or directory separator in filename: {filename!r}")
    if not _SAFE_FILENAME_RE.fullmatch(filename):
        raise ValueError(f"Filename does not match strict PNG basename policy: {filename!r}")
    return filename


def _is_reparse_or_symlink(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction) and is_junction():
        return True
    return False


def safe_manifest_path(root_dir: Path, relpath: str) -> Path:
    """Resolve a manifest-supplied relative path and verify strict containment under `root_dir`."""
    if not isinstance(relpath, str) or not relpath:
        raise ValueError(f"Expected non-empty relative path, got {relpath!r}")
    rel = Path(relpath)
    if rel.is_absolute() or rel.anchor or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Unsafe manifest path: {relpath!r}")
    root = root_dir.resolve()
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.exists() and _is_reparse_or_symlink(cur):
            raise ValueError(f"Symlink/junction component rejected in path: {cur}")
    resolved = cur.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Manifest path escapes root {root}: {resolved}")
    return resolved


def safe_dest_path(root_dir: Path, subdir: str, filename: str) -> Path:
    """Construct and verify a destination path strictly inside root_dir/subdir without symlink/junction escape."""
    if subdir not in {"imgs", "masks"}:
        raise ValueError(f"Unauthorized subdirectory: {subdir!r}")
    safe_name = validate_safe_filename(filename)
    root = root_dir.resolve()
    sub_raw = root / subdir
    if sub_raw.exists() and _is_reparse_or_symlink(sub_raw):
        raise ValueError(f"Symlink/junction directory rejected: {sub_raw}")
    sub_resolved = sub_raw.resolve()
    if sub_resolved.parent != root or not sub_resolved.is_relative_to(root):
        raise ValueError(f"Subdirectory escapes authorized root: {sub_resolved}")
    dest_raw = sub_resolved / safe_name
    if dest_raw.exists() and _is_reparse_or_symlink(dest_raw):
        raise ValueError(f"Aliased symlink destination rejected: {dest_raw}")
    dest = dest_raw.resolve()
    if dest.parent != sub_resolved or not dest.is_relative_to(root):
        raise ValueError(f"Resolved path escapes target directory: {dest}")
    return dest


def git_blob_sha1_bytes(data: bytes) -> str:
    """Compute the exact Git blob SHA-1 hash (`blob <size>\\0<content>`)."""
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode("ascii"))
    h.update(data)
    return h.hexdigest()


def file_hashes_and_size(path: Path) -> tuple[int, str, str]:
    """Stream a file once and return `(size_bytes, git_blob_sha1, sha256)`."""
    size = path.stat().st_size
    h_git = hashlib.sha1()
    h_git.update(f"blob {size}\0".encode("ascii"))
    h_256 = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h_git.update(chunk)
            h_256.update(chunk)
    return size, h_git.hexdigest(), h_256.hexdigest()


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Atomically write bytes to `dest` via temporary file + `os.replace`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _http_get_with_retry(
    http: urllib3.PoolManager,
    url: str,
    timeout: float = 30.0,
    max_retries: int = 5,
    backoff_base: float = 0.5,
    backoff_max: float = 16.0,
) -> bytes:
    headers = {"User-Agent": "aura-drive-phase01-downloader"}
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = http.request("GET", url, headers=headers, timeout=timeout, retries=False)
            status = resp.status
            if status == 200:
                return resp.data
            if status in {429, 500, 502, 503, 504}:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    delay = min(float(retry_after), backoff_max)
                else:
                    delay = min(backoff_base * (2**attempt) + random.uniform(0.0, 0.25), backoff_max)
                last_err = RuntimeError(f"HTTP {status} for {url}")
                if attempt < max_retries:
                    time.sleep(delay)
                    continue
                raise last_err
            raise RuntimeError(f"Non-retryable HTTP {status} for {url}")
        except (urllib3.exceptions.HTTPError, OSError) as exc:
            last_err = exc
            if attempt < max_retries:
                delay = min(backoff_base * (2**attempt) + random.uniform(0.0, 0.25), backoff_max)
                time.sleep(delay)
                continue
            raise
    assert last_err is not None
    raise last_err


def fetch_upstream_metadata(
    http: urllib3.PoolManager,
    api_base_url: str,
    raw_base_url: str,
    commit: str,
    trainable_list_path: str = "files_trainable",
    cache_path: Path | None = None,
    timeout: float = 30.0,
    offline_only: bool = False,
) -> dict[str, Any]:
    """Fetch pinned `files_trainable` plus Git tree blob hashes for `imgs/` and `masks/`.

    Caches the immutable pinned-commit metadata locally so interrupted downloads can
    resume with ZERO extra GitHub REST API calls. When `offline_only=True`, raises
    FileNotFoundError instead of contacting GitHub if the pinned cache is missing/mismatched.
    """
    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("commit") == commit and "imgs_tree" in cached and "masks_tree" in cached:
            return cached
        if offline_only:
            raise FileNotFoundError(
                f"Offline verification requires upstream_metadata.json matching commit {commit}; "
                f"found commit {cached.get('commit')!r} at {cache_path}"
            )
    elif offline_only:
        raise FileNotFoundError(
            f"Offline --verify-only requires cached pinned metadata at {cache_path}. "
            "Run without --verify-only once to fetch pinned upstream metadata."
        )

    ft_url = f"{raw_base_url.rstrip('/')}/{trainable_list_path}"
    ft_text = _http_get_with_retry(http, ft_url, timeout=timeout).decode("utf-8")
    all_trainable_lines = [line.strip() for line in ft_text.splitlines() if line.strip()]

    commit_obj = json.loads(
        _http_get_with_retry(http, f"{api_base_url.rstrip('/')}/git/commits/{commit}", timeout=timeout).decode("utf-8")
    )
    root_tree_sha = commit_obj["tree"]["sha"]
    root_tree = json.loads(
        _http_get_with_retry(http, f"{api_base_url.rstrip('/')}/git/trees/{root_tree_sha}", timeout=timeout).decode(
            "utf-8"
        )
    )

    dir_urls = {entry["path"]: entry["url"] for entry in root_tree["tree"] if entry["type"] == "tree"}
    for req_dir in ("imgs", "masks"):
        if req_dir not in dir_urls:
            raise RuntimeError(f"Expected directory '{req_dir}' not found in pinned commit {commit}")

    def _load_tree(dir_name: str) -> dict[str, dict[str, Any]]:
        sub = json.loads(_http_get_with_retry(http, dir_urls[dir_name], timeout=timeout).decode("utf-8"))
        if sub.get("truncated"):
            raise RuntimeError(f"GitHub tree listing truncated for {dir_name}/; cannot guarantee completeness")
        out: dict[str, dict[str, Any]] = {}
        for item in sub["tree"]:
            if item["type"] == "blob":
                name = validate_safe_filename(item["path"])
                out[name] = {"git_sha1": item["sha"], "size": int(item["size"])}
        return out

    imgs_tree = _load_tree("imgs")
    masks_tree = _load_tree("masks")

    trainable_road_masks: list[str] = []
    other_trainable_counts: dict[str, int] = {}
    for line in all_trainable_lines:
        if line.startswith("masks/"):
            trainable_road_masks.append(validate_safe_filename(line.split("/", 1)[1]))
        else:
            prefix = line.split("/", 1)[0] if "/" in line else "root"
            other_trainable_counts[prefix] = other_trainable_counts.get(prefix, 0) + 1

    meta = {
        "commit": commit,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "files_trainable_sha256": hashlib.sha256(ft_text.encode("utf-8")).hexdigest(),
        "files_trainable_total_lines": len(all_trainable_lines),
        "other_trainable_dir_counts": other_trainable_counts,
        "trainable_road_masks": sorted(set(trainable_road_masks)),
        "imgs_tree": imgs_tree,
        "masks_tree": masks_tree,
    }
    if cache_path is not None:
        atomic_write_bytes(cache_path, json.dumps(meta, indent=2).encode("utf-8"))
    return meta


def reconcile_authorized_pairs(meta: dict[str, Any]) -> dict[str, Any]:
    """Reconcile trainable mask list against upstream `imgs/` and `masks/` trees."""
    imgs_tree = meta["imgs_tree"]
    masks_tree = meta["masks_tree"]
    trainable_set = set(meta["trainable_road_masks"])
    all_imgs = set(imgs_tree.keys())
    all_masks = set(masks_tree.keys())

    authorized: list[str] = []
    missing_image: list[str] = []
    missing_mask: list[str] = []
    for fname in sorted(trainable_set):
        has_img = fname in imgs_tree
        has_msk = fname in masks_tree
        if has_img and has_msk:
            authorized.append(fname)
        else:
            if not has_img:
                missing_image.append(fname)
            if not has_msk:
                missing_mask.append(fname)

    non_trainable_masks = sorted(all_masks - trainable_set)
    imgs_without_mask = sorted(all_imgs - all_masks)
    masks_without_img = sorted(all_masks - all_imgs)

    expected_bytes = sum(imgs_tree[f]["size"] + masks_tree[f]["size"] for f in authorized)
    return {
        "authorized_filenames": authorized,
        "authorized_pair_count": len(authorized),
        "upstream_imgs_count": len(all_imgs),
        "upstream_masks_count": len(all_masks),
        "trainable_listed_count": len(trainable_set),
        "trainable_missing_image": missing_image,
        "trainable_missing_mask": missing_mask,
        "excluded_non_trainable_masks": non_trainable_masks,
        "imgs_without_mask": imgs_without_mask,
        "masks_without_img": masks_without_img,
        "expected_download_bytes": expected_bytes,
        "expected_download_gib": round(expected_bytes / (1024**3), 4),
    }


def _ensure_verified_file(
    http: urllib3.PoolManager,
    url: str,
    dest: Path,
    expected_size: int,
    expected_git_sha1: str,
    verify_only: bool = False,
    timeout: float = 30.0,
    max_retries: int = 5,
    backoff_base: float = 0.5,
    backoff_max: float = 16.0,
) -> dict[str, Any]:
    """Verify existing file or download, validate upstream Git blob SHA-1, and write atomically."""
    if dest.exists():
        size, git_sha1, sha256 = file_hashes_and_size(dest)
        if size == expected_size and git_sha1 == expected_git_sha1:
            return {
                "status": "reused",
                "bytes": size,
                "git_sha1": git_sha1,
                "sha256": sha256,
            }
        if verify_only:
            return {
                "status": "corrupted",
                "bytes": size,
                "git_sha1": git_sha1,
                "sha256": sha256,
                "error": f"Expected size={expected_size}, git_sha1={expected_git_sha1}; got size={size}, git_sha1={git_sha1}",
            }

    if verify_only:
        return {"status": "missing", "error": f"Missing file: {dest}"}

    # Retry also if transient payload corruption fails upstream hash verification
    last_hash_err: str | None = None
    for attempt in range(max_retries + 1):
        data = _http_get_with_retry(
            http,
            url,
            timeout=timeout,
            max_retries=max_retries,
            backoff_base=backoff_base,
            backoff_max=backoff_max,
        )
        actual_size = len(data)
        actual_git_sha1 = git_blob_sha1_bytes(data)
        if actual_size == expected_size and actual_git_sha1 == expected_git_sha1:
            atomic_write_bytes(dest, data)
            return {
                "status": "downloaded",
                "bytes": actual_size,
                "git_sha1": actual_git_sha1,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        last_hash_err = (
            f"Integrity mismatch for {dest.name}: expected size={expected_size}/sha1={expected_git_sha1}, "
            f"got size={actual_size}/sha1={actual_git_sha1}"
        )
        if attempt < max_retries:
            time.sleep(min(backoff_base * (2**attempt), backoff_max))
    raise ValueError(last_hash_err or f"Failed to verify {dest.name}")


def download_comma10k(
    config_path: Path,
    limit: int | None = None,
    workers: int | None = None,
    verify_only: bool = False,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    root = base_dir or _REPO_ROOT
    resolved_cfg = _resolve_repo_path(config_path, root)
    cfg = yaml.safe_load(resolved_cfg.read_text(encoding="utf-8"))

    ds_cfg = cfg["dataset"]
    acq_cfg = cfg["acquisition"]
    commit = str(ds_cfg["commit"])
    api_base = str(ds_cfg["api_base_url"])
    raw_base = str(ds_cfg["raw_base_url"]).rstrip("/")
    target_dir = _resolve_repo_path(acq_cfg["target_dir"], root)
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "imgs").mkdir(parents=True, exist_ok=True)
    (target_dir / "masks").mkdir(parents=True, exist_ok=True)

    # Disk space pre-flight guard
    disk_before = shutil.disk_usage(target_dir)
    min_free_gb = float(acq_cfg.get("min_free_disk_gb", 20.0))
    free_gb_before = disk_before.free / (1024**3)
    if not verify_only and free_gb_before < min_free_gb:
        raise RuntimeError(f"Insufficient free disk space: {free_gb_before:.2f} GiB < {min_free_gb:.2f} GiB minimum")

    max_workers = int(workers if workers is not None else acq_cfg.get("max_workers", 12))
    if max_workers <= 0:
        raise ValueError("workers must be a positive integer")
    timeout = float(acq_cfg.get("request_timeout_sec", 30.0))
    max_retries = int(acq_cfg.get("max_retries", 5))
    backoff_base = float(acq_cfg.get("backoff_base_sec", 0.5))
    backoff_max = float(acq_cfg.get("backoff_max_sec", 16.0))

    http = urllib3.PoolManager(num_pools=4, maxsize=max(max_workers * 2, 16))
    meta_cache = target_dir / "upstream_metadata.json"
    meta = fetch_upstream_metadata(
        http=http,
        api_base_url=api_base,
        raw_base_url=raw_base,
        commit=commit,
        trainable_list_path=str(acq_cfg.get("trainable_list_path", "files_trainable")),
        cache_path=meta_cache,
        timeout=timeout,
        offline_only=verify_only,
    )
    reconciliation = reconcile_authorized_pairs(meta)
    filenames = reconciliation["authorized_filenames"]
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be a positive integer")
        filenames = filenames[:limit]

    imgs_tree = meta["imgs_tree"]
    masks_tree = meta["masks_tree"]

    t_start = time.perf_counter()
    lock = threading.Lock()
    progress = {"done_pairs": 0, "downloaded": 0, "reused": 0, "failed": 0, "bytes": 0}
    total_pairs = len(filenames)

    def _process_pair(fname: str) -> dict[str, Any]:
        img_dest = safe_dest_path(target_dir, "imgs", fname)
        msk_dest = safe_dest_path(target_dir, "masks", fname)
        img_info = imgs_tree[fname]
        msk_info = masks_tree[fname]

        try:
            img_res = _ensure_verified_file(
                http=http,
                url=f"{raw_base}/imgs/{fname}",
                dest=img_dest,
                expected_size=img_info["size"],
                expected_git_sha1=img_info["git_sha1"],
                verify_only=verify_only,
                timeout=timeout,
                max_retries=max_retries,
                backoff_base=backoff_base,
                backoff_max=backoff_max,
            )
            msk_res = _ensure_verified_file(
                http=http,
                url=f"{raw_base}/masks/{fname}",
                dest=msk_dest,
                expected_size=msk_info["size"],
                expected_git_sha1=msk_info["git_sha1"],
                verify_only=verify_only,
                timeout=timeout,
                max_retries=max_retries,
                backoff_base=backoff_base,
                backoff_max=backoff_max,
            )
            ok = img_res["status"] in {"downloaded", "reused"} and msk_res["status"] in {"downloaded", "reused"}
            entry = {
                "filename": fname,
                "ok": ok,
                "image_relpath": f"imgs/{fname}",
                "mask_relpath": f"masks/{fname}",
                "image_status": img_res["status"],
                "mask_status": msk_res["status"],
                "image_bytes": img_res.get("bytes", 0),
                "mask_bytes": msk_res.get("bytes", 0),
                "image_git_sha1": img_res.get("git_sha1"),
                "mask_git_sha1": msk_res.get("git_sha1"),
                "image_sha256": img_res.get("sha256"),
                "mask_sha256": msk_res.get("sha256"),
            }
            if not ok:
                entry["error"] = "; ".join(
                    e for e in (img_res.get("error"), msk_res.get("error")) if e
                )
        except Exception as exc:
            entry = {
                "filename": fname,
                "ok": False,
                "image_relpath": f"imgs/{fname}",
                "mask_relpath": f"masks/{fname}",
                "image_status": "error",
                "mask_status": "error",
                "error": str(exc),
            }

        with lock:
            progress["done_pairs"] += 1
            if entry["ok"]:
                progress["downloaded"] += int(entry["image_status"] == "downloaded") + int(
                    entry["mask_status"] == "downloaded"
                )
                progress["reused"] += int(entry["image_status"] == "reused") + int(
                    entry["mask_status"] == "reused"
                )
                progress["bytes"] += int(entry["image_bytes"]) + int(entry["mask_bytes"])
            else:
                progress["failed"] += 1
            done = progress["done_pairs"]
            if done % 500 == 0 or done == total_pairs:
                elapsed = time.perf_counter() - t_start
                rate = done / max(elapsed, 1e-6)
                gib = progress["bytes"] / (1024**3)
                print(
                    f"[download] {done}/{total_pairs} pairs ({done/total_pairs*100:.1f}%) | "
                    f"{gib:.3f} GiB | dl={progress['downloaded']} reuse={progress['reused']} "
                    f"fail={progress['failed']} | {rate:.1f} pairs/s",
                    flush=True,
                )
        return entry

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_process_pair, filenames):
            results.append(res)

    results.sort(key=lambda r: r["filename"])
    elapsed_sec = round(time.perf_counter() - t_start, 2)
    disk_after = shutil.disk_usage(target_dir)

    ok_entries = [r for r in results if r["ok"]]
    failed_entries = [r for r in results if not r["ok"]]
    total_bytes = sum(int(r["image_bytes"]) + int(r["mask_bytes"]) for r in ok_entries)

    expected_trainable = int(acq_cfg.get("expected_trainable_pairs", reconciliation["authorized_pair_count"]))
    is_complete_manifest = (
        limit is None
        and len(failed_entries) == 0
        and len(ok_entries) == reconciliation["authorized_pair_count"]
        and len(ok_entries) == expected_trainable
    )
    manifest = {
        "dataset": ds_cfg["name"],
        "repository": ds_cfg["repository"],
        "commit": commit,
        "license": ds_cfg["license"],
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "verify_only": verify_only,
        "is_complete": is_complete_manifest,
        "limit": limit,
        "elapsed_sec": elapsed_sec,
        "reconciliation": {
            k: v for k, v in reconciliation.items() if k != "authorized_filenames"
        },
        "summary": {
            "requested_pairs": total_pairs,
            "verified_pairs": len(ok_entries),
            "failed_pairs": len(failed_entries),
            "downloaded_files": progress["downloaded"],
            "reused_files": progress["reused"],
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024**3), 4),
            "disk_free_before_gib": round(free_gb_before, 2),
            "disk_free_after_gib": round(disk_after.free / (1024**3), 2),
        },
        "failed_entries": failed_entries,
        "entries": ok_entries,
    }

    manifest_filename = "manifest.json" if is_complete_manifest else "manifest_partial.json"
    manifest_path = target_dir / manifest_filename
    atomic_write_bytes(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
    manifest["manifest_path"] = str(manifest_path)
    http.clear()
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Selective, resumable, hash-verified comma10k downloader")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs/phase01_dataset.yaml",
        help="Path to Phase 01 acquisition config",
    )
    parser.add_argument("--workers", type=int, default=None, help="Concurrent download worker threads")
    parser.add_argument("--limit", type=int, default=None, help="Optional max pair count (for smoke testing)")
    parser.add_argument("--verify-only", action="store_true", help="Verify local files offline without downloading")
    args = parser.parse_args()

    manifest = download_comma10k(
        config_path=args.config,
        limit=args.limit,
        workers=args.workers,
        verify_only=args.verify_only,
    )
    s = manifest["summary"]
    print("=== COMMA10K SELECTIVE ACQUISITION SUMMARY ===")
    print(f"Verified pairs : {s['verified_pairs']}/{s['requested_pairs']} (failed={s['failed_pairs']})")
    print(f"Files          : downloaded={s['downloaded_files']}, reused={s['reused_files']}")
    print(f"Disk usage     : {s['total_gib']:.4f} GiB | C: free after={s['disk_free_after_gib']} GiB")
    print(f"Elapsed        : {manifest['elapsed_sec']} s")
    return 0 if s["failed_pairs"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
