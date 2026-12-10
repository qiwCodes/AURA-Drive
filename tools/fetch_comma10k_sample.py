"""Reproducible fetcher for the Phase 00 representative comma10k sample.

Downloads only the curated sample pairs listed in configs/comma10k_sample.yaml
from a pinned commit SHA (avoiding the ~12.7 GiB full comma10k Git clone),
verifies cached and downloaded files against expected SHA-256 digests, writes
atomically, and records SHA-256 digests + file sizes in manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_repo_path(path: Path | str, base_dir: Path = _REPO_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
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


def _fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "aura-drive-phase00-fetcher"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_file(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    force: bool = False,
    timeout: int = 30,
) -> bool:
    """Ensure `dest` exists and matches `expected_sha256` (if provided).

    Returns True when a fresh download was written, False when a verified cached
    file was reused. Raises ValueError if downloaded bytes fail SHA-256 verification.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        if expected_sha256 is None:
            return False
        if sha256_file(dest).lower() == expected_sha256.lower():
            return False
        # Corrupted or stale cache entry: re-fetch from pinned upstream URL

    data = _fetch_bytes(url, timeout=timeout)
    if not data:
        raise ValueError(f"Downloaded empty payload from {url}")
    actual_sha = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {dest.name}: expected {expected_sha256.lower()}, got {actual_sha}"
        )
    _atomic_write_bytes(dest, data)
    return True


def fetch_sample(config_path: Path, force: bool = False, base_dir: Path | None = None) -> dict[str, Any]:
    resolved_config = _resolve_repo_path(config_path, base_dir or _REPO_ROOT)
    cfg = yaml.safe_load(resolved_config.read_text(encoding="utf-8"))
    raw_base = cfg["dataset"]["raw_base_url"].rstrip("/")
    subset_dir = _resolve_repo_path(cfg["samples"]["subset_dir"], base_dir or _REPO_ROOT)
    pairs = cfg["samples"].get("pairs") or []
    if not pairs:
        raise ValueError("No sample pairs configured under samples.pairs")

    manifest_entries: list[dict[str, Any]] = []
    downloaded_count = 0
    reused_count = 0

    for entry in pairs:
        split_dir = entry["split_dir"]
        mask_dir = entry["mask_dir"]
        filename = entry["filename"]
        note = entry.get("note", "")
        expected_img_sha = entry.get("image_sha256")
        expected_mask_sha = entry.get("mask_sha256")

        img_url = f"{raw_base}/{split_dir}/{filename}"
        mask_url = f"{raw_base}/{mask_dir}/{filename}"
        img_dest = subset_dir / split_dir / filename
        mask_dest = subset_dir / mask_dir / filename

        img_dl = download_file(img_url, img_dest, expected_sha256=expected_img_sha, force=force)
        mask_dl = download_file(mask_url, mask_dest, expected_sha256=expected_mask_sha, force=force)
        downloaded_count += int(img_dl) + int(mask_dl)
        reused_count += int(not img_dl) + int(not mask_dl)

        manifest_entries.append(
            {
                "filename": filename,
                "note": note,
                "image_relpath": f"{split_dir}/{filename}",
                "mask_relpath": f"{mask_dir}/{filename}",
                "image_url": img_url,
                "mask_url": mask_url,
                "image_bytes": img_dest.stat().st_size,
                "mask_bytes": mask_dest.stat().st_size,
                "image_sha256": sha256_file(img_dest),
                "mask_sha256": sha256_file(mask_dest),
            }
        )

    total_bytes = sum(e["image_bytes"] + e["mask_bytes"] for e in manifest_entries)
    manifest = {
        "dataset": cfg["dataset"]["name"],
        "repository": cfg["dataset"]["repository"],
        "commit": cfg["dataset"].get("commit"),
        "license": cfg["dataset"]["license"],
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "pair_count": len(manifest_entries),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024**2), 3),
        "downloaded_files": downloaded_count,
        "reused_files": reused_count,
        "entries": manifest_entries,
    }
    manifest_path = subset_dir / "manifest.json"
    _atomic_write_bytes(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch curated Phase 00 comma10k sample pairs")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs/comma10k_sample.yaml",
        help="Path to sample YAML configuration",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    manifest = fetch_sample(args.config, force=args.force)
    print(
        f"Fetched comma10k sample: {manifest['pair_count']} pairs "
        f"({manifest['total_mib']} MiB total; downloaded={manifest['downloaded_files']}, "
        f"reused={manifest['reused_files']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
