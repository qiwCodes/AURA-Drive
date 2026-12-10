"""Unit & regression tests for Phase 01 selective downloader and full-dataset auditor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from src.perception.comma10k import ROAD_CLASS_RGB
from tools import audit_comma10k, download_comma10k


def test_validate_safe_filename_rejects_traversal_and_non_png() -> None:
    assert download_comma10k.validate_safe_filename("0000_abc_2018-08-19--13-26-08_1_2.png")
    for bad in (
        "",
        "../evil.png",
        "subdir/a.png",
        r"subdir\a.png",
        "a.jpg",
        "C:/abs.png",
        ".hidden.png",
    ):
        with pytest.raises(ValueError):
            download_comma10k.validate_safe_filename(bad)


def test_safe_dest_path_blocks_unauthorized_subdir(tmp_path: Path) -> None:
    p = download_comma10k.safe_dest_path(tmp_path, "imgs", "0000_test.png")
    assert p.parent == (tmp_path / "imgs").resolve()
    with pytest.raises(ValueError, match="Unauthorized"):
        download_comma10k.safe_dest_path(tmp_path, "imgsd", "0000_test.png")


def test_reconcile_authorized_pairs_excludes_non_trainable_and_flags_missing() -> None:
    meta = {
        "trainable_road_masks": ["a.png", "b.png", "missing_img.png"],
        "imgs_tree": {
            "a.png": {"git_sha1": "1", "size": 100},
            "b.png": {"git_sha1": "2", "size": 200},
            "non_trainable.png": {"git_sha1": "3", "size": 300},
        },
        "masks_tree": {
            "a.png": {"git_sha1": "a", "size": 10},
            "b.png": {"git_sha1": "b", "size": 20},
            "missing_img.png": {"git_sha1": "c", "size": 30},
            "non_trainable.png": {"git_sha1": "d", "size": 40},
        },
    }
    rec = download_comma10k.reconcile_authorized_pairs(meta)
    assert rec["authorized_filenames"] == ["a.png", "b.png"]
    assert rec["trainable_missing_image"] == ["missing_img.png"]
    assert rec["excluded_non_trainable_masks"] == ["non_trainable.png"]
    assert rec["expected_download_bytes"] == 330


def test_ensure_verified_file_resumes_replaces_corrupt_and_rejects_bad_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"synthetic-png-bytes-12345"
    expected_sha1 = download_comma10k.git_blob_sha1_bytes(payload)
    dest = tmp_path / "imgs" / "sample.png"
    dest.parent.mkdir(parents=True)

    # Corrupted local file must be replaced cleanly on download
    dest.write_bytes(b"truncated")
    monkeypatch.setattr(download_comma10k, "_http_get_with_retry", lambda *a, **kw: payload)
    res = download_comma10k._ensure_verified_file(
        http=None,  # type: ignore[arg-type]
        url="https://example.invalid/sample.png",
        dest=dest,
        expected_size=len(payload),
        expected_git_sha1=expected_sha1,
        max_retries=1,
    )
    assert res["status"] == "downloaded"
    assert dest.read_bytes() == payload

    # Verified file is reused without network call
    monkeypatch.setattr(
        download_comma10k,
        "_http_get_with_retry",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should reuse verified file")),
    )
    res2 = download_comma10k._ensure_verified_file(
        http=None,  # type: ignore[arg-type]
        url="https://example.invalid/sample.png",
        dest=dest,
        expected_size=len(payload),
        expected_git_sha1=expected_sha1,
    )
    assert res2["status"] == "reused"

    # Corrupt upstream payload fails verification and preserves existing file bytes intact
    prior_bytes = b"prior-cached-bytes"
    dest.write_bytes(prior_bytes)
    monkeypatch.setattr(download_comma10k, "_http_get_with_retry", lambda *a, **kw: b"wrong-upstream-bytes")
    with pytest.raises(ValueError, match="Integrity mismatch"):
        download_comma10k._ensure_verified_file(
            http=None,  # type: ignore[arg-type]
            url="https://example.invalid/sample.png",
            dest=dest,
            expected_size=len(payload),
            expected_git_sha1=expected_sha1,
            max_retries=0,
        )
    assert dest.read_bytes() == prior_bytes


def test_offline_verify_only_requires_cached_metadata(tmp_path: Path) -> None:
    """R-102 P2 regression: --verify-only must never contact GitHub when cache is absent."""
    with pytest.raises(FileNotFoundError, match="Offline --verify-only"):
        download_comma10k.fetch_upstream_metadata(
            http=None,  # type: ignore[arg-type]
            api_base_url="https://example.invalid",
            raw_base_url="https://example.invalid",
            commit="deadbeef",
            cache_path=tmp_path / "missing_metadata.json",
            offline_only=True,
        )


def test_safe_manifest_path_rejects_traversal(tmp_path: Path) -> None:
    """R-102 P2 regression: manifest paths must stay strictly inside data_root."""
    (tmp_path / "imgs").mkdir()
    ok = download_comma10k.safe_manifest_path(tmp_path, "imgs/a.png")
    assert ok.parent == (tmp_path / "imgs").resolve()
    for bad in ("../outside.png", "imgs/../../outside.png", "/abs/path.png", ""):
        with pytest.raises(ValueError):
            download_comma10k.safe_manifest_path(tmp_path, bad)


def test_five_band_dhash_finds_hamming_4_across_all_four_16bit_words() -> None:
    """R-102 P2 regression: Hamming=4 with 1 bit diff in every 16-bit band must still be caught."""
    h1 = 0x0000_0000_0000_0000
    h2 = 0x0001_0001_0001_0001  # 1 differing bit in each 16-bit quadrant (Hamming = 4)
    recs = [
        {"filename": "a.png", "dhash": f"{h1:016x}"},
        {"filename": "b.png", "dhash": f"{h2:016x}"},
    ]
    clusters = audit_comma10k.find_near_duplicate_clusters(recs, max_hamming=4, data_root=None, max_rgb_mae=None)
    assert clusters == [["a.png", "b.png"]]


def test_audit_quarantines_same_size_corrupted_file_and_rejects_partial_manifest(tmp_path: Path) -> None:
    """R-102 P1/P2 regressions: recompute disk SHA-256 and reject incomplete manifests."""
    imgs = tmp_path / "imgs"
    masks = tmp_path / "masks"
    imgs.mkdir()
    masks.mkdir()
    fname = "0000_aaaaaaaaaaaaaaaa_2018-08-19--13-26-08_1_10.png"
    im1 = np.full((8, 8, 3), 100, dtype=np.uint8)
    Image.fromarray(im1).save(imgs / fname)
    msk = np.full((8, 8, 3), ROAD_CLASS_RGB[0], dtype=np.uint8)
    Image.fromarray(msk).save(masks / fname)
    isz, is1, i256 = download_comma10k.file_hashes_and_size(imgs / fname)
    msz, ms1, m256 = download_comma10k.file_hashes_and_size(masks / fname)

    # Partial manifest must be rejected by run_full_audit
    partial_manifest = {"commit": "test", "is_complete": False, "limit": 1, "entries": [{"filename": fname}]}
    (tmp_path / "manifest.json").write_text(json.dumps(partial_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete/partial"):
        audit_comma10k.run_full_audit(tmp_path, tmp_path / "a.json", tmp_path / "assets", expected_hw=(8, 8), workers=1)

    # Same-size silent corruption (different bytes of same length or wrong manifest hash) must quarantine
    full_manifest = {
        "commit": "test",
        "is_complete": True,
        "entries": [
            {
                "filename": fname,
                "image_relpath": f"imgs/{fname}",
                "mask_relpath": f"masks/{fname}",
                "image_bytes": isz,
                "mask_bytes": msz,
                "image_git_sha1": is1,
                "mask_git_sha1": ms1,
                "image_sha256": "0" * 64,  # mismatch despite identical size!
                "mask_sha256": m256,
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(full_manifest), encoding="utf-8")
    report = audit_comma10k.run_full_audit(tmp_path, tmp_path / "a.json", tmp_path / "assets", expected_hw=(8, 8), workers=1)
    assert report["summary"]["invalid_quarantined_count"] == 1
    assert any("SHA-256 mismatch" in e for e in report["quarantined_samples"][0]["errors"])


def test_audit_quarantines_severe_unknown_and_detects_duplicates(tmp_path: Path) -> None:
    imgs = tmp_path / "imgs"
    masks = tmp_path / "masks"
    imgs.mkdir()
    masks.mkdir()

    # 2 exact-duplicate valid images + 1 severely corrupted mask (50% unknown colors)
    f1 = "0000_aaaaaaaaaaaaaaaa_2018-08-19--13-26-08_1_10.png"
    f2 = "0001_bbbbbbbbbbbbbbbb_2018-08-19--14-00-00_2_20.png"
    f_bad = "0002_cccccccccccccccc_2018-08-20--10-00-00_3_30.png"

    base_img = np.zeros((16, 16, 3), dtype=np.uint8)
    base_img[:, :8] = 180
    Image.fromarray(base_img).save(imgs / f1)
    Image.fromarray(base_img).save(imgs / f2)
    Image.fromarray(np.full((16, 16, 3), 90, dtype=np.uint8)).save(imgs / f_bad)

    valid_mask = np.full((16, 16, 3), ROAD_CLASS_RGB[2], dtype=np.uint8)
    valid_mask[8:, :] = ROAD_CLASS_RGB[0]
    valid_mask[10:12, 6:10] = ROAD_CLASS_RGB[1]
    Image.fromarray(valid_mask).save(masks / f1)
    # Save f2 mask in RGBA mode to verify non-RGB warning
    rgba_mask = np.dstack((valid_mask, np.full((16, 16), 255, dtype=np.uint8)))
    Image.fromarray(rgba_mask, mode="RGBA").save(masks / f2)

    corrupt_mask = valid_mask.copy()
    corrupt_mask[:8, :] = (12, 34, 56)  # 50% unknown pixels -> quarantined!
    Image.fromarray(corrupt_mask).save(masks / f_bad)

    manifest_entries: list[dict[str, Any]] = []
    for fname in (f1, f2, f_bad):
        isz, is1, i256 = download_comma10k.file_hashes_and_size(imgs / fname)
        msz, ms1, m256 = download_comma10k.file_hashes_and_size(masks / fname)
        manifest_entries.append(
            {
                "filename": fname,
                "ok": True,
                "image_relpath": f"imgs/{fname}",
                "mask_relpath": f"masks/{fname}",
                "image_bytes": isz,
                "mask_bytes": msz,
                "image_git_sha1": is1,
                "mask_git_sha1": ms1,
                "image_sha256": i256,
                "mask_sha256": m256,
            }
        )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"commit": "test", "entries": manifest_entries}), encoding="utf-8"
    )

    out_json = tmp_path / "audit.json"
    assets_dir = tmp_path / "assets"
    report = audit_comma10k.run_full_audit(
        data_root=tmp_path,
        out_json=out_json,
        assets_dir=assets_dir,
        expected_hw=(16, 16),
        workers=1,
    )
    s = report["summary"]
    assert s["valid_pair_count"] == 2
    assert s["invalid_quarantined_count"] == 1
    assert report["quarantined_samples"][0]["filename"] == f_bad
    assert s["exact_duplicate_cluster_count"] == 1
    assert report["exact_duplicate_clusters"] == [[f1, f2]]
    assert s["near_duplicate_cluster_count"] == 1
    assert s["mask_pil_modes"]["RGBA"] == 1
    assert (assets_dir / "full_class_distribution.png").exists()
    assert (assets_dir / "full_audit_anomalies.png").exists()
