"""Phase 00 Environment, GPU Compute & Tooling Regression Tests."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from tools import env_diagnostics, fetch_comma10k_sample, inspect_comma10k


def test_python_version_is_3_12() -> None:
    assert sys.version_info.major == 3
    assert sys.version_info.minor == 12


def test_core_phase00_packages_importable() -> None:
    pkgs = env_diagnostics.collect_package_versions()
    for required in ("torch", "torchvision", "numpy", "cv2", "PIL", "matplotlib", "yaml", "psutil", "pytest"):
        assert pkgs[required] is not None, f"Missing required Phase 00 package: {required}"


def test_cuda_gpu_compute_smoke() -> None:
    assert torch.cuda.is_available(), "Expected verified RTX 2060 CUDA GPU to be available"
    device_name = torch.cuda.get_device_name(0)
    assert "RTX 2060" in device_name

    report = env_diagnostics.run_diagnostics(Path.cwd(), matrix_size=512)
    smoke = report["gpu_and_torch"]["compute_smoke"]
    assert smoke["fp32"]["ok"] is True
    assert smoke["fp16"]["ok"] is True
    assert smoke["amp_conv2d"]["ok"] is True
    assert smoke["amp_conv2d"]["output_shape"] == [2, 16, 288, 384]


def test_nearest_neighbor_categorical_resize_preserves_labels() -> None:
    """Guard test ensuring PIL NEAREST never invents intermediate class IDs."""
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[:, 16:] = 4
    resized = np.array(Image.fromarray(mask).resize((16, 16), resample=Image.Resampling.NEAREST))
    assert set(np.unique(resized).tolist()) == {0, 4}


def test_nvidia_smi_unavailable_metrics_parse_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """R-002 P2 regression: `[N/A]` nvidia-smi fields must not abort GPU diagnostics."""
    monkeypatch.setattr(
        env_diagnostics,
        "_run_cmd",
        lambda cmd, timeout=10: {
            "ok": True,
            "returncode": 0,
            "stdout": "NVIDIA GeForce RTX 2060, 617.42, 6144, 1340, 4615, 7.5, [N/A], [Not Supported]",
            "stderr": "",
        },
    )
    info = env_diagnostics.collect_gpu_and_torch_info(matrix_size=64)
    assert info["nvidia_smi"] is not None
    assert info["nvidia_smi"]["temperature_c"] is None
    assert info["nvidia_smi"]["power_limit_w"] is None
    assert info["nvidia_smi"]["memory_total_mib"] == 6144
    assert info["cuda_available"] is True


@pytest.mark.parametrize("bad_size", [0, -1, True])
def test_env_diagnostics_rejects_invalid_matrix_size(bad_size: object) -> None:
    """R-002 P3 regression: non-positive matrix sizes must fail fast."""
    with pytest.raises(ValueError, match="matrix_size"):
        env_diagnostics.collect_gpu_and_torch_info(matrix_size=bad_size)  # type: ignore[arg-type]


def test_fetcher_replaces_corrupted_cache_and_rejects_bad_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R-002 P2 regression: verify cached digests and atomic hash-checked downloads."""
    good_bytes = b"valid-png-payload"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    target = tmp_path / "sample.png"
    target.write_bytes(b"corrupted-cache")

    monkeypatch.setattr(fetch_comma10k_sample, "_fetch_bytes", lambda url, timeout=30: good_bytes)
    downloaded = fetch_comma10k_sample.download_file(
        "https://example.invalid/sample.png", target, expected_sha256=good_sha
    )
    assert downloaded is True
    assert target.read_bytes() == good_bytes

    # Verified cache is reused on second call
    monkeypatch.setattr(
        fetch_comma10k_sample,
        "_fetch_bytes",
        lambda url, timeout=30: (_ for _ in ()).throw(AssertionError("should reuse verified cache")),
    )
    assert fetch_comma10k_sample.download_file(
        "https://example.invalid/sample.png", target, expected_sha256=good_sha
    ) is False

    # Bad download digest raises ValueError and preserves existing good file
    monkeypatch.setattr(fetch_comma10k_sample, "_fetch_bytes", lambda url, timeout=30: b"tampered-bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_comma10k_sample.download_file(
            "https://example.invalid/sample.png", target, expected_sha256=good_sha, force=True
        )
    assert target.read_bytes() == good_bytes


def test_inspector_handles_masksd_class_empty_pairs_and_cwd_independence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R-002 P3 regressions: masksd aggregation, empty pairs rejection, CWD-independent paths."""
    img_dir = tmp_path / "samples" / "imgsd"
    mask_dir = tmp_path / "samples" / "masksd"
    img_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    fname = "00000.png"
    Image.new("RGB", (4, 4), (10, 20, 30)).save(img_dir / fname)
    # 10 pixels road + 6 pixels movable_in_my_car (0, 204, 255)
    mask_arr = np.full((4, 4, 3), (64, 32, 32), dtype=np.uint8)
    mask_arr[0, :, :] = (0, 204, 255)
    mask_arr[1, :2, :] = (0, 204, 255)
    Image.fromarray(mask_arr).save(mask_dir / fname)

    base_cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "comma10k_sample.yaml").read_text(encoding="utf-8"))
    cfg_masksd = {
        **base_cfg,
        "expected_dimensions": {"imgsd": {"height": 4, "width": 4, "channels": 3}},
        "samples": {
            "subset_dir": "samples",
            "pairs": [{"split_dir": "imgsd", "mask_dir": "masksd", "filename": fname, "note": "driver"}],
        },
    }
    cfg_path = tmp_path / "cfg_masksd.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_masksd), encoding="utf-8")

    # Change CWD to an unrelated subdir to verify base_dir anchoring
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    summary = inspect_comma10k.inspect_samples(cfg_path, tmp_path / "out", base_dir=tmp_path)
    assert summary["valid_pair_count"] == 1
    assert summary["aggregate_class_counts"]["movable_in_my_car"] == 6
    assert summary["aggregate_class_counts"]["road"] == 10
    assert sum(summary["aggregate_class_counts"].values()) == summary["total_pixels"] == 16

    # Empty pairs must raise ValueError rather than silently succeeding
    cfg_empty = {**cfg_masksd, "samples": {"subset_dir": "samples", "pairs": []}}
    empty_path = tmp_path / "cfg_empty.yaml"
    empty_path.write_text(yaml.safe_dump(cfg_empty), encoding="utf-8")
    with pytest.raises(ValueError, match="No sample pairs configured"):
        inspect_comma10k.inspect_samples(empty_path, tmp_path / "out_empty", base_dir=tmp_path)
