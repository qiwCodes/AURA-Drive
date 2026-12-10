# Installation and reproducibility

## Environment

Use the repository root in PowerShell on Windows. Install Python 3.12, uv, Node.js 24 and npm. The lock declares CUDA 12.6 PyTorch and NVIDIA TensorRT 10.7. The baseline was exercised on Windows with an RTX 2060 6 GiB. Use a CUDA-compatible driver for GPU experiments, FFmpeg for video acquisition and conversion, and Git for checkout. Reserve at least 20 GB of free disk before the comma10k workflow. The synthetic simulator does not load the neural weights.

```powershell
uv sync --locked
npm --prefix dashboard ci
uv run --locked python -m tools.launch_research_studio --check-only
uv run --locked python -m tools.launch_research_studio
```

Keep the services on loopback. The default ports are 8000 for the API and 3000 for Studio. The UI shows unavailable states when camera artifacts or model files are absent. The launcher and Studio request synthetic readiness, which permits a missing frozen segmentation checkpoint and still checks all included frozen file hashes. The default full readiness endpoint continues to require that checkpoint.

## Browser checks

Build the Studio and run the production launcher in the first terminal. The test configuration uses an installed Microsoft Edge by default and covers 1920×1080 and 1366×768.

```powershell
npm --prefix dashboard run build
uv run --locked python -m tools.launch_research_studio --frontend-mode start
```

In a second terminal:

```powershell
npm --prefix dashboard run test:e2e
```

The checks use synthetic sessions and the curated archived experiment rows. They cover live telemetry, viewport layout, transport controls, replay, evaluation provenance and experiment comparison. The [architecture guide](architecture.md) describes the workspace.

## Assets and verification

Read the current upstream terms and acquire only assets you have permission to use. Keep raw datasets, checkpoints, derived calibration registries, replay databases and generated evidence local. The acquisition commands make network requests when used without `--verify-only`.

| Task | Source and verification |
| --- | --- |
| Segmentation images and masks | The [pinned comma10k configuration](../configs/phase01_dataset.yaml) references the authorized directory subset. The downloader verifies upstream Git blob SHA-1 values, records local hashes and rejects corrupt downloads. Offline verification checks local evidence. |
| Object and depth experiments | [Phase 02 model configuration](../configs/phase02_models.yaml) pins provider revisions, model files, and expected SHA-256 digests where available. [Dataset configuration](../configs/phase02_data.yaml) records providers, scopes and terms. Phase 02 verification checks the local acquisition manifest and files. |
| Metric calibration and BEV benchmarks | The [Phase 03 configuration](../configs/phase03_data.yaml) lists upstream KITTI archives and metadata, the comma2k19 pose reference, revisions and local targets. The acquisition tool verifies archived hashes and generates the extended private camera registry. Keep the resulting KITTI-derived registry changes local. |
| Frozen segmentation checkpoint | Obtain the original file through an authorized artifact channel or use a separately trained checkpoint for new experiments. The preview includes no public download for the original frozen file. Expect `b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f` at `checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt`. Re-training creates a new experiment with its own digest. |
| ONNX exports and TensorRT engines | Produce these locally using the [export and parity utility](../tools/eval_phase07_backends_and_export.py) after acquiring verified weights. Provider support, driver versions and TensorRT engine compatibility can vary. |

Example verification after acquisition:

```powershell
uv run --locked python -m tools.download_comma10k --verify-only
uv run --locked python -m tools.acquire_phase02_assets --verify-only
uv run --locked python -m tools.acquire_phase03_assets --verify-only
Get-FileHash -Algorithm SHA256 checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt
```

For local training, use the [grouped split implementation](../src/perception/splits.py), [mask audit](../tools/audit_comma10k.py) and [training configuration](../configs/phase01_train.yaml). Run a smoke job before full training. With the declared grouped splits and authorized data in place:

```powershell
uv run --locked python -m tools.audit_comma10k
uv run --locked python -m src.perception.splits --audit-json data/processed/full_dataset_audit.json --out-dir data/processed/splits --group-mode dongle --seed 42
uv run --locked python -m training.train_seg --stage smoke --no-pretrained
uv run --locked python -m training.eval_seg --checkpoint path/to/local/best.pt --split-json data/processed/splits/test.json --data-root data/raw/comma10k --out-dir experiments/local-segmentation
```

Only load checkpoints from a trusted source. Record the split, seed, dependency versions, config and artifact digests with each comparison. See [methodology](methodology.md) and [historical results](results.md).

## Regression scope

The preview includes deterministic simulation, training and inference unit coverage, backend contracts, planning and browser tests. Some archived integrity checks require the frozen checkpoint, dataset-specific camera profiles, historical ledgers or raw evidence. The original review and history-reconciliation procedures require the authoritative research workspace. Use this preview for the public source and regression evidence.


```powershell
$env:NO_ALBUMENTATIONS_UPDATE = '1'
$env:HF_HUB_OFFLINE = '1'
uv run --locked python -m pytest -W error -q -ra
```

Asset-dependent checks report skip reasons. The comma10k sample fetcher can rebuild the sample fixture under local use terms. Verified KITTI profiles, model processor configuration, large weights, archived evidence and the original history each have separate acquisition requirements.
