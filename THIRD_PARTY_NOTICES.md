# Third-party notices

Original AURA Drive source code is licensed under [Apache-2.0](LICENSE). Third-party materials retain their own terms. Use the pinned manifests and the upstream notices for any separately acquired software, data or model.

## Included material

- IBM Plex Sans is distributed by Fontsource and used by Research Studio under SIL OFL 1.1. [Copyright and license](licenses/IBM-Plex-Sans-OFL.txt)
- JetBrains Mono is distributed by Fontsource and used by Research Studio under SIL OFL 1.1. [Copyright and license](licenses/JetBrains-Mono-OFL.txt)
- The comma2k19 nominal profile uses reference camera parameters attributed to comma.ai. [Upstream camera source](https://github.com/commaai/comma2k19/blob/4c7f1a6e1957745beadc1def0e7225f559b09a2a/utils/camera.py) · [Upstream MIT notice](https://github.com/commaai/comma2k19/blob/4c7f1a6e1957745beadc1def0e7225f559b09a2a/LICENSE)
- ByteTrack and SORT are research references for the project's tracker implementation. [ByteTrack](https://github.com/ifzhang/ByteTrack) · [SORT](https://github.com/abewley/sort)

## Installed dependencies and external assets

- The [Python lock](uv.lock) and [JavaScript lock](dashboard/package-lock.json) pin dependencies for installation. Packages retain their upstream licenses. Package binaries and build output are outside this source distribution. NVIDIA TensorRT and CUDA packages retain NVIDIA's package and redistribution terms.
- The [Phase 02 model manifest](configs/phase02_models.yaml) records expected revisions and weights terms. It distinguishes Depth Anything V2 Small from larger variants with different terms. Trained checkpoints and exported model artifacts need their own clearance.
- [comma10k](https://github.com/commaai/comma10k) and [comma2k19](https://github.com/commaai/comma2k19) publish MIT notices. Recorded road imagery and route-linked data require a separate publication and privacy review.
- [KITTI](https://www.cvlibs.net/datasets/kitti/) applies CC BY-NC-SA 3.0 to its datasets and benchmarks. COCO annotations and individual images have distinct terms. LISA has separate research-use terms. See the [Phase 02](configs/phase02_data.yaml) and [Phase 03](configs/phase03_data.yaml) acquisition manifests.
- Studio screenshots show project-generated synthetic scenes. Font terms apply to any separately redistributed font software.

See [asset acquisition and verification](docs/reproducibility.md#assets-and-verification).
