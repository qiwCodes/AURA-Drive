"""Local Research Studio settings and pinned Phase 05 reconciliation digests."""

from dataclasses import dataclass
from hashlib import file_digest
from ipaddress import ip_address
import os
from pathlib import Path

SCHEMA_VERSION = "6.0.0"
PROVENANCE = "SIMULATION_ONLY_EXPERIMENTAL_RESEARCH"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = "p5_dev_01_straight_cruise"
PHASE05_ASSETS = PROJECT_ROOT / "reports/assets/phase05"
PHASE06_ASSETS = PROJECT_ROOT / "reports/assets/phase06"
PHASE06_DATA = PROJECT_ROOT / "experiments/phase06"
NEURAL_VRAM_BUDGET_MB = 3584.0
FROZEN_SEGMENTATION_CHECKPOINT = "checkpoints/phase01/full_mobilenet_v3_large_unet/best.pt"
FROZEN_SHA256 = {
    FROZEN_SEGMENTATION_CHECKPOINT: "b3f3aa45a38063a01b77d1a6dff90c6eabc793c3b65ed7fb41aa20a47621016f",
    "configs/phase04_planning.yaml": "d83eefd04403529db0361cf14c6fa5a61048b1421da3498bbf17426ef5a9d2d4",
    "configs/phase05_simulator.yaml": "ebecfa5245c623687c15fa3f3d293586f07f68c4cabb966cbb21d58616ad28ed",
    "reports/assets/phase05/scenario_manifests.json": "9f5e747c3d5f0f13967cbd25140e58a827d25d3c6d885b5bbe5b14301ef6063b",
    "reports/assets/phase05/scenario_manifests_v5_1_lossless.json": "72742bece408cbb5a8d20e2ec6c925a1a5d56d836204da020064e6e57e64f7f2",
}
CORS_ORIGINS = tuple(
    f"{scheme}://{host}:{port}"
    for scheme in ("http", "https")
    for host in ("localhost", "127.0.0.1")
    for port in (3000, 3001, 8000)
)


def is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        address = ip_address(host)
        return address.is_loopback or bool(getattr(address, "ipv4_mapped", None) and address.ipv4_mapped.is_loopback)
    except ValueError:
        return False


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    allow_non_localhost: bool = False
    max_request_body_bytes: int = 2 * 1024 * 1024
    ws_queue_capacity: int = 16
    cors_origins: tuple[str, ...] = CORS_ORIGINS
    db_path: Path = PHASE06_DATA / "experiment_registry.sqlite3"
    replay_dirs: tuple[tuple[str, Path], ...] = (
        ("phase06", PHASE06_DATA / "replays"),
        ("phase05", PROJECT_ROOT / "experiments/phase05/replays"),
        ("phase05_assets", PHASE05_ASSETS),
    )
    artifact_dir: Path = PHASE05_ASSETS

    def __post_init__(self) -> None:
        if not self.allow_non_localhost and not is_loopback_host(self.host):
            raise ValueError("Non-loopback bind requires AURA_ALLOW_NON_LOCALHOST=1")
        if not 1 <= self.port <= 65535:
            raise ValueError("AURA_BACKEND_PORT must be between 1 and 65535")
        if self.max_request_body_bytes < 1 or self.ws_queue_capacity < 1:
            raise ValueError("Request and queue limits must be positive")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            host=os.environ.get("AURA_BACKEND_HOST", "127.0.0.1"),
            port=int(os.environ.get("AURA_BACKEND_PORT", "8000")),
            allow_non_localhost=os.environ.get("AURA_ALLOW_NON_LOCALHOST") == "1",
        )


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_frozen_hashes() -> dict:
    result = {}
    for path, expected in FROZEN_SHA256.items():
        try:
            actual = sha256_file(PROJECT_ROOT / path)
        except OSError:
            actual = None
        result[path] = {"expected": expected, "actual": actual, "match": expected == actual}
    return result
