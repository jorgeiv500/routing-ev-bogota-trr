from __future__ import annotations

from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    config_path = path or ROOT / "configs" / "bogota_routing_experiment.toml"
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


def project_path(*parts: str) -> Path:
    return ROOT.joinpath(*parts)
