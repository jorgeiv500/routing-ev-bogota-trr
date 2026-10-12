from __future__ import annotations

from pathlib import Path
import os
import tomllib


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "bogota_routing_experiment.toml"
CONFIG_ENV_VAR = "ROUTING_EV_CONFIG"


def config_path(path: Path | None = None) -> Path:
    """Ruta del TOML activo.

    Orden: argumento explícito; variable de entorno ROUTING_EV_CONFIG (ruta absoluta o
    relativa a la raíz del repositorio); TOML principal. Sin la variable, todo sigue igual.
    """
    if path is not None:
        return path
    env_value = os.environ.get(CONFIG_ENV_VAR, "").strip()
    if env_value:
        candidate = Path(env_value)
        return candidate if candidate.is_absolute() else ROOT / candidate
    return DEFAULT_CONFIG


def load_config(path: Path | None = None) -> dict:
    with config_path(path).open("rb") as handle:
        return tomllib.load(handle)


def project_path(*parts: str) -> Path:
    return ROOT.joinpath(*parts)
