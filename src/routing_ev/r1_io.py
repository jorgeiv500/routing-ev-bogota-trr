"""Rutas y manifiestos de los scripts de la revisión R1 (bloque A: 11, 13 y 18).

Las salidas de la revisión van a la sección [paths_r1] del TOML; raw_dir y reference_dir se
leen de [paths]. Cada script escribe un manifiesto con entradas y salidas (bytes y SHA-256),
semilla, versiones e instante de inicio y fin.
"""

from __future__ import annotations

from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import hashlib
import json
import platform
import sys

from routing_ev.config import ROOT, config_path

PACKAGES = (
    "pandas", "geopandas", "shapely", "networkx", "numpy", "scipy", "pyarrow", "rasterio", "pyproj", "pyogrio",
)


def r1_paths(cfg: dict) -> dict[str, Path]:
    """Directorios de la revisión: [paths_r1] para salidas y [paths] para insumos crudos."""
    if "paths_r1" not in cfg:
        raise KeyError("El TOML activo no tiene la sección [paths_r1]")
    out = {
        "raw_dir": ROOT / cfg["paths"]["raw_dir"],
        "reference_dir": ROOT / cfg["paths"]["reference_dir"],
    }
    for key in ("processed_dir", "tables_dir", "figures_dir", "logs_dir"):
        out[key] = ROOT / cfg["paths_r1"][key]
    return out


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(paths: list[Path]) -> list[dict[str, object]]:
    rows = []
    for path in paths:
        path = Path(path)
        rel = str(path.relative_to(ROOT)) if path.is_absolute() and str(path).startswith(str(ROOT)) else str(path)
        if path.is_file():
            rows.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path)})
        else:
            rows.append({"path": rel, "status": "no_existe"})
    return rows


def write_manifest(
    path: Path,
    *,
    script: str,
    task: str,
    started: datetime,
    inputs: list[Path],
    outputs: list[Path],
    seed: int | None = None,
    extra: dict | None = None,
) -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    finished = datetime.now(timezone.utc)
    cfg_file = config_path()
    manifest = {
        "script": script,
        "task": task,
        "config": str(cfg_file.relative_to(ROOT)) if str(cfg_file).startswith(str(ROOT)) else str(cfg_file),
        "config_sha256": sha256(cfg_file),
        "seed": seed,
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": finished.isoformat(timespec="seconds"),
        "seconds": round((finished - started).total_seconds(), 1),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "inputs": describe(inputs),
        "outputs": describe(outputs),
    }
    if extra:
        manifest.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return manifest
