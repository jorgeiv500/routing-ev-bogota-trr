from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402


def _resolve_input_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _copy_file(src: Path, dst: Path) -> dict[str, object]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return {
            "source": _display_path(src),
            "target": str(dst.relative_to(ROOT)),
            "bytes": dst.stat().st_size,
            "status": "already_staged",
        }
    shutil.copy2(src, dst)
    return {
        "source": _display_path(src),
        "target": str(dst.relative_to(ROOT)),
        "bytes": dst.stat().st_size,
        "status": "copied",
    }


def _copy_tree(src: Path, dst: Path) -> dict[str, object]:
    if src.resolve() == dst.resolve():
        total = sum(path.stat().st_size for path in dst.rglob("*") if path.is_file())
        return {
            "source": _display_path(src),
            "target": str(dst.relative_to(ROOT)),
            "bytes": total,
            "status": "already_staged",
        }
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    total = sum(path.stat().st_size for path in dst.rglob("*") if path.is_file())
    return {
        "source": _display_path(src),
        "target": str(dst.relative_to(ROOT)),
        "bytes": total,
        "status": "copied_tree",
    }


def main() -> int:
    cfg = load_config()
    ref_dir = ROOT / cfg["paths"]["reference_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    ref_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    local = cfg["local_inputs"]
    staged: list[dict[str, object]] = []
    file_map = {
        "utam_shapefile.zip": local["utam_shapefile_zip"],
        "priority_utam_scores.csv": local["priority_scores"],
        "priority_utam.geojson": local["priority_geometry"],
        "temporal_attention_by_utam.csv": local["temporal_attention"],
        "utam_social_vulnerability.csv": local["utam_social_vulnerability"],
        "utam_travel_time_matrix.csv": local["utam_travel_time_matrix"],
        "venue_priority_utam.csv": local["venue_priority"],
        "level1_targets_by_utam.csv": local["level1_targets"],
        "bogota_public_fast_sites_current.csv": local["current_fast_sites"],
        "bogota_official_ev_growth.csv": local["official_ev_growth"],
    }

    for name, src_text in file_map.items():
        src = _resolve_input_path(src_text)
        if not src.exists():
            staged.append({"source": str(src_text), "target": name, "status": "missing"})
            continue
        staged.append(_copy_file(src, ref_dir / name))

    utam_dir = _resolve_input_path(local["utam_shapefile_dir"])
    if utam_dir.exists():
        staged.append(_copy_tree(utam_dir, ref_dir / "utam_shp" / utam_dir.name))
    else:
        staged.append({"source": str(local["utam_shapefile_dir"]), "target": "utam_shp", "status": "missing"})

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verification_date": cfg["project"]["verification_date"],
        "staged_inputs": staged,
    }
    manifest_path = logs_dir / "stage_existing_bogota_inputs_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    staged_count = sum(1 for item in staged if str(item["status"]).startswith("copied") or item["status"] == "already_staged")
    print(f"Staged or verified {staged_count} local Bogotá inputs")
    print(f"Manifest: {manifest_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
