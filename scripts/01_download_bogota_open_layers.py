from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import sys
import time
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402


CKAN = "https://datosabiertos.bogota.gov.co/api/3/action"


def _download_file(url: str, path: Path, timeout: int = 180) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    return {
        "url": url,
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "status": "downloaded",
    }


def _package_show(package: str) -> dict:
    response = requests.get(f"{CKAN}/package_show", params={"id": package}, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success"):
        raise RuntimeError(f"CKAN package_show failed for {package}: {payload}")
    return payload["result"]


def _select_resource(package_data: dict, preferred_formats: list[str]) -> dict:
    resources = package_data.get("resources", [])
    preferred = [fmt.upper() for fmt in preferred_formats]
    for fmt in preferred:
        for resource in resources:
            resource_format = str(resource.get("format", "")).upper()
            if resource_format == fmt or fmt in resource_format:
                return resource
    if not resources:
        raise RuntimeError(f"No resources for {package_data.get('name')}")
    return resources[0]


def _download_ckan_layer(layer: dict, raw_dir: Path) -> dict[str, object]:
    package = layer["package"]
    package_data = _package_show(package)
    resource = _select_resource(package_data, list(layer["preferred_formats"]))
    url = resource["url"]
    fmt = str(resource.get("format", "dat")).lower().replace(" ", "_")
    suffix = Path(url.split("?")[0]).suffix
    if not suffix:
        suffix = "." + ("geojson" if "json" in fmt else fmt)
    target = raw_dir / f"{layer['name']}{suffix}"
    record = _download_file(url, target)
    record.update(
        {
            "layer": layer["name"],
            "role": layer.get("role"),
            "package": package,
            "title": package_data.get("title"),
            "license": package_data.get("license_title"),
            "metadata_modified": package_data.get("metadata_modified"),
            "resource_format": resource.get("format"),
        }
    )
    return record


def _arcgis_count(url: str) -> int | None:
    try:
        response = requests.get(
            f"{url}/query",
            params={"where": "1=1", "returnCountOnly": "true", "f": "json"},
            timeout=45,
        )
        response.raise_for_status()
        payload = response.json()
        return int(payload["count"])
    except Exception:
        return None


def _download_arcgis_geojson(layer: dict, raw_dir: Path) -> dict[str, object]:
    url = layer["url"]
    target = raw_dir / f"{layer['name']}.geojson"
    count = _arcgis_count(url)
    page_size = int(layer.get("page_size", 2000))
    if count is not None and count > page_size:
        features = []
        crs = None
        for offset in range(0, count, page_size):
            params = {
                "where": "1=1",
                "outFields": "*",
                "returnGeometry": "true",
                "outSR": "4326",
                "f": "geojson",
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "orderByFields": "OBJECTID",
            }
            response = requests.get(f"{url}/query", params=params, timeout=180)
            response.raise_for_status()
            payload = response.json()
            features.extend(payload.get("features", []))
            crs = crs or payload.get("crs")
            print(f"  {layer['name']}: {min(offset + page_size, count)}/{count}")
        target.write_text(
            json.dumps(
                {"type": "FeatureCollection", "features": features, **({"crs": crs} if crs else {})},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    else:
        params = {
            "where": "1=1",
            "outFields": "*",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "geojson",
        }
        response = requests.get(f"{url}/query", params=params, timeout=180)
        response.raise_for_status()
        target.write_bytes(response.content)
    return {
        "layer": layer["name"],
        "role": layer.get("role"),
        "url": url,
        "path": str(target.relative_to(ROOT)),
        "bytes": target.stat().st_size,
        "feature_count_reported": count,
        "status": "downloaded",
    }


def _overpass_query(cfg: dict, bbox: tuple[float, float, float, float] | None = None) -> str:
    south, west, north, east = bbox or tuple(cfg["download"]["bogota_bbox"])
    timeout = int(cfg["download"]["overpass_timeout_seconds"])
    bbox = f"{south},{west},{north},{east}"
    excluded = "footway|path|cycleway|steps|pedestrian|track|bridleway|corridor|elevator|proposed|construction"
    return f"""
[out:json][timeout:{timeout}];
(
  way["highway"]["highway"!~"{excluded}"]({bbox});
);
out tags geom;
"""


def _request_overpass(overpass_url: str, query: str, timeout: int) -> dict:
    response = requests.post(
        overpass_url,
        data={"data": query},
        timeout=timeout + 60,
        headers={"User-Agent": "routing-ev-bogota/0.1"},
    )
    response.raise_for_status()
    return response.json()


def _tile_bbox(bbox: list[float], rows: int = 4, cols: int = 4) -> list[tuple[float, float, float, float]]:
    south, west, north, east = bbox
    lat_step = (north - south) / rows
    lon_step = (east - west) / cols
    tiles = []
    for row in range(rows):
        for col in range(cols):
            tile_south = south + row * lat_step
            tile_north = south + (row + 1) * lat_step
            tile_west = west + col * lon_step
            tile_east = west + (col + 1) * lon_step
            tiles.append((tile_south, tile_west, tile_north, tile_east))
    return tiles


def _osm_payload_to_geojson(payload: dict, geojson_path: Path) -> int:
    unique: dict[int, dict] = {}
    for element in payload.get("elements", []):
        if element.get("type") == "way" and "geometry" in element and element.get("id") is not None:
            unique[int(element["id"])] = element

    features = []
    for element in unique.values():
        coords = [[point["lon"], point["lat"]] for point in element["geometry"]]
        if len(coords) < 2:
            continue
        tags = element.get("tags", {})
        props = {
            "osm_id": element.get("id"),
            "highway": tags.get("highway"),
            "name": tags.get("name"),
            "oneway": tags.get("oneway"),
            "maxspeed": tags.get("maxspeed"),
            "surface": tags.get("surface"),
            "lanes": tags.get("lanes"),
            "bridge": tags.get("bridge"),
            "tunnel": tags.get("tunnel"),
            "junction": tags.get("junction"),
        }
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "LineString", "coordinates": coords},
            }
        )
    geojson = {"type": "FeatureCollection", "features": features}
    geojson_path.write_text(json.dumps(geojson), encoding="utf-8")
    return len(features)


def _download_osm_roads(cfg: dict, raw_dir: Path) -> dict[str, object]:
    overpass_url = cfg["download"]["overpass_url"]
    timeout = int(cfg["download"]["overpass_timeout_seconds"])
    query = _overpass_query(cfg)
    raw_path = raw_dir / "osm_bogota_drive_ways_overpass.json"
    geojson_path = raw_dir / "osm_bogota_drive_ways.geojson"

    try:
        payload = _request_overpass(overpass_url, query, timeout)
        method = "single_bbox"
    except requests.HTTPError:
        combined: dict[int, dict] = {}
        tile_records = []
        for index, tile in enumerate(_tile_bbox(cfg["download"]["bogota_bbox"], rows=4, cols=4), start=1):
            tile_query = _overpass_query(cfg, tile)
            tile_payload = _request_overpass(overpass_url, tile_query, timeout)
            ways = [
                element
                for element in tile_payload.get("elements", [])
                if element.get("type") == "way" and element.get("id") is not None and "geometry" in element
            ]
            for element in ways:
                combined[int(element["id"])] = element
            tile_records.append({"tile": index, "bbox": tile, "ways": len(ways)})
            time.sleep(0.4)
        payload = {
            "version": 0.6,
            "generator": "routing-ev tiled Overpass merge",
            "tile_records": tile_records,
            "elements": list(combined.values()),
        }
        method = "tiled_4x4"

    raw_path.write_text(json.dumps(payload), encoding="utf-8")
    feature_count = _osm_payload_to_geojson(payload, geojson_path)
    return {
        "layer": "osm_bogota_drive_ways",
        "role": "operational_routable_road_graph",
        "url": overpass_url,
        "path": str(geojson_path.relative_to(ROOT)),
        "raw_path": str(raw_path.relative_to(ROOT)),
        "features": feature_count,
        "bytes": geojson_path.stat().st_size,
        "download_method": method,
        "status": "downloaded",
    }


def main() -> int:
    cfg = load_config()
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []

    for layer in cfg["download"]["ckan_layers"]:
        try:
            records.append(_download_ckan_layer(layer, raw_dir))
            print(f"Downloaded CKAN layer: {layer['name']}")
        except Exception as exc:
            records.append({"layer": layer["name"], "status": "failed", "error": repr(exc)})
            print(f"Failed CKAN layer: {layer['name']} -> {exc}")

    for layer in cfg["download"]["arcgis_layers"]:
        try:
            records.append(_download_arcgis_geojson(layer, raw_dir))
            print(f"Downloaded ArcGIS layer: {layer['name']}")
        except Exception as exc:
            records.append({"layer": layer["name"], "status": "failed", "url": layer["url"], "error": repr(exc)})
            print(f"Failed ArcGIS layer: {layer['name']} -> {exc}")

    try:
        records.append(_download_osm_roads(cfg, raw_dir))
        print("Downloaded OSM drive ways from Overpass")
    except Exception as exc:
        records.append({"layer": "osm_bogota_drive_ways", "status": "failed", "error": repr(exc)})
        print(f"Failed OSM Overpass download -> {exc}")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "verification_date": cfg["project"]["verification_date"],
        "records": records,
    }
    manifest_path = logs_dir / "download_bogota_open_layers_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest: {manifest_path.relative_to(ROOT)}")
    failures = [record for record in records if record.get("status") == "failed"]
    return 1 if failures and len(failures) == len(records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
