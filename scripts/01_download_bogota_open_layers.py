"""Descarga de capas abiertas de Bogotá con manifiesto fechado y SHA-256.

Comportamiento por defecto (sin las claves nuevas del TOML) igual al del envío:
mismas capas, misma consulta Overpass, mismo agente de usuario para Overpass.

Claves opcionales en [download]:
- user_agent: agente de usuario para todas las peticiones (Overpass, CKAN, ArcGIS, AWS).
- overpass_fallback_urls: servidores Overpass de respaldo, en orden.
- osm_snapshot_date: fecha ISO 8601 (UTC); la consulta usa [date:"..."] de Overpass.
- write_logs_manifest: si es false, no escribe logs_dir/download_bogota_open_layers_manifest.json
  (el manifiesto fechado en raw_dir se escribe siempre).
- ckan_retries, ckan_retry_wait_seconds: reintentos del portal CKAN.
- [[download.arcgis_catalogs]]: servicios que solo se catalogan (conteo y campos), sin registros.
- [download.dem]: teselas del modelo de elevación (bucket público de AWS).

Uso: python scripts/01_download_bogota_open_layers.py [--only ckan arcgis osm catalog dem]
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import config_path, load_config  # noqa: E402


CKAN = "https://datosabiertos.bogota.gov.co/api/3/action"

# Agente de usuario que el envío ya usaba para Overpass.
DEFAULT_OVERPASS_USER_AGENT = "routing-ev-bogota/0.1"

# Servicios que no se consultan nunca. RDA_Eléctrico_y_estaciones_de_carga_WFL1 publica datos
# personales de propietarios de vehículos (capa 13); no se usa en este trabajo.
BLOCKED_SERVICE_FRAGMENTS = ("RDA_El", "RDA_Electrico", "RDA_El%C3%A9ctrico")

SECTIONS = ("ckan", "arcgis", "osm", "catalog", "dem")


class OverpassRemarkError(RuntimeError):
    """Overpass devolvió HTTP 200 pero con un aviso de error (tiempo o memoria agotados)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _headers(cfg: dict, overpass: bool = False) -> dict[str, str]:
    user_agent = cfg["download"].get("user_agent")
    if user_agent:
        return {"User-Agent": str(user_agent)}
    if overpass:
        return {"User-Agent": DEFAULT_OVERPASS_USER_AGENT}
    return {}


def _check_not_blocked(url: str) -> None:
    if any(fragment in url for fragment in BLOCKED_SERVICE_FRAGMENTS):
        raise RuntimeError(f"Servicio bloqueado por contener datos personales: {url}")


def _count_elements(path: Path) -> int | None:
    """Número de elementos del archivo descargado (rasgos, filas o capas), si se puede contar."""
    suffix = path.suffix.lower()
    try:
        if suffix in {".geojson", ".json"}:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "features" in payload:
                return len(payload["features"])
            if isinstance(payload, dict) and "elements" in payload:
                return len(payload["elements"])
            return None
        if suffix == ".csv":
            with path.open("rb") as raw:
                head = raw.read(4096)
            if b"\x00" in head or head.startswith(b"7z\xbc\xaf"):
                # El servidor entregó un binario (por ejemplo, 7-zip) con nombre .csv: no se cuenta.
                return None
            with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                return max(sum(1 for _ in csv.reader(handle)) - 1, 0)
        if suffix == ".gpkg":
            import pyogrio  # noqa: PLC0415

            return int(sum(pyogrio.read_info(path, layer=name)["features"] for name, _ in pyogrio.list_layers(path)))
        if suffix in {".tif", ".tiff"}:
            import rasterio  # noqa: PLC0415

            with rasterio.open(path) as src:
                return int(src.width * src.height)
    except Exception:
        return None
    return None


def _file_record(path: Path) -> dict[str, object]:
    return {
        "path": _rel(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "element_count": _count_elements(path),
    }


def _download_file(url: str, path: Path, timeout: int = 180, headers: dict | None = None) -> dict[str, object]:
    _check_not_blocked(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    downloaded_at = _utc_now()
    # Se escribe en un temporal y se renombra al final: una descarga cortada no deja un archivo truncado.
    partial = path.with_name(path.name + ".part")
    with requests.get(url, stream=True, timeout=timeout, headers=headers or {}) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    partial.replace(path)
    return {
        "url": url,
        "downloaded_at": downloaded_at,
        **_file_record(path),
        "status": "downloaded",
    }


# --------------------------------------------------------------------------------------------
# CKAN (datosabiertos.bogota.gov.co)
# --------------------------------------------------------------------------------------------


def _package_show(package: str, headers: dict) -> dict:
    response = requests.get(f"{CKAN}/package_show", params={"id": package}, timeout=60, headers=headers)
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


def _download_ckan_layer(layer: dict, raw_dir: Path, cfg: dict) -> dict[str, object]:
    headers = _headers(cfg)
    package = layer["package"]
    retries = max(int(cfg["download"].get("ckan_retries", 1)), 1)
    wait = float(cfg["download"].get("ckan_retry_wait_seconds", 30))
    attempts: list[dict[str, object]] = []
    package_data = None
    for attempt in range(1, retries + 1):
        try:
            package_data = _package_show(package, headers)
            attempts.append({"attempt": attempt, "at": _utc_now(), "status": "ok"})
            break
        except Exception as exc:  # noqa: BLE001
            attempts.append({"attempt": attempt, "at": _utc_now(), "status": "failed", "error": repr(exc)})
            if attempt < retries:
                time.sleep(wait)
    if package_data is None:
        fallback_url = layer.get("fallback_resource_url")
        if not fallback_url:
            raise RuntimeError(f"CKAN no respondió para {package}: {attempts}")
        # Respaldo opcional: URL directa del recurso (la del manifiesto de abril de 2026).
        target = raw_dir / f"{layer['name']}{Path(str(fallback_url).split('?')[0]).suffix}"
        try:
            record = _download_file(str(fallback_url), target, headers=headers)
        except Exception as exc:  # noqa: BLE001
            attempts.append({"attempt": "fallback_resource_url", "at": _utc_now(), "status": "failed", "error": repr(exc)})
            raise RuntimeError(f"CKAN no respondió para {package} ni su URL directa: {attempts}") from exc
        attempts.append({"attempt": "fallback_resource_url", "at": _utc_now(), "status": "ok"})
        record.update(
            {
                "layer": layer["name"],
                "role": layer.get("role"),
                "source": "ckan_direct_resource_url",
                "query": {"direct_resource_url": fallback_url},
                "package": package,
                "ckan_metadata": "no disponible: package_show no respondió",
                "attempts": attempts,
            }
        )
        return record
    metadata_dir = raw_dir / "metadata" / "ckan"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = metadata_dir / f"{layer['name']}__package.json"
    metadata_path.write_text(json.dumps(package_data, indent=2, ensure_ascii=False), encoding="utf-8")

    resource = _select_resource(package_data, list(layer["preferred_formats"]))
    url = resource["url"]
    fmt = str(resource.get("format", "dat")).lower().replace(" ", "_")
    suffix = Path(url.split("?")[0]).suffix
    if not suffix:
        suffix = "." + ("geojson" if "json" in fmt else fmt)
    target = raw_dir / f"{layer['name']}{suffix}"
    record = _download_file(url, target, headers=headers)
    record.update(
        {
            "layer": layer["name"],
            "role": layer.get("role"),
            "source": "ckan",
            "query": {"package_show": package, "resource_id": resource.get("id")},
            "package": package,
            "title": package_data.get("title"),
            "license": package_data.get("license_title"),
            "metadata_modified": package_data.get("metadata_modified"),
            "resource_format": resource.get("format"),
            "resource_last_modified": resource.get("last_modified"),
            "metadata_files": [{"path": _rel(metadata_path), "sha256": _sha256(metadata_path)}],
            "attempts": attempts,
        }
    )
    return record


# --------------------------------------------------------------------------------------------
# ArcGIS (servidor de la Secretaría Distrital de Movilidad)
# --------------------------------------------------------------------------------------------


def _get_json(url: str, params: dict, headers: dict, timeout: int = 60) -> dict:
    _check_not_blocked(url)
    response = requests.get(url, params=params, timeout=timeout, headers=headers)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and "error" in payload:
        raise RuntimeError(f"ArcGIS error for {url}: {payload['error']}")
    return payload


def _arcgis_count(url: str, headers: dict | None = None) -> int | None:
    try:
        payload = _get_json(
            f"{url}/query",
            {"where": "1=1", "returnCountOnly": "true", "f": "json"},
            headers or {},
            timeout=45,
        )
        return int(payload["count"])
    except Exception:
        return None


def _service_url(layer_url: str) -> str:
    return re.sub(r"/\d+/?$", "", layer_url.rstrip("/"))


def _save_arcgis_metadata(name: str, layer_url: str, metadata_dir: Path, headers: dict) -> tuple[dict, list[dict[str, object]]]:
    """Guarda el JSON de servicio, de capa y del ítem del portal (descripción, campos, alias, fechas)."""
    metadata_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, object]] = []
    layer_meta: dict = {}
    targets = [("service", _service_url(layer_url)), ("layer", layer_url)]
    for kind, url in targets:
        payload = _get_json(url, {"f": "json"}, headers)
        if kind == "layer":
            layer_meta = payload
        path = metadata_dir / f"{name}__{kind}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        saved.append({"kind": kind, "url": url, "path": _rel(path), "sha256": _sha256(path)})
    item_id = layer_meta.get("serviceItemId")
    if item_id:
        item_url = f"https://www.arcgis.com/sharing/rest/content/items/{item_id}"
        try:
            payload = _get_json(item_url, {"f": "json"}, headers)
            path = metadata_dir / f"{name}__item.json"
            path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            saved.append({"kind": "item", "url": item_url, "path": _rel(path), "sha256": _sha256(path)})
        except Exception as exc:  # noqa: BLE001
            saved.append({"kind": "item", "url": item_url, "status": "failed", "error": repr(exc)})
    return layer_meta, saved


def _download_arcgis_geojson(layer: dict, raw_dir: Path, cfg: dict) -> dict[str, object]:
    headers = _headers(cfg)
    url = layer["url"]
    _check_not_blocked(url)
    target = raw_dir / f"{layer['name']}.geojson"
    layer_meta, metadata_files = _save_arcgis_metadata(layer["name"], url, raw_dir / "metadata" / "arcgis", headers)
    count = _arcgis_count(url, headers)
    page_size = int(layer.get("page_size", 2000))
    max_record_count = layer_meta.get("maxRecordCount")
    if max_record_count:
        page_size = min(page_size, int(max_record_count))
    oid_field = str(layer_meta.get("objectIdField") or "OBJECTID")
    downloaded_at = _utc_now()
    base_params = {
        "where": "1=1",
        "outFields": "*",
        "returnGeometry": "true",
        "outSR": "4326",
        "f": "geojson",
    }
    pages: list[dict[str, object]] = []
    if count is not None and count > page_size:
        features = []
        crs = None
        for offset in range(0, count, page_size):
            params = {
                **base_params,
                "resultOffset": offset,
                "resultRecordCount": page_size,
                "orderByFields": oid_field,
            }
            response = requests.get(f"{url}/query", params=params, timeout=180, headers=headers)
            response.raise_for_status()
            payload = response.json()
            if "error" in payload:
                raise RuntimeError(f"ArcGIS error at offset {offset}: {payload['error']}")
            page_features = payload.get("features", [])
            features.extend(page_features)
            crs = crs or payload.get("crs")
            pages.append({"offset": offset, "features": len(page_features)})
            print(f"  {layer['name']}: {min(offset + page_size, count)}/{count}")
        target.write_text(
            json.dumps(
                {"type": "FeatureCollection", "features": features, **({"crs": crs} if crs else {})},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        query = {**base_params, "orderByFields": oid_field, "resultRecordCount": page_size, "pages": pages}
    else:
        response = requests.get(f"{url}/query", params=base_params, timeout=180, headers=headers)
        response.raise_for_status()
        target.write_bytes(response.content)
        query = dict(base_params)
    record = _file_record(target)
    downloaded = record["element_count"]
    status = "downloaded"
    if count is not None and downloaded is not None and int(downloaded) != int(count):
        status = "incomplete"
    editing = layer_meta.get("editingInfo") or {}
    last_edit_ms = editing.get("lastEditDate") or editing.get("dataLastEditDate")
    return {
        "layer": layer["name"],
        "role": layer.get("role"),
        "source": "arcgis",
        "url": url,
        "query": query,
        "downloaded_at": downloaded_at,
        **record,
        "feature_count_reported": count,
        "layer_name": layer_meta.get("name"),
        "object_id_field": oid_field,
        "last_edit_date_utc": (
            datetime.fromtimestamp(int(last_edit_ms) / 1000, tz=timezone.utc).isoformat(timespec="seconds")
            if last_edit_ms
            else None
        ),
        "metadata_files": metadata_files,
        "status": status,
    }


def _catalog_arcgis_services(catalog: dict, raw_dir: Path, cfg: dict) -> dict[str, object]:
    """Lista servicios por prefijo y guarda conteo y campos de cada capa. No descarga registros."""
    headers = _headers(cfg)
    if bool(catalog.get("download_records", False)):
        raise RuntimeError("El catálogo solo lista servicios; la descarga de registros no está habilitada aquí.")
    services_url = catalog["services_url"].rstrip("/")
    prefix = str(catalog["service_prefix"])
    listing = _get_json(services_url, {"f": "json"}, headers)
    names = sorted(
        {
            service["name"]
            for service in listing.get("services", [])
            if str(service.get("name", "")).startswith(prefix) and service.get("type") == "FeatureServer"
        }
    )
    metadata_dir = raw_dir / "metadata" / catalog["name"]
    metadata_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    metadata_files: list[dict[str, object]] = []
    for name in names:
        service_url = f"{services_url}/{name}/FeatureServer"
        _check_not_blocked(service_url)
        service_meta = _get_json(service_url, {"f": "json"}, headers)
        service_path = metadata_dir / f"{name}__service.json"
        service_path.write_text(json.dumps(service_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        metadata_files.append({"path": _rel(service_path), "sha256": _sha256(service_path)})
        for layer_info in service_meta.get("layers", []):
            layer_url = f"{service_url}/{layer_info['id']}"
            layer_meta = _get_json(layer_url, {"f": "json"}, headers)
            layer_path = metadata_dir / f"{name}__layer{layer_info['id']}.json"
            layer_path.write_text(json.dumps(layer_meta, indent=2, ensure_ascii=False), encoding="utf-8")
            metadata_files.append({"path": _rel(layer_path), "sha256": _sha256(layer_path)})
            count = _arcgis_count(layer_url, headers)
            editing = layer_meta.get("editingInfo") or {}
            last_edit_ms = editing.get("lastEditDate")
            rows.append(
                {
                    "service": name,
                    "layer_id": layer_info["id"],
                    "layer_name": layer_meta.get("name"),
                    "geometry_type": layer_meta.get("geometryType"),
                    "record_count": count,
                    "last_edit_date_utc": (
                        datetime.fromtimestamp(int(last_edit_ms) / 1000, tz=timezone.utc).isoformat(timespec="seconds")
                        if last_edit_ms
                        else None
                    ),
                    "fields": [
                        {"name": field.get("name"), "type": field.get("type"), "alias": field.get("alias")}
                        for field in layer_meta.get("fields", [])
                    ],
                    "url": layer_url,
                }
            )
            print(f"  {name}/{layer_info['id']}: {count} registros (solo conteo)")
            time.sleep(0.2)
    index_path = metadata_dir / f"catalogo_{catalog['name']}.json"
    index_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = metadata_dir / f"catalogo_{catalog['name']}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["service", "layer_id", "layer_name", "geometry_type", "record_count", "last_edit_date_utc", "field_names"])
        for row in rows:
            writer.writerow(
                [
                    row["service"],
                    row["layer_id"],
                    row["layer_name"],
                    row["geometry_type"],
                    row["record_count"],
                    row["last_edit_date_utc"],
                    ";".join(str(field["name"]) for field in row["fields"]),
                ]
            )
    return {
        "layer": catalog["name"],
        "role": catalog.get("role"),
        "source": "arcgis_catalog",
        "url": services_url,
        "query": {"service_prefix": prefix, "download_records": False},
        "downloaded_at": _utc_now(),
        "services": len(names),
        "layers": len(rows),
        "total_records_reported": int(sum(int(row["record_count"] or 0) for row in rows)),
        "index_files": [
            {"path": _rel(index_path), "sha256": _sha256(index_path), "bytes": index_path.stat().st_size},
            {"path": _rel(csv_path), "sha256": _sha256(csv_path), "bytes": csv_path.stat().st_size},
        ],
        "metadata_files": metadata_files,
        "status": "cataloged",
    }


# --------------------------------------------------------------------------------------------
# Modelo de elevación (Copernicus GLO-30, bucket público de AWS)
# --------------------------------------------------------------------------------------------


def _download_dem_tiles(dem_cfg: dict, raw_dir: Path, cfg: dict) -> list[dict[str, object]]:
    headers = _headers(cfg)
    base_url = str(dem_cfg["base_url"]).rstrip("/")
    target_dir = raw_dir / str(dem_cfg.get("subdir", "dem"))
    records = []
    for tile in dem_cfg["tiles"]:
        url = f"{base_url}/{tile}/{tile}.tif"
        target = target_dir / f"{tile}.tif"
        try:
            record = _download_file(url, target, timeout=600, headers=headers)
            record.update(
                {
                    "layer": f"dem_{tile}",
                    "role": dem_cfg.get("role"),
                    "source": "aws_s3",
                    "query": {"tile": tile},
                    "dataset": dem_cfg.get("dataset"),
                }
            )
            records.append(record)
            print(f"Downloaded DEM tile: {tile}")
        except Exception as exc:  # noqa: BLE001
            records.append({"layer": f"dem_{tile}", "url": url, "status": "failed", "error": repr(exc)})
            print(f"Failed DEM tile: {tile} -> {exc}")
    return records


# --------------------------------------------------------------------------------------------
# OpenStreetMap (Overpass)
# --------------------------------------------------------------------------------------------


def _overpass_query(cfg: dict, bbox: tuple[float, float, float, float] | None = None) -> str:
    south, west, north, east = bbox or tuple(cfg["download"]["bogota_bbox"])
    timeout = int(cfg["download"]["overpass_timeout_seconds"])
    snapshot = cfg["download"].get("osm_snapshot_date")
    date_clause = f'[date:"{snapshot}"]' if snapshot else ""
    bbox = f"{south},{west},{north},{east}"
    excluded = "footway|path|cycleway|steps|pedestrian|track|bridleway|corridor|elevator|proposed|construction"
    return f"""
[out:json][timeout:{timeout}]{date_clause};
(
  way["highway"]["highway"!~"{excluded}"]({bbox});
);
out tags geom;
"""


def _request_overpass(overpass_url: str, query: str, timeout: int, headers: dict) -> dict:
    response = requests.post(
        overpass_url,
        data={"data": query},
        timeout=timeout + 60,
        headers=headers,
    )
    response.raise_for_status()
    payload = response.json()
    remark = str(payload.get("remark", "") or "")
    if "error" in remark.lower():
        # Overpass responde 200 con resultados parciales cuando se agota el tiempo o la memoria.
        raise OverpassRemarkError(remark)
    return payload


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


_OVERPASS_ERRORS = (
    requests.HTTPError,
    requests.ConnectionError,
    requests.Timeout,
    OverpassRemarkError,
    json.JSONDecodeError,
)


def _download_osm_roads(cfg: dict, raw_dir: Path) -> dict[str, object]:
    headers = _headers(cfg, overpass=True)
    servers = [cfg["download"]["overpass_url"]] + list(cfg["download"].get("overpass_fallback_urls", []))
    timeout = int(cfg["download"]["overpass_timeout_seconds"])
    query = _overpass_query(cfg)
    raw_path = raw_dir / "osm_bogota_drive_ways_overpass.json"
    geojson_path = raw_dir / "osm_bogota_drive_ways.geojson"
    attempts: list[dict[str, object]] = []
    started_at = _utc_now()

    payload = None
    server_used = None
    for server in servers:
        t0 = time.time()
        try:
            payload = _request_overpass(server, query, timeout, headers)
            attempts.append({"server": server, "mode": "single_bbox", "status": "ok", "seconds": round(time.time() - t0, 1)})
            server_used = server
            method = "single_bbox"
            break
        except _OVERPASS_ERRORS as exc:
            attempts.append(
                {"server": server, "mode": "single_bbox", "status": "failed", "seconds": round(time.time() - t0, 1), "error": repr(exc)}
            )
            print(f"Overpass single bbox failed on {server} -> {exc}")

    tile_records = []
    if payload is None:
        combined: dict[int, dict] = {}
        osm3s = None
        for index, tile in enumerate(_tile_bbox(cfg["download"]["bogota_bbox"], rows=4, cols=4), start=1):
            tile_query = _overpass_query(cfg, tile)
            tile_payload = None
            for server in servers:
                t0 = time.time()
                try:
                    tile_payload = _request_overpass(server, tile_query, timeout, headers)
                    attempts.append({"server": server, "mode": f"tile_{index}", "status": "ok", "seconds": round(time.time() - t0, 1)})
                    break
                except _OVERPASS_ERRORS as exc:
                    attempts.append(
                        {"server": server, "mode": f"tile_{index}", "status": "failed", "seconds": round(time.time() - t0, 1), "error": repr(exc)}
                    )
            if tile_payload is None:
                raise RuntimeError(f"Overpass falló en la tesela {index} con todos los servidores: {attempts[-len(servers):]}")
            osm3s = osm3s or tile_payload.get("osm3s")
            ways = [
                element
                for element in tile_payload.get("elements", [])
                if element.get("type") == "way" and element.get("id") is not None and "geometry" in element
            ]
            for element in ways:
                combined[int(element["id"])] = element
            tile_records.append({"tile": index, "bbox": tile, "ways": len(ways), "osm3s": tile_payload.get("osm3s")})
            time.sleep(0.4)
        payload = {
            "version": 0.6,
            "generator": "routing-ev tiled Overpass merge",
            "osm3s": osm3s,
            "tile_records": tile_records,
            # Orden por identificador, igual al de una consulta de recuadro único.
            "elements": [combined[key] for key in sorted(combined)],
        }
        method = "tiled_4x4"
        server_used = "per_tile"

    raw_path.write_text(json.dumps(payload), encoding="utf-8")
    feature_count = _osm_payload_to_geojson(payload, geojson_path)
    raw_record = _file_record(raw_path)
    geojson_record = _file_record(geojson_path)
    return {
        "layer": "osm_bogota_drive_ways",
        "role": "operational_routable_road_graph",
        "source": "overpass",
        "url": server_used,
        "servers_tried": servers,
        "query": query,
        "osm_snapshot_date": cfg["download"].get("osm_snapshot_date"),
        "osm3s": payload.get("osm3s"),
        "downloaded_at": started_at,
        "path": geojson_record["path"],
        "bytes": geojson_record["bytes"],
        "sha256": geojson_record["sha256"],
        "element_count": geojson_record["element_count"],
        "features": feature_count,
        "raw_path": raw_record["path"],
        "raw_bytes": raw_record["bytes"],
        "raw_sha256": raw_record["sha256"],
        "raw_element_count": raw_record["element_count"],
        "download_method": method,
        "attempts": attempts,
        "status": "downloaded",
    }


# --------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=SECTIONS, default=list(SECTIONS), help="Secciones a descargar.")
    parser.add_argument("--layer", nargs="+", default=None, help="Solo estas capas (nombre del TOML).")
    args = parser.parse_args(argv)
    sections = set(args.only)
    wanted = set(args.layer) if args.layer else None
    if wanted:
        known = {
            layer["name"]
            for key in ("ckan_layers", "arcgis_layers", "arcgis_catalogs")
            for layer in load_config()["download"].get(key, [])
        }
        unknown = sorted(wanted - known)
        if unknown:
            parser.error(f"Capas desconocidas en --layer: {unknown}")

    def _keep(name: str) -> bool:
        return wanted is None or name in wanted

    cfg = load_config()
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    run_started = datetime.now(timezone.utc)

    records: list[dict[str, object]] = []

    if "ckan" in sections:
        for layer in cfg["download"].get("ckan_layers", []):
            if not _keep(layer["name"]):
                continue
            try:
                records.append(_download_ckan_layer(layer, raw_dir, cfg))
                print(f"Downloaded CKAN layer: {layer['name']}")
            except Exception as exc:  # noqa: BLE001
                records.append({"layer": layer["name"], "source": "ckan", "status": "failed", "at": _utc_now(), "error": repr(exc)})
                print(f"Failed CKAN layer: {layer['name']} -> {exc}")

    if "arcgis" in sections:
        for layer in cfg["download"].get("arcgis_layers", []):
            if not _keep(layer["name"]):
                continue
            try:
                records.append(_download_arcgis_geojson(layer, raw_dir, cfg))
                print(f"Downloaded ArcGIS layer: {layer['name']}")
            except Exception as exc:  # noqa: BLE001
                records.append(
                    {"layer": layer["name"], "source": "arcgis", "status": "failed", "url": layer["url"], "at": _utc_now(), "error": repr(exc)}
                )
                print(f"Failed ArcGIS layer: {layer['name']} -> {exc}")

    if "catalog" in sections:
        for catalog in cfg["download"].get("arcgis_catalogs", []):
            try:
                records.append(_catalog_arcgis_services(catalog, raw_dir, cfg))
                print(f"Cataloged ArcGIS services: {catalog['name']}")
            except Exception as exc:  # noqa: BLE001
                records.append({"layer": catalog["name"], "source": "arcgis_catalog", "status": "failed", "at": _utc_now(), "error": repr(exc)})
                print(f"Failed ArcGIS catalog: {catalog['name']} -> {exc}")

    if "dem" in sections and cfg["download"].get("dem"):
        records.extend(_download_dem_tiles(cfg["download"]["dem"], raw_dir, cfg))

    if "osm" in sections:
        try:
            records.append(_download_osm_roads(cfg, raw_dir))
            print("Downloaded OSM drive ways from Overpass")
        except Exception as exc:  # noqa: BLE001
            records.append({"layer": "osm_bogota_drive_ways", "source": "overpass", "status": "failed", "at": _utc_now(), "error": repr(exc)})
            print(f"Failed OSM Overpass download -> {exc}")

    finished = datetime.now(timezone.utc)
    manifest = {
        "created_at": finished.isoformat(timespec="seconds"),
        "started_at": run_started.isoformat(timespec="seconds"),
        "elapsed_seconds": round((finished - run_started).total_seconds(), 1),
        "verification_date": cfg["project"]["verification_date"],
        "config": _rel(config_path()),
        "config_sha256": _sha256(config_path()),
        "sections": sorted(sections),
        "layers_filter": sorted(wanted) if wanted else None,
        "user_agent": _headers(cfg).get("User-Agent", "requests default"),
        "python": sys.version.split()[0],
        "requests": requests.__version__,
        "records": records,
    }
    # Nombre con fecha y secciones; nunca sobrescribe un manifiesto previo.
    stamp = run_started.strftime("%Y-%m-%dT%H%M%SZ")
    label = "" if sections == set(SECTIONS) else "_" + "-".join(name for name in SECTIONS if name in sections)
    dated_manifest = raw_dir / f"manifest_descarga_{stamp}{label}.json"
    counter = 1
    while dated_manifest.exists():
        counter += 1
        dated_manifest = raw_dir / f"manifest_descarga_{stamp}{label}_{counter}.json"
    dated_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest: {_rel(dated_manifest)}")
    if bool(cfg["download"].get("write_logs_manifest", True)):
        manifest_path = logs_dir / "download_bogota_open_layers_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Manifest: {_rel(manifest_path)}")
    failures = [record for record in records if record.get("status") == "failed"]
    return 1 if failures and len(failures) == len(records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
