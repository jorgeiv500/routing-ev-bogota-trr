"""Construye el grafo vial dirigido de Bogotá y acopla orígenes y cargadores.

Sin argumentos hace exactamente lo del envío de abril de 2026 (lee [paths] del TOML activo).

Con `--r1` (revisión R1, tarea C4) aplica la sección [origins] del TOML activo:
- `mode`: "legacy" reproduce la unión del envío (columnas _x/_y y prioridad en cero, paso S0);
  "legacy_fixed" corrige la unión y conserva la regla de 24 UTAM por puntaje (S1); "dc_all" toma
  todas las UTAM de Bogotá D.C. cuyo centroide cae en el recuadro, sin puntaje (S2, D2-C).
- `graph_exclude_highway`: clases OSM que no entran al grafo (raceway).
- `graph_exclude_bus_only` y `bus_only_rules` (etapa 1, especificación 3b): vías de uso exclusivo
  de buses (TransMilenio), con etiquetas del JSON crudo de Overpass; tabla
  `table_graph_bus_only_exclusions.csv`.
- `graph_scope`: "full" (envío) o "largest_scc" (mayor componente fuertemente conexa, D1).
- `max_snap_distance_m`: umbral de acople; lo que lo supera se excluye y se registra.
Las salidas van a [paths_r1] si existe; si no, a [paths] (TOML variantes de S1 y S2).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import argparse
import json
import pickle
import re
import sys

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import config_path, load_config  # noqa: E402


SPEED_BY_HIGHWAY = {
    "motorway": 70,
    "motorway_link": 35,
    "trunk": 55,
    "trunk_link": 30,
    "primary": 45,
    "primary_link": 25,
    "secondary": 38,
    "secondary_link": 24,
    "tertiary": 32,
    "tertiary_link": 22,
    "unclassified": 24,
    "residential": 22,
    "living_street": 12,
    "service": 15,
    "road": 20,
}


def _haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    lon1, lat1 = a
    lon2, lat2 = b
    radius = 6_371_000.0
    dlon = radians(lon2 - lon1)
    dlat = radians(lat2 - lat1)
    aa = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * radius * asin(sqrt(aa))


def _node_key(coord: tuple[float, float]) -> str:
    return f"{coord[0]:.7f},{coord[1]:.7f}"


def _parse_speed(value: object, highway: str, default: float) -> float:
    if value is None or pd.isna(value):
        return float(SPEED_BY_HIGHWAY.get(str(highway), default))
    text = str(value).lower()
    matches = re.findall(r"\d+(?:\.\d+)?", text)
    if not matches:
        return float(SPEED_BY_HIGHWAY.get(str(highway), default))
    speed = float(matches[0])
    if "mph" in text:
        speed *= 1.60934
    return float(np.clip(speed, 8.0, 90.0))


def _oneway_mode(oneway: object, junction: object) -> str:
    text = "" if oneway is None or pd.isna(oneway) else str(oneway).strip().lower()
    junction_text = "" if junction is None or pd.isna(junction) else str(junction).strip().lower()
    if text in {"-1", "reverse"}:
        return "reverse"
    if text in {"yes", "true", "1"} or junction_text == "roundabout":
        return "forward"
    return "both"


def _iter_lines(geometry) -> list[LineString]:
    if geometry is None:
        return []
    if geometry.geom_type == "LineString":
        return [geometry]
    if geometry.geom_type == "MultiLineString":
        return list(geometry.geoms)
    return []


def _build_graph_edges(osm: gpd.GeoDataFrame, cfg: dict) -> tuple[nx.DiGraph, gpd.GeoDataFrame, pd.DataFrame]:
    default_speed = float(cfg["routing"]["osm_speed_kph_default"])
    base_kwh_per_km = float(cfg["routing"]["base_consumption_kwh_per_km"])
    graph = nx.DiGraph()
    records: list[dict[str, object]] = []
    node_records: dict[str, dict[str, object]] = {}
    directed_id = 0

    for _, row in osm.iterrows():
        highway = str(row.get("highway") or "road")
        speed_kph = _parse_speed(row.get("maxspeed"), highway, default_speed)
        mode = _oneway_mode(row.get("oneway"), row.get("junction"))

        for line in _iter_lines(row.geometry):
            coords = list(line.coords)
            for start, end in zip(coords[:-1], coords[1:]):
                start_xy = (float(start[0]), float(start[1]))
                end_xy = (float(end[0]), float(end[1]))
                length_m = _haversine_m(start_xy, end_xy)
                if length_m < 0.5:
                    continue
                u = _node_key(start_xy)
                v = _node_key(end_xy)
                node_records.setdefault(u, {"node": u, "lon": start_xy[0], "lat": start_xy[1]})
                node_records.setdefault(v, {"node": v, "lon": end_xy[0], "lat": end_xy[1]})
                travel_min = (length_m / 1000.0) / speed_kph * 60.0
                energy_kwh = (length_m / 1000.0) * base_kwh_per_km

                directions = []
                if mode in {"forward", "both"}:
                    directions.append((u, v, start_xy, end_xy, 1))
                if mode in {"reverse", "both"}:
                    directions.append((v, u, end_xy, start_xy, -1))

                for uu, vv, a, b, direction in directions:
                    directed_id += 1
                    attrs = {
                        "edge_id": directed_id,
                        "u": uu,
                        "v": vv,
                        "osm_id": row.get("osm_id"),
                        "highway": highway,
                        "name": row.get("name"),
                        "oneway_mode": mode,
                        "direction": direction,
                        "length_m": length_m,
                        "speed_kph": speed_kph,
                        "travel_min": travel_min,
                        "peak_travel_min": travel_min * float(cfg["routing"]["traffic_peak_multiplier"]),
                        "energy_kwh_flat": energy_kwh,
                        "geometry": LineString([a, b]),
                    }
                    graph.add_edge(uu, vv, weight=travel_min, length_m=length_m, travel_min=travel_min, energy_kwh_flat=energy_kwh)
                    records.append(attrs)

    nodes = pd.DataFrame(node_records.values())
    edges = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    for _, row in nodes.iterrows():
        graph.add_node(row["node"], lon=float(row["lon"]), lat=float(row["lat"]))
    return graph, edges, nodes


def _snap_points_to_nodes(points: gpd.GeoDataFrame, nodes: pd.DataFrame, epsg: int) -> pd.DataFrame:
    node_gdf = gpd.GeoDataFrame(
        nodes.copy(),
        geometry=gpd.points_from_xy(nodes["lon"], nodes["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=epsg)
    pts = points.to_crs(epsg=epsg)
    snapped = gpd.sjoin_nearest(
        pts,
        node_gdf[["node", "geometry"]],
        how="left",
        distance_col="snap_distance_m",
    ).drop(columns=["index_right"], errors="ignore")
    return pd.DataFrame(snapped.drop(columns="geometry"))


def _stage_chargers(ref_dir: Path, nodes: pd.DataFrame, epsg: int, output_path: Path) -> pd.DataFrame:
    sites = pd.read_csv(ref_dir / "bogota_public_fast_sites_current.csv")
    lon_col = "lon" if "lon" in sites.columns else "longitude"
    lat_col = "lat" if "lat" in sites.columns else "latitude"
    chargers = gpd.GeoDataFrame(
        sites.copy(),
        geometry=gpd.points_from_xy(sites[lon_col], sites[lat_col]),
        crs="EPSG:4326",
    )
    snapped = _snap_points_to_nodes(chargers, nodes, epsg)
    snapped["charger_id"] = [f"CHG{i+1:02d}" for i in range(len(snapped))]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapped.to_csv(output_path, index=False)
    return snapped


def _normalize_zone(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    match = re.match(r"^(UTAM|UPR)0*(\d+)$", text)
    if match:
        return f"{match.group(1)}{int(match.group(2))}"
    return text


def _stage_origins(ref_dir: Path, nodes: pd.DataFrame, epsg: int, cfg: dict, output_path: Path) -> pd.DataFrame:
    zones = gpd.read_file(ref_dir / "priority_utam.geojson")
    zones["zone_id"] = zones["UTAM"].map(_normalize_zone)
    priority = pd.read_csv(ref_dir / "priority_utam_scores.csv")
    priority["zone_id"] = priority["UTAM"].map(_normalize_zone)
    vuln = pd.read_csv(ref_dir / "utam_social_vulnerability.csv")
    vuln["zone_id"] = vuln["UTAM"].map(_normalize_zone)
    targets = pd.read_csv(ref_dir / "level1_targets_by_utam.csv")
    targets["zone_id"] = targets["UTAM"].map(_normalize_zone)

    keep_priority = [col for col in ["zone_id", "priority_norm", "priority_score"] if col in priority.columns]
    keep_vuln = [col for col in ["zone_id", "vulnerability_index", "dane_population"] if col in vuln.columns]
    keep_targets = [col for col in ["zone_id", "target_public"] if col in targets.columns]
    zones = zones.merge(priority[keep_priority], on="zone_id", how="left")
    zones = zones.merge(vuln[keep_vuln], on="zone_id", how="left")
    zones = zones.merge(targets[keep_targets], on="zone_id", how="left")
    for col in ["priority_norm", "vulnerability_index", "target_public"]:
        if col in zones.columns:
            zones[col] = zones[col].fillna(zones[col].median())
        else:
            zones[col] = 0.0
    zones["demand_score"] = (
        0.50 * zones["priority_norm"].astype(float)
        + 0.25 * zones["vulnerability_index"].astype(float)
        + 0.25 * (
            (zones["target_public"].astype(float) - zones["target_public"].astype(float).min())
            / (zones["target_public"].astype(float).max() - zones["target_public"].astype(float).min() + 1e-9)
        )
    )
    origins = zones.sort_values("demand_score", ascending=False).head(int(cfg["routing"]["candidate_origin_count"]))
    origins = origins.to_crs(epsg=epsg)
    centroids = origins.copy()
    centroids["geometry"] = centroids.geometry.centroid
    snapped = _snap_points_to_nodes(centroids.to_crs(epsg=4326), nodes, epsg)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapped.to_csv(output_path, index=False)
    return snapped


# ---------------------------------------------------------------------------------------------
# Revisión R1 (C4). Nada de lo que sigue se ejecuta sin --r1.
# ---------------------------------------------------------------------------------------------

ORIGIN_MODES = ("legacy", "legacy_fixed", "dc_all")
GRAPH_SCOPES = ("full", "largest_scc")
SCORE_COLUMNS = ("priority_norm", "vulnerability_index", "target_public")


def _r1_settings(cfg: dict, r1: bool) -> dict[str, object]:
    """Ajustes de la sección [origins]. Sin --r1 o sin la sección: los del envío."""
    section = cfg.get("origins", {}) if r1 else {}
    max_snap = section.get("max_snap_distance_m")
    settings = {
        "r1": bool(r1),
        "mode": str(section.get("mode", "legacy")),
        "graph_exclude_highway": [str(value) for value in section.get("graph_exclude_highway", [])],
        # Etapa 1 (especificación 3b): vías de uso exclusivo de buses. Sin la clave, no se quita nada.
        "graph_exclude_bus_only": bool(section.get("graph_exclude_bus_only", False)),
        "bus_only_rules": dict(section.get("bus_only_rules", {})),
        "graph_scope": str(section.get("graph_scope", "full")),
        "max_snap_distance_m": None if max_snap is None else float(max_snap),
        "municipality_code": section.get("municipality_code"),
        "freight_loading_zone_layers": [str(v) for v in section.get("freight_loading_zone_layers", [])],
        "freight_corridor_layers": [str(v) for v in section.get("freight_corridor_layers", [])],
    }
    if settings["mode"] not in ORIGIN_MODES:
        raise ValueError(f"[origins] mode = {settings['mode']!r}; valores válidos: {ORIGIN_MODES}")
    if settings["graph_scope"] not in GRAPH_SCOPES:
        raise ValueError(f"[origins] graph_scope = {settings['graph_scope']!r}; valores válidos: {GRAPH_SCOPES}")
    if settings["mode"] == "dc_all" and settings["municipality_code"] is None:
        raise ValueError("[origins] mode = 'dc_all' exige municipality_code")
    return settings


def _output_paths(cfg: dict, r1: bool) -> dict[str, Path]:
    """[paths_r1] con --r1 si existe; si no, [paths]. raw_dir y reference_dir siempre de [paths]."""
    paths = dict(cfg["paths"])
    if r1 and "paths_r1" in cfg:
        for key in ("processed_dir", "tables_dir", "logs_dir"):
            paths[key] = cfg["paths_r1"][key]
    return {key: ROOT / str(value) for key, value in paths.items() if key.endswith("_dir")}


def _snap_unique(points: gpd.GeoDataFrame, nodes: pd.DataFrame, epsg: int) -> pd.DataFrame:
    """Como _snap_points_to_nodes, pero con una fila por punto (en un empate gana el primero)."""
    snapped = _snap_points_to_nodes(points, nodes, epsg)
    ties = int(snapped.index.duplicated(keep="first").sum())
    snapped = snapped.loc[~snapped.index.duplicated(keep="first")].copy()
    snapped.attrs["snap_ties_dropped"] = ties
    return snapped


def _merge_scores_fixed(zones: gpd.GeoDataFrame, ref_dir: Path) -> tuple[gpd.GeoDataFrame, dict[str, object]]:
    """Unión corregida de los puntajes del envío (R2.11).

    La capa priority_utam.geojson ya trae priority_norm y priority_score. En el envío la unión con
    priority_utam_scores.csv creó priority_norm_x y priority_norm_y, la columna priority_norm dejó
    de existir y 02 la llenó con 0.0 (02:210-214). Aquí se quitan esas columnas de la capa antes de
    unir, cada unión se valida uno a uno y se comprueba que ningún puntaje quede en cero.
    """
    priority = pd.read_csv(ref_dir / "priority_utam_scores.csv")
    priority["zone_id"] = priority["UTAM"].map(_normalize_zone)
    vuln = pd.read_csv(ref_dir / "utam_social_vulnerability.csv")
    vuln["zone_id"] = vuln["UTAM"].map(_normalize_zone)
    targets = pd.read_csv(ref_dir / "level1_targets_by_utam.csv")
    targets["zone_id"] = targets["UTAM"].map(_normalize_zone)

    keep_priority = [col for col in ["zone_id", "priority_norm", "priority_score"] if col in priority.columns]
    keep_vuln = [col for col in ["zone_id", "vulnerability_index", "dane_population"] if col in vuln.columns]
    keep_targets = [col for col in ["zone_id", "target_public"] if col in targets.columns]
    duplicated_in_layer = [col for col in keep_priority + keep_vuln + keep_targets if col != "zone_id" and col in zones.columns]
    zones = zones.drop(columns=duplicated_in_layer)
    report: dict[str, object] = {"columns_dropped_from_geometry_layer": duplicated_in_layer, "matched_rows": {}}
    for frame, keep, name in [(priority, keep_priority, "priority"), (vuln, keep_vuln, "vulnerability"), (targets, keep_targets, "targets")]:
        before = len(zones)
        zones = zones.merge(frame[keep], on="zone_id", how="left", validate="one_to_one")
        assert len(zones) == before, f"La unión con {name} cambió el número de zonas"
        report["matched_rows"][name] = int(zones["zone_id"].isin(frame["zone_id"]).sum())
    suffixed = [col for col in zones.columns if col.endswith(("_x", "_y"))]
    assert not suffixed, f"Columnas duplicadas por la unión: {suffixed}"
    for col in SCORE_COLUMNS:
        assert col in zones.columns, f"La columna de puntaje {col} no existe después de la unión"
        values = zones[col].astype(float)
        assert values.notna().any(), f"{col}: ninguna zona unió"
        assert not values.fillna(0.0).eq(0.0).all(), f"{col}: quedó en cero después de la unión"
        report.setdefault("non_null_after_merge", {})[col] = int(values.notna().sum())
    return zones, report


def _stage_origins_legacy_fixed(
    ref_dir: Path, nodes: pd.DataFrame, epsg: int, cfg: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Paso S1: misma regla de 24 UTAM por puntaje que el envío, con la unión corregida."""
    zones = gpd.read_file(ref_dir / "priority_utam.geojson")
    zones["zone_id"] = zones["UTAM"].map(_normalize_zone)
    zones, report = _merge_scores_fixed(zones, ref_dir)
    for col in SCORE_COLUMNS:
        zones[col] = zones[col].fillna(zones[col].median())
    zones["demand_score"] = (
        0.50 * zones["priority_norm"].astype(float)
        + 0.25 * zones["vulnerability_index"].astype(float)
        + 0.25 * (
            (zones["target_public"].astype(float) - zones["target_public"].astype(float).min())
            / (zones["target_public"].astype(float).max() - zones["target_public"].astype(float).min() + 1e-9)
        )
    )
    origins = zones.sort_values("demand_score", ascending=False).head(int(cfg["routing"]["candidate_origin_count"]))
    origins = origins.to_crs(epsg=epsg)
    centroids = origins.copy()
    centroids["geometry"] = centroids.geometry.centroid
    snapped = _snap_unique(centroids.to_crs(epsg=4326), nodes, epsg)
    report["snap_ties_dropped"] = snapped.attrs.get("snap_ties_dropped", 0)
    registry = snapped[["UTAM", "zone_id", "demand_score", "node", "snap_distance_m"]].copy()
    registry["selected_by_score"] = True
    return snapped, registry, report


def _freight_stratum(polygons: gpd.GeoDataFrame, raw_dir: Path, settings: dict, epsg: int) -> pd.DataFrame:
    """Cuenta zonas de cargue (puntos) y corredores de carga (líneas) que tocan cada UTAM."""
    polys = polygons[["zone_id", "geometry"]].to_crs(epsg=epsg)
    counts = pd.DataFrame({"zone_id": polys["zone_id"]})
    for layer in settings["freight_loading_zone_layers"]:
        points = gpd.read_file(raw_dir / f"{layer}.geojson").to_crs(epsg=epsg)
        hits = gpd.sjoin(points[["geometry"]], polys, how="inner", predicate="intersects")
        counts[f"n_{layer}"] = counts["zone_id"].map(hits.groupby("zone_id").size()).fillna(0).astype(int)
    for layer in settings["freight_corridor_layers"]:
        lines = gpd.read_file(raw_dir / f"{layer}.geojson").to_crs(epsg=epsg)
        hits = gpd.sjoin(polys, lines[["geometry"]], how="inner", predicate="intersects")
        counts[f"n_{layer}"] = counts["zone_id"].map(hits.groupby("zone_id").size()).fillna(0).astype(int)
    zone_cols = [f"n_{layer}" for layer in settings["freight_loading_zone_layers"]]
    corridor_cols = [f"n_{layer}" for layer in settings["freight_corridor_layers"]]
    counts["has_loading_zone"] = counts[zone_cols].sum(axis=1).gt(0) if zone_cols else False
    counts["crossed_by_freight_corridor"] = counts[corridor_cols].sum(axis=1).gt(0) if corridor_cols else False
    counts["freight_stratum"] = np.where(counts["has_loading_zone"] | counts["crossed_by_freight_corridor"], "freight", "other")
    return counts


def _stage_origins_dc_all(
    cfg: dict, raw_dir: Path, nodes: pd.DataFrame, epsg: int, settings: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Paso S2 y revisión: todas las UTAM de Bogotá D.C. con centroide en el recuadro (D1, D2-C)."""
    utam = gpd.read_file(ROOT / cfg["local_inputs"]["utam_shapefile_dir"])
    utam["zone_id"] = utam["UTAM"].map(_normalize_zone)
    assert not utam["zone_id"].duplicated().any(), "UTAM repetidas en la capa"
    south, west, north, east = [float(value) for value in cfg["download"]["bogota_bbox"]]
    projected = utam.to_crs(epsg=epsg)
    centroids = projected.geometry.centroid.to_crs(epsg=4326)
    registry = pd.DataFrame(
        {
            "UTAM": utam["UTAM"],
            "zone_id": utam["zone_id"],
            "UTAMNombre": utam.get("UTAMNombre"),
            "LOCNombre": utam.get("LOCNombre"),
            "MUNCodigo": utam["MUNCodigo"].astype(float).astype(int),
            "MUNNombre": utam.get("MUNNombre"),
            "area_km2": projected.geometry.area / 1e6,
            "lon": centroids.x.to_numpy(),
            "lat": centroids.y.to_numpy(),
        }
    )
    registry["in_municipality"] = registry["MUNCodigo"].eq(int(settings["municipality_code"]))
    registry["centroid_in_bbox"] = registry["lat"].between(south, north) & registry["lon"].between(west, east)
    candidates_mask = registry["in_municipality"] & registry["centroid_in_bbox"]
    points = gpd.GeoDataFrame(
        registry.loc[candidates_mask, ["zone_id"]].copy(),
        geometry=gpd.points_from_xy(registry.loc[candidates_mask, "lon"], registry.loc[candidates_mask, "lat"]),
        crs="EPSG:4326",
    )
    snapped = _snap_unique(points, nodes, epsg)
    registry = registry.merge(snapped[["zone_id", "node", "snap_distance_m"]], on="zone_id", how="left")
    stratum = _freight_stratum(utam.loc[candidates_mask.to_numpy()], raw_dir, settings, epsg)
    registry = registry.merge(stratum, on="zone_id", how="left")
    max_snap = settings["max_snap_distance_m"]
    within = registry["snap_distance_m"].le(max_snap) if max_snap is not None else registry["snap_distance_m"].notna()
    registry["included"] = candidates_mask & within
    registry["exclusion_reason"] = np.select(
        [~registry["in_municipality"], ~registry["centroid_in_bbox"], ~within],
        ["outside_municipality", "centroid_outside_bbox", "snap_distance_above_max"],
        default="",
    )
    origins = registry.loc[registry["included"]].drop(columns=["included", "exclusion_reason"]).reset_index(drop=True)
    report = {
        "utam_in_layer": int(len(registry)),
        "utam_in_municipality": int(registry["in_municipality"].sum()),
        "utam_in_municipality_and_bbox": int(candidates_mask.sum()),
        "excluded_snap_above_max": int((candidates_mask & ~within).sum()),
        "origins": int(len(origins)),
        "snap_ties_dropped": snapped.attrs.get("snap_ties_dropped", 0),
        "freight_stratum_counts": origins["freight_stratum"].value_counts().to_dict(),
    }
    return origins, registry, report


def _bus_only_criterion(osm: gpd.GeoDataFrame, raw_json: Path, rules: dict) -> pd.Series:
    """Vías de uso exclusivo de buses (TransMilenio), con las etiquetas del JSON crudo de Overpass.

    El GeoJSON de 01 solo guarda osm_id, highway, name, oneway, maxspeed, surface, lanes, bridge,
    tunnel y junction; access, motor_vehicle, bus, psv y service están en el JSON crudo (`out tags
    geom`). Criterios, en este orden (una vía cuenta en el primero que cumple):
    1. highway en rules.highway (busway);
    2. service en rules.service (bus);
    3. vía cerrada al tráfico general (access o motor_vehicle en rules.closed_values) con bus o psv
       permitido (rules.permit_tags);
    4. vía cerrada al tráfico general cuyo nombre contiene rules.name_pattern (supuesto de
       implementación: carriles TransMilenio sin etiqueta bus ni psv).
    """
    payload = json.loads(raw_json.read_text(encoding="utf-8"))
    tags = {int(el["id"]): el.get("tags", {}) for el in payload["elements"] if el.get("type") == "way"}
    missing = int((~osm["osm_id"].astype("int64").isin(tags.keys())).sum())
    if missing:
        raise ValueError(f"{missing} vías del GeoJSON no están en el JSON crudo de Overpass")
    highway_set = {str(v) for v in rules.get("highway", [])}
    service_set = {str(v) for v in rules.get("service", [])}
    closed_values = {str(v) for v in rules.get("closed_values", [])}
    closed_keys = [str(v) for v in rules.get("closed_keys", ["access", "motor_vehicle"])]
    permit = {str(k): {str(v) for v in vals} for k, vals in dict(rules.get("permit_tags", {})).items()}
    pattern = str(rules.get("name_pattern", "")).lower()
    criterion = []
    for osm_id in osm["osm_id"].astype("int64"):
        t = tags[int(osm_id)]
        closed = any(str(t.get(key, "")) in closed_values for key in closed_keys)
        name = f"{t.get('name', '')} {t.get('alt_name', '')}".lower()
        if str(t.get("highway", "")) in highway_set:
            criterion.append("highway_busway")
        elif str(t.get("service", "")) in service_set:
            criterion.append("service_bus")
        elif closed and any(str(t.get(key, "")) in values for key, values in permit.items()):
            criterion.append("closed_with_bus_or_psv")
        elif closed and pattern and pattern in name:
            criterion.append("closed_named_transmilenio")
        else:
            criterion.append("")
    return pd.Series(criterion, index=osm.index, name="bus_only_criterion")


def _apply_snap_threshold(frame: pd.DataFrame, max_snap: float | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if max_snap is None:
        return frame, frame.iloc[0:0]
    keep = frame["snap_distance_m"].le(max_snap)
    return frame.loc[keep].reset_index(drop=True), frame.loc[~keep].reset_index(drop=True)


def _largest_scc_restriction(
    graph: nx.DiGraph, directed_edges: gpd.GeoDataFrame, nodes: pd.DataFrame
) -> tuple[nx.DiGraph, gpd.GeoDataFrame, pd.DataFrame, dict[str, int]]:
    components = list(nx.strongly_connected_components(graph))
    largest = max(components, key=len)
    info = {
        "strong_components_before_restriction": len(components),
        "largest_strong_component_nodes": len(largest),
    }
    restricted = graph.subgraph(largest).copy()
    edges = directed_edges.loc[directed_edges["u"].isin(largest) & directed_edges["v"].isin(largest)].reset_index(drop=True)
    kept_nodes = nodes.loc[nodes["node"].isin(largest)].reset_index(drop=True)
    return restricted, edges, kept_nodes, info


def _main_r1(cfg: dict, settings: dict) -> int:
    paths = _output_paths(cfg, True)
    raw_dir, ref_dir = paths["raw_dir"], paths["reference_dir"]
    processed_dir, tables_dir, logs_dir = paths["processed_dir"], paths["tables_dir"], paths["logs_dir"]
    for directory in (processed_dir, tables_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)
    epsg = int(cfg["project"]["map_epsg"])
    started = datetime.now(timezone.utc)

    osm = gpd.read_file(raw_dir / "osm_bogota_drive_ways.geojson")
    graph_info: dict[str, object] = {"osm_input_ways": int(len(osm))}
    excluded_mask = osm["highway"].astype(str).isin(settings["graph_exclude_highway"])
    graph_info["excluded_ways_by_highway"] = {
        key: int(value) for key, value in osm.loc[excluded_mask, "highway"].astype(str).value_counts().items()
    }
    if excluded_mask.any():
        _, excluded_edges, _ = _build_graph_edges(osm.loc[excluded_mask], cfg)
        graph_info["excluded_directed_edges"] = int(len(excluded_edges))
        graph_info["excluded_directed_length_km"] = float(excluded_edges["length_m"].sum() / 1000.0)
    else:
        graph_info["excluded_directed_edges"] = 0
        graph_info["excluded_directed_length_km"] = 0.0
    # Etapa 1 (especificación 3b): vías de uso exclusivo de buses (TransMilenio).
    bus_report = pd.DataFrame(columns=["criterion", "highway", "ways", "directed_edges", "directed_km"])
    if settings["graph_exclude_bus_only"]:
        criterion = _bus_only_criterion(osm, raw_dir / "osm_bogota_drive_ways_overpass.json", settings["bus_only_rules"])
        # Una vía raceway no se cuenta dos veces.
        criterion = criterion.where(~excluded_mask, "")
        bus_mask = criterion.ne("")
        rows = []
        for (crit, highway), group in osm.loc[bus_mask].assign(_crit=criterion[bus_mask]).groupby(["_crit", "highway"]):
            _, crit_edges, _ = _build_graph_edges(group.drop(columns="_crit"), cfg)
            rows.append(
                {
                    "criterion": crit,
                    "highway": highway,
                    "ways": int(len(group)),
                    "directed_edges": int(len(crit_edges)),
                    "directed_km": float(crit_edges["length_m"].sum() / 1000.0),
                }
            )
        bus_report = pd.DataFrame(rows)
        graph_info["excluded_bus_only_ways"] = int(bus_mask.sum())
        graph_info["excluded_bus_only_directed_edges"] = int(bus_report["directed_edges"].sum()) if len(bus_report) else 0
        graph_info["excluded_bus_only_directed_length_km"] = float(bus_report["directed_km"].sum()) if len(bus_report) else 0.0
        excluded_mask = excluded_mask | bus_mask
    graph, directed_edges, nodes = _build_graph_edges(osm.loc[~excluded_mask], cfg)
    # Aristas que siguen con "TransMilenio" en el nombre (control de la exclusión).
    tm_left = directed_edges["name"].fillna("").astype(str).str.contains("transmilenio", case=False)
    graph_info["remaining_transmilenio_named_directed_edges_full_graph"] = int(tm_left.sum())
    graph_info["remaining_transmilenio_named_directed_km_full_graph"] = float(directed_edges.loc[tm_left, "length_m"].sum() / 1000.0)
    graph_info.update(
        {
            "full_nodes": int(graph.number_of_nodes()),
            "full_directed_edge_records": int(len(directed_edges)),
            "full_graph_edges": int(graph.number_of_edges()),
            "full_weak_components": int(nx.number_weakly_connected_components(graph)),
            "full_total_directed_length_km": float(directed_edges["length_m"].sum() / 1000.0),
        }
    )
    if settings["graph_scope"] == "largest_scc":
        graph, directed_edges, nodes, scc_info = _largest_scc_restriction(graph, directed_edges, nodes)
        graph_info.update(scc_info)
    tm_left = directed_edges["name"].fillna("").astype(str).str.contains("transmilenio", case=False)
    graph_info["remaining_transmilenio_named_directed_edges"] = int(tm_left.sum())
    graph_info["remaining_transmilenio_named_directed_km"] = float(directed_edges.loc[tm_left, "length_m"].sum() / 1000.0)
    if settings["graph_exclude_bus_only"]:
        bus_report.to_csv(tables_dir / "table_graph_bus_only_exclusions.csv", index=False)

    graph_path = processed_dir / "bogota_drive_graph.pkl"
    edges_path = processed_dir / "bogota_drive_edges_directed.parquet"
    nodes_path = processed_dir / "bogota_drive_nodes.csv"
    with graph_path.open("wb") as handle:
        pickle.dump(graph, handle)
    directed_edges.to_parquet(edges_path, index=False)
    nodes.to_csv(nodes_path, index=False)

    max_snap = settings["max_snap_distance_m"]
    # Cargadores de la red de cinco sitios (los que usa 03). Las redes DC las acopla 11.
    sites = pd.read_csv(ref_dir / "bogota_public_fast_sites_current.csv")
    charger_points = gpd.GeoDataFrame(sites.copy(), geometry=gpd.points_from_xy(sites["lon"], sites["lat"]), crs="EPSG:4326")
    chargers = _snap_unique(charger_points, nodes, epsg)
    chargers["charger_id"] = [f"CHG{i+1:02d}" for i in range(len(chargers))]
    chargers, chargers_excluded = _apply_snap_threshold(chargers, max_snap)
    assert len(chargers) > 0, "Ningún cargador quedó dentro del umbral de acople"
    chargers.to_csv(processed_dir / "bogota_charger_nodes.csv", index=False)

    if settings["mode"] == "legacy":
        origins = _stage_origins(ref_dir, nodes, epsg, cfg, processed_dir / "bogota_origin_nodes.csv")
        registry = origins[["UTAM", "zone_id", "node", "snap_distance_m"]].copy()
        report: dict[str, object] = {"note": "unión del envío sin corregir (paso S0)"}
        origins, origins_excluded = _apply_snap_threshold(origins, max_snap)
    elif settings["mode"] == "legacy_fixed":
        origins, registry, report = _stage_origins_legacy_fixed(ref_dir, nodes, epsg, cfg)
        origins, origins_excluded = _apply_snap_threshold(origins, max_snap)
    else:
        origins, registry, report = _stage_origins_dc_all(cfg, raw_dir, nodes, epsg, settings)
        origins_excluded = registry.loc[registry["exclusion_reason"].eq("snap_distance_above_max")]
    if max_snap is not None:
        assert origins["snap_distance_m"].le(max_snap).all(), "Un origen supera el umbral de acople"
        assert chargers["snap_distance_m"].le(max_snap).all(), "Un cargador supera el umbral de acople"
    assert origins["zone_id"].is_unique, "Orígenes repetidos"
    origins.to_csv(processed_dir / "bogota_origin_nodes.csv", index=False)
    registry.to_csv(tables_dir / "table_origin_registry.csv", index=False)
    origins_excluded.to_csv(tables_dir / "table_origin_snap_exclusions.csv", index=False)
    chargers_excluded.to_csv(tables_dir / "table_charger_snap_exclusions.csv", index=False)
    if "freight_stratum" in origins.columns:
        stratum = (
            origins.groupby("freight_stratum")
            .agg(
                utam=("zone_id", "count"),
                with_loading_zone=("has_loading_zone", "sum"),
                crossed_by_corridor=("crossed_by_freight_corridor", "sum"),
                area_km2=("area_km2", "sum"),
            )
            .reset_index()
        )
        stratum.to_csv(tables_dir / "table_origin_freight_stratum.csv", index=False)

    highway_counts = Counter(directed_edges["highway"].astype(str))
    metrics = pd.DataFrame(
        [
            {"metric": "osm_input_ways", "value": len(osm)},
            {"metric": "directed_edges", "value": len(directed_edges)},
            {"metric": "nodes", "value": len(nodes)},
            {"metric": "total_directed_length_km", "value": directed_edges["length_m"].sum() / 1000.0},
            {"metric": "weak_components", "value": nx.number_weakly_connected_components(graph)},
            {"metric": "largest_weak_component_nodes", "value": len(max(nx.weakly_connected_components(graph), key=len))},
            {"metric": "strong_components", "value": nx.number_strongly_connected_components(graph)},
            {"metric": "snapped_chargers", "value": len(chargers)},
            {"metric": "snapped_origin_zones", "value": len(origins)},
            {"metric": "max_origin_snap_distance_m", "value": float(origins["snap_distance_m"].max())},
            {"metric": "max_charger_snap_distance_m", "value": float(chargers["snap_distance_m"].max())},
        ]
        + [{"metric": f"r1_{key}", "value": value} for key, value in graph_info.items() if not isinstance(value, dict)]
        + [{"metric": f"r1_excluded_ways_{key}", "value": value} for key, value in graph_info["excluded_ways_by_highway"].items()]
        + [{"metric": f"highway_edges_{key}", "value": value} for key, value in highway_counts.most_common(12)]
    )
    metrics_path = tables_dir / "table_graph_coverage_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    def rel(path: Path) -> str:
        return str(path.relative_to(ROOT))

    manifest = {
        "created_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "flow": "r1",
        "config": rel(config_path()),
        "settings": settings,
        "graph": rel(graph_path),
        "edges": rel(edges_path),
        "nodes": rel(nodes_path),
        "chargers": rel(processed_dir / "bogota_charger_nodes.csv"),
        "origins": rel(processed_dir / "bogota_origin_nodes.csv"),
        "origin_registry": rel(tables_dir / "table_origin_registry.csv"),
        "metrics": rel(metrics_path),
        "graph_info": graph_info,
        "origins_report": report,
    }
    manifest_path = logs_dir / "build_bogota_routing_graph_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"[r1] mode={settings['mode']} graph_scope={settings['graph_scope']} max_snap={max_snap}")
    print(f"Graph nodes: {len(nodes):,}")
    print(f"Directed edges: {len(directed_edges):,}")
    print(f"Chargers snapped: {len(chargers)} (max {chargers['snap_distance_m'].max():.1f} m)")
    print(f"Origin zones snapped: {len(origins)} (max {origins['snap_distance_m'].max():.1f} m)")
    print(f"Metrics: {rel(metrics_path)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--r1", action="store_true", help="Aplica la sección [origins] (revisión R1, C4).")
    args = parser.parse_args(argv)
    cfg = load_config()
    if args.r1:
        return _main_r1(cfg, _r1_settings(cfg, True))

    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    ref_dir = ROOT / cfg["paths"]["reference_dir"]
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    osm_path = raw_dir / "osm_bogota_drive_ways.geojson"
    osm = gpd.read_file(osm_path)
    graph, directed_edges, nodes = _build_graph_edges(osm, cfg)

    graph_path = processed_dir / "bogota_drive_graph.pkl"
    edges_path = processed_dir / "bogota_drive_edges_directed.geojson"
    nodes_path = processed_dir / "bogota_drive_nodes.csv"
    with graph_path.open("wb") as handle:
        pickle.dump(graph, handle)
    directed_edges.to_file(edges_path, driver="GeoJSON")
    nodes.to_csv(nodes_path, index=False)

    chargers = _stage_chargers(ref_dir, nodes, int(cfg["project"]["map_epsg"]), processed_dir / "bogota_charger_nodes.csv")
    origins = _stage_origins(ref_dir, nodes, int(cfg["project"]["map_epsg"]), cfg, processed_dir / "bogota_origin_nodes.csv")

    highway_counts = Counter(directed_edges["highway"].astype(str))
    metrics = pd.DataFrame(
        [
            {"metric": "osm_input_ways", "value": len(osm)},
            {"metric": "directed_edges", "value": len(directed_edges)},
            {"metric": "nodes", "value": len(nodes)},
            {"metric": "total_directed_length_km", "value": directed_edges["length_m"].sum() / 1000.0},
            {"metric": "weak_components", "value": nx.number_weakly_connected_components(graph)},
            {"metric": "largest_weak_component_nodes", "value": len(max(nx.weakly_connected_components(graph), key=len))},
            {"metric": "snapped_chargers", "value": len(chargers)},
            {"metric": "snapped_origin_zones", "value": len(origins)},
        ]
        + [{"metric": f"highway_edges_{key}", "value": value} for key, value in highway_counts.most_common(12)]
    )
    metrics_path = tables_dir / "table_graph_coverage_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "graph": str(graph_path.relative_to(ROOT)),
        "edges": str(edges_path.relative_to(ROOT)),
        "nodes": str(nodes_path.relative_to(ROOT)),
        "chargers": "data/processed/bogota_charger_nodes.csv",
        "origins": "data/processed/bogota_origin_nodes.csv",
        "metrics": str(metrics_path.relative_to(ROOT)),
    }
    manifest_path = logs_dir / "build_bogota_routing_graph_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Graph nodes: {len(nodes):,}")
    print(f"Directed edges: {len(directed_edges):,}")
    print(f"Chargers snapped: {len(chargers)}")
    print(f"Origin zones snapped: {len(origins)}")
    print(f"Metrics: {metrics_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
