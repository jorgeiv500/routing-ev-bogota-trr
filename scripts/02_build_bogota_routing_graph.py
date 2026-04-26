from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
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

from routing_ev.config import load_config  # noqa: E402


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


def main() -> int:
    cfg = load_config()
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
