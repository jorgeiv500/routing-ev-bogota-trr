from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import heapq
import json
import pickle
import sys

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402


def _edge_energy(edge: dict) -> float:
    length_km = float(edge.get("length_m", 0.0)) / 1000.0
    travel_min = float(edge.get("travel_min", 0.0))
    nominal_min = length_km / 30.0 * 60.0 if length_km > 0 else travel_min
    congestion_factor = max((travel_min / max(nominal_min, 1e-6)) - 1.0, 0.0)
    return float(edge.get("energy_kwh_flat", 0.0)) * (1.0 + 0.12 * congestion_factor)


def _weight_distance(_u: str, _v: str, edge: dict) -> float:
    return float(edge.get("length_m", 0.0))


def _weight_time(_u: str, _v: str, edge: dict) -> float:
    return float(edge.get("travel_min", 0.0))


def _weight_energy(_u: str, _v: str, edge: dict) -> float:
    return _edge_energy(edge)


WEIGHTS = {
    "shortest_distance": _weight_distance,
    "fastest_time": _weight_time,
    "energy_aware": _weight_energy,
}


STRATEGY_WEIGHTS = {
    "shortest_distance": "shortest_distance",
    "fastest_time": "fastest_time",
    "energy_aware": "energy_aware",
    "nearest_charger": "shortest_distance",
    "safe_masked_policy": "energy_aware",
}

WAIT_LIMIT_MIN = 15.0

CHARGER_ALIAS: dict[str, str] = {}


def _charger_alias(value: object) -> object:
    if pd.isna(value):
        return value
    text = str(value)
    if text == "" or text.lower() in {"none", "nan"}:
        return text
    if text.startswith("C") and text[1:].isdigit():
        return text
    if text not in CHARGER_ALIAS:
        CHARGER_ALIAS[text] = f"C{len(CHARGER_ALIAS) + 1}"
    return CHARGER_ALIAS[text]


def _charger_alias_list(value: object) -> object:
    if pd.isna(value):
        return value
    text = str(value)
    if not text:
        return text
    return ";".join(str(_charger_alias(part)) for part in text.split(";") if part)


def _anonymize_output_table(df: pd.DataFrame) -> pd.DataFrame:
    """Remove site names and coordinate-like node labels from public CSV outputs."""
    public = df.copy()
    for col in ["charger_name", "selected_charger", "unavailable_charger", "removed_charger"]:
        if col in public.columns:
            public[col] = public[col].map(_charger_alias)
    if "unavailable_chargers" in public.columns:
        public["unavailable_chargers"] = public["unavailable_chargers"].map(_charger_alias_list)
    if "origin_node" in public.columns:
        if "zone_id" in public.columns:
            zone_order = {zone: f"O{idx + 1:02d}" for idx, zone in enumerate(sorted(public["zone_id"].dropna().unique()))}
            public["origin_node"] = public["zone_id"].map(zone_order).fillna("O00")
        else:
            origin_order = {node: f"O{idx + 1:02d}" for idx, node in enumerate(sorted(public["origin_node"].dropna().unique()))}
            public["origin_node"] = public["origin_node"].map(origin_order).fillna("O00")
    if "charger_node" in public.columns:
        if "charger_id" in public.columns:
            public["charger_node"] = public["charger_id"].fillna("").astype(str).map(lambda value: f"{value}_node" if value else "")
        else:
            charger_order = {node: f"CN{idx + 1:02d}" for idx, node in enumerate(sorted(public["charger_node"].dropna().unique()))}
            public["charger_node"] = public["charger_node"].map(charger_order).fillna("CN00")
    return public


def _route_metrics(graph: nx.DiGraph, route_nodes: list[str], cfg: dict) -> dict[str, float]:
    length_m = 0.0
    travel_min = 0.0
    energy_kwh = 0.0
    for u, v in zip(route_nodes[:-1], route_nodes[1:]):
        edge = graph[u][v]
        length_m += float(edge.get("length_m", 0.0))
        travel_min += float(edge.get("travel_min", 0.0))
        energy_kwh += _edge_energy(edge)
    battery_kwh = float(cfg["routing"]["van_battery_kwh"])
    usable_fraction = float(cfg["routing"]["usable_battery_fraction"])
    soc_min = float(cfg["routing"]["soc_min_fraction"])
    available_trip_kwh = battery_kwh * max(usable_fraction - soc_min, 0.0)
    end_soc_fraction = usable_fraction - energy_kwh / battery_kwh
    return {
        "distance_km": length_m / 1000.0,
        "travel_min": travel_min,
        "peak_travel_min": travel_min * float(cfg["routing"]["traffic_peak_multiplier"]),
        "energy_kwh": energy_kwh,
        "battery_feasible": bool(energy_kwh <= available_trip_kwh),
        "end_soc_fraction": end_soc_fraction,
        "soc_margin_fraction": end_soc_fraction - soc_min,
    }


def _nearest_loading_zone(origins: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    loading_path = ROOT / cfg["paths"]["raw_dir"] / "zonas_cargue_descargue.geojson"
    if not loading_path.exists():
        return origins[["zone_id"]].assign(nearest_loading_zone_m=np.nan)
    origin_gdf = gpd.GeoDataFrame(
        origins.copy(),
        geometry=gpd.points_from_xy(origins["lon"], origins["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=int(cfg["project"]["map_epsg"]))
    loading = gpd.read_file(loading_path).to_crs(epsg=int(cfg["project"]["map_epsg"]))
    nearest = gpd.sjoin_nearest(
        origin_gdf[["zone_id", "geometry"]],
        loading[["geometry"]],
        how="left",
        distance_col="nearest_loading_zone_m",
    ).drop(columns=["index_right"], errors="ignore")
    clean = pd.DataFrame(nearest.drop(columns="geometry"))
    return (
        clean.groupby("zone_id", as_index=False)["nearest_loading_zone_m"]
        .min()
        .reset_index(drop=True)
    )


def _nearest_grid_capacity(chargers: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    grid_path = ROOT / cfg["paths"]["raw_dir"] / "capacidad_electrica_pot.geojson"
    if not grid_path.exists():
        return chargers[["charger_id"]].assign(nearest_grid_capacity_m=np.nan, grid_capacity_label="")
    charger_gdf = gpd.GeoDataFrame(
        chargers.copy(),
        geometry=gpd.points_from_xy(chargers["lon"], chargers["lat"]),
        crs="EPSG:4326",
    )
    grid = gpd.read_file(grid_path)
    # The POT GeoJSON advertises EPSG:4326, but coordinates are stored in the
    # same projected CarMAGBOG CRS used by other POT layers.
    if float(grid.total_bounds[0]) > 1000:
        malla = gpd.read_file(ROOT / cfg["paths"]["raw_dir"] / "malla_vial_intermedia_pot.gpkg", rows=1)
        grid = grid.set_crs(malla.crs, allow_override=True)
        charger_gdf = charger_gdf.to_crs(malla.crs)
    else:
        grid = grid.to_crs(epsg=int(cfg["project"]["map_epsg"]))
        charger_gdf = charger_gdf.to_crs(epsg=int(cfg["project"]["map_epsg"]))
    label_cols = [col for col in ["CAPACIDAD_", "CAPACIDAD1", "ESTACION"] if col in grid.columns]
    nearest = gpd.sjoin_nearest(
        charger_gdf[["charger_id", "geometry"]],
        grid[label_cols + ["geometry"]],
        how="left",
        distance_col="nearest_grid_capacity_m",
    ).drop(columns=["index_right"], errors="ignore")
    if "CAPACIDAD_" in nearest.columns:
        nearest["grid_capacity_label"] = nearest["CAPACIDAD_"].astype(str)
    elif "CAPACIDAD1" in nearest.columns:
        nearest["grid_capacity_label"] = nearest["CAPACIDAD1"].astype(str)
    else:
        nearest["grid_capacity_label"] = ""
    clean = pd.DataFrame(nearest.drop(columns="geometry"))
    clean = clean.sort_values("nearest_grid_capacity_m", na_position="last")
    return clean.groupby("charger_id", as_index=False).first()


def _multi_target_routes(
    graph: nx.DiGraph,
    origins: pd.DataFrame,
    chargers: pd.DataFrame,
    weight_name: str,
) -> list[dict[str, object]]:
    weight_func = WEIGHTS[weight_name]
    reversed_graph = graph.reverse(copy=False)
    charger_nodes = [node for node in chargers["node"].dropna().astype(str).tolist() if node in graph]
    distances, paths = nx.multi_source_dijkstra(reversed_graph, sources=charger_nodes, weight=weight_func)
    charger_by_node = chargers.set_index("node").to_dict(orient="index")
    rows = []
    for _, origin in origins.iterrows():
        source = str(origin["node"])
        if source not in paths:
            rows.append(
                {
                    "strategy": weight_name,
                    "zone_id": origin["zone_id"],
                    "origin_node": source,
                    "status": "no_path",
                }
            )
            continue
        reverse_path = paths[source]
        charger_node = reverse_path[0]
        route_nodes = list(reversed(reverse_path))
        charger = charger_by_node.get(charger_node, {})
        metrics = _route_metrics(graph, route_nodes, load_config())
        rows.append(
            {
                "strategy": weight_name,
                "zone_id": origin["zone_id"],
                "origin_node": source,
                "charger_node": charger_node,
                "charger_id": charger.get("charger_id", ""),
                "charger_name": charger.get("site_name", ""),
                "path_node_count": len(route_nodes),
                "status": "ok",
                **metrics,
                "route_nodes": route_nodes,
            }
        )
    return rows


def _specific_charger_route(
    graph: nx.DiGraph,
    origin: pd.Series,
    charger: pd.Series,
    strategy: str,
    weight_name: str,
    cfg: dict,
) -> dict[str, object]:
    source = str(origin["node"])
    target = str(charger["node"])
    if source not in graph or target not in graph:
        return {
            "strategy": strategy,
            "zone_id": origin["zone_id"],
            "origin_node": source,
            "charger_node": target,
            "charger_id": charger.get("charger_id", ""),
            "charger_name": charger.get("site_name", ""),
            "status": "no_path",
            "route_nodes": [],
        }
    try:
        route_nodes = nx.shortest_path(graph, source=source, target=target, weight=WEIGHTS[weight_name])
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return {
            "strategy": strategy,
            "zone_id": origin["zone_id"],
            "origin_node": source,
            "charger_node": target,
            "charger_id": charger.get("charger_id", ""),
            "charger_name": charger.get("site_name", ""),
            "status": "no_path",
            "route_nodes": [],
        }
    metrics = _route_metrics(graph, route_nodes, cfg)
    return {
        "strategy": strategy,
        "zone_id": origin["zone_id"],
        "origin_node": source,
        "charger_node": target,
        "charger_id": charger.get("charger_id", ""),
        "charger_name": charger.get("site_name", ""),
        "path_node_count": len(route_nodes),
        "status": "ok",
        **metrics,
        "route_nodes": route_nodes,
    }


def _dijkstra_paths_to_targets(
    graph: nx.DiGraph,
    source: str,
    targets: set[str],
    weight_name: str,
) -> dict[str, list[str]]:
    if source not in graph or not targets:
        return {}

    weight_func = WEIGHTS[weight_name]
    distances: dict[str, float] = {source: 0.0}
    predecessors: dict[str, str] = {}
    found: set[str] = set()
    heap: list[tuple[float, str]] = [(0.0, source)]

    while heap and found != targets:
        current_distance, node = heapq.heappop(heap)
        if current_distance > distances.get(node, np.inf):
            continue
        if node in targets:
            found.add(node)
            if found == targets:
                break
        for neighbor, edge in graph[node].items():
            edge_weight = float(weight_func(node, neighbor, edge))
            candidate_distance = current_distance + edge_weight
            if candidate_distance < distances.get(neighbor, np.inf):
                distances[neighbor] = candidate_distance
                predecessors[neighbor] = node
                heapq.heappush(heap, (candidate_distance, neighbor))

    paths = {}
    for target in found:
        path = [target]
        while path[-1] != source:
            path.append(predecessors[path[-1]])
        paths[target] = list(reversed(path))
    return paths


def _route_row_from_nodes(
    graph: nx.DiGraph,
    origin: pd.Series,
    charger: pd.Series,
    strategy: str,
    cfg: dict,
    route_nodes: list[str] | None,
) -> dict[str, object]:
    source = str(origin["node"])
    target = str(charger["node"])
    if not route_nodes:
        return {
            "strategy": strategy,
            "zone_id": origin["zone_id"],
            "origin_node": source,
            "charger_node": target,
            "charger_id": charger.get("charger_id", ""),
            "charger_name": charger.get("site_name", ""),
            "status": "no_path",
            "route_nodes": [],
        }
    metrics = _route_metrics(graph, route_nodes, cfg)
    return {
        "strategy": strategy,
        "zone_id": origin["zone_id"],
        "origin_node": source,
        "charger_node": target,
        "charger_id": charger.get("charger_id", ""),
        "charger_name": charger.get("site_name", ""),
        "path_node_count": len(route_nodes),
        "status": "ok",
        **metrics,
        "route_nodes": route_nodes,
    }


def _nearest_charger_routes(
    graph: nx.DiGraph,
    origins: pd.DataFrame,
    chargers: pd.DataFrame,
    cfg: dict,
) -> list[dict[str, object]]:
    epsg = int(cfg["project"]["map_epsg"])
    origin_gdf = gpd.GeoDataFrame(
        origins.copy(),
        geometry=gpd.points_from_xy(origins["lon"], origins["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=epsg)
    charger_gdf = gpd.GeoDataFrame(
        chargers.copy(),
        geometry=gpd.points_from_xy(chargers["lon"], chargers["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=epsg)
    rows = []
    for idx, origin in origins.iterrows():
        distances = charger_gdf.distance(origin_gdf.geometry.iloc[idx])
        charger = chargers.iloc[int(distances.idxmin())]
        rows.append(_specific_charger_route(graph, origin, charger, "nearest_charger", "shortest_distance", cfg))
    return rows


def _nearest_charger_routes_from_candidates(
    origins: pd.DataFrame,
    chargers: pd.DataFrame,
    candidate_rows: list[dict[str, object]],
    cfg: dict,
) -> list[dict[str, object]]:
    epsg = int(cfg["project"]["map_epsg"])
    origin_gdf = gpd.GeoDataFrame(
        origins.copy(),
        geometry=gpd.points_from_xy(origins["lon"], origins["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=epsg)
    charger_gdf = gpd.GeoDataFrame(
        chargers.copy(),
        geometry=gpd.points_from_xy(chargers["lon"], chargers["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=epsg)
    candidates = pd.DataFrame(candidate_rows)
    candidates = candidates.loc[candidates["route_mode"].eq("shortest_distance")].copy()

    rows = []
    for idx, origin in origins.iterrows():
        distances = charger_gdf.distance(origin_gdf.geometry.iloc[idx])
        charger = chargers.iloc[int(distances.idxmin())]
        match = candidates.loc[
            candidates["zone_id"].eq(origin["zone_id"]) & candidates["charger_id"].eq(charger["charger_id"])
        ]
        if match.empty:
            rows.append(
                {
                    "strategy": "nearest_charger",
                    "zone_id": origin["zone_id"],
                    "origin_node": str(origin["node"]),
                    "charger_node": str(charger["node"]),
                    "charger_id": charger.get("charger_id", ""),
                    "charger_name": charger.get("site_name", ""),
                    "status": "no_path",
                    "route_nodes": [],
                }
            )
            continue
        row = match.iloc[0].to_dict()
        row["strategy"] = "nearest_charger"
        rows.append(row)
    return rows


def _safe_masked_policy_routes(
    graph: nx.DiGraph,
    origins: pd.DataFrame,
    chargers: pd.DataFrame,
    cfg: dict,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows = []
    candidate_rows = []
    for _, origin in origins.iterrows():
        candidates = [
            _specific_charger_route(graph, origin, charger, "safe_masked_policy", "energy_aware", cfg)
            for _, charger in chargers.iterrows()
        ]
        for candidate in candidates:
            candidate_rows.append(dict(candidate))
        feasible = [row for row in candidates if row.get("status") == "ok" and bool(row.get("battery_feasible", False))]
        if not feasible:
            fallback = min(
                (row for row in candidates if row.get("status") == "ok"),
                key=lambda row: float(row.get("energy_kwh", np.inf)),
                default=candidates[0],
            )
            fallback["masked_feasible_actions"] = 0
            fallback["mask_status"] = "no_battery_feasible_action"
            rows.append(fallback)
            continue
        for row in feasible:
            low_soc_risk = max(0.0, 0.20 - float(row.get("soc_margin_fraction", 0.0)))
            row["safe_policy_score"] = (
                float(row.get("travel_min", np.inf))
                + 4.0 * float(row.get("energy_kwh", np.inf))
                + 120.0 * low_soc_risk
            )
            row["masked_feasible_actions"] = len(feasible)
            row["mask_status"] = "battery_safe"
        rows.append(min(feasible, key=lambda row: float(row["safe_policy_score"])))
    return rows, candidate_rows


def _safe_masked_policy_routes_from_candidates(
    candidate_rows: list[dict[str, object]],
    cfg: dict,
) -> list[dict[str, object]]:
    candidates = pd.DataFrame(candidate_rows)
    candidates = candidates.loc[candidates["route_mode"].eq("energy_aware")].copy()
    rows = []
    for _, group in candidates.groupby("zone_id"):
        group = group.copy()
        feasible = group.loc[group["status"].eq("ok") & group["battery_feasible"].astype(bool)].copy()
        if feasible.empty:
            fallback = group.loc[group["status"].eq("ok")].sort_values("energy_kwh").head(1)
            if fallback.empty:
                row = group.iloc[0].to_dict()
            else:
                row = fallback.iloc[0].to_dict()
            row["strategy"] = "safe_masked_policy"
            row["masked_feasible_actions"] = 0
            row["mask_status"] = "no_battery_feasible_action"
            rows.append(row)
            continue
        feasible["safe_policy_score"] = feasible["travel_min"] + 4.0 * feasible["energy_kwh"] + 120.0 * np.maximum(
            0.0, 0.20 - feasible["soc_margin_fraction"]
        )
        feasible["masked_feasible_actions"] = len(feasible)
        feasible["mask_status"] = "battery_safe"
        row = feasible.sort_values("safe_policy_score").iloc[0].to_dict()
        row["strategy"] = "safe_masked_policy"
        rows.append(row)
    return rows


def _decision_candidate_actions(
    graph: nx.DiGraph,
    origins: pd.DataFrame,
    chargers: pd.DataFrame,
    cfg: dict,
) -> list[dict[str, object]]:
    rows = []
    reversed_graph = graph.reverse(copy=False)
    origin_records = [(str(row["node"]), row) for _, row in origins.iterrows()]
    origin_nodes = {node for node, _row in origin_records if node in graph}

    for _, charger in chargers.iterrows():
        charger_node = str(charger["node"])
        for route_mode in ["shortest_distance", "fastest_time", "energy_aware"]:
            reverse_paths = _dijkstra_paths_to_targets(reversed_graph, charger_node, origin_nodes, route_mode)
            for origin_node, origin in origin_records:
                reverse_path = reverse_paths.get(origin_node)
                route_nodes = list(reversed(reverse_path)) if reverse_path else None
                row = _route_row_from_nodes(
                    graph,
                    origin,
                    charger,
                    "graph_decision_candidate",
                    cfg,
                    route_nodes,
                )
                row["route_mode"] = route_mode
                rows.append(row)
    return rows


def _safe_mask_robustness(candidate_table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if candidate_table.empty:
        return pd.DataFrame()

    battery_kwh = float(cfg["routing"]["van_battery_kwh"])
    soc_min = float(cfg["routing"]["soc_min_fraction"])
    usable_soc = float(cfg["routing"]["usable_battery_fraction"])
    ok_candidates = candidate_table.loc[candidate_table["status"].eq("ok")].copy()
    nominal_selected_chargers = []
    for _, group in ok_candidates.groupby("zone_id"):
        group = group.copy()
        group["scenario_soc_margin_fraction"] = usable_soc - group["energy_kwh"] / battery_kwh - soc_min
        group = group.loc[group["scenario_soc_margin_fraction"].ge(0.0)].copy()
        if group.empty:
            continue
        group["scenario_low_soc_risk"] = np.maximum(0.0, 0.20 - group["scenario_soc_margin_fraction"])
        group["scenario_safe_policy_score"] = (
            group["travel_min"] + 4.0 * group["energy_kwh"] + 120.0 * group["scenario_low_soc_risk"]
        )
        nominal_selected_chargers.append(group.sort_values("scenario_safe_policy_score").iloc[0]["charger_name"])
    top_charger = pd.Series(nominal_selected_chargers).value_counts().idxmax() if nominal_selected_chargers else ""
    scenarios = [
        ("nominal_soc", usable_soc, ""),
        ("moderate_low_soc", 0.30, ""),
        ("low_soc", 0.25, ""),
        ("very_low_soc", 0.22, ""),
        ("dominant_charger_outage", usable_soc, top_charger),
    ]

    rows = []
    for scenario, initial_soc, unavailable_charger in scenarios:
        selected = []
        infeasible_origins = 0
        for zone_id, group in ok_candidates.groupby("zone_id"):
            group = group.copy()
            if unavailable_charger:
                group = group.loc[group["charger_name"].ne(unavailable_charger)].copy()
            group["scenario_soc_margin_fraction"] = initial_soc - group["energy_kwh"] / battery_kwh - soc_min
            group = group.loc[group["scenario_soc_margin_fraction"].ge(0.0)].copy()
            if group.empty:
                infeasible_origins += 1
                continue
            group["scenario_low_soc_risk"] = np.maximum(0.0, 0.20 - group["scenario_soc_margin_fraction"])
            group["scenario_safe_policy_score"] = (
                group["travel_min"] + 4.0 * group["energy_kwh"] + 120.0 * group["scenario_low_soc_risk"]
            )
            best = group.sort_values("scenario_safe_policy_score").iloc[0].copy()
            best["scenario_masked_actions"] = len(group)
            selected.append(best)

        selected_df = pd.DataFrame(selected)
        origins = int(candidate_table["zone_id"].nunique())
        if selected_df.empty:
            rows.append(
                {
                    "scenario": scenario,
                    "initial_soc_fraction": initial_soc,
                    "unavailable_charger": unavailable_charger,
                    "origins": origins,
                    "feasible_origins": 0,
                    "feasible_rate": 0.0,
                    "mean_masked_actions": 0.0,
                    "mean_travel_min": np.nan,
                    "mean_energy_kwh": np.nan,
                    "min_soc_margin_fraction": np.nan,
                }
            )
            continue
        rows.append(
            {
                "scenario": scenario,
                "initial_soc_fraction": initial_soc,
                "unavailable_charger": unavailable_charger,
                "origins": origins,
                "feasible_origins": int(len(selected_df)),
                "feasible_rate": float(len(selected_df) / origins),
                "mean_masked_actions": float(selected_df["scenario_masked_actions"].mean()),
                "mean_travel_min": float(selected_df["travel_min"].mean()),
                "mean_energy_kwh": float(selected_df["energy_kwh"].mean()),
                "min_soc_margin_fraction": float(selected_df["scenario_soc_margin_fraction"].min()),
            }
        )
    return pd.DataFrame(rows)


def _select_nominal_safe_chargers(candidate_table: pd.DataFrame, cfg: dict) -> list[str]:
    battery_kwh = float(cfg["routing"]["van_battery_kwh"])
    soc_min = float(cfg["routing"]["soc_min_fraction"])
    usable_soc = float(cfg["routing"]["usable_battery_fraction"])
    selected = []
    ok_candidates = candidate_table.loc[candidate_table["status"].eq("ok")].copy()
    for _, group in ok_candidates.groupby("zone_id"):
        group = group.copy()
        group["decision_soc_margin_fraction"] = usable_soc - group["energy_kwh"] / battery_kwh - soc_min
        group = group.loc[group["decision_soc_margin_fraction"].ge(0.0)].copy()
        if group.empty:
            continue
        group["decision_low_soc_risk"] = np.maximum(0.0, 0.20 - group["decision_soc_margin_fraction"])
        group["decision_score"] = group["travel_min"] + 4.0 * group["energy_kwh"] + 120.0 * group["decision_low_soc_risk"]
        selected.append(str(group.sort_values("decision_score").iloc[0]["charger_name"]))
    return selected


def _graph_decision_layer_experiment(candidate_table: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    if candidate_table.empty:
        return pd.DataFrame(), pd.DataFrame()

    selected_chargers = _select_nominal_safe_chargers(candidate_table, cfg)
    dominant_charger = pd.Series(selected_chargers).value_counts().idxmax() if selected_chargers else ""
    ok_candidates = candidate_table.loc[candidate_table["status"].eq("ok")].copy()
    charger_names = sorted(str(name) for name in ok_candidates["charger_name"].dropna().unique())
    delayed_chargers = [dominant_charger] + [name for name in charger_names if name != dominant_charger]
    delay_map = {
        charger: wait
        for charger, wait in zip([charger for charger in delayed_chargers if charger], [20.0, 10.0, 6.0], strict=False)
    }
    scenario_waits = {
        "nominal": {},
        "low_soc": {},
        "charger_outage": {},
        "charging_delay": delay_map,
        "compound_stress": delay_map,
    }
    scenarios = [
        {"scenario": "nominal", "initial_soc_fraction": float(cfg["routing"]["usable_battery_fraction"]), "unavailable_charger": ""},
        {"scenario": "low_soc", "initial_soc_fraction": 0.25, "unavailable_charger": ""},
        {"scenario": "charger_outage", "initial_soc_fraction": float(cfg["routing"]["usable_battery_fraction"]), "unavailable_charger": dominant_charger},
        {"scenario": "charging_delay", "initial_soc_fraction": float(cfg["routing"]["usable_battery_fraction"]), "unavailable_charger": ""},
        {"scenario": "compound_stress", "initial_soc_fraction": 0.25, "unavailable_charger": dominant_charger},
    ]
    policies = {
        "fastest_unmasked": {
            "score_col": "travel_min",
            "mask_battery": False,
            "mask_availability": False,
            "mask_wait": False,
        },
        "energy_unmasked": {
            "score_col": "energy_kwh",
            "mask_battery": False,
            "mask_availability": False,
            "mask_wait": False,
        },
        "nearest_route_unmasked": {
            "score_col": "distance_km",
            "mask_battery": False,
            "mask_availability": False,
            "mask_wait": False,
        },
        "fastest_feasible": {
            "score_col": "travel_min",
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
        },
        "energy_feasible": {
            "score_col": "energy_kwh",
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
        },
        "nearest_available": {
            "score_col": "distance_km",
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
        },
        "safe_no_wait": {
            "score_col": "decision_score_no_wait",
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
        },
        "safe_graph_decision": {
            "score_col": "decision_score",
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
        },
    }

    battery_kwh = float(cfg["routing"]["van_battery_kwh"])
    soc_min = float(cfg["routing"]["soc_min_fraction"])
    action_rows = []

    for scenario in scenarios:
        scenario_name = str(scenario["scenario"])
        initial_soc = float(scenario["initial_soc_fraction"])
        unavailable_charger = str(scenario["unavailable_charger"])
        waits = scenario_waits[scenario_name]
        for policy, policy_cfg in policies.items():
            for zone_id, group in ok_candidates.groupby("zone_id"):
                group = group.copy()
                group["waiting_min"] = group["charger_name"].map(waits).fillna(0.0).astype(float)
                group["operational_time_min"] = group["travel_min"] + group["waiting_min"]
                group["decision_soc_margin_fraction"] = initial_soc - group["energy_kwh"] / battery_kwh - soc_min
                group["battery_decision_feasible"] = group["decision_soc_margin_fraction"].ge(0.0)
                group["charger_available"] = True if not unavailable_charger else group["charger_name"].ne(unavailable_charger)
                group["wait_decision_feasible"] = group["waiting_min"].fillna(np.inf).le(WAIT_LIMIT_MIN)
                group["decision_low_soc_risk"] = np.maximum(0.0, 0.20 - group["decision_soc_margin_fraction"])
                group["decision_score_no_wait"] = (
                    group["travel_min"] + 4.0 * group["energy_kwh"] + 120.0 * group["decision_low_soc_risk"]
                )
                group["decision_score"] = (
                    group["operational_time_min"] + 4.0 * group["energy_kwh"] + 120.0 * group["decision_low_soc_risk"]
                )

                decision_pool = group
                masked_actions = len(group)
                if bool(policy_cfg["mask_battery"]) or bool(policy_cfg["mask_availability"]):
                    mask = pd.Series(True, index=group.index)
                    if bool(policy_cfg["mask_battery"]):
                        mask &= group["battery_decision_feasible"]
                    if bool(policy_cfg["mask_availability"]):
                        mask &= group["charger_available"]
                    if bool(policy_cfg["mask_wait"]):
                        mask &= group["wait_decision_feasible"]
                    decision_pool = group.loc[mask].copy()
                    masked_actions = len(decision_pool)
                if decision_pool.empty:
                    action_rows.append(
                        {
                            "scenario": scenario_name,
                            "policy": policy,
                            "zone_id": zone_id,
                            "selected_charger": "",
                            "valid_decision": False,
                            "invalid_reason": "no_feasible_action",
                            "masked_feasible_actions": 0,
                            "initial_soc_fraction": initial_soc,
                            "unavailable_charger": unavailable_charger,
                            "travel_min": np.nan,
                            "waiting_min": np.nan,
                            "wait_limit_min": WAIT_LIMIT_MIN,
                            "operational_time_min": np.nan,
                            "energy_kwh": np.nan,
                            "decision_soc_margin_fraction": np.nan,
                        }
                    )
                    continue

                selected = decision_pool.sort_values(str(policy_cfg["score_col"])).iloc[0]
                valid = bool(
                    selected["battery_decision_feasible"]
                    and selected["charger_available"]
                    and selected["wait_decision_feasible"]
                )
                invalid_reason = ""
                if not bool(selected["charger_available"]):
                    invalid_reason = "charger_unavailable"
                elif not bool(selected["battery_decision_feasible"]):
                    invalid_reason = "battery_infeasible"
                elif not bool(selected["wait_decision_feasible"]):
                    invalid_reason = "wait_exceeded"
                action_rows.append(
                    {
                        "scenario": scenario_name,
                        "policy": policy,
                        "zone_id": zone_id,
                        "selected_charger": selected["charger_name"],
                        "valid_decision": valid,
                        "invalid_reason": invalid_reason,
                        "masked_feasible_actions": masked_actions,
                        "initial_soc_fraction": initial_soc,
                        "unavailable_charger": unavailable_charger,
                        "travel_min": float(selected["travel_min"]),
                        "waiting_min": float(selected["waiting_min"]),
                        "wait_limit_min": WAIT_LIMIT_MIN,
                        "operational_time_min": float(selected["operational_time_min"]),
                        "energy_kwh": float(selected["energy_kwh"]),
                        "decision_soc_margin_fraction": float(selected["decision_soc_margin_fraction"]),
                    }
                )

    action_table = pd.DataFrame(action_rows)
    valid = action_table.loc[action_table["valid_decision"]].copy()
    summary = (
        action_table.groupby(["scenario", "policy"], as_index=False)
        .agg(
            decisions=("zone_id", "count"),
            valid_decisions=("valid_decision", "sum"),
            invalid_decisions=("valid_decision", lambda values: int((~values).sum())),
            unavailable_selections=("invalid_reason", lambda values: int((values == "charger_unavailable").sum())),
            battery_infeasible_selections=("invalid_reason", lambda values: int((values == "battery_infeasible").sum())),
            wait_exceeded_selections=("invalid_reason", lambda values: int((values == "wait_exceeded").sum())),
            no_feasible_actions=("invalid_reason", lambda values: int((values == "no_feasible_action").sum())),
            mean_masked_feasible_actions=("masked_feasible_actions", "mean"),
        )
    )
    valid_summary = (
        valid.groupby(["scenario", "policy"], as_index=False)
        .agg(
            mean_operational_time_min=("operational_time_min", "mean"),
            mean_waiting_min=("waiting_min", "mean"),
            mean_energy_kwh=("energy_kwh", "mean"),
            min_soc_margin_fraction=("decision_soc_margin_fraction", "min"),
        )
    )
    summary = summary.merge(valid_summary, on=["scenario", "policy"], how="left")
    summary["valid_rate"] = summary["valid_decisions"] / summary["decisions"]
    scenario_order = {row["scenario"]: idx for idx, row in enumerate(scenarios)}
    policy_order = {policy: idx for idx, policy in enumerate(policies)}
    summary["scenario_order"] = summary["scenario"].map(scenario_order)
    summary["policy_order"] = summary["policy"].map(policy_order)
    summary = summary.sort_values(["scenario_order", "policy_order"]).drop(columns=["scenario_order", "policy_order"])
    action_table["scenario_order"] = action_table["scenario"].map(scenario_order)
    action_table["policy_order"] = action_table["policy"].map(policy_order)
    action_table = action_table.sort_values(["scenario_order", "policy_order", "zone_id"]).drop(
        columns=["scenario_order", "policy_order"]
    )
    return summary, action_table


def _stochastic_graph_decision_experiment(
    candidate_table: pd.DataFrame,
    cfg: dict,
    n_states: int = 300,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if candidate_table.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    battery_kwh = float(cfg["routing"]["van_battery_kwh"])
    soc_min = float(cfg["routing"]["soc_min_fraction"])
    rng = np.random.default_rng(int(cfg["project"]["random_seed"]))
    chargers = sorted(candidate_table.loc[candidate_table["status"].eq("ok"), "charger_name"].dropna().unique())
    selected_chargers = _select_nominal_safe_chargers(candidate_table, cfg)
    dominant = pd.Series(selected_chargers).value_counts().idxmax() if selected_chargers else chargers[0]
    ok_candidates = candidate_table.loc[candidate_table["status"].eq("ok")].copy()
    policies = {
        "fastest_unmasked": {
            "mask_battery": False,
            "mask_availability": False,
            "mask_wait": False,
            "score_mode": "fastest",
        },
        "battery_mask_only": {
            "mask_battery": True,
            "mask_availability": False,
            "mask_wait": False,
            "score_mode": "safe_no_wait",
        },
        "availability_mask_only": {
            "mask_battery": False,
            "mask_availability": True,
            "mask_wait": False,
            "score_mode": "safe_no_wait",
        },
        "fastest_feasible": {
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
            "score_mode": "fastest",
        },
        "energy_feasible": {
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
            "score_mode": "energy",
        },
        "nearest_available": {
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
            "score_mode": "distance",
        },
        "safe_no_wait": {
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
            "score_mode": "safe_no_wait",
        },
        "safe_graph_decision": {
            "mask_battery": True,
            "mask_availability": True,
            "mask_wait": True,
            "score_mode": "safe_wait",
        },
    }

    state_rows = []
    action_rows = []
    candidate_state_rows = []
    reachable_zones = sorted(ok_candidates["zone_id"].dropna().unique())
    for state_id in range(n_states):
        initial_soc = float(rng.uniform(0.22, 0.85))
        traffic_multiplier = float(rng.lognormal(mean=0.0, sigma=0.16))
        traffic_multiplier = float(np.clip(traffic_multiplier, 0.75, 1.55))
        outage_probability = 0.08 + (0.12 if initial_soc < 0.35 else 0.0)
        unavailable = [charger for charger in chargers if rng.random() < outage_probability]
        if len(unavailable) == len(chargers):
            unavailable.remove(str(rng.choice(unavailable)))
        if dominant not in unavailable and rng.random() < 0.18:
            unavailable.append(dominant)
        waits = {
            charger: float(rng.gamma(shape=1.6, scale=3.2) + (6.0 if charger == dominant else 0.0))
            for charger in chargers
        }
        for charger in unavailable:
            waits[charger] = np.nan
        state_rows.append(
            {
                "state_id": state_id,
                "initial_soc_fraction": initial_soc,
                "traffic_multiplier": traffic_multiplier,
                "unavailable_chargers": ";".join(unavailable),
                "mean_available_wait_min": float(np.nanmean(list(waits.values()))),
                "outage_count": len(unavailable),
            }
        )

        state_candidates = ok_candidates.copy()
        state_candidates["state_id"] = state_id
        state_candidates["initial_soc_fraction"] = initial_soc
        state_candidates["traffic_multiplier"] = traffic_multiplier
        state_candidates["dynamic_travel_min"] = state_candidates["travel_min"] * traffic_multiplier
        state_candidates["dynamic_energy_kwh"] = state_candidates["energy_kwh"] * (
            1.0 + 0.12 * max(traffic_multiplier - 1.0, 0.0)
        )
        state_candidates["waiting_min"] = state_candidates["charger_name"].map(waits).astype(float)
        state_candidates["charger_available"] = ~state_candidates["charger_name"].isin(unavailable)
        state_candidates["wait_decision_feasible"] = state_candidates["waiting_min"].fillna(np.inf).le(WAIT_LIMIT_MIN)
        state_candidates["decision_soc_margin_fraction"] = (
            initial_soc - state_candidates["dynamic_energy_kwh"] / battery_kwh - soc_min
        )
        state_candidates["battery_decision_feasible"] = state_candidates["decision_soc_margin_fraction"].ge(0.0)
        state_candidates["decision_low_soc_risk"] = np.maximum(
            0.0, 0.20 - state_candidates["decision_soc_margin_fraction"]
        )
        state_candidates["operational_time_min"] = (
            state_candidates["dynamic_travel_min"] + state_candidates["waiting_min"].fillna(0.0)
        )
        state_candidates["score_fastest"] = state_candidates["dynamic_travel_min"]
        state_candidates["score_energy"] = state_candidates["dynamic_energy_kwh"]
        state_candidates["score_distance"] = state_candidates["distance_km"]
        state_candidates["score_safe_no_wait"] = (
            state_candidates["dynamic_travel_min"]
            + 4.0 * state_candidates["dynamic_energy_kwh"]
            + 120.0 * state_candidates["decision_low_soc_risk"]
        )
        state_candidates["score_safe_wait"] = (
            state_candidates["dynamic_travel_min"]
            + state_candidates["waiting_min"].fillna(0.0)
            + 4.0 * state_candidates["dynamic_energy_kwh"]
            + 120.0 * state_candidates["decision_low_soc_risk"]
        )
        candidate_state_rows.extend(
            state_candidates[
                [
                    "state_id",
                    "zone_id",
                    "charger_name",
                    "route_mode",
                    "distance_km",
                    "dynamic_travel_min",
                    "dynamic_energy_kwh",
                    "waiting_min",
                    "initial_soc_fraction",
                    "traffic_multiplier",
                    "charger_available",
                    "wait_decision_feasible",
                    "battery_decision_feasible",
                    "decision_soc_margin_fraction",
                    "decision_low_soc_risk",
                    "score_fastest",
                    "score_energy",
                    "score_distance",
                    "score_safe_no_wait",
                    "score_safe_wait",
                ]
            ].to_dict("records")
        )

        for policy_name, policy in policies.items():
            decision_pool = state_candidates.copy()
            decision_pool["policy_score"] = decision_pool[f"score_{policy['score_mode']}"]
            if policy["mask_battery"]:
                decision_pool = decision_pool.loc[decision_pool["battery_decision_feasible"]].copy()
            if policy["mask_availability"]:
                decision_pool = decision_pool.loc[decision_pool["charger_available"]].copy()
            if policy["mask_wait"]:
                decision_pool = decision_pool.loc[decision_pool["wait_decision_feasible"]].copy()

            selected_by_zone = (
                decision_pool.sort_values(["zone_id", "policy_score"])
                .drop_duplicates("zone_id")
                .set_index("zone_id")
            )
            action_counts = decision_pool.groupby("zone_id").size().to_dict()
            for zone_id in reachable_zones:
                if zone_id not in selected_by_zone.index:
                    action_rows.append(
                        {
                            "state_id": state_id,
                            "policy": policy_name,
                            "zone_id": zone_id,
                            "valid_decision": False,
                            "invalid_reason": "no_feasible_action",
                            "selected_charger": "",
                            "route_mode": "",
                            "masked_feasible_actions": 0,
                            "operational_time_min": np.nan,
                            "waiting_min": np.nan,
                            "wait_limit_min": WAIT_LIMIT_MIN,
                            "energy_kwh": np.nan,
                            "soc_margin_fraction": np.nan,
                        }
                    )
                    continue

                selected = selected_by_zone.loc[zone_id]
                valid = bool(
                    selected["battery_decision_feasible"]
                    and selected["charger_available"]
                    and selected["wait_decision_feasible"]
                )
                invalid_reason = ""
                if not bool(selected["charger_available"]):
                    invalid_reason = "charger_unavailable"
                elif not bool(selected["battery_decision_feasible"]):
                    invalid_reason = "battery_infeasible"
                elif not bool(selected["wait_decision_feasible"]):
                    invalid_reason = "wait_exceeded"
                action_rows.append(
                    {
                        "state_id": state_id,
                        "policy": policy_name,
                        "zone_id": zone_id,
                        "valid_decision": valid,
                        "invalid_reason": invalid_reason,
                        "selected_charger": selected["charger_name"],
                        "route_mode": selected.get("route_mode", ""),
                        "masked_feasible_actions": int(action_counts.get(zone_id, 0)),
                        "operational_time_min": float(selected["operational_time_min"]),
                        "waiting_min": float(selected["waiting_min"]) if pd.notna(selected["waiting_min"]) else np.nan,
                        "wait_limit_min": WAIT_LIMIT_MIN,
                        "energy_kwh": float(selected["dynamic_energy_kwh"]),
                        "soc_margin_fraction": float(selected["decision_soc_margin_fraction"]),
                    }
                )

    action_table = pd.DataFrame(action_rows)
    state_table = pd.DataFrame(state_rows)
    valid_actions = action_table.loc[action_table["valid_decision"]].copy()
    summary = (
        action_table.groupby("policy", as_index=False)
        .agg(
            decisions=("zone_id", "count"),
            valid_decisions=("valid_decision", "sum"),
            invalid_decisions=("valid_decision", lambda values: int((~values).sum())),
            unavailable_selections=("invalid_reason", lambda values: int((values == "charger_unavailable").sum())),
            battery_infeasible_selections=("invalid_reason", lambda values: int((values == "battery_infeasible").sum())),
            wait_exceeded_selections=("invalid_reason", lambda values: int((values == "wait_exceeded").sum())),
            no_feasible_actions=("invalid_reason", lambda values: int((values == "no_feasible_action").sum())),
            mean_masked_feasible_actions=("masked_feasible_actions", "mean"),
        )
    )
    valid_summary = (
        valid_actions.groupby("policy", as_index=False)
        .agg(
            mean_operational_time_min=("operational_time_min", "mean"),
            p95_operational_time_min=("operational_time_min", lambda values: float(np.quantile(values, 0.95))),
            mean_waiting_min=("waiting_min", "mean"),
            mean_energy_kwh=("energy_kwh", "mean"),
            p05_soc_margin_fraction=("soc_margin_fraction", lambda values: float(np.quantile(values, 0.05))),
        )
    )
    summary = summary.merge(valid_summary, on="policy", how="left")
    summary["valid_rate"] = summary["valid_decisions"] / summary["decisions"]
    summary["states"] = n_states
    summary["invalid_decisions_per_state"] = summary["invalid_decisions"] / n_states
    order = {name: idx for idx, name in enumerate(policies)}
    summary["policy_order"] = summary["policy"].map(order)
    summary = summary.sort_values("policy_order").drop(columns="policy_order")
    return summary, state_table.merge(action_table, on="state_id", how="left"), pd.DataFrame(candidate_state_rows)


def _charger_criticality_experiment(candidate_table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    if candidate_table.empty:
        return pd.DataFrame()
    battery_kwh = float(cfg["routing"]["van_battery_kwh"])
    soc_min = float(cfg["routing"]["soc_min_fraction"])
    usable_soc = float(cfg["routing"]["usable_battery_fraction"])
    ok_candidates = candidate_table.loc[candidate_table["status"].eq("ok")].copy()
    chargers = sorted(ok_candidates["charger_name"].dropna().unique())

    def evaluate(unavailable_charger: str) -> dict[str, float | str | int]:
        selected = []
        for _, group in ok_candidates.groupby("zone_id"):
            group = group.copy()
            if unavailable_charger:
                group = group.loc[group["charger_name"].ne(unavailable_charger)].copy()
            group["decision_soc_margin_fraction"] = usable_soc - group["energy_kwh"] / battery_kwh - soc_min
            group = group.loc[group["decision_soc_margin_fraction"].ge(0.0)].copy()
            if group.empty:
                continue
            group["decision_low_soc_risk"] = np.maximum(0.0, 0.20 - group["decision_soc_margin_fraction"])
            group["decision_score"] = group["travel_min"] + 4.0 * group["energy_kwh"] + 120.0 * group["decision_low_soc_risk"]
            selected.append(group.sort_values("decision_score").iloc[0])
        selected_df = pd.DataFrame(selected)
        origins = int(ok_candidates["zone_id"].nunique())
        if selected_df.empty:
            return {
                "removed_charger": unavailable_charger or "None",
                "feasible_origins": 0,
                "origins": origins,
                "feasible_rate": 0.0,
                "mean_travel_min": np.nan,
                "mean_energy_kwh": np.nan,
            }
        return {
            "removed_charger": unavailable_charger or "None",
            "feasible_origins": int(len(selected_df)),
            "origins": origins,
            "feasible_rate": float(len(selected_df) / origins),
            "mean_travel_min": float(selected_df["travel_min"].mean()),
            "mean_energy_kwh": float(selected_df["energy_kwh"].mean()),
        }

    rows = [evaluate("")]
    rows.extend(evaluate(charger) for charger in chargers)
    table = pd.DataFrame(rows)
    base = table.loc[table["removed_charger"].eq("None")].iloc[0]
    table["delta_travel_min"] = table["mean_travel_min"] - float(base["mean_travel_min"])
    table["delta_energy_kwh"] = table["mean_energy_kwh"] - float(base["mean_energy_kwh"])
    table["lost_feasible_origins"] = int(base["feasible_origins"]) - table["feasible_origins"]
    return table.sort_values(["lost_feasible_origins", "delta_travel_min"], ascending=[False, False])


def _route_geometry(route_nodes: list[str], graph: nx.DiGraph) -> LineString | None:
    coords = []
    for node in route_nodes:
        data = graph.nodes[node]
        coords.append((float(data["lon"]), float(data["lat"])))
    if len(coords) < 2:
        return None
    return LineString(coords)


def main() -> int:
    cfg = load_config()
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    with (processed_dir / "bogota_drive_graph.pkl").open("rb") as handle:
        graph: nx.DiGraph = pickle.load(handle)
    origins = pd.read_csv(processed_dir / "bogota_origin_nodes.csv")
    chargers = pd.read_csv(processed_dir / "bogota_charger_nodes.csv")

    loading_dist = _nearest_loading_zone(origins, cfg)
    grid_dist = _nearest_grid_capacity(chargers, cfg)

    rows = []
    for strategy in WEIGHTS:
        rows.extend(_multi_target_routes(graph, origins, chargers, strategy))
    decision_candidate_rows = _decision_candidate_actions(graph, origins, chargers, cfg)
    rows.extend(_nearest_charger_routes_from_candidates(origins, chargers, decision_candidate_rows, cfg))
    rows.extend(_safe_masked_policy_routes_from_candidates(decision_candidate_rows, cfg))

    route_df = pd.DataFrame(rows)
    route_df = route_df.merge(loading_dist, on="zone_id", how="left")
    route_df = route_df.merge(grid_dist[["charger_id", "nearest_grid_capacity_m", "grid_capacity_label"]], on="charger_id", how="left")
    route_nodes = route_df.pop("route_nodes")
    route_table = route_df.copy()
    _anonymize_output_table(route_table).to_csv(tables_dir / "table_seed_route_results.csv", index=False)
    safe_candidate_table = pd.DataFrame(decision_candidate_rows).drop(columns=["route_nodes"], errors="ignore")
    _anonymize_output_table(safe_candidate_table).to_csv(tables_dir / "table_safe_policy_candidate_actions.csv", index=False)

    summary = (
        route_table.loc[route_table["status"].eq("ok")]
        .groupby("strategy", as_index=False)
        .agg(
            routes=("zone_id", "count"),
            feasible_routes=("battery_feasible", "sum"),
            mean_distance_km=("distance_km", "mean"),
            mean_travel_min=("travel_min", "mean"),
            mean_peak_travel_min=("peak_travel_min", "mean"),
            mean_energy_kwh=("energy_kwh", "mean"),
            min_soc_margin_fraction=("soc_margin_fraction", "min"),
            mean_loading_distance_m=("nearest_loading_zone_m", "mean"),
            mean_grid_distance_m=("nearest_grid_capacity_m", "mean"),
        )
    )
    summary["battery_feasible_rate"] = summary["feasible_routes"] / summary["routes"]
    summary.to_csv(tables_dir / "table_seed_route_summary.csv", index=False)

    dependency = (
        route_table.loc[route_table["status"].eq("ok")]
        .groupby(["strategy", "charger_name"], as_index=False)
        .agg(
            routes=("zone_id", "count"),
            mean_travel_min=("travel_min", "mean"),
            mean_energy_kwh=("energy_kwh", "mean"),
        )
        .sort_values(["strategy", "routes"], ascending=[True, False])
    )
    _anonymize_output_table(dependency).to_csv(tables_dir / "table_seed_charger_dependency.csv", index=False)

    robustness = _safe_mask_robustness(safe_candidate_table, cfg)
    _anonymize_output_table(robustness).to_csv(tables_dir / "table_safe_policy_robustness.csv", index=False)
    decision_summary, decision_actions = _graph_decision_layer_experiment(safe_candidate_table, cfg)
    decision_summary.to_csv(tables_dir / "table_graph_decision_layer_summary.csv", index=False)
    _anonymize_output_table(decision_actions).to_csv(tables_dir / "table_graph_decision_layer_actions.csv", index=False)
    stochastic_summary, stochastic_actions, stochastic_candidates = _stochastic_graph_decision_experiment(safe_candidate_table, cfg)
    stochastic_summary.to_csv(tables_dir / "table_graph_decision_monte_carlo_summary.csv", index=False)
    _anonymize_output_table(stochastic_actions).to_csv(tables_dir / "table_graph_decision_monte_carlo_actions.csv", index=False)
    _anonymize_output_table(stochastic_candidates).to_csv(
        tables_dir / "table_graph_decision_monte_carlo_candidates.csv",
        index=False,
    )
    charger_criticality = _charger_criticality_experiment(safe_candidate_table, cfg)
    _anonymize_output_table(charger_criticality).to_csv(tables_dir / "table_charger_criticality.csv", index=False)

    features = []
    for idx, row in route_table.iterrows():
        if row["status"] != "ok":
            continue
        geom = _route_geometry(route_nodes.iloc[idx], graph)
        if geom is None:
            continue
        props = _anonymize_output_table(pd.DataFrame([row.to_dict()])).iloc[0].to_dict()
        features.append({**props, "geometry": geom})
    routes_gdf = gpd.GeoDataFrame(features, geometry="geometry", crs="EPSG:4326")
    routes_gdf.to_file(processed_dir / "bogota_seed_routes.geojson", driver="GeoJSON")

    # Ruta configurable (paths.docs_dir); por defecto docs/, como antes.
    docs_dir = ROOT / cfg["paths"].get("docs_dir", "docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    card_path = docs_dir / "experiment_card.md"
    best = summary.sort_values(["mean_energy_kwh", "mean_travel_min"]).iloc[0]
    card_path.write_text(
        "\n".join(
            [
                "# Experiment Card",
                "",
                "- Experiment name: `bogota_seed_electric_freight_routing`",
                f"- Graph nodes: `{graph.number_of_nodes():,}`",
                f"- Graph directed edges: `{graph.number_of_edges():,}`",
                f"- Origin zones: `{len(origins)}`",
                f"- Public charger sites: `{len(chargers)}`",
                f"- Route strategies: `{', '.join(STRATEGY_WEIGHTS.keys())}`",
                "",
                "## Best Seed Result",
                "",
                f"- Lowest mean energy strategy: `{best['strategy']}`",
                f"- Mean energy: `{best['mean_energy_kwh']:.3f}` kWh",
                f"- Mean travel time: `{best['mean_travel_min']:.2f}` min",
                f"- Battery-feasible rate: `{best['battery_feasible_rate']:.2%}`",
                "",
                "## Core Outputs",
                "",
                "- `outputs/tables/table_seed_route_results.csv`",
                "- `outputs/tables/table_seed_route_summary.csv`",
                "- `data/processed/bogota_seed_routes.geojson`",
            ]
        ),
        encoding="utf-8",
    )

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "route_results": "outputs/tables/table_seed_route_results.csv",
        "route_summary": "outputs/tables/table_seed_route_summary.csv",
        "safe_policy_candidate_actions": "outputs/tables/table_safe_policy_candidate_actions.csv",
        "safe_policy_robustness": "outputs/tables/table_safe_policy_robustness.csv",
        "graph_decision_layer_summary": "outputs/tables/table_graph_decision_layer_summary.csv",
        "graph_decision_layer_actions": "outputs/tables/table_graph_decision_layer_actions.csv",
        "graph_decision_monte_carlo_summary": "outputs/tables/table_graph_decision_monte_carlo_summary.csv",
        "graph_decision_monte_carlo_actions": "outputs/tables/table_graph_decision_monte_carlo_actions.csv",
        "charger_criticality": "outputs/tables/table_charger_criticality.csv",
        "route_geometries": "data/processed/bogota_seed_routes.geojson",
        "experiment_card": "docs/experiment_card.md",
    }
    (logs_dir / "seed_routing_experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
