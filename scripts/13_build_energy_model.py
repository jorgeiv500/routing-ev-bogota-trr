"""Modelo de energía por arista de la revisión R1 (C17; decisiones D14 y D17).

Especificación de la fase 2, sección 4, con parámetros de equipo/propuestas/literatura.md:

    E_ij = c0 d_ij + m g max(dz_ij, 0) / eta_trac - eta_reg m g max(-dz_ij, 0)     (J -> kWh)

- Altura de cada nodo desde el DEM Copernicus GLO-30 (interpolación bilineal entre centros de
  celda; las teselas son de tipo "Point").
- Suavizado: la altura de cada nodo es el promedio del perfil a lo largo de la red, hasta
  energy.smoothing_window_m / 2 por cada rama que sale del nodo (se sigue la vía a través de
  nodos de grado 2). Una arista corta toma así la pendiente del tramo de vía que la rodea, y la
  diferencia de altura sigue siendo una diferencia entre nodos.
- Tope de pendiente +-energy.grade_clip_abs aplicado a las alturas de los nodos: envolvente
  inferior Lipschitz sobre la red, z'(n) = min_m [z(m) + clip * d(m, n)], con d la distancia por
  la red. Toda arista queda con |pendiente| <= clip y la altura sigue siendo una función del nodo.
  Se reporta cuántas aristas pasaban el tope y cuántos nodos bajan. (Recortar la pendiente arista
  por arista rompe esa propiedad: con la carga vacía dejaba 2.243 pesos de ruteo negativos.)
- Escenarios de carga útil sobre la masa de ensayo del furgón medido; c0 base y plano de contraste.
- Peso de ruteo no negativo (desplazamiento de Johnson con el potencial eta_reg m g z del nodo):
  w_ij = E_ij - (phi_j - phi_i), con phi = eta_reg m g z / 3,6e6. La energía de un camino es
  sum(w) + phi(destino) - phi(origen); Dijkstra sobre w da el camino de mínima energía exacto
  mientras w >= 0 (se verifica y se reporta).

Salidas en [paths_r1]: parquet por arista (u, v) y por nodo, tablas de pendientes y del
recorrido de prueba, y manifiesto. Todo parámetro sale de [energy] y [download.dem].

Etapa 1 (D23): `--dem fabdem` usa las teselas de [download.dem_fabdem] (FABDEM, sin edificios ni
árboles) y escribe las mismas salidas con el sufijo `_fabdem`. Sin argumento, Copernicus GLO-30.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge as rio_merge
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402

J_PER_KWH = 3.6e6


# --------------------------------------------------------------------------------------------
# Alturas
# --------------------------------------------------------------------------------------------

def dem_mosaic(dem_files: list[Path], bbox: list[float], margin_deg: float = 0.01) -> tuple[np.ndarray, rasterio.Affine]:
    south, west, north, east = bbox
    sources = [rasterio.open(path) for path in dem_files]
    try:
        for src in sources:
            if src.tags().get("AREA_OR_POINT") != "Point":
                raise ValueError(f"{src.name}: se esperaba AREA_OR_POINT=Point")
        array, transform = rio_merge(
            sources, bounds=(west - margin_deg, south - margin_deg, east + margin_deg, north + margin_deg)
        )
        nodata = sources[0].nodata
    finally:
        for src in sources:
            src.close()
    band = array[0].astype(np.float64)
    if nodata is not None:
        band[band == nodata] = np.nan
    return band, transform


def bilinear(band: np.ndarray, transform: rasterio.Affine, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Interpolación bilineal entre centros de celda (col + 0,5 y fila + 0,5 en la transformada)."""
    inv = ~transform
    col_f, row_f = inv * (lon, lat)
    c = np.asarray(col_f) - 0.5
    r = np.asarray(row_f) - 0.5
    c0 = np.floor(c).astype(int)
    r0 = np.floor(r).astype(int)
    if (c0 < 0).any() or (r0 < 0).any() or (c0 + 1 >= band.shape[1]).any() or (r0 + 1 >= band.shape[0]).any():
        raise ValueError("Hay nodos fuera del mosaico del DEM")
    dc = c - c0
    dr = r - r0
    z00 = band[r0, c0]
    z01 = band[r0, c0 + 1]
    z10 = band[r0 + 1, c0]
    z11 = band[r0 + 1, c0 + 1]
    z = (1 - dr) * ((1 - dc) * z00 + dc * z01) + dr * ((1 - dc) * z10 + dc * z11)
    if np.isnan(z).any():
        raise ValueError("El DEM no tiene valor en algún nodo")
    return z


def smooth_node_heights(n_nodes: int, seg_a: np.ndarray, seg_b: np.ndarray, seg_len: np.ndarray, z: np.ndarray, half_window: float) -> np.ndarray:
    """Promedio del perfil de altura sobre la red, hasta half_window metros por cada rama.

    El perfil es lineal entre nodos. Desde cada nodo se recorre cada arista incidente y se sigue
    por nodos de grado 2 hasta completar half_window o llegar a una intersección o un extremo.
    """
    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    for a, b, length in zip(seg_a.tolist(), seg_b.tolist(), seg_len.tolist()):
        adjacency[a].append((b, length))
        adjacency[b].append((a, length))
    degree = np.fromiter((len(neigh) for neigh in adjacency), dtype=np.int64, count=n_nodes)
    smoothed = np.empty(n_nodes, dtype=np.float64)
    for node in range(n_nodes):
        total_integral = 0.0
        total_length = 0.0
        z_node = z[node]
        for first, first_len in adjacency[node]:
            prev, cur, nxt, length = node, node, first, first_len
            z_cur = z_node
            remaining = half_window
            while True:
                z_next = z[nxt]
                if length >= remaining:
                    z_end = z_cur + (z_next - z_cur) * remaining / length
                    total_integral += remaining * (z_cur + z_end) / 2.0
                    total_length += remaining
                    break
                total_integral += length * (z_cur + z_next) / 2.0
                total_length += length
                remaining -= length
                if degree[nxt] != 2:
                    break
                n0, l0 = adjacency[nxt][0]
                n1, l1 = adjacency[nxt][1]
                step = (n1, l1) if n0 == cur else (n0, l0)
                if step[0] == node and cur != node:
                    break  # ciclo cerrado de nodos de grado 2
                prev, cur = cur, nxt
                z_cur = z_next
                nxt, length = step
        smoothed[node] = total_integral / total_length if total_length > 0 else z_node
    return smoothed


def lipschitz_lower_envelope(n_nodes: int, seg_a: np.ndarray, seg_b: np.ndarray, seg_len: np.ndarray, z: np.ndarray, max_grade: float) -> np.ndarray:
    """z'(n) = min_m [z(m) + max_grade * d(m, n)] con un solo Dijkstra desde un nodo virtual."""
    z_min = float(z.min())
    eps = 1e-6
    source = n_nodes
    rows = np.concatenate([seg_a, seg_b, np.full(n_nodes, source)])
    cols = np.concatenate([seg_b, seg_a, np.arange(n_nodes)])
    data = np.concatenate([max_grade * seg_len, max_grade * seg_len, z - z_min + eps])
    graph = csr_matrix((data, (rows, cols)), shape=(n_nodes + 1, n_nodes + 1))
    dist = dijkstra(graph, directed=True, indices=source)
    envelope = z_min + dist[:n_nodes] - eps
    return np.minimum(envelope, z)


def node_heights(z_raw: np.ndarray, seg: pd.DataFrame, window_m: float, clip: float) -> tuple[np.ndarray, np.ndarray]:
    """Suavizado sobre la red con la ventana dada y tope de pendiente; devuelve (suavizada, final)."""
    a, b, length = seg["a"].to_numpy(), seg["b"].to_numpy(), seg["length_m"].to_numpy()
    z_smooth = smooth_node_heights(len(z_raw), a, b, length, z_raw, window_m / 2.0)
    return z_smooth, lipschitz_lower_envelope(len(z_raw), a, b, length, z_smooth, clip)


# --------------------------------------------------------------------------------------------
# Energía
# --------------------------------------------------------------------------------------------

def efficiencies(ecfg: dict) -> tuple[float, float]:
    eta_trac = 1.0 / (float(ecfg["motor_factor_traction"]) * float(ecfg["battery_factor_discharge"]))
    eta_reg = float(ecfg["motor_factor_regeneration"]) * float(ecfg["battery_factor_recovery"])
    return eta_trac, eta_reg


def slope_term_kwh(dz: np.ndarray, mass_kg: float, g: float, eta_trac: float, eta_reg: float) -> np.ndarray:
    up = np.maximum(dz, 0.0)
    down = np.maximum(-dz, 0.0)
    return (mass_kg * g * up / eta_trac - eta_reg * mass_kg * g * down) / J_PER_KWH


def _quantiles(values: np.ndarray, weights: np.ndarray | None, probs: list[float]) -> list[float]:
    if weights is None:
        return [float(np.quantile(values, p)) for p in probs]
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w) / w.sum()
    return [float(v[np.searchsorted(cum, p)]) for p in probs]


def grade_distribution(seg: pd.DataFrame, clip: float) -> pd.DataFrame:
    rows = []
    probs = [0.5, 0.75, 0.9, 0.95, 0.99]
    for label, col in [("suavizada_sin_recorte", "abs_grade_smoothed"), ("cruda_sin_suavizar", "abs_grade_raw"), ("usada_con_tope", "abs_grade_used")]:
        values = seg[col].to_numpy()
        lengths = seg["length_m"].to_numpy()
        for weight_label, weights in [("por_arista", None), ("por_longitud", lengths)]:
            q = _quantiles(values, weights, probs)
            share = lambda thr: float((weights[values > thr].sum() / weights.sum()) if weights is not None else (values > thr).mean())  # noqa: E731
            rows.append(
                {
                    "grade": label,
                    "weighting": weight_label,
                    "segments": int(len(values)),
                    "length_km": float(lengths.sum() / 1000.0),
                    **{f"p{int(p * 100)}_abs_grade": val for p, val in zip(probs, q)},
                    "share_above_0.02": share(0.02),
                    "share_above_0.05": share(0.05),
                    "share_above_0.10": share(0.10),
                    f"share_above_{clip:.2f}": share(clip),
                }
            )
    return pd.DataFrame(rows)


def test_paths(
    edges: pd.DataFrame, node_index: dict[str, int], origins: pd.DataFrame, sites: pd.DataFrame, energy_cols: list[str]
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Camino más rápido (travel_min de 02) de cada origen a cada sitio; energía con cada modelo."""
    n = len(node_index)
    u = edges["u_idx"].to_numpy()
    v = edges["v_idx"].to_numpy()
    time = edges["travel_min"].to_numpy()
    reverse = csr_matrix((time, (v, u)), shape=(n, n))
    edge_lookup = pd.Series(np.arange(len(edges)), index=pd.MultiIndex.from_arrays([u, v]))
    site_nodes = sites["node"].map(node_index).to_numpy()
    origin_nodes = origins["node"].map(node_index).to_numpy()
    _, pred = dijkstra(reverse, directed=True, indices=site_nodes, return_predecessors=True)
    length = edges["length_m"].to_numpy()
    energy = {col: edges[col].to_numpy() for col in energy_cols}
    rows = []
    edge_lists: list[np.ndarray] = []
    dz = edges["dz_m"].to_numpy()
    for k, (_, site) in enumerate(sites.iterrows()):
        for _, origin in origins.iterrows():
            o = node_index[origin["node"]]
            path_edges = []
            cur = o
            target = site_nodes[k]
            ok = True
            while cur != target:
                nxt = pred[k, cur]
                if nxt < 0:
                    ok = False
                    break
                path_edges.append(edge_lookup[(cur, nxt)])
                cur = nxt
            if not ok:
                continue
            idx = np.asarray(path_edges, dtype=np.int64)
            row = {
                "site_node": site["node"],
                "site_key": site["site_key"],
                "zone_id": origin["zone_id"],
                "edges": int(len(idx)),
                "length_km": float(length[idx].sum() / 1000.0),
                "travel_min": float(time[idx].sum()),
                "climb_m": float(np.maximum(dz[idx], 0.0).sum()),
                "net_dz_m": float(dz[idx].sum()),
            }
            for col in energy_cols:
                row[col] = float(energy[col][idx].sum())
            rows.append(row)
            edge_lists.append(idx)
    return pd.DataFrame(rows), edge_lists


def min_energy_check(edges: pd.DataFrame, n: int, sites: pd.DataFrame, node_index: dict[str, int], origins: pd.DataFrame, payload: str, phi: np.ndarray) -> pd.DataFrame:
    """Energía del camino de mínima energía (Dijkstra sobre w con potencial) por par origen-sitio."""
    u = edges["u_idx"].to_numpy()
    v = edges["v_idx"].to_numpy()
    w = edges[f"w_grade_{payload}_kwh"].to_numpy()
    # csgraph ignora los ceros explícitos como aristas: se suma un épsilon despreciable.
    reverse = csr_matrix((w + 1e-12, (v, u)), shape=(n, n))
    site_nodes = sites["node"].map(node_index).to_numpy()
    origin_nodes = origins["node"].map(node_index).to_numpy()
    dist = dijkstra(reverse, directed=True, indices=site_nodes)
    rows = []
    for k, (_, site) in enumerate(sites.iterrows()):
        for j, (_, origin) in enumerate(origins.iterrows()):
            o = origin_nodes[j]
            reduced = dist[k, o]
            if not np.isfinite(reduced):
                continue
            rows.append(
                {
                    "site_node": site["node"],
                    "zone_id": origin["zone_id"],
                    f"min_energy_{payload}_kwh": float(reduced + phi[site_nodes[k]] - phi[o]),
                }
            )
    return pd.DataFrame(rows)


DEM_SECTIONS = {"copernicus": ("dem", ""), "fabdem": ("dem_fabdem", "_fabdem")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dem", choices=list(DEM_SECTIONS), default="copernicus")
    args = parser.parse_args(argv)
    started = datetime.now(timezone.utc)
    cfg = load_config()
    ecfg = cfg["energy"]
    paths = r1_paths(cfg)
    for key in ("processed_dir", "tables_dir", "logs_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)
    section, sfx = DEM_SECTIONS[args.dem]
    dem_cfg = cfg["download"][section]
    dem_files = [paths["raw_dir"] / dem_cfg["subdir"] / f"{tile}.tif" for tile in dem_cfg["tiles"]]
    edges_path = paths["processed_dir"] / "bogota_drive_edges_directed.parquet"
    nodes_path = paths["processed_dir"] / "bogota_drive_nodes.csv"
    origins_path = paths["processed_dir"] / "bogota_origin_nodes.csv"
    sites_path = paths["processed_dir"] / "charger_sites_r1.csv"

    nodes = pd.read_csv(nodes_path)
    edges = pd.read_parquet(edges_path, columns=["u", "v", "length_m", "travel_min", "highway", "osm_id"])
    duplicates = int(edges.duplicated(["u", "v"]).sum())
    edges = edges.drop_duplicates(["u", "v"], keep="last").reset_index(drop=True)
    node_index = {node: k for k, node in enumerate(nodes["node"])}
    edges["u_idx"] = edges["u"].map(node_index)
    edges["v_idx"] = edges["v"].map(node_index)
    if edges[["u_idx", "v_idx"]].isna().any().any():
        raise ValueError("Aristas con nodos que no están en la tabla de nodos")
    edges["u_idx"] = edges["u_idx"].astype(np.int64)
    edges["v_idx"] = edges["v_idx"].astype(np.int64)

    # Alturas por nodo.
    # Las vías que cruzan el borde del recuadro dejan nodos fuera de él: el mosaico cubre los nodos.
    extent = [nodes["lat"].min(), nodes["lon"].min(), nodes["lat"].max(), nodes["lon"].max()]
    band, transform = dem_mosaic(dem_files, [float(x) for x in extent])
    z_raw = bilinear(band, transform, nodes["lon"].to_numpy(), nodes["lat"].to_numpy())
    pair = np.sort(edges[["u_idx", "v_idx"]].to_numpy(), axis=1)
    seg = pd.DataFrame({"a": pair[:, 0], "b": pair[:, 1], "length_m": edges["length_m"].to_numpy()})
    seg = seg.drop_duplicates(["a", "b"]).reset_index(drop=True)
    # Suavizado y tope de pendiente sobre las alturas de los nodos.
    clip = float(ecfg["grade_clip_abs"])
    window = float(ecfg["smoothing_window_m"])
    z_smooth, z = node_heights(z_raw, seg, window, clip)
    nodes_lowered = z < z_smooth - 1e-6
    u = edges["u_idx"].to_numpy()
    v = edges["v_idx"].to_numpy()
    length = edges["length_m"].to_numpy()
    dz_smooth = z_smooth[v] - z_smooth[u]
    dz_raw = z_raw[v] - z_raw[u]
    grade_smooth = dz_smooth / length
    clipped = np.abs(grade_smooth) > clip
    dz_used = z[v] - z[u]
    grade_used = dz_used / length
    assert (np.abs(grade_used) <= clip + 1e-6).all(), "Una arista supera el tope de pendiente"
    edges["z_u_raw_m"] = z_raw[u]
    edges["z_v_raw_m"] = z_raw[v]
    edges["z_u_smoothed_m"] = z_smooth[u]
    edges["z_v_smoothed_m"] = z_smooth[v]
    edges["z_u_m"] = z[u]
    edges["z_v_m"] = z[v]
    edges["dz_raw_m"] = dz_raw
    edges["dz_smoothed_m"] = dz_smooth
    edges["dz_m"] = dz_used
    edges["grade"] = grade_used
    edges["grade_smoothed"] = grade_smooth
    edges["smoothed_grade_above_cap"] = clipped

    # Energía.
    eta_trac, eta_reg = efficiencies(ecfg)
    g = float(ecfg["gravity_m_s2"])
    c0 = float(ecfg["c0_base_kwh_per_km"])
    flat = float(ecfg["flat_contrast_kwh_per_km"])
    base_mass = float(ecfg["vehicle_test_mass_kg"])
    payloads = {str(k): float(val) for k, val in ecfg["payload_scenarios_kg"].items()}
    km = length / 1000.0
    edges["length_km"] = km
    edges["e_flat_kwh"] = flat * km
    energy_cols = ["e_flat_kwh"]
    node_out = pd.DataFrame(
        {"node": nodes["node"], "lon": nodes["lon"], "lat": nodes["lat"], "z_raw_m": z_raw, "z_smoothed_m": z_smooth, "z_m": z}
    )
    negative_w = {}
    negative_e = {}
    for name, payload in payloads.items():
        mass = base_mass + payload
        slope = slope_term_kwh(dz_used, mass, g, eta_trac, eta_reg)
        phi = eta_reg * mass * g * z / J_PER_KWH
        edges[f"slope_{name}_kwh"] = slope
        edges[f"e_grade_{name}_kwh"] = c0 * km + slope
        w = edges[f"e_grade_{name}_kwh"].to_numpy() - (phi[v] - phi[u])
        negative_w[name] = int((w < -1e-9).sum())
        # Errores de redondeo del orden de 1e-15 se llevan a cero.
        edges[f"w_grade_{name}_kwh"] = np.where((w < 0) & (w >= -1e-9), 0.0, w)
        node_out[f"phi_{name}_kwh"] = phi
        negative_e[name] = int((edges[f"e_grade_{name}_kwh"] < 0).sum())
        energy_cols.append(f"e_grade_{name}_kwh")
    for name in payloads:
        if negative_w[name]:
            raise AssertionError(f"Pesos de ruteo negativos con carga {name}: {negative_w[name]}")

    edge_out_cols = [
        "u", "v", "length_m", "length_km", "highway", "osm_id", "travel_min",
        "z_u_raw_m", "z_v_raw_m", "z_u_smoothed_m", "z_v_smoothed_m", "z_u_m", "z_v_m", "dz_raw_m", "dz_smoothed_m", "dz_m",
        "grade", "grade_smoothed", "smoothed_grade_above_cap", "e_flat_kwh",
    ] + [f"{prefix}_{name}_kwh" for name in payloads for prefix in ("slope", "e_grade", "w_grade")]
    out_edges = paths["processed_dir"] / f"edge_energy_r1{sfx}.parquet"
    out_nodes = paths["processed_dir"] / f"node_elevation_r1{sfx}.parquet"
    edges[edge_out_cols].to_parquet(out_edges, index=False)
    node_out.to_parquet(out_nodes, index=False)

    # Distribución de pendientes por segmento (sin contar dos veces las vías de doble sentido).
    seg_frame = edges.assign(a=pair[:, 0], b=pair[:, 1]).drop_duplicates(["a", "b"]).copy()
    seg_frame["abs_grade_smoothed"] = seg_frame["grade_smoothed"].abs()
    seg_frame["abs_grade_raw"] = (seg_frame["dz_raw_m"] / seg_frame["length_m"]).abs()
    seg_frame["abs_grade_used"] = seg_frame["grade"].abs()
    dist = grade_distribution(seg_frame, clip)
    out_grade = paths["tables_dir"] / f"table_edge_grade_distribution{sfx}.csv"
    dist.to_csv(out_grade, index=False)

    def by_class(frame: pd.DataFrame, col: str) -> pd.DataFrame:
        grouped = frame.assign(_abs=frame[col].abs(), _len=frame["length_m"])
        rows_c = []
        for highway, d in grouped.groupby("highway"):
            w = d["_len"].to_numpy()
            values = d["_abs"].to_numpy()
            rows_c.append(
                {
                    "highway": highway,
                    "segments": int(len(d)),
                    "length_km": float(w.sum() / 1000.0),
                    "mean_abs_grade_by_length": float(np.average(values, weights=w)),
                    "p50_abs_grade_by_length": _quantiles(values, w, [0.5])[0],
                    "share_length_above_0.05": float(w[values > 0.05].sum() / w.sum()),
                    "share_length_above_0.10": float(w[values > 0.10].sum() / w.sum()),
                }
            )
        return pd.DataFrame(rows_c).sort_values("length_km", ascending=False)

    grade_class = by_class(seg_frame, "grade")
    out_class = paths["tables_dir"] / f"table_edge_grade_by_highway{sfx}.csv"
    grade_class.to_csv(out_class, index=False)
    short = edges["length_m"] < float(ecfg["smoothing_window_m"])
    clip_summary = pd.DataFrame(
        [
            {"item": "directed_edges", "value": int(len(edges))},
            {"item": "duplicate_uv_records_dropped", "value": duplicates},
            {"item": "undirected_segments", "value": int(len(seg_frame))},
            {"item": "nodes", "value": int(len(nodes))},
            {"item": "directed_edges_shorter_than_window", "value": int(short.sum())},
            {"item": "directed_edges_smoothed_grade_above_cap", "value": int(clipped.sum())},
            {"item": "segments_smoothed_grade_above_cap", "value": int((seg_frame["abs_grade_smoothed"] > clip).sum())},
            {"item": "segments_raw_grade_above_clip", "value": int((seg_frame["abs_grade_raw"] > clip).sum())},
            {"item": "node_height_min_m", "value": float(z.min())},
            {"item": "node_height_max_m", "value": float(z.max())},
            {"item": "node_height_median_m", "value": float(np.median(z))},
            {"item": "mean_abs_smoothing_change_m", "value": float(np.mean(np.abs(z_smooth - z_raw)))},
            {"item": "nodes_lowered_by_grade_cap", "value": int(nodes_lowered.sum())},
            {"item": "max_node_lowering_m", "value": float(np.max(z_smooth - z))},
            {"item": "mean_node_lowering_among_lowered_m", "value": float(np.mean((z_smooth - z)[nodes_lowered])) if nodes_lowered.any() else 0.0},
            {"item": "directed_edges_changed_by_grade_cap", "value": int((np.abs(dz_used - dz_smooth) > 1e-6).sum())},
            {"item": "eta_traction", "value": eta_trac},
            {"item": "eta_regeneration", "value": eta_reg},
        ]
        + [{"item": f"edges_negative_energy_{name}", "value": negative_e[name]} for name in payloads]
        + [{"item": f"edges_negative_routing_weight_{name}", "value": negative_w[name]} for name in payloads]
    )
    out_clip = paths["tables_dir"] / f"table_edge_grade_summary{sfx}.csv"
    clip_summary.to_csv(out_clip, index=False)

    # Parámetros del modelo con su fuente y estatus.
    params = pd.DataFrame(
        [
            ("c0 (base)", c0, "kWh/km", "literatura: Cieślik y Antczak 2023 (furgón N1 urbano)"),
            ("c0 (sensibilidad, mínimo)", float(ecfg["c0_sensitivity_kwh_per_km"][0]), "kWh/km", "literatura: Kin, Hopman y Quak 2021"),
            ("c0 (sensibilidad, máximo)", float(ecfg["c0_sensitivity_kwh_per_km"][1]), "kWh/km", "literatura: Kin, Hopman y Quak 2021"),
            ("Plano de contraste", flat, "kWh/km", "supuesto del envío"),
            ("Masa de ensayo", base_mass, "kg", "literatura: Cieślik y Antczak 2023"),
            *[(f"Carga útil '{k}'", val, "kg", "supuesto de escenario" if k not in ("vacia", "llena") else "literatura: Cieślik y Antczak 2023 (0 y carga admisible)") for k, val in payloads.items()],
            ("Escenario base de carga útil", str(ecfg["payload_base"]), "", "supuesto de escenario"),
            ("Eficiencia de tracción (cadena completa)", eta_trac, "", "literatura: Goeke y Schneider 2015 (camión mediano)"),
            ("Eficiencia de regeneración (cadena completa)", eta_reg, "", "literatura: Goeke y Schneider 2015 (camión mediano)"),
            ("g", g, "m/s2", "constante física"),
            ("Ventana de suavizado", float(ecfg["smoothing_window_m"]), "m", "supuesto de implementación (especificación 4.3)"),
            ("Tope de pendiente (sobre alturas de nodo)", clip, "", "supuesto de implementación (especificación 4.3)"),
        ],
        columns=["parameter", "value", "unit", "source_or_status"],
    )
    out_params = paths["tables_dir"] / f"table_energy_model_parameters{sfx}.csv"
    params.to_csv(out_params, index=False)

    # Recorrido de prueba entre orígenes y sitios.
    origins = pd.read_csv(origins_path)
    sites = pd.read_csv(sites_path)
    sites = sites.loc[sites["network"].isin(ecfg["test_path_networks"]) & sites["included"]].copy()
    unique_sites = sites.drop_duplicates("node")
    paths_df, edge_lists = test_paths(edges, node_index, origins, unique_sites, energy_cols)
    # Mínima energía (verifica que el desplazamiento con potencial funciona: debe ser <= la del más rápido).
    base_payload = str(ecfg["payload_base"])
    phi_base = node_out[f"phi_{base_payload}_kwh"].to_numpy()
    min_e = min_energy_check(edges, len(nodes), unique_sites, node_index, origins, base_payload, phi_base)
    paths_df = paths_df.merge(min_e, on=["site_node", "zone_id"], how="left")
    membership = sites.groupby("node")["network"].agg(lambda x: ";".join(sorted(set(x))))
    paths_df["networks"] = paths_df["site_node"].map(membership)
    paths_df["fastest_minus_min_energy_kwh"] = paths_df[f"e_grade_{base_payload}_kwh"] - paths_df[f"min_energy_{base_payload}_kwh"]
    out_paths = paths["tables_dir"] / f"table_energy_test_paths{sfx}.csv"
    paths_df.to_csv(out_paths, index=False)
    rows = []
    groups = [("todas", paths_df)] + [
        (net, paths_df.loc[paths_df["site_node"].isin(sites.loc[sites["network"].eq(net), "node"])])
        for net in ecfg["test_path_networks"]
    ]
    for network, group in groups:
        for col in energy_cols:
            per_km = group[col] / group["length_km"]
            rows.append(
                {
                    "network": network,
                    "model": col.replace("_kwh", ""),
                    "site_nodes": int(group["site_node"].nunique()),
                    "paths": int(len(group)),
                    "total_km": float(group["length_km"].sum()),
                    "kwh_per_km_pooled": float(group[col].sum() / group["length_km"].sum()),
                    "kwh_per_km_mean": float(per_km.mean()),
                    "kwh_per_km_p05": float(per_km.quantile(0.05)),
                    "kwh_per_km_p50": float(per_km.quantile(0.50)),
                    "kwh_per_km_p95": float(per_km.quantile(0.95)),
                    "pct_diff_vs_flat_pooled": float(100.0 * (group[col].sum() / group["e_flat_kwh"].sum() - 1.0)),
                    "pct_diff_vs_flat_mean": float(100.0 * (group[col] / group["e_flat_kwh"] - 1.0).mean()),
                    "share_paths_above_flat": float((group[col] > group["e_flat_kwh"]).mean()),
                }
            )
    test_summary = pd.DataFrame(rows)
    check = {
        "pairs": int(len(paths_df)),
        "min_energy_le_fastest_all": bool((paths_df["fastest_minus_min_energy_kwh"] >= -1e-9).all()),
        "mean_fastest_minus_min_energy_kwh": float(paths_df["fastest_minus_min_energy_kwh"].mean()),
    }
    out_test = paths["tables_dir"] / f"table_energy_test_paths_summary{sfx}.csv"
    test_summary.to_csv(out_test, index=False)

    # Sensibilidad a la ventana de suavizado (el DEM es de superficie: puentes, árboles y edificios).
    base_mass_payload = base_mass + payloads[base_payload]
    trunk_mask = seg_frame["highway"].isin(["trunk", "primary"]).to_numpy()
    flat_paths = paths_df["e_flat_kwh"].to_numpy()
    km_paths = paths_df["length_km"].to_numpy()
    seg_u = seg_frame["u"].map(node_index).to_numpy()
    seg_v = seg_frame["v"].map(node_index).to_numpy()
    seg_len = seg_frame["length_m"].to_numpy()
    sens_rows = []
    windows = [window] + [float(x) for x in ecfg["smoothing_window_sensitivity_m"]]
    for w_m in windows:
        z_s_w, z_w = (z_smooth, z) if w_m == window else node_heights(z_raw, seg, w_m, clip)
        dz_w = z_w[v] - z_w[u]
        e_w = c0 * km + slope_term_kwh(dz_w, base_mass_payload, g, eta_trac, eta_reg)
        path_e = np.array([e_w[idx].sum() for idx in edge_lists])
        path_climb = np.array([np.maximum(dz_w[idx], 0.0).sum() for idx in edge_lists])
        seg_grade = np.abs(z_w[seg_v] - z_w[seg_u]) / seg_len
        sens_rows.append(
            {
                "smoothing_window_m": w_m,
                "payload": base_payload,
                "kwh_per_km_pooled": float(path_e.sum() / km_paths.sum()),
                "pct_diff_vs_flat_pooled": float(100.0 * (path_e.sum() / flat_paths.sum() - 1.0)),
                "climb_m_per_km_pooled": float(path_climb.sum() / km_paths.sum()),
                "share_length_abs_grade_above_0.05_all": float(seg_len[seg_grade > 0.05].sum() / seg_len.sum()),
                "mean_abs_grade_trunk_primary_by_length": float(np.average(seg_grade[trunk_mask], weights=seg_len[trunk_mask])),
                "nodes_lowered_by_grade_cap": int((z_w < z_s_w - 1e-6).sum()),
            }
        )
    window_sens = pd.DataFrame(sens_rows)
    out_window = paths["tables_dir"] / f"table_energy_smoothing_window_sensitivity{sfx}.csv"
    window_sens.to_csv(out_window, index=False)

    write_manifest(
        paths["logs_dir"] / f"build_energy_model{sfx}_manifest.json",
        script="scripts/13_build_energy_model.py",
        task="C17",
        started=started,
        inputs=[Path(__file__), ROOT / "src/routing_ev/r1_io.py", edges_path, nodes_path, origins_path, sites_path, *dem_files],
        outputs=[out_edges, out_nodes, out_grade, out_class, out_clip, out_params, out_paths, out_test, out_window],
        extra={
            "eta_traction": eta_trac,
            "eta_regeneration": eta_reg,
            "payload_masses_kg": {k: base_mass + val for k, val in payloads.items()},
            "negative_energy_edges": negative_e,
            "negative_routing_weight_edges": negative_w,
            "min_energy_check": check,
            "edge_columns": edge_out_cols,
            "path_energy_note": "E(camino) = sum(w_grade_<carga>) + phi_<carga>(destino) - phi_<carga>(origen)",
            "dem": args.dem,
            "dem_dataset": dem_cfg.get("dataset"),
        },
    )
    print(clip_summary.to_string(index=False))
    print(dist.to_string(index=False))
    print(grade_class.head(8).to_string(index=False))
    print(test_summary.to_string(index=False))
    print(window_sens.to_string(index=False))
    print(check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
