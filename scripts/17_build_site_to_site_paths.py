"""Matriz de caminos entre sitios de carga por hora (etapa 2, C18; especificación, sección 9).

Para el recurso: el vehículo que llega a un sitio que no lo puede atender sigue desde ese sitio a
otro. Con el mismo criterio del conjunto único de candidatos (14), desde cada nodo de sitio de las
tres redes hacia cada otro nodo de sitio se sacan:
- el camino más corto por distancia;
- el camino de mínima energía con el modelo principal (pesos w_grade con el potencial phi);
- el camino más rápido con los minutos medios Waze de cada hora de [stage2].site_path_hours
  (horas de salida posibles del recurso).
Dijkstra inverso con scipy.sparse.csgraph (funciones de 14). Dos sitios en el mismo nodo (D26) tienen un
camino vacío: distancia, tiempo y energía cero.

Salidas en [paths_r1]:
- site_paths_r1.parquet: un registro por camino único (nodo de salida, nodo de llegada, distancia,
  energía principal, plana y por carga útil, minutos medios por hora).
- site_path_edges_r1.npz: aristas de cada camino (CSR).
- site_actions_r1.parquet: (nodo de salida, nodo de llegada, criterio, camino).
- table_site_to_site_paths_summary.csv: tamaño de la matriz.
Todo parámetro en [candidates], [energy] y [stage2] del TOML.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import importlib.util
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("cand14", ROOT / "scripts" / "14_build_candidate_set.py")
cand14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cand14)


def main() -> int:
    t0 = time.time()
    started = datetime.now(timezone.utc)
    cfg = load_config()
    ecfg = cfg["energy"]
    s2 = cfg["stage2"]
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    hours = [int(h) for h in s2["site_path_hours"]]
    payload = str(ecfg["payload_base"])
    energy_model, energy_dem = cand14.energy_main_from_verdict(cfg, tables)
    if not energy_model.startswith("grade_"):
        raise ValueError("17 espera el modelo principal con pendiente (veredicto de 13b)")
    sfx = "" if energy_dem == "copernicus" else f"_{energy_dem}"

    nodes_path = proc / "bogota_drive_nodes.csv"
    edges_path = proc / "bogota_drive_edges_directed.parquet"
    hourly_path = proc / "traffic_hourly_edge_minutes.parquet"
    sites_path = proc / "charger_sites_r1.csv"
    e_path = proc / f"edge_energy_r1{sfx}.parquet"
    inputs = [Path(__file__), nodes_path, edges_path, hourly_path, sites_path, e_path, tables / "table_dem_validation.csv"]

    nodes = pd.read_csv(nodes_path, usecols=["node"])
    node_index = pd.Series(np.arange(len(nodes)), index=nodes["node"])
    n = len(nodes)
    edges = pd.read_parquet(edges_path, columns=["u", "v", "length_m"])
    u = node_index.reindex(edges["u"]).to_numpy()
    v = node_index.reindex(edges["v"]).to_numpy()
    length = edges["length_m"].to_numpy()
    edge_key = u.astype(np.int64) * n + v.astype(np.int64)
    order = np.argsort(edge_key)
    sorted_keys = edge_key[order]

    def edge_of(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        keys = a.astype(np.int64) * n + b.astype(np.int64)
        if len(keys) == 0:
            return np.zeros(0, dtype=np.int32)
        pos = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
        if (sorted_keys[pos] != keys).any():
            raise RuntimeError("Paso de camino sin arista")
        return order[pos].astype(np.int32)

    payload_names = list(ecfg["payload_scenarios_kg"].keys())
    ecols = [f"e_grade_{p}_kwh" for p in payload_names] + [f"w_grade_{payload}_kwh"]
    e = pd.read_parquet(e_path, columns=["u", "v", *ecols])
    if not (e["u"].to_numpy() == edges["u"].to_numpy()).all() or not (e["v"].to_numpy() == edges["v"].to_numpy()).all():
        e = edges[["u", "v"]].merge(e, on=["u", "v"], how="left", validate="one_to_one")
    w_main = e[f"w_grade_{payload}_kwh"].to_numpy()
    if (w_main < 0).any():
        raise ValueError("Pesos de energía negativos")
    flat_kwh = float(ecfg["flat_contrast_kwh_per_km"]) * length / 1000.0
    minutes = cand14.load_hourly_minutes(hourly_path, edges, hours)

    sites = pd.read_csv(sites_path)
    sites = sites.loc[sites["included"] & sites["network"].isin(cfg["candidates"]["networks"])].reset_index(drop=True)
    site_nodes = np.array(sorted(set(node_index.reindex(sites["node"]).to_numpy())), dtype=np.int64)

    criteria: list[tuple[str, np.ndarray]] = [("dist", length), ("energy_main", w_main)]
    criteria += [(f"time_h{h:02d}", minutes[:, j]) for j, h in enumerate(hours)]
    timings = {}
    store: dict[bytes, int] = {}
    path_edges: list[np.ndarray] = []
    meta: list[tuple[int, int]] = []
    rows = []
    for name, weight in criteria:
        t = time.time()
        pred = cand14.reverse_dijkstra(n, u, v, weight, site_nodes)
        for k, s_node in enumerate(site_nodes):
            plist = cand14.extract_paths(pred[k], site_nodes, int(s_node), edge_of)
            for j, eidx in enumerate(plist):
                f_node = int(site_nodes[j])
                key = int(s_node).to_bytes(8, "little") + f_node.to_bytes(8, "little") + eidx.tobytes()
                pid = store.get(key)
                if pid is None:
                    pid = len(path_edges)
                    store[key] = pid
                    path_edges.append(eidx)
                    meta.append((f_node, int(s_node)))
                rows.append((name, f_node, int(s_node), pid))
        timings[name] = round(time.time() - t, 2)

    indptr = np.zeros(len(path_edges) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(p) for p in path_edges])
    indices = np.concatenate(path_edges).astype(np.int32) if indptr[-1] > 0 else np.zeros(0, dtype=np.int32)
    inc = csr_matrix((np.ones(len(indices)), indices, indptr), shape=(len(path_edges), len(edges)))
    meta_a = np.array(meta)
    node_names = nodes["node"].to_numpy()
    df = pd.DataFrame({
        "path_id": np.arange(len(path_edges), dtype=np.int32),
        "from_node": node_names[meta_a[:, 0]],
        "to_node": node_names[meta_a[:, 1]],
        "n_edges": np.diff(indptr).astype(np.int32),
        "length_km": inc @ length / 1000.0,
        "energy_main_kwh": inc @ e[f"e_grade_{payload}_kwh"].to_numpy(),
        "energy_flat_kwh": inc @ flat_kwh,
    })
    for p in payload_names:
        df[f"energy_{p}_kwh"] = inc @ e[f"e_grade_{p}_kwh"].to_numpy()
    for j, h in enumerate(hours):
        df[f"time_h{h:02d}_min"] = inc @ minutes[:, j]
    acts = pd.DataFrame(rows, columns=["criterion", "from_idx", "to_idx", "path_id"])
    acts["from_node"] = node_names[acts["from_idx"].to_numpy()]
    acts["to_node"] = node_names[acts["to_idx"].to_numpy()]
    acts = acts.drop(columns=["from_idx", "to_idx"])[["from_node", "to_node", "criterion", "path_id"]]
    # Comprobación: cada camino elegido es el de menor costo de su criterio entre los caminos del mismo par.
    cost_col = {"dist": "length_km"} | {f"time_h{h:02d}": f"time_h{h:02d}_min" for h in hours}
    worst = 0.0
    pairs = acts[["from_node", "to_node", "path_id"]].drop_duplicates()
    for crit, col in cost_col.items():
        sub = acts.loc[acts["criterion"].eq(crit)].merge(df[["path_id", col]], on="path_id")
        best = pairs.merge(df[["path_id", col]], on="path_id").groupby(["from_node", "to_node"])[col].min().rename("best")
        sub = sub.merge(best, left_on=["from_node", "to_node"], right_index=True)
        worst = max(worst, float((sub[col] - sub["best"]).max()))
    if worst > 1e-6:
        raise RuntimeError(f"Un camino entre sitios no es el mínimo de su criterio (exceso {worst})")

    out_p = proc / "site_paths_r1.parquet"
    out_e = proc / "site_path_edges_r1.npz"
    out_a = proc / "site_actions_r1.parquet"
    out_t = tables / "table_site_to_site_paths_summary.csv"
    df.to_parquet(out_p, index=False)
    np.savez_compressed(out_e, indptr=indptr, indices=indices, n_edges_graph=np.int64(len(edges)))
    acts.to_parquet(out_a, index=False)
    summary = pd.DataFrame([
        {"item": "site_nodes", "value": len(site_nodes)},
        {"item": "ordered_pairs_with_distinct_nodes", "value": len(site_nodes) * (len(site_nodes) - 1)},
        {"item": "unique_paths", "value": len(path_edges)},
        {"item": "hours", "value": f"{hours[0]} a {hours[-1]}"},
        {"item": "mean_paths_per_pair", "value": float(pairs.groupby(["from_node", "to_node"]).size().mean())},
        {"item": "max_excess_over_best_criterion", "value": worst},
    ])
    summary.to_csv(out_t, index=False)
    write_manifest(
        paths["logs_dir"] / "build_site_to_site_paths_manifest.json",
        script="scripts/17_build_site_to_site_paths.py",
        task="Etapa 2, C18: matriz de caminos entre sitios por hora (especificación, sección 9)",
        started=started,
        inputs=inputs,
        outputs=[out_p, out_e, out_a, out_t],
        extra={"energy_main_model": energy_model, "energy_main_dem": energy_dem, "payload": payload, "hours": hours,
               "unique_paths": len(path_edges), "dijkstra_seconds_by_criterion": timings, "elapsed_s": round(time.time() - t0, 1)},
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
