"""Conjunto único de pares ruta-cargador candidatos (etapa 1, C5; especificación, sección 5).

Para cada sitio de las redes N5, DC2025 y DC2026 (nodos únicos) corre Dijkstra inverso con
scipy.sparse.csgraph sobre el grafo de 02 --r1 y saca, desde cada origen:
- el camino más corto por distancia (una vez por sitio);
- el camino de mínima energía con el modelo principal de energía (una vez por sitio: la energía no
  depende de la hora). Con energía con pendiente se usan los pesos w_grade con el potencial phi
  (pesos no negativos; especificación 4b, punto 4); con energía plana es el camino de distancia;
- el camino más rápido con los minutos medios de cada hora de [candidates].hours (12, Waze);
- para los pasos S3 y S4 de la tabla de antes y después: el camino más rápido con el tiempo de flujo
  libre de 02 (energía plana: su camino de mínima energía es el de distancia).

Quita duplicados por secuencia de aristas (equivale a secuencia de nodos). Para cada origen, hora y
red, el conjunto de candidatos es la unión, por sitio, de los caminos distintos. Ese mismo conjunto lo
usan todas las reglas y todos los regímenes.

Salidas (en [paths_r1].processed_dir y tables_dir):
- candidate_paths_r1.parquet: un registro por camino único (origen, nodo del sitio, aristas,
  distancia, energía principal, energía plana, energía con Copernicus, minutos de flujo libre y
  minutos medios por hora).
- candidate_path_edges_r1.npz: aristas de cada camino en formato CSR (indptr, indices).
- candidate_actions_r1.parquet: acciones (esquema, red, hora, origen, sitio, camino, criterios).
- table_candidate_set_size.csv: tamaño medio del conjunto por red y esquema.
Todo parámetro en [candidates] del TOML.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402


def energy_main_from_verdict(cfg: dict, tables_dir: Path) -> tuple[str, str]:
    """Modelo principal de energía: [candidates].energy_main_model o el veredicto de 13b ("auto")."""
    choice = str(cfg["candidates"]["energy_main_model"])
    if choice != "auto":
        return choice, choice.replace("grade_", "") if choice.startswith("grade_") else ""
    verdict = pd.read_csv(tables_dir / "table_dem_validation.csv")
    row = verdict.loc[verdict["criterion"].eq("VEREDICTO")].iloc[0]
    model = str(row["energy_main_model"])
    return model, (str(row["energy_main_dem"]) if model.startswith("grade_") else "")


def load_hourly_minutes(path: Path, edges: pd.DataFrame, hours: list[int]) -> np.ndarray:
    """Minutos por arista (filas en el orden de `edges`) y hora (columnas en el orden de `hours`).

    12 escribe una fila por arista y hora, en el orden de las aristas de 02 y con las 24 horas
    seguidas. Se comprueba ese orden; si no se cumple, se une por (u, v).
    """
    table = pq.read_table(path, columns=["u", "v", "h", "minutes"])
    all_h = np.asarray(table.column("h").to_numpy(), dtype=np.int64)
    n_h = int(np.unique(all_h).size)
    n_e = len(edges)
    if table.num_rows == n_e * n_h:
        u_first = table.column("u").to_pandas().to_numpy()[::n_h].astype(str)
        v_first = table.column("v").to_pandas().to_numpy()[::n_h].astype(str)
        h_mat = all_h.reshape(n_e, n_h)
        if (u_first == edges["u"].to_numpy()).all() and (v_first == edges["v"].to_numpy()).all() and (h_mat == h_mat[0]).all():
            mat = np.asarray(table.column("minutes").to_numpy()).reshape(n_e, n_h)
            col = {int(h): j for j, h in enumerate(h_mat[0])}
            return mat[:, [col[h] for h in hours]]
    frame = table.to_pandas()
    frame["u"] = frame["u"].astype(str)
    frame["v"] = frame["v"].astype(str)
    wide = frame.pivot_table(index=["u", "v"], columns="h", values="minutes", aggfunc="first")
    wide = wide.reindex(pd.MultiIndex.from_frame(edges[["u", "v"]]))
    if wide[hours].isna().any().any():
        raise ValueError("Faltan minutos por hora para alguna arista")
    return wide[hours].to_numpy()


def reverse_dijkstra(n: int, u: np.ndarray, v: np.ndarray, w: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Predecesores de Dijkstra en el grafo invertido desde cada sitio (siguiente nodo hacia el sitio)."""
    # csgraph trata los ceros explícitos como ausencia de arista: se suma un épsilon despreciable.
    graph = csr_matrix((w + 1e-12, (v, u)), shape=(n, n))
    _, pred = dijkstra(graph, directed=True, indices=sources, return_predecessors=True)
    return pred


def extract_paths(pred_row: np.ndarray, origins: np.ndarray, target: int, edge_of) -> list[np.ndarray]:  # noqa: ANN001
    """Camino de cada origen al sitio siguiendo los predecesores; devuelve índices de arista."""
    cur = origins.copy()
    active = cur != target
    steps: list[np.ndarray] = []
    nodes_seq = [cur.copy()]
    while active.any():
        nxt = np.where(active, pred_row[cur], cur)
        if (nxt[active] < 0).any():
            raise RuntimeError("Origen sin camino al sitio (el grafo debería ser fuertemente conexo)")
        nodes_seq.append(nxt.copy())
        cur = nxt
        active = cur != target
        steps.append(active.copy())
    seq = np.vstack(nodes_seq)  # (pasos + 1, orígenes)
    out = []
    for j in range(len(origins)):
        col = seq[:, j]
        stop = int(np.argmax(col == target)) if (col == target).any() else len(col) - 1
        path_nodes = col[: stop + 1]
        out.append(edge_of(path_nodes[:-1], path_nodes[1:]))
    return out


def main() -> int:
    t0 = time.time()
    started = datetime.now(timezone.utc)
    cfg = load_config()
    ccfg = cfg["candidates"]
    ecfg = cfg["energy"]
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    hours = [int(h) for h in ccfg["hours"]]
    payload = str(ecfg["payload_base"])
    energy_model, energy_dem = energy_main_from_verdict(cfg, tables)

    nodes_path = proc / "bogota_drive_nodes.csv"
    edges_path = proc / "bogota_drive_edges_directed.parquet"
    hourly_path = proc / "traffic_hourly_edge_minutes.parquet"
    origins_path = proc / "bogota_origin_nodes.csv"
    sites_path = proc / "charger_sites_r1.csv"
    e_cop_path = proc / "edge_energy_r1.parquet"
    n_cop_path = proc / "node_elevation_r1.parquet"
    inputs = [Path(__file__), nodes_path, edges_path, hourly_path, origins_path, sites_path, e_cop_path, n_cop_path, tables / "table_dem_validation.csv"]

    nodes = pd.read_csv(nodes_path, usecols=["node"])
    node_index = pd.Series(np.arange(len(nodes)), index=nodes["node"])
    n = len(nodes)
    edges = pd.read_parquet(edges_path, columns=["u", "v", "length_m", "travel_min"])
    if edges.duplicated(["u", "v"]).any():
        raise ValueError("Aristas (u, v) repetidas")
    u = node_index.reindex(edges["u"]).to_numpy()
    v = node_index.reindex(edges["v"]).to_numpy()
    length = edges["length_m"].to_numpy()
    ff_min = edges["travel_min"].to_numpy()
    edge_key = u.astype(np.int64) * n + v.astype(np.int64)
    order = np.argsort(edge_key)
    sorted_keys = edge_key[order]

    def edge_of(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        keys = a.astype(np.int64) * n + b.astype(np.int64)
        pos = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
        if (sorted_keys[pos] != keys).any():
            raise RuntimeError("Paso de camino sin arista")
        return order[pos].astype(np.int32)

    # Energía por arista: modelo principal, plano y Copernicus (contraste).
    flat_kwh = float(ecfg["flat_contrast_kwh_per_km"]) * length / 1000.0

    def load_energy(sfx: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        e = pd.read_parquet(proc / f"edge_energy_r1{sfx}.parquet", columns=["u", "v", f"e_grade_{payload}_kwh", f"w_grade_{payload}_kwh"])
        if not (e["u"].to_numpy() == edges["u"].to_numpy()).all() or not (e["v"].to_numpy() == edges["v"].to_numpy()).all():
            e = edges[["u", "v"]].merge(e, on=["u", "v"], how="left", validate="one_to_one")
        ph = pd.read_parquet(proc / f"node_elevation_r1{sfx}.parquet", columns=["node", f"phi_{payload}_kwh"]).set_index("node")[f"phi_{payload}_kwh"]
        return e[f"e_grade_{payload}_kwh"].to_numpy(), e[f"w_grade_{payload}_kwh"].to_numpy(), ph.reindex(nodes["node"]).to_numpy()

    e_cop, _, _ = load_energy("")
    if energy_model.startswith("grade_"):
        sfx = "" if energy_dem == "copernicus" else f"_{energy_dem}"
        inputs += [proc / f"edge_energy_r1{sfx}.parquet", proc / f"node_elevation_r1{sfx}.parquet"]
        e_main, w_main, _phi = load_energy(sfx)
        if (w_main < 0).any():
            raise ValueError("Pesos de energía negativos")
    else:
        e_main, w_main = flat_kwh, flat_kwh

    # Minutos por arista y hora (12).
    minutes = load_hourly_minutes(hourly_path, edges, hours)

    origins = pd.read_csv(origins_path)
    o_idx = node_index.reindex(origins["node"]).to_numpy()
    sites = pd.read_csv(sites_path)
    sites = sites.loc[sites["included"] & sites["network"].isin(ccfg["networks"])].reset_index(drop=True)
    site_nodes = np.array(sorted(set(node_index.reindex(sites["node"]).to_numpy())), dtype=np.int64)

    # Criterios: (nombre, pesos). La energía plana es proporcional a la distancia: su camino es el de distancia.
    criteria: list[tuple[str, np.ndarray]] = [("dist", length), ("time_ff", ff_min)]
    if energy_model.startswith("grade_"):
        criteria.append(("energy_main", w_main))
    criteria += [(f"time_h{h:02d}", minutes[:, j]) for j, h in enumerate(hours)]

    timings = {}
    path_store: dict[bytes, int] = {}
    path_edges: list[np.ndarray] = []
    path_meta: list[tuple[int, int]] = []  # (origen, nodo del sitio)
    choice_rows = []  # (criterio, origen, nodo del sitio, path_id)
    for name, weight in criteria:
        t = time.time()
        pred = reverse_dijkstra(n, u, v, weight, site_nodes)
        for k, s_node in enumerate(site_nodes):
            plist = extract_paths(pred[k], o_idx, int(s_node), edge_of)
            for j, eidx in enumerate(plist):
                key = int(s_node).to_bytes(8, "little") + int(o_idx[j]).to_bytes(8, "little") + eidx.tobytes()
                pid = path_store.get(key)
                if pid is None:
                    pid = len(path_edges)
                    path_store[key] = pid
                    path_edges.append(eidx)
                    path_meta.append((j, int(s_node)))
                choice_rows.append((name, j, int(s_node), pid))
        timings[name] = round(time.time() - t, 2)
    if not energy_model.startswith("grade_"):
        choice_rows += [("energy_main", j, s, pid) for (c, j, s, pid) in choice_rows if c == "dist"]
    # Energía plana (S3, S4): su camino de mínima energía es el de distancia.
    choice_rows += [("energy_flat", j, s, pid) for (c, j, s, pid) in choice_rows if c == "dist"]

    # Atributos por camino.
    indptr = np.zeros(len(path_edges) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(p) for p in path_edges])
    indices = np.concatenate(path_edges).astype(np.int32)
    incidence = csr_matrix((np.ones(len(indices)), indices, indptr), shape=(len(path_edges), len(edges)))
    meta = np.array(path_meta)
    path_df = pd.DataFrame(
        {
            "path_id": np.arange(len(path_edges), dtype=np.int32),
            "origin_idx": meta[:, 0].astype(np.int16),
            "zone_id": origins["zone_id"].to_numpy()[meta[:, 0]],
            "site_node": nodes["node"].to_numpy()[meta[:, 1]],
            "n_edges": np.diff(indptr).astype(np.int32),
            "length_km": incidence @ length / 1000.0,
            "energy_main_kwh": incidence @ e_main,
            "energy_flat_kwh": incidence @ flat_kwh,
            "energy_grade_copernicus_kwh": incidence @ e_cop,
            "time_ff_min": incidence @ ff_min,
        }
    )
    for j, h in enumerate(hours):
        path_df[f"time_h{h:02d}_min"] = incidence @ minutes[:, j]
    path_df.attrs = {}

    # Comprobación de optimalidad: cada camino elegido tiene el costo mínimo de su criterio entre los caminos del mismo par.
    choices = pd.DataFrame(choice_rows, columns=["criterion", "origin_idx", "site_node_idx", "path_id"])
    choices["site_node"] = nodes["node"].to_numpy()[choices["site_node_idx"].to_numpy()]
    cost_col = {"dist": "length_km", "time_ff": "time_ff_min", "energy_main": "energy_main_kwh", "energy_flat": "energy_flat_kwh"}
    cost_col.update({f"time_h{h:02d}": f"time_h{h:02d}_min" for h in hours})
    check_rows = []
    for crit, col in cost_col.items():
        sub = choices.loc[choices["criterion"].eq(crit)].merge(path_df[["path_id", col]], on="path_id")
        pair_paths = choices[["origin_idx", "site_node", "path_id"]].drop_duplicates().merge(path_df[["path_id", col]], on="path_id")
        best = pair_paths.groupby(["origin_idx", "site_node"])[col].min().rename("best")
        sub = sub.merge(best, left_on=["origin_idx", "site_node"], right_index=True)
        check_rows.append({"criterion": crit, "pairs": int(len(sub)), "max_excess_over_best": float((sub[col] - sub["best"]).max())})
    check = pd.DataFrame(check_rows)
    if (check["max_excess_over_best"] > 1e-6).any():
        raise RuntimeError(f"Un camino elegido no es el mínimo de su criterio:\n{check}")

    # Acciones por esquema, red, hora y origen.
    site_cols = ["network", "site_key", "node"]
    site_tab = sites[site_cols].rename(columns={"node": "site_node"})
    rows = []
    schemes = {"r1": [("dist", None), ("energy_main", None)] + [(f"time_h{h:02d}", h) for h in hours]}
    for net in ccfg["networks"]:
        net_sites = site_tab.loc[site_tab["network"].eq(net)]
        merged = choices.merge(net_sites, on="site_node", how="inner")
        # Esquema de la revisión: distancia, energía principal y tiempo de la hora.
        base = merged.loc[merged["criterion"].isin(["dist", "energy_main"])]
        for h in hours:
            hour_rows = pd.concat([base, merged.loc[merged["criterion"].eq(f"time_h{h:02d}")]])
            grouped = hour_rows.groupby(["origin_idx", "site_key", "path_id"])["criterion"].agg(lambda s: "+".join(sorted(set(s)))).reset_index()
            grouped["scheme"] = "r1"
            grouped["hour"] = h
            grouped["network"] = net
            rows.append(grouped)
        # Esquema de S3 y S4: distancia, energía plana y tiempo de flujo libre (sin hora).
        env_rows = merged.loc[merged["criterion"].isin(["dist", "energy_flat", "time_ff"])]
        grouped = env_rows.groupby(["origin_idx", "site_key", "path_id"])["criterion"].agg(lambda s: "+".join(sorted(set(s)))).reset_index()
        grouped["scheme"] = "envio_s3s4"
        grouped["hour"] = -1
        grouped["network"] = net
        rows.append(grouped)
    actions = pd.concat(rows, ignore_index=True)
    actions = actions[["scheme", "network", "hour", "origin_idx", "site_key", "path_id", "criterion"]]
    actions = actions.sort_values(["scheme", "network", "hour", "origin_idx", "site_key", "path_id"]).reset_index(drop=True)
    actions["origin_idx"] = actions["origin_idx"].astype(np.int16)
    actions["hour"] = actions["hour"].astype(np.int16)
    assert not actions.duplicated(["scheme", "network", "hour", "origin_idx", "site_key", "path_id"]).any()

    size = (
        actions.groupby(["scheme", "network", "hour", "origin_idx"]).agg(candidates=("path_id", "size"), sites=("site_key", "nunique")).reset_index()
    )
    size_tab = (
        size.groupby(["scheme", "network"])
        .agg(
            decisions_origin_hour=("candidates", "size"),
            mean_candidates=("candidates", "mean"),
            min_candidates=("candidates", "min"),
            max_candidates=("candidates", "max"),
            sites=("sites", "max"),
        )
        .reset_index()
    )
    size_tab["mean_candidates_per_site"] = size_tab["mean_candidates"] / size_tab["sites"]
    by_hour = size.groupby(["scheme", "network", "hour"])["candidates"].mean().rename("mean_candidates").reset_index()
    crit_share = actions.assign(n_crit=actions["criterion"].str.count(r"\+") + 1).groupby(["scheme", "network"])["n_crit"].value_counts(normalize=True).rename("share").reset_index()

    out_paths = proc / "candidate_paths_r1.parquet"
    out_edges = proc / "candidate_path_edges_r1.npz"
    out_actions = proc / "candidate_actions_r1.parquet"
    out_size = tables / "table_candidate_set_size.csv"
    out_size_h = tables / "table_candidate_set_size_by_hour.csv"
    out_crit = tables / "table_candidate_criteria_overlap.csv"
    out_check = tables / "table_candidate_optimality_check.csv"
    path_df.to_parquet(out_paths, index=False)
    np.savez_compressed(out_edges, indptr=indptr, indices=indices, n_edges_graph=np.int64(len(edges)))
    actions.to_parquet(out_actions, index=False)
    size_tab.to_csv(out_size, index=False)
    by_hour.to_csv(out_size_h, index=False)
    crit_share.to_csv(out_crit, index=False)
    check.to_csv(out_check, index=False)
    write_manifest(
        paths["logs_dir"] / "build_candidate_set_manifest.json",
        script="scripts/14_build_candidate_set.py",
        task="Etapa 1, C5 (especificación, sección 5)",
        started=started,
        inputs=inputs,
        outputs=[out_paths, out_edges, out_actions, out_size, out_size_h, out_crit, out_check],
        extra={
            "energy_main_model": energy_model,
            "energy_main_dem": energy_dem,
            "payload": payload,
            "site_nodes": int(len(site_nodes)),
            "origins": int(len(o_idx)),
            "unique_paths": int(len(path_edges)),
            "dijkstra_seconds_by_criterion": timings,
            "elapsed_s": round(time.time() - t0, 1),
        },
    )
    print(size_tab.to_string(index=False))
    print(check.to_string(index=False))
    print({"unique_paths": len(path_edges), "elapsed_s": round(time.time() - t0, 1), "energy_main_model": energy_model})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
