"""Caminos fijos frente a caminos recalculados con el tráfico del día (especificación 3, punto 4).

En el Monte Carlo (15) los caminos candidatos son los más cortos con los tiempos medios de la hora y
en cada estado solo se recalcula su tiempo con las razones del día. Aquí, en los primeros
[experiment].path_reoptimization_states estados de S5 (mismos días y mismo estado de los sitios),
se recalcula para cada sitio el camino más rápido con los tiempos del día (Dijkstra inverso con
scipy.sparse.csgraph), se añade al conjunto de candidatos y se vuelve a decidir. Se reporta:
- cuán lejos está el camino fijo más rápido de cada par origen-sitio del óptimo del día;
- cuántas decisiones cambiarían de sitio o de tiempo hasta empezar a cargar con cada regla, en el
  nivel base de q y rho, para todos los SoC.
La energía y la distancia de los caminos nuevos se suman sobre el árbol de predecesores por saltos de
puntero. Todo parámetro sale del TOML.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.experiment_engine import RULES, CandidateGroup, MODE_ORDER, evaluate_block  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp15 = _load("exp15", "15_run_feasibility_ranking_experiment.py")
cand14 = _load("cand14", "14_build_candidate_set.py")


def tree_sums(pred: np.ndarray, weight_to_pred: np.ndarray, root: int) -> np.ndarray:
    """Suma de pesos desde cada nodo hasta la raíz por el árbol de predecesores (saltos de puntero)."""
    nxt = np.where(pred < 0, np.arange(len(pred)), pred)
    val = np.where(pred < 0, 0.0, weight_to_pred)
    nxt[root] = root
    val[root] = 0.0
    for _ in range(64):
        if (nxt == nxt[nxt]).all() and (val[nxt] == 0).all():
            break
        val = val + val[nxt]
        nxt = nxt[nxt]
    return val


def main(argv: list[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-states", type=int, default=None, help="Solo para pruebas; la corrida registrada usa el TOML.")
    parser.add_argument("--tag", default="", help="Sufijo de las salidas (pruebas).")
    args = parser.parse_args(argv)
    t0 = time.time()
    started = datetime.now(timezone.utc)
    cfg = load_config()
    x = cfg["experiment"]
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    n_check = int(args.n_states or x["path_reoptimization_states"])
    sfx = f"_{args.tag}" if args.tag else ""
    hours = [int(h) for h in x["mc_hours"]]
    prm = exp15.params_from(cfg)
    com = exp15.load_common(cfg)
    origins, sites, paths_df = com["origins"], com["sites"], com["paths_df"]
    n_o = len(origins)
    soc_levels = np.array([float(b) for b in x["soc_levels"]])

    nodes = pd.read_csv(proc / "bogota_drive_nodes.csv", usecols=["node"])
    node_index = pd.Series(np.arange(len(nodes)), index=nodes["node"])
    n = len(nodes)
    edges = pd.read_parquet(proc / "bogota_drive_edges_directed.parquet", columns=["u", "v", "length_m"])
    u = node_index.reindex(edges["u"]).to_numpy()
    v = node_index.reindex(edges["v"]).to_numpy()
    length_km = edges["length_m"].to_numpy() / 1000.0
    energy_model = json.loads((paths["logs_dir"] / "build_candidate_set_manifest.json").read_text(encoding="utf-8"))["energy_main_model"]
    if energy_model.startswith("grade_"):
        dem = energy_model.replace("grade_", "")
        esfx = "" if dem == "copernicus" else f"_{dem}"
        e_main = pd.read_parquet(proc / f"edge_energy_r1{esfx}.parquet", columns=[f"e_grade_{cfg['energy']['payload_base']}_kwh"]).iloc[:, 0].to_numpy()
    else:
        e_main = float(cfg["energy"]["flat_contrast_kwh_per_km"]) * length_km
    minutes = cand14.load_hourly_minutes(proc / "traffic_hourly_edge_minutes.parquet", edges, hours)
    days, edge_corridor, per_hour, _ = exp15.bitcarrier_inputs(cfg, proc, edges, hours)
    weekdays = np.array([d.weekday() for d in days])
    states = pd.read_csv(proc / "experiment_S5_states.csv")
    site_st = pd.read_parquet(proc / "experiment_S5_site_states.parquet", filters=[("level", "==", 0), ("state", "<", n_check)])
    o_idx = node_index.reindex(origins["node"]).to_numpy()
    hours_tab = pd.read_csv(proc / "charger_site_hours_r1.csv")
    acts = com["actions"].loc[com["actions"]["scheme"].eq("r1") & com["actions"]["hour"].isin(hours)]
    groups = exp15.build_groups(acts, paths_df, sites, n_o, "energy_main_kwh", "p_s_kw")
    networks = list(x["networks"])
    net_sites = {net: sites.loc[sites["network"].eq(net)].reset_index(drop=True) for net in networks}
    site_nodes = np.array(sorted(set(node_index.reindex(sites["node"]).to_numpy())), dtype=np.int64)
    k_of_node = {int(s): k for k, s in enumerate(site_nodes)}

    # Uso del tiempo fijo de 15 para el mismo día (comprobación de coherencia).
    tday = {}
    for j, h in enumerate(hours):
        inv_r, inv_rmed = per_hour[h]
        tday[h] = exp15.path_day_minutes(com["incidence"], minutes[:, j], edge_corridor, inv_r, inv_rmed)

    key = u.astype(np.int64) * n + v.astype(np.int64)
    order = np.argsort(key)
    skey = key[order]
    rows_gap, rows_dec = [], []
    for s in range(n_check):
        d = int(states.loc[s, "day_index"])
        wd = int(weekdays[d])
        for j, h in enumerate(hours):
            inv_r, inv_rmed = per_hour[h]
            inv_e = np.where(edge_corridor >= 0, inv_r[np.maximum(edge_corridor, 0), d], inv_rmed[d])
            w = minutes[:, j] * inv_e
            graph = csr_matrix((w + 1e-12, (v, u)), shape=(n, n))
            dist, pred = dijkstra(graph, directed=True, indices=site_nodes, return_predecessors=True)
            # Peso de cada nodo hacia su predecesor (la arista nodo -> pred existe en el grafo original).
            star = {}
            for k, s_node in enumerate(site_nodes):
                p = pred[k]
                has = p >= 0
                ek = np.full(n, -1, dtype=np.int64)
                q = np.arange(n)[has].astype(np.int64) * n + p[has].astype(np.int64)
                pos = np.minimum(np.searchsorted(skey, q), len(skey) - 1)
                ek[np.flatnonzero(has)] = order[pos]
                e_to = np.where(ek >= 0, e_main[np.maximum(ek, 0)], 0.0)
                d_to = np.where(ek >= 0, length_km[np.maximum(ek, 0)], 0.0)
                star[int(s_node)] = (dist[k, o_idx], tree_sums(p, e_to, int(s_node))[o_idx], tree_sums(p, d_to, int(s_node))[o_idx])
            for net in networks:
                ns = net_sites[net]
                grp = groups[(net, h)]
                safe = np.where(grp.valid, grp.path, 0)
                T_fix = np.where(grp.valid, tday[h][safe, d], np.inf)
                J = len(ns)
                s_nodes = node_index.reindex(ns["node"]).to_numpy()
                T_new = np.column_stack([star[int(x_)][0] for x_ in s_nodes])
                E_new = np.column_stack([star[int(x_)][1] for x_ in s_nodes])
                D_new = np.column_stack([star[int(x_)][2] for x_ in s_nodes])
                # Brecha del camino fijo más rápido de cada par origen-sitio frente al óptimo del día.
                for jj in range(J):
                    best_fixed = np.where(grp.site == jj, T_fix, np.inf).min(axis=1)
                    gap = best_fixed - T_new[:, jj]
                    rows_gap.append({"state": s, "hour": h, "network": net, "site_key": ns.loc[jj, "site_key"],
                                     "pairs": n_o, "gap_mean_min": float(gap.mean()), "gap_max_min": float(gap.max()),
                                     "pairs_gap_le_0_01": int((gap <= 0.01).sum()), "gap_min": float(gap.min())})
                P_new = ns["p_s_kw"].to_numpy()[None, :]
                aug = CandidateGroup(
                    network=net, hour=h,
                    path=np.concatenate([grp.path, np.full((n_o, J), -2)], axis=1),
                    site=np.concatenate([grp.site, np.tile(np.arange(J), (n_o, 1))], axis=1),
                    valid=np.concatenate([grp.valid, np.ones((n_o, J), dtype=bool)], axis=1),
                    E=np.concatenate([grp.E, E_new], axis=1), D=np.concatenate([grp.D, D_new], axis=1),
                    P=np.concatenate([grp.P, np.repeat(P_new, n_o, axis=0)], axis=1),
                    repl=np.concatenate([grp.repl, 60.0 * E_new / P_new], axis=1),
                    mode=np.concatenate([grp.mode, np.full((n_o, J), len(MODE_ORDER))], axis=1),
                    site_keys=grp.site_keys,
                )
                st = site_st.loc[(site_st["state"] == s) & (site_st["network"] == net)].set_index("site_key").reindex(ns["site_key"])
                up = st["up"].to_numpy(dtype=bool)[None, None, :]
                wait = st["wait_min"].to_numpy(dtype=float)[None, None, :]
                sat = st["saturated"].to_numpy(dtype=bool)[None, None, :]
                soc = soc_levels[None, :]
                fr, to = exp15.open_hours(hours_tab, list(ns["site_key"]), str(x["hours_scenario"]))
                res = {}
                for label, g, T in [("fixed", grp, T_fix), ("reopt", aug, np.concatenate([T_fix, T_new], axis=1))]:
                    t_arr = h + float(x["decision_minute_offset"]) / 60.0 + T / 60.0
                    with np.errstate(invalid="ignore"):
                        open_ = (t_arr >= fr[g.site, wd]) & (t_arr < to[g.site, wd])
                    res[label] = evaluate_block(g, T[None], open_[None], up, wait, sat, soc, prm)
                ef, er = res["fixed"]["empty"][0, 0], res["reopt"]["empty"][0, 0]  # (B, O)
                both = ~ef & ~er
                row = {"state": s, "hour": h, "network": net, "decisions": int(ef.size), "empty_fixed": int(ef.sum()), "empty_reopt": int(er.sum())}
                for rule in RULES:
                    tw_f = res["fixed"][f"{rule}_T"][0, 0] + res["fixed"][f"{rule}_W"][0, 0]
                    tw_r = res["reopt"][f"{rule}_T"][0, 0] + res["reopt"][f"{rule}_W"][0, 0]
                    site_change = res["fixed"][f"{rule}_site"][0, 0] != res["reopt"][f"{rule}_site"][0, 0]
                    with np.errstate(invalid="ignore"):
                        diff = np.where(both, tw_f - tw_r, 0.0)
                    row[f"{rule}_site_changes"] = int((site_change & both).sum())
                    row[f"{rule}_tw_changes"] = int((np.abs(diff) > 1e-6).sum())
                    row[f"{rule}_tw_gain_sum"] = float(diff.sum())
                    row[f"{rule}_tw_gain_max"] = float(diff.max()) if both.any() else 0.0
                    row[f"{rule}_decisions_both_nonempty"] = int(both.sum())
                rows_dec.append(row)
        print(f"estado {s}: {round(time.time() - t0, 1)} s", flush=True)

    gap = pd.DataFrame(rows_gap)
    dec = pd.DataFrame(rows_dec)
    out_gap = tables / f"table_path_reoptimization_gap{sfx}.csv"
    out_dec_raw = tables / f"table_path_reoptimization_decisions_by_state{sfx}.csv"
    gap.to_csv(out_gap, index=False)
    dec.to_csv(out_dec_raw, index=False)
    srows = []
    for net, g in dec.groupby("network", sort=False):
        gg = gap.loc[gap["network"].eq(net)]
        base = {"network": net, "states": n_check, "decisions": int(g["decisions"].sum()),
                "empty_fixed": int(g["empty_fixed"].sum()), "empty_reopt": int(g["empty_reopt"].sum()),
                "pairs_fixed_within_0_01_min_of_day_optimum_share": float(gg["pairs_gap_le_0_01"].sum() / gg["pairs"].sum()),
                "pair_gap_mean_min": float((gg["gap_mean_min"] * gg["pairs"]).sum() / gg["pairs"].sum()),
                "pair_gap_max_min": float(gg["gap_max_min"].max())}
        for rule in RULES:
            nb = g[f"{rule}_decisions_both_nonempty"].sum()
            srows.append({**base, "rule": rule, "decisions_both_nonempty": int(nb),
                          "share_site_changes": float(g[f"{rule}_site_changes"].sum() / nb),
                          "share_tw_changes": float(g[f"{rule}_tw_changes"].sum() / nb),
                          "mean_tw_gain_min": float(g[f"{rule}_tw_gain_sum"].sum() / nb),
                          "max_tw_gain_min": float(g[f"{rule}_tw_gain_max"].max())})
    summary = pd.DataFrame(srows)
    out_sum = tables / f"table_path_reoptimization_summary{sfx}.csv"
    summary.to_csv(out_sum, index=False)
    write_manifest(
        paths["logs_dir"] / f"check_path_reoptimization{sfx}_manifest.json",
        script="scripts/15b_check_path_reoptimization.py",
        task="Etapa 1: especificación 3, punto 4",
        started=started,
        inputs=[Path(__file__), ROOT / "src/routing_ev/experiment_engine.py", proc / "experiment_S5_states.csv",
                proc / "experiment_S5_site_states.parquet", *com["inputs"], proc / "traffic_hourly_edge_minutes.parquet"],
        outputs=[out_gap, out_dec_raw, out_sum],
        seed=int(x["seed"]),
        extra={"states_checked": n_check, "seconds": round(time.time() - t0, 1)},
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
