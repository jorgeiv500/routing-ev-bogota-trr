"""Experimentos de la etapa 2 (C13, C18, C9, C11 y D22; especificación de la fase 2, secciones 9 a 12).

Tareas (`--tarea`):
- descomposicion: S4 a S5 en N5, diseño factorial 2^4 de los ingredientes de [stage2.decomposition]
  (horarios, esperas M/M/c, tráfico medido, energía con FABDEM) sobre los 1.000 estados de S5.
- principal: corrida principal con un modelo de demanda (`--demanda fixed|adaptive`): RQ1 y RQ2 con el
  núcleo de la etapa 1 (con demanda fija solo el nivel base, para comprobar que reproduce S5 y para
  costo, mapa por UTAM y criticidad), y RQ3 con los regímenes de información y el recurso en los cinco
  niveles de q y rho.
- m21: régimen availability_functional (hallazgo M2-1) con los regímenes de RQ3, nivel base, min(T+W) ([stage2.m21]).
- sensibilidad: una variante de [[stage2.sensitivity]] (`--variante nombre`) en el nivel base: RQ1, RQ2
  y RQ3 (min(T+W) con los tres regímenes), con los mismos estados de S5.

Números aleatorios comunes: los estados son los de S5 (misma semilla, mismo orden de sorteo: día,
uniformes por conector y uniformes de cola por sitio físico). Todas las variantes, regímenes, reglas,
niveles y SoC usan los mismos sorteos. Todo parámetro sale del TOML.
"""

from __future__ import annotations

from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import argparse
import copy
import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.experiment_engine import (  # noqa: E402
    CAUSES, RULE_SUMS, RULES, SOFT_SUMS, Accumulator, build_groups, evaluate_block, path_day_minutes, site_states,
)
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402
from routing_ev.stage2 import (  # noqa: E402
    PAIR_SUMS, RQ3_SUMS, OUTCOMES, RecourseTables, RegimeDef, criticality_sums, known_site_info, pair_sums,
    per_site_best, regime_sums, simulate_regime,
)


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exp15 = _load("exp15", "15_run_feasibility_ranking_experiment.py")
cand14 = _load("cand14", "14_build_candidate_set.py")


# --------------------------------------------------------------------------------------------
# Variantes
# --------------------------------------------------------------------------------------------

def variant_config(cfg: dict, var: dict | None) -> dict:
    """Copia del TOML con los reemplazos de [experiment] de la variante."""
    out = copy.deepcopy(cfg)
    if var and "experiment" in var:
        for k, v in var["experiment"].items():
            if k not in out["experiment"]:
                raise KeyError(f"La variante cambia una clave que no existe en [experiment]: {k}")
            out["experiment"][k] = v
    return out


def find_variant(cfg: dict, name: str) -> dict:
    for v in cfg["stage2"]["sensitivity"]:
        if v["name"] == name:
            return v
    raise KeyError(f"Variante desconocida: {name}")


def energy_column(var: dict | None, cfg: dict, paths_df: pd.DataFrame, incidence: csr_matrix, proc: Path, tables: Path,
                  site_paths: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str]:
    """Energía por camino (candidatos de origen y caminos entre sitios) según la variante. El conjunto de caminos no cambia."""
    ecfg = cfg["energy"]
    spec = (var or {}).get("energy", {"mode": "main"})
    mode = spec["mode"]
    if mode == "main":
        return paths_df["energy_main_kwh"].to_numpy(), site_paths["energy_main_kwh"].to_numpy(), "energía principal (FABDEM, carga media)"
    if mode == "flat":
        return paths_df["energy_flat_kwh"].to_numpy(), site_paths["energy_flat_kwh"].to_numpy(), "plana 0,24 kWh/km"
    if mode == "c0":
        dc = float(spec["value"]) - float(ecfg["c0_base_kwh_per_km"])
        return (paths_df["energy_main_kwh"].to_numpy() + dc * paths_df["length_km"].to_numpy(),
                site_paths["energy_main_kwh"].to_numpy() + dc * site_paths["length_km"].to_numpy(), f"c0 = {spec['value']} kWh/km")
    if mode == "payload":
        name = str(spec["value"])
        model, dem = cand14.energy_main_from_verdict(cfg, tables)
        sfx = "" if dem == "copernicus" else f"_{dem}"
        edges = pd.read_parquet(proc / "bogota_drive_edges_directed.parquet", columns=["u", "v"])
        e = pd.read_parquet(proc / f"edge_energy_r1{sfx}.parquet", columns=["u", "v", f"e_grade_{name}_kwh"])
        if not (e["u"].to_numpy() == edges["u"].to_numpy()).all() or not (e["v"].to_numpy() == edges["v"].to_numpy()).all():
            e = edges[["u", "v"]].merge(e, on=["u", "v"], how="left", validate="one_to_one")
        return incidence @ e[f"e_grade_{name}_kwh"].to_numpy(), site_paths[f"energy_{name}_kwh"].to_numpy(), f"carga útil {name}"
    raise ValueError(f"Modo de energía desconocido: {mode}")


# --------------------------------------------------------------------------------------------
# Insumos comunes
# --------------------------------------------------------------------------------------------

def hour_ratios(cfg: dict, proc: Path, edges: pd.DataFrame, days: list, hours: list[int], missing: float) -> tuple[np.ndarray, dict, dict]:
    """Como exp15.bitcarrier_inputs, para horas cualesquiera y la lista de días de S5 (no cambia el sorteo).

    Un día sin mediana a una hora toma la razón `missing` (tiempo medio Waze). Devuelve el corredor por arista,
    {hora: (1/r, 1/mediana)} y los días sin dato por hora."""
    x = cfg["experiment"]
    lo, hi = (float(v) for v in x["bitcarrier_clip_percentiles"])
    ratios = pd.read_parquet(proc / "traffic_bitcarrier_day_ratios.parquet", columns=["fecha", "h", "tid", "r"])
    dayh = pd.read_parquet(proc / "traffic_bitcarrier_day_hour_median_ratio.parquet")
    assoc = pd.read_parquet(proc / "traffic_bitcarrier_corridor_edges.parquet", columns=["u", "v", "tid"])
    dayh = dayh.assign(_d=pd.to_datetime(dayh["fecha"]).dt.date)
    day_pos = {d: i for i, d in enumerate(days)}
    tids = sorted(assoc["tid"].unique())
    tid_pos = {t: i for i, t in enumerate(tids)}
    corr = edges[["u", "v"]].merge(assoc, on=["u", "v"], how="left", validate="one_to_one")
    edge_corridor = corr["tid"].map(tid_pos).fillna(-1).astype(np.int64).to_numpy()
    ratios = ratios.assign(_d=pd.to_datetime(ratios["fecha"]).dt.date)
    out, miss = {}, {}
    for h in hours:
        rh = ratios.loc[ratios["h"].eq(h)]
        p_lo, p_hi = np.percentile(rh["r"], [lo, hi])
        med = dayh.loc[dayh["h"].eq(h) & dayh["_d"].isin(day_pos)]
        rmed = np.full(len(days), np.nan)
        rmed[med["_d"].map(day_pos).to_numpy()] = med["r_median"].to_numpy()
        miss[h] = int(np.isnan(rmed).sum())
        rmed = np.where(np.isnan(rmed), missing, rmed)
        inv_r = np.tile(1.0 / rmed, (len(tids), 1))
        sub = rh.loc[rh["tid"].isin(tid_pos) & rh["_d"].isin(day_pos)]
        inv_r[sub["tid"].map(tid_pos).to_numpy(), sub["_d"].map(day_pos).to_numpy()] = 1.0 / np.clip(sub["r"].to_numpy(), p_lo, p_hi)
        out[h] = (inv_r, 1.0 / rmed)
    return edge_corridor, out, miss


def draw_states(cfg: dict, sites: pd.DataFrame, days: list, n_states: int) -> dict:
    """Mismos sorteos de S5 (exp15.run_s5): día, uniformes por conector y de cola por sitio físico."""
    x = cfg["experiment"]
    rng = np.random.default_rng(int(x["seed"]))
    phys_list = sorted(sites["phys_id"].unique())
    max_c = int(sites["c_s"].max())
    # Se sortean siempre los [experiment].n_states estados de S5 y se toman los primeros n_states (las pruebas cortas
    # ven los mismos estados que la corrida completa).
    n_all = max(int(x["n_states"]), n_states)
    day_idx = rng.integers(0, len(days), size=n_all)
    u_conn = rng.random((n_all, len(phys_list), max_c))
    u_w1 = rng.random((n_all, len(phys_list)))
    u_w2 = rng.random((n_all, len(phys_list)))
    return {"phys_pos": {p: i for i, p in enumerate(phys_list)}, "day_idx": day_idx[:n_states], "u_conn": u_conn[:n_states],
            "u_w1": u_w1[:n_states], "u_w2": u_w2[:n_states]}


def remap_days(cfg: dict, day_idx: np.ndarray, days: list) -> tuple[np.ndarray, int]:
    """Variante "no_january": los estados con un día de los meses excluidos toman otro día (semilla propia)."""
    dp = cfg["stage2"]["day_pool"]
    excl = {int(m) for m in dp["no_january_months_excluded"]}
    allowed = np.array([i for i, d in enumerate(days) if d.month not in excl])
    bad = np.flatnonzero([days[i].month in excl for i in day_idx])
    rng = np.random.default_rng(int(dp["redraw_seed"]))
    out = day_idx.copy()
    out[bad] = allowed[rng.integers(0, len(allowed), size=len(bad))]
    return out, int(len(bad))


def load_inputs(cfg: dict, var: dict | None) -> dict:
    """Todo lo que no depende del bloque de estados: candidatos, tiempos por día, sitios, horarios y recurso."""
    x = cfg["experiment"]
    s2 = cfg["stage2"]
    com = exp15.load_common(cfg)
    paths = com["paths"]
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    hours = [int(h) for h in x["mc_hours"]]
    sites = com["sites"].copy()
    if var and "power_column" in var:
        sites["p_s_kw"] = sites[var["power_column"]].astype(float)
    hours_override = {}
    for ov in (var or {}).get("site_overrides", []):
        m = sites["site_key"].eq(ov["site_key"])
        if not m.any():
            raise KeyError(f"Sitio desconocido en site_overrides: {ov['site_key']}")
        if "power_kw" in ov:
            sites.loc[m, "p_s_kw"] = float(ov["power_kw"])
        if "open_from_h" in ov:
            hours_override[ov["site_key"]] = (float(ov["open_from_h"]), float(ov["open_to_h"]))
    edges = pd.read_parquet(proc / "bogota_drive_edges_directed.parquet", columns=["u", "v"])
    minutes = cand14.load_hourly_minutes(proc / "traffic_hourly_edge_minutes.parquet", edges, hours)
    days, edge_corridor, per_hour, bc_info = exp15.bitcarrier_inputs(cfg, proc, edges, hours)
    tday = {}
    for j, h in enumerate(hours):
        inv_r, inv_rmed = per_hour[h]
        tday[h] = path_day_minutes(com["incidence"], minutes[:, j], edge_corridor, inv_r, inv_rmed)
    # Caminos entre sitios (17) y sus minutos por día a cada hora de salida.
    sp = pd.read_parquet(proc / "site_paths_r1.parquet")
    sa = pd.read_parquet(proc / "site_actions_r1.parquet")
    snpz = np.load(proc / "site_path_edges_r1.npz")
    s_inc = csr_matrix((np.ones(len(snpz["indices"])), snpz["indices"], snpz["indptr"]), shape=(len(sp), int(snpz["n_edges_graph"])))
    rec_hours = [int(h) for h in s2["site_path_hours"]]
    rec_minutes = cand14.load_hourly_minutes(proc / "traffic_hourly_edge_minutes.parquet", edges, rec_hours)
    ec2, rper, rmiss = hour_ratios(cfg, proc, edges, days, rec_hours, float(s2["missing_day_ratio"]))
    if not np.array_equal(ec2, edge_corridor):
        raise RuntimeError("Corredores por arista distintos entre 15 y 19")
    s_tday = {}
    for j, h in enumerate(rec_hours):
        inv_r, inv_rmed = rper[h]
        s_tday[h] = path_day_minutes(s_inc, rec_minutes[:, j], edge_corridor, inv_r, inv_rmed)
    paths_df = com["paths_df"].copy()
    e_paths, e_site_paths, e_label = energy_column(var, cfg, paths_df, com["incidence"], proc, tables, sp)
    paths_df["energy_var_kwh"] = e_paths
    sp = sp.assign(energy_var_kwh=e_site_paths)
    return {"com": com, "paths": paths, "proc": proc, "tables": tables, "hours": hours, "sites": sites, "days": days,
            "tday": tday, "bc_info": bc_info, "paths_df": paths_df, "site_paths": sp, "site_actions": sa, "s_tday": s_tday,
            "rec_hours": rec_hours, "rec_missing_days": rmiss, "hours_override": hours_override, "energy_label": e_label}


def recourse_tables(inp: dict, net: str, ns: pd.DataFrame, n_days: int) -> RecourseTables:
    """Candidatos de recurso de una red por hora de salida: distancia, energía principal y tiempo de esa hora."""
    sp, sa = inp["site_paths"], inp["site_actions"]
    keys = list(ns["site_key"])
    node_of = dict(zip(ns["site_key"], ns["node"]))
    J = len(keys)
    lookup: dict[tuple[str, str, str], set[int]] = {}
    for fn, tn, cr, pid in sa[["from_node", "to_node", "criterion", "path_id"]].itertuples(index=False):
        lookup.setdefault((fn, tn, cr), set()).add(int(pid))
    per_h = []
    for h in inp["rec_hours"]:
        rows = []
        for j, kj in enumerate(keys):
            for t, kt in enumerate(keys):
                if t == j:
                    continue
                pids = set()
                for cr in ("dist", "energy_main", f"time_h{h:02d}"):
                    pids |= lookup.get((node_of[kj], node_of[kt], cr), set())
                if not pids:
                    raise RuntimeError(f"Sin camino de recurso de {kj} a {kt} a las {h}")
                for pid in sorted(pids):
                    rows.append((j, t, pid))
        per_h.append(rows)
    k2 = max(max(np.bincount([r[0] for r in rows], minlength=J)) for rows in per_h)
    Hr = len(inp["rec_hours"])
    target = np.zeros((Hr, J, k2), dtype=np.int64)
    valid = np.zeros((Hr, J, k2), dtype=bool)
    E = np.full((Hr, J, k2), np.inf)
    D = np.full((Hr, J, k2), np.inf)
    Tm = np.full((Hr, J, k2), np.inf)
    Td = np.full((Hr, J, k2, n_days), np.inf)
    P = np.ones((Hr, J, k2))
    pkw = ns["p_s_kw"].to_numpy()
    ev = sp.set_index("path_id")["energy_var_kwh"]
    dv = sp.set_index("path_id")["length_km"]
    for hi, (h, rows) in enumerate(zip(inp["rec_hours"], per_h)):
        tm = sp.set_index("path_id")[f"time_h{h:02d}_min"]
        fill = np.zeros(J, dtype=np.int64)
        for j, t, pid in rows:
            k = fill[j]
            target[hi, j, k] = t
            valid[hi, j, k] = True
            E[hi, j, k] = ev[pid]
            D[hi, j, k] = dv[pid]
            Tm[hi, j, k] = tm[pid]
            Td[hi, j, k] = inp["s_tday"][h][pid]
            P[hi, j, k] = pkw[t]
            fill[j] += 1
    return RecourseTables(hours=np.array(inp["rec_hours"]), target=target, valid=valid, E=E, D=D, T_mean=Tm, T_day=Td, P=P)


def network_states(cfg: dict, inp: dict, draws: dict, net: str, levels: pd.DataFrame, demand: str) -> dict:
    x = cfg["experiment"]
    ns = inp["sites"].loc[inp["sites"]["network"].eq(net)].reset_index(drop=True)
    phys = ns["phys_id"].map(draws["phys_pos"]).to_numpy()
    c_s = ns["c_s"].to_numpy().astype(np.int64)
    p_kw = ns["p_s_kw"].to_numpy().astype(float)
    S = draws["u_conn"].shape[0]
    L = len(levels)
    up = np.zeros((S, L, len(ns)), dtype=bool)
    wait = np.zeros((S, L, len(ns)))
    sat = np.zeros((S, L, len(ns)), dtype=bool)
    ewn = np.zeros((S, L, len(ns)))
    ewf = np.zeros((S, L, len(ns)))
    for li, lv in levels.iterrows():
        st = site_states(draws["u_conn"], draws["u_w1"], draws["u_w2"], phys, c_s, p_kw, float(lv["q"]), float(lv["rho"]),
                         float(x["session_energy_kwh"]), str(x["queue_servers"]), None, demand)
        up[:, li], wait[:, li], sat[:, li], ewn[:, li] = st["up"], st["wait_min"], st["saturated"], st["expected_wait_nominal_min"]
        ewf[:, li] = st["expected_wait_given_functional_min"]
    hours_tab = pd.read_csv(inp["proc"] / "charger_site_hours_r1.csv")
    fr, to = exp15.open_hours(hours_tab, list(ns["site_key"]), str(x["hours_scenario"]))
    for j, key in enumerate(ns["site_key"]):
        if key in inp["hours_override"]:
            fr[j, :], to[j, :] = inp["hours_override"][key]
    return {"sites": ns, "up": up, "wait": wait, "sat": sat, "ewn": ewn, "ewf": ewf, "open_from": fr, "open_to": to}


def levels_for(cfg: dict, all_levels: bool) -> pd.DataFrame:
    x = cfg["experiment"]
    if all_levels:
        return exp15.levels_from(x)
    return pd.DataFrame([(float(x["q_base"]), float(x["rho_base"]))], columns=["q", "rho"]).rename_axis("level").reset_index()


def rq12_meta(cfg: dict, prm, levels: pd.DataFrame, hours: list[int], networks: list[str], net_info: dict, origins: pd.DataFrame,
              stratum: np.ndarray, soc_levels: np.ndarray, n_states: int, step: str) -> dict:
    x = cfg["experiment"]
    return {
        "step": step,
        "dims": {"state": n_states, "hour": hours, "network": networks, "level": levels.to_dict(orient="records"), "soc": soc_levels.tolist()},
        "rules": RULES, "rule_sums": RULE_SUMS, "causes": CAUSES, "soft_sums": SOFT_SUMS, "soft_m": prm.soft_m,
        "site_keys": {net: list(net_info[net]["sites"]["site_key"]) for net in networks},
        "stratum_labels": ["freight", "other"],
        "stratum_sizes": [int((stratum == 0).sum()), int((stratum == 1).sum())],
        "zone_ids": list(origins["zone_id"]),
        "regret_bins": {"time_bin_min": float(x["regret_time_bin_min"]), "energy_bin_kwh": float(x["regret_energy_bin_kwh"])},
    }


def new_accumulator(cfg: dict, prm, n_states: int, hours, networks, n_levels: int, n_soc: int, n_o: int, n_sites_max: int, stratum) -> Accumulator:
    x = cfg["experiment"]
    return Accumulator(n_states, hours, networks, n_levels, n_soc, n_o, n_sites_max, stratum, prm.soft_m, 0,
                       float(x["regret_time_bin_min"]), int(x["regret_time_bins"]), float(x["regret_energy_bin_kwh"]), int(x["regret_energy_bins"]))


# --------------------------------------------------------------------------------------------
# Corrida principal y de sensibilidad
# --------------------------------------------------------------------------------------------

def run_pass(cfg0: dict, prefix: str, var: dict | None, demand: str, all_levels: bool, rq12_all_levels: bool,
             regime_rule_pairs: list, comparisons: list, extras: bool, n_states: int, check_states: int | None) -> dict:
    t0 = time.time()
    started = datetime.now(timezone.utc)
    cfg = variant_config(cfg0, var)
    x = cfg["experiment"]
    s2 = cfg["stage2"]
    prm = exp15.params_from(cfg)
    traffic_known = str((var or {}).get("traffic_known", s2["traffic_known"]))
    inp = load_inputs(cfg, var)
    com, proc = inp["com"], inp["proc"]
    origins, paths_df = com["origins"], inp["paths_df"]
    n_o = len(origins)
    hours = inp["hours"]
    networks = list(s2["networks"])
    soc_levels = np.array([float(b) for b in x["soc_levels"]])
    B = len(soc_levels)
    days = inp["days"]
    draws = draw_states(cfg, com["sites"], days, n_states)
    day_idx = draws["day_idx"]
    n_redrawn = 0
    if (var or {}).get("day_pool") == "no_january":
        day_idx, n_redrawn = remap_days(cfg, day_idx, days)
    weekdays = np.array([d.weekday() for d in days])
    levels = levels_for(cfg, all_levels)
    L = len(levels)
    net_info = {net: network_states(cfg, inp, draws, net, levels, demand) for net in networks}
    acts = com["actions"].loc[com["actions"]["scheme"].eq("r1") & com["actions"]["hour"].isin(hours)]
    groups = build_groups(acts, paths_df, inp["sites"], n_o, "energy_var_kwh", "p_s_kw")
    rec = {net: recourse_tables(inp, net, net_info[net]["sites"], len(days)) for net in networks}
    J_max = int(inp["sites"].groupby("network").size().max())
    regimes = {name: RegimeDef(name=name, **cfg["stage2"]["regimes"][name]) for name in {r for r, _ in regime_rule_pairs}}
    rr_names = [f"{r}|{u}" for r, u in regime_rule_pairs]
    pair_names = []
    for ra, rb in comparisons:
        for r, u in regime_rule_pairs:
            if r == ra and (rb, u) in [tuple(p) for p in regime_rule_pairs]:
                pair_names.append((f"{ra}|{u}", f"{rb}|{u}"))
    rq12_levels = list(range(L)) if rq12_all_levels else [0]
    n_rq12_states = n_states if check_states is None else min(n_states, check_states)
    acc = new_accumulator(cfg, prm, n_rq12_states, hours, networks, len(rq12_levels), B, n_o, J_max, com["stratum"])
    rq3 = np.zeros((n_states, len(networks), L, B, len(rr_names), len(RQ3_SUMS)))
    rq3_h = np.zeros((n_states, len(hours), len(networks), B, len(rr_names), len(RQ3_SUMS)))
    pairs = np.zeros((n_states, len(networks), L, B, len(pair_names), len(PAIR_SUMS)))
    crit = np.zeros((n_states, len(networks), B, J_max, 4)) if extras else None
    utam = np.zeros((n_states, len(networks), B, n_o)) if extras else None
    price = {}
    cost = np.zeros((n_rq12_states, len(hours), len(networks), len(rq12_levels), B, len(RULES)))
    ccfg = cfg["co2_cost"]
    for net in networks:
        p = net_info[net]["sites"]["price_cop_per_kwh"].to_numpy(dtype=float)
        price[net] = np.where(np.isfinite(p) & (p > 0), p, float(ccfg["tariff_missing_cop_per_kwh"]))
    block = int(x["state_block"])
    offset_h = float(x["decision_minute_offset"]) / 60.0
    timing = {}
    for ni, net in enumerate(networks):
        info = net_info[net]
        J = len(info["sites"])
        for hi, h in enumerate(hours):
            tg = time.time()
            grp = groups[(net, h)]
            safe_path = np.where(grp.valid, grp.path, 0)
            T_mean = np.where(grp.valid, paths_df[f"time_h{h:02d}_min"].to_numpy()[safe_path], np.inf)
            for s0 in range(0, n_states, block):
                s1 = min(n_states, s0 + block)
                d = day_idx[s0:s1]
                T = np.where(grp.valid[None], inp["tday"][h][safe_path[None, :, :], d[:, None, None]], np.inf)
                wd = weekdays[d]
                fr = info["open_from"][grp.site[None, :, :], wd[:, None, None]]
                to = info["open_to"][grp.site[None, :, :], wd[:, None, None]]
                with np.errstate(invalid="ignore"):
                    t_arr = h + offset_h + T / 60.0
                    open_ = (t_arr >= fr) & (t_arr < to)
                    if traffic_known == "realized":
                        T_k, open_k = T, open_
                    else:
                        T_k = np.broadcast_to(T_mean[None], T.shape)
                        tk = h + offset_h + T_k / 60.0
                        open_k = (tk >= fr) & (tk < to)
                soc = np.broadcast_to(soc_levels[None, :], (s1 - s0, B))
                up, wait, sat, ewn = info["up"][s0:s1], info["wait"][s0:s1], info["sat"][s0:s1], info["ewn"][s0:s1]
                ewf = info["ewf"][s0:s1]
                # RQ1 y RQ2 (núcleo de la etapa 1), costo y mapa por UTAM.
                if s0 < n_rq12_states:
                    e1 = min(s1, n_rq12_states) - s0
                    res = evaluate_block(grp, T[:e1], open_[:e1], up[:e1][:, rq12_levels], wait[:e1][:, rq12_levels], sat[:e1][:, rq12_levels], soc[:e1], prm)
                    acc.add(s0, hi, ni, res)
                    ne = ~res["empty_known"]
                    for ri, rule in enumerate(RULES):
                        c_dec = np.where(ne, res[f"{rule}_E"] * price[net][res[f"{rule}_site"]], 0.0)
                        cost[s0:s0 + e1, hi, ni, :, :, ri] += c_dec.sum(-1)
                    if extras:
                        utam[s0:s0 + e1, ni] += res["empty"][:, 0]
                if extras:
                    best = per_site_best(grp, T, open_, up[:, :1], wait[:, :1], soc, prm, J)
                    crit[s0:s1, ni, :, :J] += criticality_sums(best)[:, 0]
                # RQ3: regímenes de información con recurso.
                if regime_rule_pairs:
                    known = {name: known_site_info(reg, up, wait, sat, ewn, prm.wait_max_min, ewf) for name, reg in regimes.items()}
                    out_rr = {}
                    for rr, (rname, rule) in zip(rr_names, regime_rule_pairs):
                        up_k, w_k, ok_k = known[rname]
                        r = simulate_regime(grp, rec[net], h + offset_h, rule, T, T_k, open_, open_k, up, wait, up_k, w_k, ok_k, soc, d,
                                            wd, info["open_from"], info["open_to"], prm, traffic_known, int(s2["max_failed_arrivals"]))
                        out_rr[rr] = r
                        sums = regime_sums(r)  # (S, C, B, M)
                        k = rr_names.index(rr)
                        rq3[s0:s1, ni, :, :, k] += sums
                        rq3_h[s0:s1, hi, ni, :, k] += sums[:, 0]
                    for pi, (ra, rb) in enumerate(pair_names):
                        pairs[s0:s1, ni, :, :, pi] += pair_sums(out_rr[ra], out_rr[rb])
            timing[f"{net}_h{h:02d}"] = round(time.time() - tg, 1)
            print(f"{prefix} {net} h{h:02d}: {timing[f'{net}_h{h:02d}']} s", flush=True)
    paths = inp["paths"]
    outs = []
    lev_rq12 = levels.iloc[rq12_levels].reset_index(drop=True)
    lev_rq12["level"] = range(len(lev_rq12))
    meta12 = rq12_meta(cfg, prm, lev_rq12, hours, networks, net_info, origins, com["stratum"], soc_levels, n_rq12_states, prefix)
    out12 = proc / f"stage2_{prefix}_rq12_state_sums.npz"
    np.savez_compressed(out12, **acc.arrays(), cost_cop=cost)
    (proc / f"stage2_{prefix}_rq12_meta.json").write_text(json.dumps(meta12, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    outs += [out12, proc / f"stage2_{prefix}_rq12_meta.json"]
    if regime_rule_pairs:
        out3 = proc / f"stage2_{prefix}_rq3.npz"
        np.savez_compressed(out3, rq3=rq3, rq3_hour=rq3_h, pairs=pairs)
        outs.append(out3)
    if extras:
        oute = proc / f"stage2_{prefix}_extras.npz"
        np.savez_compressed(oute, criticality=crit, utam_empty=utam)
        outs.append(oute)
    meta = {
        "prefix": prefix,
        "variant": var,
        "demand": demand,
        "traffic_known": traffic_known,
        "energy": inp["energy_label"],
        "dims": {"state": n_states, "hour": hours, "network": networks, "level": levels.to_dict(orient="records"), "soc": soc_levels.tolist()},
        "rq12_levels": rq12_levels,
        "rq12_states": n_rq12_states,
        "regime_rule_pairs": rr_names,
        "pairs": [list(p) for p in pair_names],
        "rq3_sums": RQ3_SUMS,
        "pair_sums": PAIR_SUMS,
        "outcomes": OUTCOMES,
        "site_keys": {net: list(net_info[net]["sites"]["site_key"]) for net in networks},
        "site_price_cop_per_kwh": {net: price[net].tolist() for net in networks},
        "criticality_sums": ["empty_after", "n_common", "tw_before_sum", "tw_after_sum"] if extras else None,
        "zone_ids": list(origins["zone_id"]),
        "rec_hours": inp["rec_hours"],
        "rec_days_missing_by_hour": inp["rec_missing_days"],
        "states_redrawn_day": n_redrawn,
        "max_failed_arrivals": int(s2["max_failed_arrivals"]),
        "seconds": {"total": round(time.time() - t0, 1), "by_group": timing},
        "seed": int(x["seed"]),
    }
    out_meta = proc / f"stage2_{prefix}_meta.json"
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    outs.append(out_meta)
    write_manifest(
        paths["logs_dir"] / f"run_stage2_{prefix}_manifest.json",
        script="scripts/19_run_stage2_experiments.py",
        task=f"Etapa 2 ({prefix})",
        started=started,
        inputs=[Path(__file__), ROOT / "src/routing_ev/stage2.py", ROOT / "src/routing_ev/experiment_engine.py", *com["inputs"],
                proc / "site_paths_r1.parquet", proc / "site_actions_r1.parquet", proc / "site_path_edges_r1.npz",
                proc / "traffic_hourly_edge_minutes.parquet", proc / "traffic_bitcarrier_day_ratios.parquet",
                proc / "traffic_bitcarrier_day_hour_median_ratio.parquet", proc / "traffic_bitcarrier_corridor_edges.parquet"],
        outputs=outs,
        seed=int(x["seed"]),
        extra={"seconds": meta["seconds"], "variant": var, "demand": demand},
    )
    print(json.dumps(meta["seconds"]["total"]), flush=True)
    return meta


# --------------------------------------------------------------------------------------------
# Descomposición de S4 a S5 (N5)
# --------------------------------------------------------------------------------------------

def decomposition_actions(actions: pd.DataFrame, net: str, hours: list[int], traffic: bool, energy: bool) -> pd.DataFrame:
    """Candidatos de N5 para una combinación: distancia, energía (plana = distancia, o FABDEM) y tiempo
    (flujo libre de 02 o Waze de la hora). Con los cuatro ingredientes es el conjunto de S5."""
    a = actions.loc[actions["network"].eq(net)]
    ch = a.assign(criterion=a["criterion"].str.split("+")).explode("criterion")
    r1 = ch.loc[ch["scheme"].eq("r1")]
    env = ch.loc[ch["scheme"].eq("envio_s3s4")]
    key = ["origin_idx", "site_key", "path_id"]
    dist = r1.loc[r1["criterion"].eq("dist"), key + ["criterion"]].drop_duplicates()
    e_rows = (r1.loc[r1["criterion"].eq("energy_main")] if energy else env.loc[env["criterion"].eq("energy_flat")])[key + ["criterion"]].drop_duplicates()
    out = []
    for h in hours:
        t_rows = (r1.loc[r1["criterion"].eq(f"time_h{h:02d}") & r1["hour"].eq(h)] if traffic else env.loc[env["criterion"].eq("time_ff")])[key + ["criterion"]]
        g = pd.concat([dist, e_rows, t_rows]).groupby(key)["criterion"].agg(lambda s: "+".join(sorted(set(s)))).reset_index()
        out.append(g.assign(network=net, hour=h, scheme="decomp"))
    return pd.concat(out, ignore_index=True)


def run_decomposition(cfg: dict, n_states: int) -> dict:
    t0 = time.time()
    started = datetime.now(timezone.utc)
    x = cfg["experiment"]
    dc = cfg["stage2"]["decomposition"]
    s3 = cfg["before_after"]["S3"]
    prm = exp15.params_from(cfg)
    inp = load_inputs(cfg, None)
    com, proc = inp["com"], inp["proc"]
    origins, paths_df = com["origins"], inp["paths_df"]
    n_o = len(origins)
    hours = inp["hours"]
    net = str(dc["network"])
    soc_levels = np.array([float(b) for b in x["soc_levels"]])
    B = len(soc_levels)
    days = inp["days"]
    draws = draw_states(cfg, com["sites"], days, n_states)
    day_idx = draws["day_idx"]
    weekdays = np.array([d.weekday() for d in days])
    levels = levels_for(cfg, False)
    info = network_states(cfg, inp, draws, net, levels, "fixed")
    ns = info["sites"]
    J = len(ns)
    # Supuestos del envío para los 1.000 estados: multiplicador común lognormal recortado y esperas gamma con el
    # extra del sitio dominante (mismo cálculo de 15 para S3 y S4).
    env_acts = com["actions"].loc[com["actions"]["scheme"].eq("envio_s3s4") & com["actions"]["network"].eq(net)]
    grp_env = build_groups(env_acts, paths_df, ns, n_o, "energy_flat_kwh", "p_s_kw")[(net, -1)]
    dom = exp15.dominant_site(grp_env, ns, paths_df, cfg, prm)
    rng = np.random.default_rng(int(dc["envio_draws_seed"]))
    lo_m, hi_m = (float(v) for v in s3["traffic_clip"])
    mult = np.clip(rng.lognormal(mean=0.0, sigma=float(s3["traffic_lognormal_sigma"]), size=n_states), lo_m, hi_m)
    gam = rng.gamma(shape=float(s3["wait_gamma_shape"]), scale=float(s3["wait_gamma_scale_min"]), size=(n_states, J))
    gam[:, dom] += float(s3["dominant_wait_extra_min"])
    gamma_wait = np.where(info["up"][:, 0], gam, np.nan)[:, None]  # (S, 1, J)
    factors = list(dc["chain_order"])
    combos = list(product([0, 1], repeat=len(factors)))
    results = {}
    outs = []
    timing = {}
    block = int(x["state_block"])
    offset_h = float(x["decision_minute_offset"]) / 60.0
    for combo in combos:
        f = dict(zip(factors, combo))
        code = "".join(f"{k[0]}{v}" for k, v in f.items())
        tg = time.time()
        acts = decomposition_actions(com["actions"], net, hours, bool(f["traffic"]), bool(f["energy"]))
        ecol = "energy_main_kwh" if f["energy"] else "energy_flat_kwh"
        groups = build_groups(acts, paths_df, ns.assign(network=net), n_o, ecol, "p_s_kw")
        acc = new_accumulator(cfg, prm, n_states, hours, [net], 1, B, n_o, J, com["stratum"])
        for hi, h in enumerate(hours):
            grp = groups[(net, h)]
            safe_path = np.where(grp.valid, grp.path, 0)
            t_ff = np.where(grp.valid, paths_df["time_ff_min"].to_numpy()[safe_path], np.inf)
            for s0 in range(0, n_states, block):
                s1 = min(n_states, s0 + block)
                d = day_idx[s0:s1]
                if f["traffic"]:
                    T = np.where(grp.valid[None], inp["tday"][h][safe_path[None, :, :], d[:, None, None]], np.inf)
                else:
                    T = t_ff[None] * mult[s0:s1, None, None]
                if f["hours"]:
                    wd = weekdays[d]
                    fr = info["open_from"][grp.site[None, :, :], wd[:, None, None]]
                    to = info["open_to"][grp.site[None, :, :], wd[:, None, None]]
                    with np.errstate(invalid="ignore"):
                        t_arr = h + offset_h + T / 60.0
                        open_ = (t_arr >= fr) & (t_arr < to)
                else:
                    open_ = None
                up = info["up"][s0:s1]
                if f["waits"]:
                    wait, sat = info["wait"][s0:s1], info["sat"][s0:s1]
                else:
                    wait, sat = gamma_wait[s0:s1], np.zeros_like(up)
                soc = np.broadcast_to(soc_levels[None, :], (s1 - s0, B))
                res = evaluate_block(grp, T, open_, up, wait, sat, soc, prm)
                acc.add(s0, hi, 0, res)
        meta = rq12_meta(cfg, prm, levels, hours, [net], {net: info}, origins, com["stratum"], soc_levels, n_states, f"decomp_{code}")
        meta["factors"] = f
        meta["dominant_site_gamma"] = ns["site_key"].iloc[dom]
        out = proc / f"stage2_decomp_{code}_state_sums.npz"
        np.savez_compressed(out, **acc.arrays())
        (proc / f"stage2_decomp_{code}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        outs += [out, proc / f"stage2_decomp_{code}_meta.json"]
        timing[code] = round(time.time() - tg, 1)
        print(f"descomposición {code}: {timing[code]} s", flush=True)
        results[code] = f
    write_manifest(
        inp["paths"]["logs_dir"] / "run_stage2_decomposition_manifest.json",
        script="scripts/19_run_stage2_experiments.py",
        task="Etapa 2: descomposición de S4 a S5 en N5 (factorial 2^4)",
        started=started,
        inputs=[Path(__file__), ROOT / "src/routing_ev/experiment_engine.py", *com["inputs"]],
        outputs=outs,
        seed=int(x["seed"]),
        extra={"envio_draws_seed": int(dc["envio_draws_seed"]), "factors": factors, "seconds": timing, "total_s": round(time.time() - t0, 1),
               "dominant_site_gamma": ns["site_key"].iloc[dom]},
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tarea", choices=["descomposicion", "principal", "sensibilidad", "m21"], required=True)
    parser.add_argument("--demanda", choices=["fixed", "adaptive"], default="fixed")
    parser.add_argument("--variante", default=None, help="Nombre de [[stage2.sensitivity]] o 'todas'.")
    parser.add_argument("--n-states", type=int, default=None, help="Solo para pruebas; la corrida registrada usa el TOML.")
    parser.add_argument("--tag", default="", help="Sufijo de las salidas (pruebas).")
    args = parser.parse_args(argv)
    cfg = load_config()
    n = int(args.n_states or cfg["experiment"]["n_states"])
    sfx = f"_{args.tag}" if args.tag else ""
    s2 = cfg["stage2"]
    pairs = [list(p) for p in s2["regime_rule_pairs"]]
    comps = [list(c) for c in s2["regime_comparisons"]]
    if args.tarea == "descomposicion":
        run_decomposition(cfg, n)
    elif args.tarea == "principal":
        check = int(s2["s5_check_states"])
        run_pass(cfg, f"main_{args.demanda}{sfx}", None, args.demanda, all_levels=True, rq12_all_levels=args.demanda != "fixed",
                 regime_rule_pairs=pairs, comparisons=comps, extras=args.demanda == "fixed", n_states=n, check_states=check)
    elif args.tarea == "m21":
        # Hallazgo M2-1 (ronda 6): régimen availability_functional frente a los regímenes de RQ3, nivel base, mismos
        # estados de S5. RQ1 y RQ2 del nivel base se recalculan como chequeo de reproducción.
        mc = s2["m21"]
        run_pass(cfg, f"m21_{args.demanda}{sfx}", None, args.demanda, all_levels=False, rq12_all_levels=True,
                 regime_rule_pairs=[list(p) for p in mc["regime_rule_pairs"]], comparisons=[list(c) for c in mc["regime_comparisons"]],
                 extras=False, n_states=n, check_states=None)
    else:
        names = [v["name"] for v in s2["sensitivity"]] if args.variante == "todas" else [args.variante]
        sp = [list(p) for p in s2["sensitivity_regime_rule_pairs"]]
        sc = [list(c) for c in s2["sensitivity_regime_comparisons"]]
        for name in names:
            var = find_variant(cfg, name)
            run_pass(cfg, f"sens_{var['name']}{sfx}", var, str(var.get("demand", "fixed")), all_levels=False, rq12_all_levels=True,
                     regime_rule_pairs=sp, comparisons=sc, extras=False, n_states=n, check_states=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
