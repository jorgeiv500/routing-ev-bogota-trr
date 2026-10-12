"""Monte Carlo de factibilidad y ordenamiento (etapa 1: C6 a C8, C19; especificación 6 a 8 y 12).

Pasos:
- S5 (por defecto): configuración de la revisión. Redes N5, DC2025 y DC2026; tiempos medios Waze por
  hora con el día de tráfico sorteado de Bitcarrier 2022 (especificación 3b); energía del modelo
  principal (veredicto de 13b); horarios de los sitios; fallas independientes por conector; cola
  M/M/c con los conectores que funcionan; SoC como factor de diseño; horas 7, 10, 13, 16 y 19.
- S3 y S4 (`--paso S3|S4`): definición operativa de la sección 12 con el motor nuevo. N5, energía
  plana, tiempo de flujo libre de 02 por un multiplicador común lognormal, esperas gamma del envío.
  S3 conserva fallas acopladas al SoC y SoC sorteado; S4 cambia a fallas por conector y SoC como factor.
  Números aleatorios comunes: S3 sortea con la semilla y el orden de sitios de 03, así usa los mismos
  300 estados que S2 y S2b; S4 toma de S3 el multiplicador y las esperas de cada estado y solo sortea
  las fallas por conector (semilla propia).

Cada estado sortea (números aleatorios comunes entre reglas, redes, niveles de q y de rho, horas y
SoC): un día hábil de Bitcarrier, una uniforme por conector y dos uniformes de cola por sitio físico.
Salidas en [paths_r1]: sumas por estado (npz) para el bootstrap pareado de 16, estado realizado de
cada sitio por estado (parquet, insumo de la etapa 2), estados sorteados y manifiesto.
Todo parámetro sale de [experiment], [candidates], [energy] y [before_after] del TOML.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
import argparse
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
    CAUSES, RULE_SUMS, RULES, SOFT_SUMS, Accumulator, Params, build_groups, evaluate_block, path_day_minutes, site_states,
)
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("cand14", ROOT / "scripts" / "14_build_candidate_set.py")
cand14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cand14)


def params_from(cfg: dict) -> Params:
    x = cfg["experiment"]
    return Params(
        battery_kwh=float(x["battery_kwh"]),
        soc_reserve=float(x["soc_reserve"]),
        wait_max_min=float(x["wait_max_min"]),
        w_energy=float(x["composite_energy_weight_min_per_kwh"]),
        w_risk=float(x["composite_risk_weight_min"]),
        risk_margin=float(x["composite_risk_margin"]),
        soft_m=[float(m) for m in x["soft_penalty_m"]],
        unstable_wait_score=float(x["unstable_queue_wait_score_min"]),
        diag_order=list(x["diagnostic_cause_order"]),
        empty_order=list(x["empty_cause_order"]),
        tie_tol=float(x["tie_tolerance"]),
    )


def levels_from(x: dict) -> pd.DataFrame:
    q_base, rho_base = float(x["q_base"]), float(x["rho_base"])
    if x["level_design"] == "oat":
        rows = [(q_base, rho_base)]
        rows += [(float(q), rho_base) for q in x["q_levels"] if float(q) != q_base]
        rows += [(q_base, float(r)) for r in x["rho_levels"] if float(r) != rho_base]
    elif x["level_design"] == "full":
        rows = [(q_base, rho_base)] + [(float(q), float(r)) for q in x["q_levels"] for r in x["rho_levels"] if (float(q), float(r)) != (q_base, rho_base)]
    else:
        raise ValueError("level_design debe ser 'oat' o 'full'")
    return pd.DataFrame(rows, columns=["q", "rho"]).rename_axis("level").reset_index()


def physical_ids(sites: pd.DataFrame, match: pd.DataFrame) -> pd.Series:
    """Identificador físico común a las tres redes (para números aleatorios comunes por sitio)."""
    dc2026_fids = set(sites.loc[sites["network"].eq("DC2026"), "source_id"].astype(int))
    by_2025: dict[int, int] = {}
    for _, r in match.loc[match["matched"]].iterrows():
        id25, fid = int(r["id_2025"]), int(r["fid_2026"])
        if id25 not in by_2025 or (fid in dc2026_fids and by_2025[id25] not in dc2026_fids):
            by_2025[id25] = fid
    out = []
    for _, r in sites.iterrows():
        if r["network"] == "DC2026":
            out.append(f"P2026-{int(r['source_id'])}")
        elif r["network"] == "N5":
            out.append(f"P2026-{int(r['n5_match_fid_2026'])}")
        else:
            fid = by_2025.get(int(r["source_id"]))
            out.append(f"P2026-{fid}" if fid is not None else f"P2025-{int(r['source_id'])}")
    return pd.Series(out, index=sites.index)


def open_hours(hours_tab: pd.DataFrame, site_keys: list[str], scenario: str) -> tuple[np.ndarray, np.ndarray]:
    col_from, col_to = ("base_open_from_h", "base_open_to_h") if scenario == "base" else ("sensitivity_open_from_h", "sensitivity_open_to_h")
    tab = hours_tab.set_index(["site_key", "weekday"])
    fr = np.full((len(site_keys), 7), np.nan)
    to = np.full((len(site_keys), 7), np.nan)
    for j, key in enumerate(site_keys):
        for wd in range(7):
            fr[j, wd] = tab.at[(key, wd), col_from]
            to[j, wd] = tab.at[(key, wd), col_to]
    return fr, to


def bitcarrier_inputs(cfg: dict, proc: Path, edges: pd.DataFrame, hours: list[int]) -> tuple[list[date], np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]], dict]:
    """Días, corredor por arista y, por hora, 1/r (corredores x días) y 1/mediana del día."""
    x = cfg["experiment"]
    lo, hi = (float(v) for v in x["bitcarrier_clip_percentiles"])
    ratios = pd.read_parquet(proc / "traffic_bitcarrier_day_ratios.parquet", columns=["fecha", "h", "tid", "r"])
    dayh = pd.read_parquet(proc / "traffic_bitcarrier_day_hour_median_ratio.parquet")
    assoc = pd.read_parquet(proc / "traffic_bitcarrier_corridor_edges.parquet", columns=["u", "v", "tid"])
    dayh = dayh.assign(_d=pd.to_datetime(dayh["fecha"]).dt.date)
    all_days = sorted(dayh["_d"].unique())
    if bool(x["bitcarrier_require_all_mc_hours"]):
        # Un día entra al sorteo solo si tiene dato en todas las horas del Monte Carlo (se sortea el día completo).
        complete = dayh.loc[dayh["h"].isin(hours)].groupby("_d")["h"].nunique()
        days = sorted(complete.index[complete.eq(len(hours))])
    else:
        days = all_days
    excluded_days = sorted(set(all_days) - set(days))
    day_pos = {d: i for i, d in enumerate(days)}
    tids = sorted(assoc["tid"].unique())
    tid_pos = {t: i for i, t in enumerate(tids)}
    corr = edges[["u", "v"]].merge(assoc, on=["u", "v"], how="left", validate="one_to_one")
    edge_corridor = corr["tid"].map(tid_pos).fillna(-1).astype(np.int64).to_numpy()
    per_hour = {}
    info = {"days": len(days), "days_excluded_missing_hour": [str(d) for d in excluded_days], "corridors_on_edges": len(tids),
            "edges_with_corridor": int((edge_corridor >= 0).sum()), "clip": {}}
    for h in hours:
        rh = ratios.loc[ratios["h"].eq(h)]
        p_lo, p_hi = np.percentile(rh["r"], [lo, hi])
        info["clip"][h] = [float(p_lo), float(p_hi)]
        med = dayh.loc[dayh["h"].eq(h) & dayh["_d"].isin(day_pos)].assign(d=lambda f: f["_d"].map(day_pos))
        rmed = np.full(len(days), np.nan)
        rmed[med["d"].to_numpy()] = med["r_median"].to_numpy()
        if np.isnan(rmed).any():
            raise ValueError(f"Falta la mediana del día a la hora {h}")
        inv_r = np.tile(1.0 / rmed, (len(tids), 1))
        sub = rh.loc[rh["tid"].isin(tid_pos) & pd.to_datetime(rh["fecha"]).dt.date.isin(day_pos)]
        rows = sub["tid"].map(tid_pos).to_numpy()
        cols = pd.to_datetime(sub["fecha"]).dt.date.map(day_pos).to_numpy()
        inv_r[rows, cols] = 1.0 / np.clip(sub["r"].to_numpy(), p_lo, p_hi)
        per_hour[h] = (inv_r, 1.0 / rmed)
    return days, edge_corridor, per_hour, info


def load_common(cfg: dict) -> dict:
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    origins = pd.read_csv(proc / "bogota_origin_nodes.csv")
    sites = pd.read_csv(proc / "charger_sites_r1.csv")
    sites = sites.loc[sites["included"] & sites["network"].isin(cfg["experiment"]["networks"])].reset_index(drop=True)
    match = pd.read_csv(tables / "table_charger_match_2026_2025.csv")
    sites["phys_id"] = physical_ids(sites, match)
    paths_df = pd.read_parquet(proc / "candidate_paths_r1.parquet")
    actions = pd.read_parquet(proc / "candidate_actions_r1.parquet")
    npz = np.load(proc / "candidate_path_edges_r1.npz")
    n_graph_edges = int(npz["n_edges_graph"])
    incidence = csr_matrix((np.ones(len(npz["indices"])), npz["indices"], npz["indptr"]), shape=(len(paths_df), n_graph_edges))
    stratum = np.where(origins["freight_stratum"].eq("freight"), 0, 1)
    inputs = [
        proc / "bogota_origin_nodes.csv", proc / "charger_sites_r1.csv", proc / "charger_site_hours_r1.csv",
        tables / "table_charger_match_2026_2025.csv", proc / "candidate_paths_r1.parquet",
        proc / "candidate_actions_r1.parquet", proc / "candidate_path_edges_r1.npz",
    ]
    return {"paths": paths, "origins": origins, "sites": sites, "paths_df": paths_df, "actions": actions,
            "incidence": incidence, "stratum": stratum, "inputs": inputs}


def save_outputs(prefix: str, acc: Accumulator, meta: dict, paths: dict) -> list[Path]:
    out_npz = paths["processed_dir"] / f"experiment_{prefix}_state_sums.npz"
    np.savez_compressed(out_npz, **acc.arrays())
    out_meta = paths["processed_dir"] / f"experiment_{prefix}_meta.json"
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return [out_npz, out_meta]


def d25_sites(sites: pd.DataFrame, actions: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """D25: subredes de DC2025 para un furgón con CCS y para uno con GB/T (una por potencia GB/T supuesta).

    CCS: sitios con algún conector CCS; c_s = conectores CCS; P_s = potencia CCS (base de D24).
    GB/T: sitios con algún conector GB/T; c_s = conectores GB/T; P_s = cada valor de
    [chargers].gbt_power_sensitivity_kw. Cada estándar es un grupo de servidores con la misma ocupación rho.
    """
    base = sites.loc[sites["network"].eq("DC2025")]
    rows, acts, nets = [], [], []
    ccs = base.loc[base["n_ccs_connectors"] > 0].copy()
    ccs["network"] = "DC2025_CCS"
    ccs["c_s"] = ccs["n_ccs_connectors"].astype(int)
    ccs["slot_offset"] = 0
    rows.append(ccs)
    nets.append("DC2025_CCS")
    for kw in cfg["chargers"]["gbt_power_sensitivity_kw"]:
        g = base.loc[base["n_gbt_connectors"] > 0].copy()
        g["network"] = f"DC2025_GBT{int(kw)}"
        g["c_s"] = g["n_gbt_connectors"].astype(int)
        g["p_s_kw"] = float(kw)
        g["slot_offset"] = g["n_ccs_connectors"].astype(int)
        rows.append(g)
        nets.append(f"DC2025_GBT{int(kw)}")
    out = pd.concat(rows, ignore_index=True)
    src = actions.loc[actions["network"].eq("DC2025")]
    for net in nets:
        keys = set(out.loc[out["network"].eq(net), "site_key"])
        acts.append(src.loc[src["site_key"].isin(keys)].assign(network=net))
    return out, pd.concat(acts, ignore_index=True), nets


def run_s5(cfg: dict, n_states: int, tag: str, variant: str = "S5") -> int:
    t0 = time.time()
    started = datetime.now(timezone.utc)
    x = cfg["experiment"]
    com = load_common(cfg)
    paths = com["paths"]
    proc = paths["processed_dir"]
    prm = params_from(cfg)
    hours = [int(h) for h in x["mc_hours"]]
    networks = list(x["networks"])
    soc_levels = np.array([float(b) for b in x["soc_levels"]])
    levels = levels_from(x)
    origins, sites, paths_df = com["origins"], com["sites"], com["paths_df"]
    n_o = len(origins)

    # Tiempos por camino, hora y día.
    t = time.time()
    edges = pd.read_parquet(proc / "bogota_drive_edges_directed.parquet", columns=["u", "v"])
    minutes = cand14.load_hourly_minutes(proc / "traffic_hourly_edge_minutes.parquet", edges, hours)
    days, edge_corridor, per_hour, bc_info = bitcarrier_inputs(cfg, proc, edges, hours)
    tday = {}
    for j, h in enumerate(hours):
        inv_r, inv_rmed = per_hour[h]
        tday[h] = path_day_minutes(com["incidence"], minutes[:, j], edge_corridor, inv_r, inv_rmed)
        mean_check = com["incidence"] @ minutes[:, j]
        if not np.allclose(mean_check, paths_df[f"time_h{h:02d}_min"].to_numpy(), rtol=1e-9, atol=1e-6):
            raise RuntimeError("Los minutos medios por camino no coinciden con 14")
    t_paths = round(time.time() - t, 1)
    weekdays = np.array([d.weekday() for d in days])

    # Estados (números aleatorios comunes).
    rng = np.random.default_rng(int(x["seed"]))
    phys_list = sorted(sites["phys_id"].unique())
    phys_pos = {p: i for i, p in enumerate(phys_list)}
    max_c = int(sites["c_s"].max())
    day_idx = rng.integers(0, len(days), size=n_states)
    u_conn = rng.random((n_states, len(phys_list), max_c))
    u_w1 = rng.random((n_states, len(phys_list)))
    u_w2 = rng.random((n_states, len(phys_list)))
    states = pd.DataFrame({"state": np.arange(n_states), "day_index": day_idx, "date": [days[i] for i in day_idx], "weekday": weekdays[day_idx]})

    # D25: subredes por estándar de conector (los sorteos de arriba no cambian: números aleatorios comunes con S5).
    all_actions = com["actions"]
    if variant == "D25":
        sites, all_actions, networks = d25_sites(sites, all_actions, cfg)
    elif "slot_offset" not in sites.columns:
        sites = sites.assign(slot_offset=0)
    # Estado de los sitios por red y nivel.
    hours_tab = pd.read_csv(proc / "charger_site_hours_r1.csv")
    net_info = {}
    site_rows = []
    energy_col = "energy_main_kwh"
    for net in networks:
        ns = sites.loc[sites["network"].eq(net)].reset_index(drop=True)
        phys = ns["phys_id"].map(phys_pos).to_numpy()
        c_s = ns["c_s"].to_numpy().astype(np.int64)
        p_kw = ns["p_s_kw"].to_numpy().astype(float)
        up = np.zeros((n_states, len(levels), len(ns)), dtype=bool)
        wait = np.zeros((n_states, len(levels), len(ns)))
        sat = np.zeros((n_states, len(levels), len(ns)), dtype=bool)
        for li, lv in levels.iterrows():
            st = site_states(u_conn, u_w1, u_w2, phys, c_s, p_kw, float(lv["q"]), float(lv["rho"]), float(x["session_energy_kwh"]),
                             str(x["queue_servers"]), ns["slot_offset"].to_numpy())
            up[:, li], wait[:, li], sat[:, li] = st["up"], st["wait_min"], st["saturated"]
            frame = pd.DataFrame(
                {
                    "state": np.repeat(np.arange(n_states), len(ns)),
                    "network": net,
                    "site_key": np.tile(ns["site_key"].to_numpy(), n_states),
                    "phys_id": np.tile(ns["phys_id"].to_numpy(), n_states),
                    "level": li,
                    "q": float(lv["q"]),
                    "rho": float(lv["rho"]),
                    "c_s": np.tile(c_s, n_states),
                    "p_s_kw": np.tile(p_kw, n_states),
                    "n_functional": st["n_functional"].ravel(),
                    "up": st["up"].ravel(),
                    "saturated": st["saturated"].ravel(),
                    "wait_min": st["wait_min"].ravel(),
                    "expected_wait_given_functional_min": st["expected_wait_given_functional_min"].ravel(),
                    "expected_wait_nominal_min": st["expected_wait_nominal_min"].ravel(),
                    "p_wait_nominal": st["p_wait_nominal"].ravel(),
                }
            )
            site_rows.append(frame)
        fr, to = open_hours(hours_tab, list(ns["site_key"]), str(x["hours_scenario"]))
        net_info[net] = {"sites": ns, "up": up, "wait": wait, "sat": sat, "open_from": fr, "open_to": to}
    site_states_df = pd.concat(site_rows, ignore_index=True)

    acts = all_actions.loc[all_actions["scheme"].eq("r1") & all_actions["hour"].isin(hours)]
    groups = build_groups(acts, paths_df, sites, n_o, energy_col, "p_s_kw")
    n_sites_max = int(sites.groupby("network").size().max())
    acc = Accumulator(
        n_states, hours, networks, len(levels), len(soc_levels), n_o, n_sites_max, com["stratum"], prm.soft_m, 0,
        float(x["regret_time_bin_min"]), int(x["regret_time_bins"]), float(x["regret_energy_bin_kwh"]), int(x["regret_energy_bins"]),
    )
    block = int(x["state_block"])
    offset_h = float(x["decision_minute_offset"]) / 60.0
    t = time.time()
    timing_groups = {}
    for ni, net in enumerate(networks):
        info = net_info[net]
        for hi, h in enumerate(hours):
            tg = time.time()
            grp = groups[(net, h)]
            safe_path = np.where(grp.valid, grp.path, 0)
            for s0 in range(0, n_states, block):
                s1 = min(n_states, s0 + block)
                d = day_idx[s0:s1]
                T = tday[h][safe_path[None, :, :], d[:, None, None]]
                T = np.where(grp.valid[None], T, np.inf)
                wd = weekdays[d]
                t_arr = h + offset_h + T / 60.0
                fr = info["open_from"][grp.site[None, :, :], wd[:, None, None]]
                to = info["open_to"][grp.site[None, :, :], wd[:, None, None]]
                with np.errstate(invalid="ignore"):
                    open_ = (t_arr >= fr) & (t_arr < to)
                soc = np.broadcast_to(soc_levels[None, :], (s1 - s0, len(soc_levels)))
                res = evaluate_block(grp, T, open_, info["up"][s0:s1], info["wait"][s0:s1], info["sat"][s0:s1], soc, prm)
                acc.add(s0, hi, ni, res)
            timing_groups[f"{net}_h{h:02d}"] = round(time.time() - tg, 1)
            print(f"{net} h{h:02d}: {timing_groups[f'{net}_h{h:02d}']} s", flush=True)
    t_engine = round(time.time() - t, 1)

    prefix = variant if not tag else f"{variant}_{tag}"
    meta = {
        "step": variant,
        "dims": {"state": n_states, "hour": hours, "network": networks, "level": levels.to_dict(orient="records"), "soc": soc_levels.tolist()},
        "rules": RULES, "rule_sums": RULE_SUMS, "causes": CAUSES, "soft_sums": SOFT_SUMS, "soft_m": prm.soft_m,
        "site_keys": {net: list(net_info[net]["sites"]["site_key"]) for net in networks},
        "stratum_labels": ["freight", "other"],
        "stratum_sizes": [int((com["stratum"] == 0).sum()), int((com["stratum"] == 1).sum())],
        "zone_ids": list(origins["zone_id"]),
        "candidate_set_size": {f"{k[0]}_h{k[1]:02d}": float(g.valid.sum(1).mean()) for k, g in groups.items()},
        "bitcarrier": bc_info,
        "energy_col": energy_col,
        "regret_bins": {"time_bin_min": float(x["regret_time_bin_min"]), "energy_bin_kwh": float(x["regret_energy_bin_kwh"])},
        "seconds": {"path_day_times": t_paths, "engine": t_engine, "total": round(time.time() - t0, 1), "by_group": timing_groups},
        "seed": int(x["seed"]),
    }
    outs = save_outputs(prefix, acc, meta, paths)
    out_sites = proc / f"experiment_{prefix}_site_states.parquet"
    site_states_df.to_parquet(out_sites, index=False)
    out_states = proc / f"experiment_{prefix}_states.csv"
    states.to_csv(out_states, index=False)
    levels.to_csv(paths["tables_dir"] / f"table_experiment_{prefix}_levels.csv", index=False)
    write_manifest(
        paths["logs_dir"] / f"run_experiment_{prefix}_manifest.json",
        script="scripts/15_run_feasibility_ranking_experiment.py",
        task=f"Etapa 1: C6 a C8, C19 ({variant})",
        started=started,
        inputs=[Path(__file__), ROOT / "src/routing_ev/experiment_engine.py", *com["inputs"],
                proc / "traffic_hourly_edge_minutes.parquet", proc / "traffic_bitcarrier_day_ratios.parquet",
                proc / "traffic_bitcarrier_day_hour_median_ratio.parquet", proc / "traffic_bitcarrier_corridor_edges.parquet",
                proc / "bogota_drive_edges_directed.parquet"],
        outputs=[*outs, out_sites, out_states, paths["tables_dir"] / f"table_experiment_{prefix}_levels.csv"],
        seed=int(x["seed"]),
        extra={"seconds": meta["seconds"], "n_states": n_states, "levels": meta["dims"]["level"]},
    )
    print(json.dumps(meta["seconds"], ensure_ascii=False))
    return 0


def dominant_site(groups_env, sites_n5: pd.DataFrame, paths_df: pd.DataFrame, cfg: dict, prm: Params) -> int:
    """Sitio "dominante" del envío: el más elegido por la compuesta nominal con SoC = fracción utilizable."""
    grp = groups_env
    soc = float(cfg["before_after"]["dominant_rule_soc"])
    T = np.where(grp.valid, paths_df["time_ff_min"].to_numpy()[np.where(grp.valid, grp.path, 0)], np.inf)
    margin = soc - grp.E / prm.battery_kwh - prm.soc_reserve
    ok = grp.valid & (margin >= 0)
    score = T + prm.w_energy * grp.E + prm.w_risk * np.maximum(0.0, prm.risk_margin - margin)
    from routing_ev.experiment_engine import lex_argmin  # noqa: PLC0415
    k = lex_argmin(ok, score, T, grp.E, prm.tie_tol)
    chosen = grp.site[np.arange(grp.site.shape[0]), k][ok.any(1)]
    counts = np.bincount(chosen, minlength=len(sites_n5))
    return int(np.argmax(counts))


def envio_states(s3: dict, n_states: int, seed: int, J: int, dom: int, draw_order: list[int]) -> dict[str, np.ndarray]:
    """Estados del Monte Carlo del envío (03) con su mismo flujo de números aleatorios.

    03 sortea, por estado: SoC uniforme, multiplicador lognormal recortado, una uniforme por sitio para
    la caída (acoplada al SoC), a veces una elección y una uniforme del sitio dominante, y una espera
    gamma por sitio. Recorre los sitios en el orden de sus nombres en el envío (draw_order, del TOML).
    Con ese orden y la misma semilla, S3 usa los mismos estados que S2 y S2b (números aleatorios
    comunes). Devuelve índices locales de la red N5.
    """
    rng = np.random.default_rng(seed)
    sigma = float(s3["traffic_lognormal_sigma"])
    lo_m, hi_m = (float(v) for v in s3["traffic_clip"])
    soc = np.zeros(n_states)
    mult = np.zeros(n_states)
    down_mask = np.zeros((n_states, J), dtype=bool)
    waits = np.zeros((n_states, J))
    for s in range(n_states):
        soc[s] = rng.uniform(*[float(v) for v in s3["soc_uniform"]])
        mult[s] = np.clip(rng.lognormal(mean=0.0, sigma=sigma), lo_m, hi_m)
        p_out = float(s3["outage_base"]) + (float(s3["outage_low_soc_extra"]) if soc[s] < float(s3["low_soc_threshold"]) else 0.0)
        down = [j for j in draw_order if rng.random() < p_out]
        if len(down) == J:
            down.remove(int(rng.choice(down)))
        if dom not in down and rng.random() < float(s3["dominant_extra_outage"]):
            down.append(dom)
        w = rng.gamma(shape=float(s3["wait_gamma_shape"]), scale=float(s3["wait_gamma_scale_min"]), size=J)
        w_site = np.zeros(J)
        w_site[draw_order] = w
        w_site[dom] += float(s3["dominant_wait_extra_min"])
        down_mask[s, down] = True
        waits[s] = w_site
    return {"soc": soc, "mult": mult, "down": down_mask, "wait": waits}


def run_envio_like(cfg: dict, step: str) -> int:
    t0 = time.time()
    started = datetime.now(timezone.utc)
    x = cfg["experiment"]
    sc = cfg["before_after"][step]
    s3 = cfg["before_after"]["S3"]
    com = load_common(cfg)
    paths = com["paths"]
    prm = params_from(cfg)
    origins, paths_df = com["origins"], com["paths_df"]
    n_o = len(origins)
    sites = com["sites"].loc[com["sites"]["network"].eq("N5")].reset_index(drop=True)
    acts = com["actions"].loc[com["actions"]["scheme"].eq("envio_s3s4") & com["actions"]["network"].eq("N5")]
    grp = build_groups(acts, paths_df, sites, n_o, "energy_flat_kwh", "p_s_kw")[("N5", -1)]
    dom = dominant_site(grp, sites, paths_df, cfg, prm)
    n_states = int(sc["n_states"])
    J = len(sites)
    c_s = sites["c_s"].to_numpy().astype(np.int64)
    local = {key: j for j, key in enumerate(sites["site_key"])}
    draw_keys = [str(k) for k in s3["envio_draw_order"]]
    if sorted(draw_keys) != sorted(local):
        raise ValueError("[before_after.S3].envio_draw_order debe listar una vez cada sitio de N5")
    draw_order = [local[k] for k in draw_keys]
    # S3 y S4 comparten los estados del envío (semilla de S3): SoC y caídas de S3; multiplicador y esperas en los dos.
    env = envio_states(s3, n_states, int(s3["seed"]), J, dom, draw_order)
    mult = env["mult"]
    up = np.ones((n_states, 1, J), dtype=bool)
    wait = np.zeros((n_states, 1, J))
    if step == "S3":
        soc = env["soc"][:, None]
        up[:, 0] = ~env["down"]
        wait[:, 0] = np.where(up[:, 0], env["wait"], np.nan)
        soc_levels = None
    else:
        # S4: cambian solo las fallas (independientes por conector, q base; flujo propio con [before_after.S4].failure_seed)
        # y el SoC (factor de diseño). Tráfico y esperas son los de S3, estado por estado.
        soc_levels = np.array([float(b) for b in x["soc_levels"]])
        soc = np.broadcast_to(soc_levels[None, :], (n_states, len(soc_levels))).copy()
        q = float(x["q_base"])
        max_c = int(c_s.max())
        rng_f = np.random.default_rng(int(sc["failure_seed"]))
        u = rng_f.random((n_states, J, max_c))
        works = (u >= q) & (np.arange(max_c)[None, None, :] < c_s[None, :, None])
        up[:, 0] = works.any(2)
        wait[:, 0] = np.where(up[:, 0], env["wait"], np.nan)
    sat = np.zeros_like(up)
    T_ff = np.where(grp.valid, paths_df["time_ff_min"].to_numpy()[np.where(grp.valid, grp.path, 0)], np.inf)
    acc = Accumulator(
        n_states, [-1], ["N5"], 1, soc.shape[1], n_o, J, com["stratum"], prm.soft_m, 0,
        float(x["regret_time_bin_min"]), int(x["regret_time_bins"]), float(x["regret_energy_bin_kwh"]), int(x["regret_energy_bins"]),
    )
    block = int(x["state_block"])
    for s0 in range(0, n_states, block):
        s1 = min(n_states, s0 + block)
        T = T_ff[None] * mult[s0:s1, None, None]
        res = evaluate_block(grp, T, None, up[s0:s1], wait[s0:s1], sat[s0:s1], soc[s0:s1], prm)
        acc.add(s0, 0, 0, res)
    keys = np.array(sites["site_key"])
    states = pd.DataFrame({
        "state": np.arange(n_states), "traffic_multiplier": mult, "sites_down": (~up[:, 0]).sum(1),
        "sites_down_keys": [";".join(keys[~row]) for row in up[:, 0]],
        "mean_available_wait_min": [float(np.mean(w[r])) if r.any() else np.nan for w, r in zip(wait[:, 0], up[:, 0])],
    })
    if step == "S3":
        states["soc"] = soc[:, 0]
    seeds = {"envio_states_seed": int(s3["seed"])}
    if step == "S4":
        seeds["failure_seed"] = int(sc["failure_seed"])
    meta = {
        "step": step,
        "description": sc["description"],
        "dims": {"state": n_states, "hour": [-1], "network": ["N5"], "level": [{"level": 0, "q": float(x["q_base"]) if step == "S4" else None, "rho": None}],
                 "soc": soc_levels.tolist() if soc_levels is not None else "U(0,22; 0,85) por estado"},
        "rules": RULES, "rule_sums": RULE_SUMS, "causes": CAUSES, "soft_sums": SOFT_SUMS, "soft_m": prm.soft_m,
        "site_keys": {"N5": list(sites["site_key"])},
        "dominant_site": sites["site_key"].iloc[dom],
        "stratum_labels": ["freight", "other"],
        "zone_ids": list(origins["zone_id"]),
        "candidate_set_size_mean": float(grp.valid.sum(1).mean()),
        "seconds": round(time.time() - t0, 1),
        "seed": int(s3["seed"]),
        "seeds": seeds,
        "envio_draw_order": draw_keys,
    }
    outs = save_outputs(step, acc, meta, paths)
    out_states = paths["processed_dir"] / f"experiment_{step}_states.csv"
    states.to_csv(out_states, index=False)
    write_manifest(
        paths["logs_dir"] / f"run_experiment_{step}_manifest.json",
        script="scripts/15_run_feasibility_ranking_experiment.py",
        task=f"Etapa 1: C13 ({step}, motor nuevo)",
        started=started,
        inputs=[Path(__file__), ROOT / "src/routing_ev/experiment_engine.py", *com["inputs"]],
        outputs=[*outs, out_states],
        seed=int(s3["seed"]),
        extra={"seconds": meta["seconds"], "dominant_site": meta["dominant_site"], "seeds": seeds, "envio_draw_order": draw_keys},
    )
    print(json.dumps({"step": step, "seconds": meta["seconds"], "dominant": meta["dominant_site"]}, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paso", choices=["S5", "S3", "S4", "D25"], default="S5")
    parser.add_argument("--n-states", type=int, default=None, help="Solo para pruebas; la corrida registrada usa el TOML.")
    parser.add_argument("--tag", default="", help="Sufijo de las salidas (pruebas).")
    args = parser.parse_args(argv)
    cfg = load_config()
    if args.paso in ("S5", "D25"):
        n = int(args.n_states or cfg["experiment"]["n_states"])
        return run_s5(cfg, n, args.tag, args.paso)
    return run_envio_like(cfg, args.paso)


if __name__ == "__main__":
    raise SystemExit(main())
