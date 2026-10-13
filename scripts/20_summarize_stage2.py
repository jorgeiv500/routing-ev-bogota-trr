"""Tablas de la etapa 2 (C13, C18, C9 y D22; especificación de la fase 2, secciones 9, 9b, 10 y 12).

Lee las sumas por estado de 15 (S5) y de 19 (descomposición, corridas principales y sensibilidad) y
calcula, con bootstrap pareado sobre estados (los mismos remuestreos de 16 para todo):
- Descomposición de S4 a S5 en N5: las 16 combinaciones, la cadena S4' -> S4a -> S4b -> S4c -> S4d (= S5-N5),
  el efecto de cada ingrediente solo sobre S4' y su valor de Shapley (promedio de sus efectos marginales
  sobre los 24 órdenes), con causa del vacío y regla ganadora en T+W.
- RQ1 con las dos variantes de demanda (fija de la etapa 1 y adaptada a los conectores que funcionan).
- RQ3: por demanda, red, nivel (q, rho), SoC, régimen y regla: abstenciones, varamientos, búsquedas sin
  opción o agotadas y llegadas fallidas por 1.000 decisiones totales de la celda (mismo denominador para
  los regímenes); proporción de decisiones que terminan cargando; tiempo realizado hasta empezar a cargar
  y energía sobre las decisiones que cargan; diferencias pareadas entre regímenes (tiempo y energía sobre
  las decisiones que cargan con los dos; tasas sobre todas las decisiones).
- C9: tabla larga de la sensibilidad uno a uno y tabla resumen con el rango de cada métrica principal.
- D22: probabilidad de conjunto vacío por UTAM (SoC 0,20 y todos, nivel base) con IC por UTAM y
  geometría para el mapa; criticidad por retiro de un sitio (vacíos y T+W de min(T+W) con información
  completa), cinco sitios más críticos por red.
Salidas en [paths_r1].tables_dir. Semilla del bootstrap en [experiment.bootstrap].
"""

from __future__ import annotations

from datetime import datetime, timezone
from itertools import permutations
from math import factorial
from pathlib import Path
import importlib.util
import json
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402

_spec = importlib.util.spec_from_file_location("sum16", ROOT / "scripts" / "16_summarize_rq1_rq2.py")
sum16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sum16)

CAUSE_ORDER = ["battery", "closed", "down", "saturated", "wait"]
RULE_LABEL = {"fastest": "fastest-feasible", "energy": "energy-feasible", "nearest": "nearest-feasible", "min_tw": "min(T+W)-feasible",
              "composite": "compuesta", "replenish": "tiempo para reponer"}


def _soc_sel(socs: list[float]) -> list[tuple[str, list[int]]]:
    return [(f"{b:.2f}", [j]) for j, b in enumerate(socs)] + [("todos", list(range(len(socs))))]


# --------------------------------------------------------------------------------------------
# Descomposición de S4 a S5
# --------------------------------------------------------------------------------------------

def decomposition(proc: Path, cfg: dict, boot) -> dict[str, pd.DataFrame]:
    dc = cfg["stage2"]["decomposition"]
    factors = list(dc["chain_order"])
    letters = [f[0] for f in factors]
    codes = ["".join(f"{l}{b}" for l, b in zip(letters, bits)) for bits in np.ndindex(*(2,) * len(factors))]
    data = {}
    for code in codes:
        a = dict(np.load(proc / f"stage2_decomp_{code}_state_sums.npz"))
        m = json.loads((proc / f"stage2_decomp_{code}_meta.json").read_text(encoding="utf-8"))
        data[code] = (a, m)
    # Por combinación: vacíos por 100 decisiones (IC), causas por 100, T+W por regla y regla ganadora.
    rows, emp_cols, dec_cols = [], [], []
    for code in codes:
        a, m = data[code]
        dec = a["n_dec"][:, :, 0, 0].sum((1, 2))
        emp = dec - a["n_nonempty"][:, :, 0, 0].sum((1, 2))
        emp_cols.append(100 * emp)
        dec_cols.append(dec)
    p, lo, hi = boot.ratio(np.column_stack(emp_cols), np.column_stack(dec_cols))
    for i, code in enumerate(codes):
        a, m = data[code]
        flags = {f: int(code[2 * k + 1]) for k, f in enumerate(factors)}
        ec = a["empty_cause"][:, :, 0, 0].sum((0, 1, 2))
        dec = a["n_dec"][:, :, 0, 0].sum()
        ne = a["n_nonempty"][:, :, 0, 0].sum()
        R = a["rule"][:, :, 0, 0].sum((0, 1, 2))
        row = {"code": code, **{f"with_{f}": v for f, v in flags.items()}, "states": a["n_dec"].shape[0], "decisions": float(dec),
               "empty_per_100": p[i], "empty_per_100_ci_lo": lo[i], "empty_per_100_ci_hi": hi[i]}
        for ci, c in enumerate(m["causes"]):
            row[f"empty_{c}_per_100"] = 100 * ec[ci] / dec
            row[f"empty_{c}_share"] = ec[ci] / ec.sum() if ec.sum() > 0 else np.nan
        tw = {}
        for ri, rule in enumerate(m["rules"]):
            tw[rule] = R[ri, m["rule_sums"].index("TW")] / ne
            row[f"TW_{rule}_min"] = tw[rule]
            row[f"E_{rule}_kwh"] = R[ri, m["rule_sums"].index("E")] / ne
        row["winner_TW_rule"] = min(tw, key=tw.get)
        row["composite_minus_min_tw_min"] = tw["composite"] - tw["min_tw"]
        rows.append(row)
    combos = pd.DataFrame(rows)
    # Cadena en el orden del encargo, efectos solos y Shapley, con IC (mismos remuestreos).
    W = boot.w
    rate = {}
    for code in codes:
        a, _ = data[code]
        dec = a["n_dec"][:, :, 0, 0].sum((1, 2))
        emp = dec - a["n_nonempty"][:, :, 0, 0].sum((1, 2))
        rate[code] = (100 * emp.sum() / dec.sum(), 100 * (W @ emp) / (W @ dec))

    def code_of(on: set[str]) -> str:
        return "".join(f"{f[0]}{int(f in on)}" for f in factors)

    def ci(v: np.ndarray) -> tuple[float, float]:
        return float(np.percentile(v, boot.lo)), float(np.percentile(v, boot.hi))

    erows = []
    on: set[str] = set()
    labels = ["S4'", "S4a", "S4b", "S4c", "S4d"]
    prev = code_of(on)
    erows.append({"kind": "cadena", "step": labels[0], "adds": "--", "code": prev, "empty_per_100": rate[prev][0],
                  "ci_lo": ci(rate[prev][1])[0], "ci_hi": ci(rate[prev][1])[1], "change_vs_previous": np.nan, "change_ci_lo": np.nan, "change_ci_hi": np.nan})
    for k, f in enumerate(factors):
        on = on | {f}
        cur = code_of(on)
        d = rate[cur][1] - rate[prev][1]
        erows.append({"kind": "cadena", "step": labels[k + 1], "adds": f, "code": cur, "empty_per_100": rate[cur][0], "ci_lo": ci(rate[cur][1])[0],
                      "ci_hi": ci(rate[cur][1])[1], "change_vs_previous": rate[cur][0] - rate[prev][0], "change_ci_lo": ci(d)[0], "change_ci_hi": ci(d)[1]})
        prev = cur
    base = code_of(set())
    for f in factors:
        cur = code_of({f})
        d = rate[cur][1] - rate[base][1]
        erows.append({"kind": "solo sobre S4'", "step": f"S4' + {f}", "adds": f, "code": cur, "empty_per_100": rate[cur][0], "ci_lo": ci(rate[cur][1])[0],
                      "ci_hi": ci(rate[cur][1])[1], "change_vs_previous": rate[cur][0] - rate[base][0], "change_ci_lo": ci(d)[0], "change_ci_hi": ci(d)[1]})
    full = code_of(set(factors))
    for f in factors:
        cur = code_of(set(factors) - {f})
        d = rate[full][1] - rate[cur][1]
        erows.append({"kind": "quitado de S5-N5", "step": f"S5-N5 sin {f}", "adds": f, "code": cur, "empty_per_100": rate[cur][0], "ci_lo": ci(rate[cur][1])[0],
                      "ci_hi": ci(rate[cur][1])[1], "change_vs_previous": rate[full][0] - rate[cur][0], "change_ci_lo": ci(d)[0], "change_ci_hi": ci(d)[1]})
    n_orders = factorial(len(factors))
    for f in factors:
        pt, bt = 0.0, np.zeros(W.shape[0])
        for order in permutations(factors):
            before = set(order[: order.index(f)])
            c1, c0 = code_of(before | {f}), code_of(before)
            pt += (rate[c1][0] - rate[c0][0]) / n_orders
            bt += (rate[c1][1] - rate[c0][1]) / n_orders
        erows.append({"kind": "Shapley", "step": f"Shapley {f}", "adds": f, "code": "--", "empty_per_100": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                      "change_vs_previous": pt, "change_ci_lo": ci(bt)[0], "change_ci_hi": ci(bt)[1],
                      "share_of_total_change": pt / (rate[full][0] - rate[base][0])})
    effects = pd.DataFrame(erows)
    return {"combos": combos, "effects": effects}


# --------------------------------------------------------------------------------------------
# RQ1 con las dos variantes de demanda
# --------------------------------------------------------------------------------------------

def rq1_demand(proc: Path, boot) -> dict[str, pd.DataFrame]:
    af, mf = sum16.load(proc, "S5")
    aa, ma = _load_s2(proc, "main_adaptive")
    nets, socs, levels = mf["dims"]["network"], mf["dims"]["soc"], mf["dims"]["level"]
    if ma["dims"]["level"] != levels or ma["dims"]["network"] != nets:
        raise RuntimeError("La corrida adaptativa no tiene los mismos niveles o redes que S5")
    rows, nf, df_, na, da = [], [], [], [], []
    for n, net in enumerate(nets):
        for li, lv in enumerate(levels):
            for hlab, hsel in [(str(h), [i]) for i, h in enumerate(mf["dims"]["hour"])] + [("todas", list(range(len(mf["dims"]["hour"]))))]:
                for blab, bsel in _soc_sel(socs):
                    rows.append({"network": net, "level": li, "q": lv["q"], "rho": lv["rho"], "hour": hlab, "soc": blab})
                    for arr, nl, dl in ((af, nf, df_), (aa, na, da)):
                        dec = arr["n_dec"][:, hsel][:, :, n, li][:, :, bsel].sum((1, 2))
                        emp = dec - arr["n_nonempty"][:, hsel][:, :, n, li][:, :, bsel].sum((1, 2))
                        nl.append(100 * emp)
                        dl.append(dec)
    NF, DF, NA, DA = (np.column_stack(x) for x in (nf, df_, na, da))
    pf, lf, hf = boot.ratio(NF, DF)
    pa, la, ha = boot.ratio(NA, DA)
    pdif, ldif, hdif = boot.diff_ratio(NA, DA, NF, DF)
    t = pd.DataFrame(rows)
    t["p_empty_fixed_pct"], t["fixed_ci_lo"], t["fixed_ci_hi"] = pf, lf, hf
    t["p_empty_adaptive_pct"], t["adaptive_ci_lo"], t["adaptive_ci_hi"] = pa, la, ha
    t["adaptive_minus_fixed_pp"], t["diff_ci_lo"], t["diff_ci_hi"] = pdif, ldif, hdif
    causes = sum16.rq1_tables(aa, ma, boot)["causes"].assign(demand="adaptive")
    return {"rq1": t, "causes_adaptive": causes}


def _load_s2(proc: Path, prefix: str) -> tuple[dict, dict]:
    a = dict(np.load(proc / f"stage2_{prefix}_rq12_state_sums.npz"))
    m = json.loads((proc / f"stage2_{prefix}_rq12_meta.json").read_text(encoding="utf-8"))
    return a, m


# --------------------------------------------------------------------------------------------
# RQ3
# --------------------------------------------------------------------------------------------

def rq3_tables(proc: Path, prefix: str, boot, demand_label: str) -> dict[str, pd.DataFrame]:
    r = dict(np.load(proc / f"stage2_{prefix}_rq3.npz"))
    m = json.loads((proc / f"stage2_{prefix}_meta.json").read_text(encoding="utf-8"))
    S = m["rq3_sums"]
    nets, socs, levels, rrs = m["dims"]["network"], m["dims"]["soc"], m["dims"]["level"], m["regime_rule_pairs"]
    X = r["rq3"]  # (S, N, L, B, RR, M)
    rows, nums, dens = [], [], []
    per1000 = ["abstain", "stranded", "no_option", "exhausted", "failed_arrivals"]
    for n, net in enumerate(nets):
        for li, lv in enumerate(levels):
            for blab, bsel in _soc_sel(socs):
                for k, rr in enumerate(rrs):
                    reg, rule = rr.split("|")
                    sub = X[:, n, li][:, bsel][:, :, k].sum(1)  # (S, M)
                    base = {"demand": demand_label, "network": net, "level": li, "q": lv["q"], "rho": lv["rho"], "soc": blab, "regime": reg, "rule": rule,
                            "decisions": float(sub[:, S.index("dec")].sum()), "charged_decisions": float(sub[:, S.index("charged")].sum())}
                    for name in per1000:
                        rows.append({**base, "metric": f"{name}_per_1000"}); nums.append(1000 * sub[:, S.index(name)]); dens.append(sub[:, S.index("dec")])
                    rows.append({**base, "metric": "no_charge_per_1000"})
                    nums.append(1000 * (sub[:, S.index("dec")] - sub[:, S.index("charged")])); dens.append(sub[:, S.index("dec")])
                    rows.append({**base, "metric": "charged_pct"}); nums.append(100 * sub[:, S.index("charged")]); dens.append(sub[:, S.index("dec")])
                    rows.append({**base, "metric": "charged_after_fail_pct"}); nums.append(100 * sub[:, S.index("charged_after_fail")]); dens.append(sub[:, S.index("dec")])
                    for name, col in (("time_to_charge_min", "time_sum"), ("travel_min", "travel_sum"), ("wait_min", "wait_sum"),
                                      ("recourse_travel_min", "recourse_time_sum"), ("energy_kwh", "energy_sum")):
                        rows.append({**base, "metric": name}); nums.append(sub[:, S.index(col)]); dens.append(sub[:, S.index("charged")])
    p, lo, hi = boot.ratio(np.column_stack(nums), np.column_stack(dens))
    long = pd.DataFrame(rows)
    long["value"], long["ci_lo"], long["ci_hi"] = p, lo, hi
    # Diferencias pareadas entre regímenes.
    PS = m["pair_sums"]
    Y = r["pairs"]  # (S, N, L, B, P, 7)
    drows, n1, d1, n2, d2 = [], [], [], [], []
    for n, net in enumerate(nets):
        for li, lv in enumerate(levels):
            for blab, bsel in _soc_sel(socs):
                for pi, (ra, rb) in enumerate(m["pairs"]):
                    ka, kb = rrs.index(ra), rrs.index(rb)
                    reg_a, rule = ra.split("|")
                    reg_b = rb.split("|")[0]
                    ps = Y[:, n, li][:, bsel][:, :, pi].sum(1)
                    xa = X[:, n, li][:, bsel][:, :, ka].sum(1)
                    xb = X[:, n, li][:, bsel][:, :, kb].sum(1)
                    base = {"demand": demand_label, "network": net, "level": li, "q": lv["q"], "rho": lv["rho"], "soc": blab, "rule": rule,
                            "regime_a": reg_a, "regime_b": reg_b, "both_charged": float(ps[:, PS.index("n_both")].sum())}
                    for name, ca, cb in (("time_to_charge_min", "time_a", "time_b"), ("energy_kwh", "energy_a", "energy_b"), ("wait_min", "wait_a", "wait_b")):
                        drows.append({**base, "metric": f"{name}_a_minus_b_common"})
                        n1.append(ps[:, PS.index(ca)] - ps[:, PS.index(cb)]); d1.append(ps[:, PS.index("n_both")])
                        n2.append(np.zeros(len(ps))); d2.append(np.ones(len(ps)))
                    for name, scale in (("failed_arrivals", 1000), ("stranded", 1000), ("abstain", 1000), ("charged", 100)):
                        drows.append({**base, "metric": f"{name}_{'per_1000' if scale == 1000 else 'pct'}_a_minus_b"})
                        n1.append(scale * xa[:, S.index(name)]); d1.append(xa[:, S.index("dec")])
                        n2.append(scale * xb[:, S.index(name)]); d2.append(xb[:, S.index("dec")])
                    drows.append({**base, "metric": "no_charge_per_1000_a_minus_b"})
                    n1.append(1000 * (xa[:, S.index("dec")] - xa[:, S.index("charged")])); d1.append(xa[:, S.index("dec")])
                    n2.append(1000 * (xb[:, S.index("dec")] - xb[:, S.index("charged")])); d2.append(xb[:, S.index("dec")])
    p, lo, hi = boot.diff_ratio(*(np.column_stack(v) for v in (n1, d1, n2, d2)))
    diffs = pd.DataFrame(drows)
    diffs["value"], diffs["ci_lo"], diffs["ci_hi"] = p, lo, hi
    diffs["significant_95"] = (diffs["ci_lo"] > 0) | (diffs["ci_hi"] < 0)
    # Por hora (nivel base, todos los SoC).
    H = r["rq3_hour"]  # (S, Hh, N, B, RR, M)
    hrows, hn, hd = [], [], []
    for n, net in enumerate(nets):
        for hi_, h in enumerate(m["dims"]["hour"]):
            for k, rr in enumerate(rrs):
                reg, rule = rr.split("|")
                sub = H[:, hi_, n, :, k].sum(1)
                base = {"demand": demand_label, "network": net, "hour": h, "regime": reg, "rule": rule}
                for metric, num, den in (("charged_pct", 100 * sub[:, S.index("charged")], sub[:, S.index("dec")]),
                                         ("failed_arrivals_per_1000", 1000 * sub[:, S.index("failed_arrivals")], sub[:, S.index("dec")]),
                                         ("stranded_per_1000", 1000 * sub[:, S.index("stranded")], sub[:, S.index("dec")]),
                                         ("time_to_charge_min", sub[:, S.index("time_sum")], sub[:, S.index("charged")])):
                    hrows.append({**base, "metric": metric}); hn.append(num); hd.append(den)
    p, lo, hi = boot.ratio(np.column_stack(hn), np.column_stack(hd))
    byh = pd.DataFrame(hrows)
    byh["value"], byh["ci_lo"], byh["ci_hi"] = p, lo, hi
    return {"long": long, "diffs": diffs, "by_hour": byh, "meta": m}


# --------------------------------------------------------------------------------------------
# C9: sensibilidad
# --------------------------------------------------------------------------------------------

def sens_metrics(a12: dict, m12: dict, r3: dict | None, m3: dict | None, boot, lev: int = 0) -> list[dict]:
    """Métricas principales por red (nivel `lev` del arreglo de RQ1 y RQ2; RQ3 en el nivel 0 de su arreglo)."""
    out = []
    nets, socs, rules, rs = m12["dims"]["network"], m12["dims"]["soc"], m12["rules"], m12["rule_sums"]
    b20 = socs.index(0.2)
    for n, net in enumerate(nets):
        dec = a12["n_dec"][:, :, n, lev]
        ne = a12["n_nonempty"][:, :, n, lev]
        items = [("RQ1", "p_empty_all_soc_pct", 100 * (dec - ne).sum((1, 2)), dec.sum((1, 2))),
                 ("RQ1", "p_empty_soc020_pct", 100 * (dec - ne)[:, :, b20].sum(1), dec[:, :, b20].sum(1))]
        ec = a12["empty_cause"][:, :, n, lev].sum((1, 2))  # (S, causes)
        for ci, c in enumerate(m12["causes"]):
            items.append(("RQ1", f"empty_cause_{c}_share_pct", 100 * ec[:, ci], ec.sum(1)))
        R = a12["rule"][:, :, n, lev].sum((1, 2))  # (S, rules, sums)
        den = ne.sum((1, 2))
        for rule in rules:
            items.append(("RQ2", f"TW_{rule}_min", R[:, rules.index(rule), rs.index("TW")], den))
        for rule in ("composite", "fastest", "energy", "replenish"):
            items.append(("RQ2", f"TW_{rule}_minus_min_tw_min", R[:, rules.index(rule), rs.index("TW")] - R[:, rules.index("min_tw"), rs.index("TW")], den))
        items.append(("RQ2", "E_min_tw_minus_energy_kwh", R[:, rules.index("min_tw"), rs.index("E")] - R[:, rules.index("energy"), rs.index("E")], den))
        if r3 is not None:
            S3 = m3["rq3_sums"]
            X = r3["rq3"][:, n, 0].sum(1)  # (S, RR, M)
            for k, rr in enumerate(m3["regime_rule_pairs"]):
                reg, rule = rr.split("|")
                if rule != "min_tw" or reg not in ("static", "availability", "complete"):
                    continue
                items.append(("RQ3", f"{reg}_charged_pct", 100 * X[:, k, S3.index("charged")], X[:, k, S3.index("dec")]))
                items.append(("RQ3", f"{reg}_failed_arrivals_per_1000", 1000 * X[:, k, S3.index("failed_arrivals")], X[:, k, S3.index("dec")]))
                items.append(("RQ3", f"{reg}_stranded_per_1000", 1000 * X[:, k, S3.index("stranded")], X[:, k, S3.index("dec")]))
                items.append(("RQ3", f"{reg}_time_to_charge_min", X[:, k, S3.index("time_sum")], X[:, k, S3.index("charged")]))
            Y = r3["pairs"][:, n, 0].sum(1)  # (S, P, 7)
            PS = m3["pair_sums"]
            for pi, (ra, rb) in enumerate(m3["pairs"]):
                reg_a, rule = ra.split("|")
                reg_b = rb.split("|")[0]
                if rule != "min_tw" or reg_b != "complete" or reg_a not in ("static", "availability"):
                    continue
                items.append(("RQ3", f"{reg_a}_minus_complete_time_common_min", Y[:, pi, PS.index("time_a")] - Y[:, pi, PS.index("time_b")], Y[:, pi, PS.index("n_both")]))
        num = np.column_stack([i[2] for i in items])
        dd = np.column_stack([i[3] for i in items])
        p, lo, hi = boot.ratio(num, dd)
        for (rq, name, _, _), pp, ll, hh in zip(items, p, lo, hi):
            out.append({"network": net, "rq": rq, "metric": name, "value": pp, "ci_lo": ll, "ci_hi": hh, "_num": None})
        # Regla ganadora en T+W (RQ2).
        tw = {rule: R[:, rules.index(rule), rs.index("TW")].sum() / den.sum() for rule in rules}
        out.append({"network": net, "rq": "RQ2", "metric": "winner_TW_rule", "value": min(tw, key=tw.get), "ci_lo": np.nan, "ci_hi": np.nan, "_num": None})
    return out


def sensitivity(proc: Path, cfg: dict, boot) -> dict[str, pd.DataFrame]:
    a5, m5 = sum16.load(proc, "S5")
    r3b = dict(np.load(proc / "stage2_main_fixed_rq3.npz"))
    m3b = json.loads((proc / "stage2_main_fixed_meta.json").read_text(encoding="utf-8"))
    rows = [{"variant": "base", "group": "base", "status": "q 0,27; rho 0,6; 40 kWh; W 15 min; b_min 0,15; c0 0,24 con FABDEM", **r}
            for r in sens_metrics(a5, m5, r3b, m3b, boot, 0)]
    missing = []
    for var in cfg["stage2"]["sensitivity"]:
        name = var["name"]
        if not (proc / f"stage2_sens_{name}_rq12_state_sums.npz").exists():
            missing.append(name)
            continue
        a, m = _load_s2(proc, f"sens_{name}")
        r3 = dict(np.load(proc / f"stage2_sens_{name}_rq3.npz"))
        m3 = json.loads((proc / f"stage2_sens_{name}_meta.json").read_text(encoding="utf-8"))
        rows += [{"variant": name, "group": var["group"], "status": var["status"], **r} for r in sens_metrics(a, m, r3, m3, boot, 0)]
    long = pd.DataFrame(rows).drop(columns="_num")
    base = long.loc[long["variant"].eq("base"), ["network", "metric", "value"]].rename(columns={"value": "base_value"})
    long = long.merge(base, on=["network", "metric"], how="left")
    num = pd.to_numeric(long["value"], errors="coerce")
    long["diff_vs_base"] = num - pd.to_numeric(long["base_value"], errors="coerce")
    srows = []
    for (net, metric), g in long.loc[long["variant"].ne("base")].groupby(["network", "metric"], sort=False):
        v = pd.to_numeric(g["value"], errors="coerce")
        bval = long.loc[long["variant"].eq("base") & long["network"].eq(net) & long["metric"].eq(metric), "value"].iloc[0]
        if v.notna().any():
            i_min, i_max = v.idxmin(), v.idxmax()
            srows.append({"network": net, "rq": g["rq"].iloc[0], "metric": metric, "base": bval, "min": v.min(), "variant_min": g.loc[i_min, "variant"],
                          "max": v.max(), "variant_max": g.loc[i_max, "variant"], "range": v.max() - v.min(),
                          "largest_abs_change_variant": g.loc[(v - float(bval)).abs().idxmax(), "variant"]})
        else:
            winners = g["value"].value_counts().to_dict()
            srows.append({"network": net, "rq": g["rq"].iloc[0], "metric": metric, "base": bval, "min": np.nan, "variant_min": "", "max": np.nan,
                          "variant_max": "", "range": np.nan, "largest_abs_change_variant": json.dumps(winners, ensure_ascii=False)})
    return {"long": long, "summary": pd.DataFrame(srows), "missing": missing}


# --------------------------------------------------------------------------------------------
# D22: mapa por UTAM y criticidad
# --------------------------------------------------------------------------------------------

def _normalize_zone(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    match = re.match(r"^(UTAM|UPR)0*(\d+)$", str(value).strip())
    return f"{match.group(1)}{int(match.group(2))}" if match else str(value).strip()


def d22(proc: Path, cfg: dict, boot, origins: pd.DataFrame) -> dict:
    e = dict(np.load(proc / "stage2_main_fixed_extras.npz"))
    m = json.loads((proc / "stage2_main_fixed_meta.json").read_text(encoding="utf-8"))
    nets, socs, hours = m["dims"]["network"], m["dims"]["soc"], m["dims"]["hour"]
    U = e["utam_empty"]  # (S, N, B, O): vacíos sumados sobre las horas, nivel base
    n_h = len(hours)
    b20 = socs.index(0.2)
    rows, nums = [], []
    for n, net in enumerate(nets):
        for o, z in enumerate(m["zone_ids"]):
            for blab, bsel, den in ((f"{socs[b20]:.2f}", [b20], n_h), ("todos", list(range(len(socs))), n_h * len(socs))):
                rows.append({"network": net, "zone_id": z, "soc": blab, "decisions": den * U.shape[0]})
                nums.append(100 * U[:, n, bsel, o].sum(1) / den)
    num = np.column_stack(nums)
    p, lo, hi = boot.ratio(num, np.ones_like(num))
    t = pd.DataFrame(rows)
    t["p_empty_pct"], t["ci_lo"], t["ci_hi"] = p, lo, hi
    wide = t.pivot_table(index="zone_id", columns=["network", "soc"], values=["p_empty_pct", "ci_lo", "ci_hi"], aggfunc="first")
    wide.columns = [f"{v}_{net}_soc{s.replace('.', '')}" for v, net, s in wide.columns]
    wide = wide.reset_index()
    o = origins[["zone_id", "UTAMNombre", "LOCNombre", "freight_stratum", "snap_distance_m"]].copy()
    utab = o.merge(wide, on="zone_id", how="left", validate="one_to_one")
    utam = gpd.read_file(ROOT / cfg["local_inputs"]["utam_shapefile_dir"])
    utam["zone_id"] = utam["UTAM"].map(_normalize_zone)
    geo = utam[["zone_id", "geometry"]].merge(utab, on="zone_id", how="inner", validate="one_to_one").to_crs(4326)
    # Criticidad: retiro de un sitio a la vez (información completa, min(T+W), nivel base).
    C = e["criticality"]  # (S, N, B, Jmax, 4)
    # T+W después menos antes, sobre las decisiones atendidas con y sin el sitio.
    crows, cn1, cd1, cn2, cd2 = [], [], [], [], []
    for n, net in enumerate(nets):
        for j, key in enumerate(m["site_keys"][net]):
            for blab, bsel in (("todos", list(range(len(socs)))), (f"{socs[b20]:.2f}", [b20])):
                c = C[:, n, bsel, j].sum(1)  # (S, 4)
                crows.append({"network": net, "site_key": key, "soc": blab, "metric": "tw_change_common_min"})
                cn1.append(c[:, 3]); cd1.append(c[:, 1]); cn2.append(c[:, 2]); cd2.append(c[:, 1])
    p, lo, hi = boot.diff_ratio(*(np.column_stack(v) for v in (cn1, cd1, cn2, cd2)))
    ct = pd.DataFrame(crows)
    ct["value"], ct["ci_lo"], ct["ci_hi"] = p, lo, hi
    return {"utam_long": t, "utam_wide": utab, "utam_geo": geo, "crit_raw": ct, "meta": m}


def criticality_table(ct: pd.DataFrame, proc: Path, boot, sites: pd.DataFrame) -> pd.DataFrame:
    """Convierte los vacíos después del retiro en cambio por 100 decisiones frente a la red completa (S5, nivel base)."""
    a5, m5 = sum16.load(proc, "S5")
    socs = m5["dims"]["soc"]
    b20 = socs.index(0.2)
    rows, n1, d1, n2, d2 = [], [], [], [], []
    e = dict(np.load(proc / "stage2_main_fixed_extras.npz"))
    m = json.loads((proc / "stage2_main_fixed_meta.json").read_text(encoding="utf-8"))
    C = e["criticality"]
    for n, net in enumerate(m["dims"]["network"]):
        n5 = m5["dims"]["network"].index(net)
        for blab, bsel in (("todos", list(range(len(socs)))), (f"{socs[b20]:.2f}", [b20])):
            dec = a5["n_dec"][:, :, n5, 0][:, :, bsel].sum((1, 2))
            emp = dec - a5["n_nonempty"][:, :, n5, 0][:, :, bsel].sum((1, 2))
            for j, key in enumerate(m["site_keys"][net]):
                after = C[:, n, bsel, j, 0].sum(1)
                rows.append({"network": net, "site_key": key, "soc": blab})
                n1.append(100 * after); d1.append(dec); n2.append(100 * emp); d2.append(dec)
    p, lo, hi = boot.diff_ratio(*(np.column_stack(v) for v in (n1, d1, n2, d2)))
    t = pd.DataFrame(rows)
    t["empty_change_per_100"], t["empty_ci_lo"], t["empty_ci_hi"] = p, lo, hi
    tw = ct.loc[ct["metric"].eq("tw_change_common_min"), ["network", "site_key", "soc", "value", "ci_lo", "ci_hi"]].rename(
        columns={"value": "tw_change_common_min", "ci_lo": "tw_ci_lo", "ci_hi": "tw_ci_hi"})
    t = t.merge(tw, on=["network", "site_key", "soc"], how="left")
    # Cuota de selecciones de min(T+W) por sitio en S5 (nivel base, todas las horas y SoC).
    share = []
    for _, r in t.iterrows():
        n5 = m5["dims"]["network"].index(r["network"])
        keys = m5["site_keys"][r["network"]]
        cnt = a5["site_counts"][:, n5, 0, :, m5["rules"].index("min_tw"), : len(keys)].sum((0, 1)).astype(float)
        share.append(100 * cnt[keys.index(r["site_key"])] / cnt.sum())
    t["min_tw_selection_share_pct"] = share
    info = sites[["site_key", "site_name", "c_s", "p_s_kw", "p_s_status", "hours_text", "hours_status"]]
    t = t.merge(info, on="site_key", how="left")
    t["rank_in_network"] = t.groupby(["network", "soc"])["empty_change_per_100"].rank(ascending=False, method="first").astype(int)
    t["top5"] = t["rank_in_network"] <= 5
    return t.sort_values(["network", "soc", "rank_in_network"]).reset_index(drop=True)


M21_REG_METRICS = ["charged_pct", "failed_arrivals_per_1000", "stranded_per_1000", "no_option_per_1000", "exhausted_per_1000",
                   "abstain_per_1000", "time_to_charge_min", "wait_min"]
M21_DIFF_METRICS = ["time_to_charge_min_a_minus_b_common", "wait_min_a_minus_b_common", "charged_pct_a_minus_b",
                    "failed_arrivals_per_1000_a_minus_b", "stranded_per_1000_a_minus_b"]


def m21_table(proc: Path, boot) -> pd.DataFrame:
    """Hallazgo M2-1: availability_functional frente a static, static_rank_only, availability y complete. Nivel base,
    min(T+W), todos los SoC, demanda fija y adaptada. Formato largo: filas de régimen (comparison vacío) y filas de
    diferencia pareada a menos b. "stranded" es la búsqueda sin servicio (unserved detour)."""
    out = []
    for demand in ("fixed", "adaptive"):
        t = rq3_tables(proc, f"m21_{demand}", boot, demand)
        lg = t["long"].query("level == 0 and soc == 'todos' and rule == 'min_tw' and metric in @M21_REG_METRICS")
        out.append(lg.assign(regime_a=lg["regime"], regime_b="", n_common=np.nan)[
            ["demand", "network", "q", "rho", "rule", "regime_a", "regime_b", "metric", "value", "ci_lo", "ci_hi", "decisions", "n_common"]])
        df = t["diffs"].query("level == 0 and soc == 'todos' and rule == 'min_tw' and metric in @M21_DIFF_METRICS")
        out.append(df.assign(decisions=np.nan, n_common=df["both_charged"])[
            ["demand", "network", "q", "rho", "rule", "regime_a", "regime_b", "metric", "value", "ci_lo", "ci_hi", "decisions", "n_common"]])
    res = pd.concat(out, ignore_index=True)
    res["metric"] = res["metric"].str.replace("stranded", "unserved_detours", regex=False)
    return res


def main_m21() -> int:
    """Solo la tabla de M2-1 (no recalcula las demás tablas de la etapa 2)."""
    started = datetime.now(timezone.utc)
    cfg = load_config()
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    bcfg = cfg["experiment"]["bootstrap"]
    boot = sum16.Boot(int(cfg["experiment"]["n_states"]), int(bcfg["n"]), int(bcfg["seed"]), float(bcfg["confidence"]))
    out = tables / "table_rq3_availability_functional.csv"
    m21_table(proc, boot).to_csv(out, index=False)
    inputs = [Path(__file__)] + [proc / f"stage2_m21_{d}_{k}" for d in ("fixed", "adaptive") for k in ("rq3.npz", "meta.json")]
    write_manifest(paths["logs_dir"] / "summarize_m21_manifest.json", script="scripts/20_summarize_stage2.py --solo m21",
                   task="Hallazgo M2-1: régimen availability_functional (RQ3, nivel base, min(T+W))", started=started,
                   inputs=inputs, outputs=[out], seed=int(bcfg["seed"]), extra={"bootstrap": bcfg})
    return 0


def main() -> int:
    if "--solo" in sys.argv:
        if sys.argv[sys.argv.index("--solo") + 1] != "m21":
            raise SystemExit("--solo solo acepta m21")
        return main_m21()
    started = datetime.now(timezone.utc)
    cfg = load_config()
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    bcfg = cfg["experiment"]["bootstrap"]
    boot = sum16.Boot(int(cfg["experiment"]["n_states"]), int(bcfg["n"]), int(bcfg["seed"]), float(bcfg["confidence"]))
    outputs, inputs = [], [Path(__file__)]

    def save(df: pd.DataFrame, name: str) -> None:
        df.to_csv(tables / name, index=False)
        outputs.append(tables / name)

    origins = pd.read_csv(proc / "bogota_origin_nodes.csv")
    sites = pd.read_csv(proc / "charger_sites_r1.csv")
    dec = decomposition(proc, cfg, boot)
    save(dec["combos"], "table_s4_s5_decomposition_combos.csv")
    save(dec["effects"], "table_s4_s5_decomposition_effects.csv")
    rq1 = rq1_demand(proc, boot)
    save(rq1["rq1"], "table_rq1_demand_bounds.csv")
    save(rq1["causes_adaptive"], "table_rq1_empty_causes_adaptive.csv")
    r3f = rq3_tables(proc, "main_fixed", boot, "fixed")
    r3a = rq3_tables(proc, "main_adaptive", boot, "adaptive")
    save(pd.concat([r3f["long"], r3a["long"]], ignore_index=True), "table_rq3_regimes.csv")
    save(pd.concat([r3f["diffs"], r3a["diffs"]], ignore_index=True), "table_rq3_regime_differences.csv")
    save(pd.concat([r3f["by_hour"], r3a["by_hour"]], ignore_index=True), "table_rq3_regimes_by_hour.csv")
    sens = sensitivity(proc, cfg, boot)
    save(sens["long"], "table_c9_sensitivity_long.csv")
    save(sens["summary"], "table_c9_sensitivity_summary.csv")
    d = d22(proc, cfg, boot, origins)
    save(d["utam_long"], "table_d22_empty_by_utam_long.csv")
    save(d["utam_wide"], "table_d22_empty_by_utam.csv")
    geo_path = tables / "table_d22_empty_by_utam.geojson"
    if geo_path.exists():
        geo_path.unlink()
    d["utam_geo"].to_file(geo_path, driver="GeoJSON")
    outputs.append(geo_path)
    crit = criticality_table(d["crit_raw"], proc, boot, sites)
    save(crit, "table_d22_site_criticality.csv")
    for pref in ["S5"]:
        inputs += [proc / f"experiment_{pref}_state_sums.npz", proc / f"experiment_{pref}_meta.json"]
    inputs += sorted(proc.glob("stage2_*.npz")) + sorted(proc.glob("stage2_*meta.json"))
    write_manifest(
        paths["logs_dir"] / "summarize_stage2_manifest.json",
        script="scripts/20_summarize_stage2.py",
        task="Etapa 2: descomposición S4-S5, RQ1 con dos demandas, RQ3, C9 y D22",
        started=started,
        inputs=inputs,
        outputs=outputs,
        seed=int(bcfg["seed"]),
        extra={"bootstrap": bcfg, "sensitivity_missing": sens["missing"]},
    )
    print(dec["effects"].to_string(index=False))
    if sens["missing"]:
        print("Variantes sin corrida:", sens["missing"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
