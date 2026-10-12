"""Tablas de RQ1, RQ2, C7, diagnóstico y convergencia (etapa 1; especificación 6 a 8).

Lee las sumas por estado de 15 (experiment_S5_state_sums.npz y su meta) y calcula, con bootstrap
pareado sobre estados (los mismos remuestreos para todas las reglas, redes, niveles y SoC):

- RQ1: probabilidad de conjunto factible vacío por red, nivel (q, rho), hora, SoC y estrato de
  carga; descomposición de la causa del vacío; diferencia entre estratos.
- RQ2 (nivel base): métricas de cada regla sobre el mismo conjunto factible; regret pareado frente a
  min(T+W) y frente a energy-feasible (media, P95 de los histogramas, proporción > 0); regla que
  gana en tiempo y diferencia de cada regla con la compuesta; frontera tiempo-energía; concentración
  por sitio (Herfindahl y sitio más usado).
- C7: penalización suave con M de [experiment].soft_penalty_m frente al filtro duro y al diagnóstico.
- Diagnóstico unfiltered fastest: selecciones inviables por causa.
- Convergencia con los primeros n estados de [experiment].convergence_states.
- D25 (si existe experiment_D25_state_sums.npz): compatibilidad CCS frente a GB/T en DC2025.
Salidas en [paths_r1].tables_dir. Semilla del bootstrap en [experiment.bootstrap].
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402


class Boot:
    """Bootstrap pareado: una matriz de pesos multinomiales (remuestreos x estados) para todo."""

    def __init__(self, n_states: int, n_boot: int, seed: int, conf: float):
        rng = np.random.default_rng(seed)
        self.w = rng.multinomial(n_states, np.full(n_states, 1.0 / n_states), size=n_boot).astype(np.float64)
        self.lo = 100 * (1 - conf) / 2
        self.hi = 100 - self.lo

    def ratio(self, num: np.ndarray, den: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """num, den: (estados, celdas). Devuelve punto, límite inferior y superior por celda."""
        with np.errstate(invalid="ignore", divide="ignore"):
            point = num.sum(0) / den.sum(0)
            boot = (self.w @ num) / (self.w @ den)
        return point, np.nanpercentile(boot, self.lo, axis=0), np.nanpercentile(boot, self.hi, axis=0)

    def diff_ratio(self, num1, den1, num2, den2):
        with np.errstate(invalid="ignore", divide="ignore"):
            point = num1.sum(0) / den1.sum(0) - num2.sum(0) / den2.sum(0)
            boot = (self.w @ num1) / (self.w @ den1) - (self.w @ num2) / (self.w @ den2)
        return point, np.nanpercentile(boot, self.lo, axis=0), np.nanpercentile(boot, self.hi, axis=0)


def hist_quantile(hist: np.ndarray, bin_width: float, q: float) -> tuple[float, float]:
    """Cuantil q de un histograma de clases [k w, (k+1) w): devuelve los dos bordes de su clase."""
    total = hist.sum()
    if total == 0:
        return float("nan"), float("nan")
    cum = np.cumsum(hist)
    idx = int(np.searchsorted(cum, q * total))
    return idx * bin_width, (idx + 1) * bin_width


def load(proc: Path, prefix: str) -> tuple[dict, dict]:
    arr = dict(np.load(proc / f"experiment_{prefix}_state_sums.npz"))
    meta = json.loads((proc / f"experiment_{prefix}_meta.json").read_text(encoding="utf-8"))
    return arr, meta


def soc_cells(arr_s: np.ndarray, socs: list[float]) -> list[tuple[str, np.ndarray]]:
    """(etiqueta, arreglo sumado sobre las celdas de SoC elegidas). arr_s tiene el SoC en el último eje."""
    out = [(f"{b:.2f}", arr_s[..., j]) for j, b in enumerate(socs)]
    out.append(("todos", arr_s.sum(-1)))
    return out


def rq1_tables(a: dict, m: dict, boot: Boot) -> dict[str, pd.DataFrame]:
    nets, hours, socs = m["dims"]["network"], m["dims"]["hour"], m["dims"]["soc"]
    levels = m["dims"]["level"]
    S = a["n_dec"].shape[0]
    rows, num_cols, den_cols = [], [], []
    for n, net in enumerate(nets):
        for li, lv in enumerate(levels):
            for hlab, hsel in [(str(h), [i]) for i, h in enumerate(hours)] + [("todas", list(range(len(hours))))]:
                for blab, bsel in [(f"{b:.2f}", [j]) for j, b in enumerate(socs)] + [("todos", list(range(len(socs))))]:
                    dec = a["n_dec"][:, hsel][:, :, n, li][:, :, bsel].sum((1, 2))
                    emp = dec - a["n_nonempty"][:, hsel][:, :, n, li][:, :, bsel].sum((1, 2))
                    est = a["empty_stratum"][:, hsel][:, :, n, li][:, :, bsel].sum((1, 2))  # (S, 2)
                    dst = a["dec_stratum"][:, hsel][:, :, n, li][:, :, bsel].sum((1, 2))
                    for slab, num, den in [("todos", emp, dec), (m["stratum_labels"][0], est[:, 0], dst[:, 0]), (m["stratum_labels"][1], est[:, 1], dst[:, 1])]:
                        rows.append({"network": net, "level": li, "q": lv["q"], "rho": lv["rho"], "hour": hlab, "soc": blab, "stratum": slab,
                                     "decisions": float(den.sum()), "empty": float(num.sum())})
                        num_cols.append(num)
                        den_cols.append(den)
    num = np.column_stack(num_cols)
    den = np.column_stack(den_cols)
    p, lo, hi = boot.ratio(num, den)
    full = pd.DataFrame(rows)
    full["p_empty"], full["ci_lo"], full["ci_hi"] = p, lo, hi

    # Causas (horas agrupadas).
    crow = []
    for n, net in enumerate(nets):
        for li, lv in enumerate(levels):
            ec = a["empty_cause"][:, :, n, li]  # (S, H, B, causes)
            for blab, sub in [(f"{b:.2f}", ec[:, :, j]) for j, b in enumerate(socs)] + [("todos", ec.sum(2))]:
                tot = sub.sum((0, 1))
                row = {"network": net, "level": li, "q": lv["q"], "rho": lv["rho"], "soc": blab, "empty": float(tot.sum())}
                for ci, cname in enumerate(m["causes"]):
                    row[f"n_{cname}"] = float(tot[ci])
                    row[f"share_{cname}"] = float(tot[ci] / tot.sum()) if tot.sum() > 0 else np.nan
                crow.append(row)
    causes = pd.DataFrame(crow)

    # Diferencia entre estratos (carga menos otro), nivel base, horas agrupadas.
    drow, n1, d1, n2, d2 = [], [], [], [], []
    for n, net in enumerate(nets):
        es = a["empty_stratum"][:, :, n, 0]
        ds = a["dec_stratum"][:, :, n, 0]
        for blab, bsel in [(f"{b:.2f}", [j]) for j, b in enumerate(socs)] + [("todos", list(range(len(socs))))]:
            drow.append({"network": net, "soc": blab})
            n1.append(es[:, :, bsel, 0].sum((1, 2)))
            d1.append(ds[:, :, bsel, 0].sum((1, 2)))
            n2.append(es[:, :, bsel, 1].sum((1, 2)))
            d2.append(ds[:, :, bsel, 1].sum((1, 2)))
    p, lo, hi = boot.diff_ratio(np.column_stack(n1), np.column_stack(d1), np.column_stack(n2), np.column_stack(d2))
    strat = pd.DataFrame(drow)
    strat["p_empty_freight_minus_other"], strat["ci_lo"], strat["ci_hi"] = p, lo, hi
    return {"full": full, "causes": causes, "stratum_diff": strat}


def rq2_tables(a: dict, m: dict, boot: Boot) -> dict[str, pd.DataFrame]:
    nets, hours, socs, rules, rs = m["dims"]["network"], m["dims"]["hour"], m["dims"]["soc"], m["rules"], m["rule_sums"]
    L = 0
    R = a["rule"][:, :, :, L]  # (S, H, N, B, rules, sums)
    NE = a["n_nonempty"][:, :, :, L]  # (S, H, N, B)
    tb = m["regret_bins"]["time_bin_min"]
    eb = m["regret_bins"]["energy_bin_kwh"]
    metric_rows, num_cols, den_cols = [], [], []
    diff_rows, dn1, dd1, dn2 = [], [], [], []
    for n, net in enumerate(nets):
        for blab, bsel in [(f"{b:.2f}", [j]) for j, b in enumerate(socs)] + [("todos", list(range(len(socs))))]:
            den = NE[:, :, n][:, :, bsel].sum((1, 2))
            for ri, rule in enumerate(rules):
                row = {"network": net, "soc": blab, "rule": rule, "decisions_nonempty": float(den.sum())}
                for mi, name in enumerate(rs):
                    metric_rows.append({**row, "metric": name})
                    num_cols.append(R[:, :, n][:, :, bsel][:, :, :, ri, mi].sum((1, 2)))
                    den_cols.append(den)
                # Diferencias pareadas de T+W frente a la compuesta y a min(T+W).
                tw = rs.index("TW")
                for ref in ("composite", "min_tw"):
                    diff_rows.append({"network": net, "soc": blab, "rule": rule, "reference": ref})
                    dn1.append(R[:, :, n][:, :, bsel][:, :, :, ri, tw].sum((1, 2)) - R[:, :, n][:, :, bsel][:, :, :, rules.index(ref), tw].sum((1, 2)))
                    dd1.append(den)
    p, lo, hi = boot.ratio(np.column_stack(num_cols), np.column_stack(den_cols))
    long = pd.DataFrame(metric_rows)
    long["mean"], long["ci_lo"], long["ci_hi"] = p, lo, hi
    wide = long.pivot_table(index=["network", "soc", "rule", "decisions_nonempty"], columns="metric", values=["mean", "ci_lo", "ci_hi"], sort=False)
    wide.columns = [f"{name}_{stat}" if stat != "mean" else name for stat, name in wide.columns]
    wide = wide.reset_index()
    # P95 del regret desde los histogramas (nivel base).
    p95_t, p95_e = [], []
    for _, r in wide.iterrows():
        n = nets.index(r["network"])
        ri = rules.index(r["rule"])
        labels = [f"{b:.2f}" for b in socs]
        bsel = list(range(len(socs))) if r["soc"] == "todos" else [labels.index(r["soc"])]
        p95_t.append(hist_quantile(a["hist_t"][n, bsel, ri].sum(0), tb, 0.95))
        p95_e.append(hist_quantile(a["hist_e"][n, bsel, ri].sum(0), eb, 0.95))
    wide["regTW_p95_class_lo"] = [x[0] for x in p95_t]
    wide["regTW_p95_class_hi"] = [x[1] for x in p95_t]
    wide["regE_p95_class_lo"] = [x[0] for x in p95_e]
    wide["regE_p95_class_hi"] = [x[1] for x in p95_e]
    p, lo, hi = boot.ratio(np.column_stack(dn1), np.column_stack(dd1))
    diffs = pd.DataFrame(diff_rows)
    diffs["mean_TW_diff_min"], diffs["ci_lo"], diffs["ci_hi"] = p, lo, hi
    diffs["significant_95"] = (diffs["ci_lo"] > 0) | (diffs["ci_hi"] < 0)
    winners = (
        wide.loc[:, ["network", "soc", "rule", "TW"]]
        .sort_values(["network", "soc", "TW"])
        .groupby(["network", "soc"], sort=False)
        .agg(winner_rule=("rule", "first"), winner_TW=("TW", "first"))
        .reset_index()
    )
    comp = diffs.loc[diffs["reference"].eq("composite")]
    winners = winners.merge(
        comp.rename(columns={"rule": "winner_rule", "mean_TW_diff_min": "winner_minus_composite_min", "ci_lo": "winner_minus_composite_ci_lo",
                             "ci_hi": "winner_minus_composite_ci_hi", "significant_95": "winner_vs_composite_significant_95"})[
            ["network", "soc", "winner_rule", "winner_minus_composite_min", "winner_minus_composite_ci_lo", "winner_minus_composite_ci_hi", "winner_vs_composite_significant_95"]],
        on=["network", "soc", "winner_rule"], how="left",
    )
    # Frontera tiempo-energía por red y hora (SoC agrupados).
    frow = []
    for n, net in enumerate(nets):
        for hlab, hsel in [(str(h), [i]) for i, h in enumerate(hours)] + [("todas", list(range(len(hours))))]:
            den = NE[:, hsel, n].sum()
            pts = []
            for ri, rule in enumerate(rules):
                tw = R[:, hsel, n][..., ri, rs.index("TW")].sum() / den
                e = R[:, hsel, n][..., ri, rs.index("E")].sum() / den
                pts.append((rule, tw, e))
            for rule, tw, e in pts:
                dominated = any((tw2 <= tw and e2 <= e) and (tw2 < tw or e2 < e) for r2, tw2, e2 in pts if r2 != rule)
                frow.append({"network": net, "hour": hlab, "rule": rule, "mean_TW_min": tw, "mean_E_kwh": e, "on_frontier": not dominated})
    frontier = pd.DataFrame(frow)
    # Concentración por sitio (nivel base).
    crow = []
    for n, net in enumerate(nets):
        keys = m["site_keys"][net]
        for hlab, hsel in [(str(h), [i]) for i, h in enumerate(hours)] + [("todas", list(range(len(hours))))]:
            for ri, rule in enumerate(rules):
                cnt = a["site_counts"][hsel][:, n, L, :, ri, : len(keys)].sum((0, 1)).astype(float)
                share = cnt / cnt.sum()
                top = int(np.argmax(cnt))
                crow.append({"network": net, "hour": hlab, "rule": rule, "selections": float(cnt.sum()), "herfindahl": float((share**2).sum()),
                             "top_site": keys[top], "top_site_share": float(share[top]), "sites_used": int((cnt > 0).sum()), "sites_in_network": len(keys)})
    conc = pd.DataFrame(crow)
    return {"rules": wide, "diffs": diffs, "winners": winners, "frontier": frontier, "concentration": conc}


def soft_and_diag(a: dict, m: dict, boot: Boot) -> dict[str, pd.DataFrame]:
    nets, socs, rules, rs, ss, causes = m["dims"]["network"], m["dims"]["soc"], m["rules"], m["rule_sums"], m["soft_sums"], m["causes"]
    levels = m["dims"]["level"]
    rows, nums, dens = [], [], []
    for n, net in enumerate(nets):
        for blab, bsel in [(f"{b:.2f}", [j]) for j, b in enumerate(socs)] + [("todos", list(range(len(socs))))]:
            dec = a["n_dec"][:, :, n, 0][:, :, bsel].sum((1, 2))
            ne = a["n_nonempty"][:, :, n, 0][:, :, bsel].sum((1, 2))
            # Filtro duro (compuesta) y diagnóstico.
            comp = a["rule"][:, :, n, 0][:, :, bsel][:, :, :, rules.index("composite")].sum((1, 2))
            # El filtro duro no elige acciones inviables: se abstiene cuando el conjunto factible está vacío.
            entries = [("hard_filter_composite", "inf", np.zeros_like(dec), dec, dec - ne, comp[:, rs.index("regTW")], ne, comp[:, rs.index("regTW_pos")], None)]
            dg = a["diag"][:, :, n, 0][:, :, bsel].sum((1, 2))  # (S, causes)
            entries.append(("unfiltered_fastest", "--", dg.sum(1), dec, dec - ne, None, None, None, dg))
            for mi, mval in enumerate(m["soft_m"]):
                sf = a["soft"][:, :, n, 0][:, :, bsel][:, :, :, mi].sum((1, 2))  # (S, soft sums)
                cause_mat = np.column_stack([sf[:, ss.index(f"cause_{c}")] for c in causes])
                entries.append((f"soft_penalty_m{int(mval)}", f"{int(mval)}", sf[:, ss.index("infeasible")], dec, sf[:, ss.index("forced")],
                                sf[:, ss.index("regTW")], sf[:, ss.index("feasible")], sf[:, ss.index("regTW_pos")], cause_mat))
            for policy, mlab, infeas, d, forced, reg, feas, regpos, cmat in entries:
                base = {"network": net, "soc": blab, "policy": policy, "penalty_m": mlab, "decisions": float(d.sum())}
                rows.append({**base, "metric": "infeasible_per_100"}); nums.append(100 * infeas); dens.append(d)
                rows.append({**base, "metric": "empty_set_per_100"}); nums.append(100 * forced); dens.append(d)
                if reg is not None:
                    rows.append({**base, "metric": "regret_TW_vs_min_tw_mean"}); nums.append(reg); dens.append(feas)
                    rows.append({**base, "metric": "regret_TW_vs_min_tw_share_pos"}); nums.append(regpos); dens.append(feas)
                if cmat is not None:
                    for ci, cname in enumerate(causes):
                        rows.append({**base, "metric": f"infeasible_{cname}_per_100"}); nums.append(100 * cmat[:, ci]); dens.append(d)
    p, lo, hi = boot.ratio(np.column_stack(nums), np.column_stack(dens))
    soft = pd.DataFrame(rows)
    soft["value"], soft["ci_lo"], soft["ci_hi"] = p, lo, hi
    # Diagnóstico por nivel (todas las horas y SoC).
    drows = []
    for n, net in enumerate(nets):
        for li, lv in enumerate(levels):
            dec = a["n_dec"][:, :, n, li].sum()
            dg = a["diag"][:, :, n, li].sum((0, 1, 2))
            row = {"network": net, "level": li, "q": lv["q"], "rho": lv["rho"], "decisions": float(dec), "infeasible": float(dg.sum()),
                   "infeasible_per_100": float(100 * dg.sum() / dec)}
            for ci, cname in enumerate(causes):
                row[f"{cname}_per_100"] = float(100 * dg[ci] / dec)
            drows.append(row)
    return {"soft": soft, "diag_levels": pd.DataFrame(drows)}


def convergence(a: dict, m: dict, cfg: dict) -> pd.DataFrame:
    bcfg = cfg["experiment"]["bootstrap"]
    nets, socs, rules, rs = m["dims"]["network"], m["dims"]["soc"], m["rules"], m["rule_sums"]
    rows = []
    for n_s in cfg["experiment"]["convergence_states"]:
        n_s = int(n_s)
        if n_s > a["n_dec"].shape[0]:
            continue
        boot = Boot(n_s, int(bcfg["n"]), int(bcfg["seed"]), float(bcfg["confidence"]))
        for n, net in enumerate(nets):
            dec = a["n_dec"][:n_s, :, n, 0]
            ne = a["n_nonempty"][:n_s, :, n, 0]
            b20 = socs.index(0.20) if 0.20 in socs else 0
            items = [
                ("p_empty_all_soc", (dec - ne).sum((1, 2)), dec.sum((1, 2))),
                (f"p_empty_soc_{socs[b20]:.2f}", (dec - ne)[:, :, b20].sum(1), dec[:, :, b20].sum(1)),
            ]
            R = a["rule"][:n_s, :, n, 0]
            den = ne.sum((1, 2))
            for rule in ("min_tw", "composite", "fastest"):
                items.append((f"mean_TW_{rule}", R[..., rules.index(rule), rs.index("TW")].sum((1, 2)), den))
            items.append(("composite_minus_min_tw_TW", (R[..., rules.index("composite"), rs.index("TW")] - R[..., rules.index("min_tw"), rs.index("TW")]).sum((1, 2)), den))
            num = np.column_stack([i[1] for i in items])
            dd = np.column_stack([i[2] for i in items])
            p, lo, hi = boot.ratio(num, dd)
            for (name, _, _), pp, ll, hh in zip(items, p, lo, hi):
                rows.append({"states": n_s, "network": net, "metric": name, "value": pp, "ci_lo": ll, "ci_hi": hh, "ci_width": hh - ll})
    return pd.DataFrame(rows)


def main() -> int:
    started = datetime.now(timezone.utc)
    cfg = load_config()
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    bcfg = cfg["experiment"]["bootstrap"]
    a, m = load(proc, "S5")
    boot = Boot(a["n_dec"].shape[0], int(bcfg["n"]), int(bcfg["seed"]), float(bcfg["confidence"]))
    outputs = []

    def save(df: pd.DataFrame, name: str) -> None:
        path = tables / name
        df.to_csv(path, index=False)
        outputs.append(path)

    r1 = rq1_tables(a, m, boot)
    save(r1["full"], "table_rq1_empty_probability.csv")
    save(r1["causes"], "table_rq1_empty_causes.csv")
    save(r1["stratum_diff"], "table_rq1_empty_stratum_difference.csv")
    r2 = rq2_tables(a, m, boot)
    save(r2["rules"], "table_rq2_rule_metrics.csv")
    save(r2["diffs"], "table_rq2_tw_differences.csv")
    save(r2["winners"], "table_rq2_time_winner.csv")
    save(r2["frontier"], "table_rq2_time_energy_frontier.csv")
    save(r2["concentration"], "table_rq2_site_concentration.csv")
    sd = soft_and_diag(a, m, boot)
    save(sd["soft"], "table_c7_soft_penalty.csv")
    save(sd["diag_levels"], "table_diag_unfiltered_fastest_by_level.csv")
    save(convergence(a, m, cfg), "table_experiment_convergence.csv")
    inputs = [Path(__file__), proc / "experiment_S5_state_sums.npz", proc / "experiment_S5_meta.json"]
    if (proc / "experiment_D25_state_sums.npz").exists():
        ad, md = load(proc, "D25")
        bd = Boot(ad["n_dec"].shape[0], int(bcfg["n"]), int(bcfg["seed"]), float(bcfg["confidence"]))
        d25 = rq1_tables(ad, md, bd)["full"]
        d25 = d25.loc[d25["stratum"].eq("todos") & d25["hour"].eq("todas")]
        d25 = d25.merge(pd.DataFrame({"network": md["dims"]["network"], "sites": [len(md["site_keys"][k]) for k in md["dims"]["network"]]}), on="network")
        save(d25, "table_d25_connector_compatibility_empty.csv")
        inputs += [proc / "experiment_D25_state_sums.npz", proc / "experiment_D25_meta.json"]
    write_manifest(
        paths["logs_dir"] / "summarize_rq1_rq2_manifest.json",
        script="scripts/16_summarize_rq1_rq2.py",
        task="Etapa 1: RQ1, RQ2, C7, diagnóstico, convergencia y D25",
        started=started,
        inputs=inputs,
        outputs=outputs,
        seed=int(bcfg["seed"]),
        extra={"bootstrap": bcfg},
    )
    print(r2["winners"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
