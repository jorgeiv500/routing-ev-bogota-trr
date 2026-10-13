#!/usr/bin/env python3
"""Tablas LaTeX de la revisión R1 (TRR 26-00737) a partir de outputs/r1/tables/.

Lee solo archivos CSV de outputs/r1/tables/ y escribe en submission/trr_2026_r1/source/:

- generated_r1_before_after.tex  (tab:r1-before-after)
- generated_r1_rq1.tex           (tab:r1-rq1)
- generated_r1_rq2.tex           (tab:r1-rq2)
- generated_r1_rq3.tex           (tab:r1-rq3)
- generated_r1_sensitivity.tex   (tab:r1-sensitivity)
- generated_r1_co2.tex           (tab:r1-co2)

Además deja un manifiesto con el SHA-256 de cada entrada y salida en
outputs/r1/logs/build_r1_latex_tables_manifest.json.

Formato: booktabs, ancho \\textwidth (una columna), letra \\small, título arriba, un decimal en
minutos, kWh y porcentajes. Excepciones declaradas en la nota de cada tabla: vacíos por 100
decisiones con dos decimales en la tabla de antes y después (S2 y S3 tienen 10 y 5 vacíos) y
diferencias de T+W con dos decimales en RQ2 (son de centésimas de minuto). CO2 en kg con tres
decimales. Los IC del 95 % son los de las tablas (bootstrap pareado sobre estados).

Uso: .venv/bin/python scripts/23_build_r1_latex_tables.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "r1" / "tables"
OUT_DIR = ROOT / "submission" / "trr_2026_r1" / "source"
MANIFEST = ROOT / "outputs" / "r1" / "logs" / "build_r1_latex_tables_manifest.json"

NETWORKS = ["N5", "DC2025", "DC2026"]
NET = {"N5": "N5", "DC2025": "DC-2025", "DC2026": "DC-2026"}
# Orden de las reglas: de menor a mayor T+W medio en las tres redes (se comprueba en build_rq2).
RULES = ["min_tw", "replenish", "composite", "fastest", "nearest", "energy"]
RULE = {
    "min_tw": "min(T+W)",
    "replenish": "Time-to-replenish",
    "composite": "Composite",
    "fastest": "Fastest-feasible",
    "nearest": "Nearest-feasible",
    "energy": "Energy-feasible",
}
MINUS = "$-$"
HEADER = "% Generado por scripts/23_build_r1_latex_tables.py desde outputs/r1/tables/. Las cifras se cambian en el script.\n"

READ_FILES: dict[str, Path] = {}


# --------------------------------------------------------------------------------------------
# Lectura y formato
# --------------------------------------------------------------------------------------------


def read(name: str) -> pd.DataFrame:
    """Lee un CSV de outputs/r1/tables/ como texto (sin convertir '0.20' ni 'todos')."""
    path = TABLES / name
    READ_FILES[name] = path
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def f(x) -> float:
    """Texto del CSV a número; vacío o 'nan' da NaN."""
    if x is None:
        return float("nan")
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    return float(s)


def one(df: pd.DataFrame, **conds) -> pd.Series:
    """La única fila que cumple las condiciones (si no hay exactamente una, se detiene)."""
    m = pd.Series(True, index=df.index)
    for k, v in conds.items():
        m &= df[k] == v
    sub = df[m]
    if len(sub) != 1:
        raise SystemExit(f"Se esperaba una fila con {conds}; hay {len(sub)}")
    return sub.iloc[0]


def rnd(x: float, nd: int) -> Decimal:
    """Redondeo decimal a nd cifras, mitad hacia arriba (no el de coma flotante)."""
    q = Decimal(1).scaleb(-nd)
    d = Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)  # sin "-0.0"
    return d


def num(x, nd: int = 1, sign: bool = False, sep: bool = True) -> str:
    """Número con nd decimales, separador de miles, signo menos tipográfico y '+' opcional."""
    x = f(x) if not isinstance(x, (int, float)) else x
    if x is None or math.isnan(x):
        return "n.a."
    d = rnd(x, nd)
    body = format(abs(d), f",.{nd}f" if sep else f".{nd}f")
    if d < 0:
        return MINUS + body
    if sign and d > 0:
        return "+" + body
    return body


def nd_min(x) -> int:
    """Decimales de una diferencia pareada en minutos: dos si es menor de 1 min, uno si no
    (contrato de integración, corrección 8 del 13 de octubre)."""
    return 2 if abs(rnd(f(x) if not isinstance(x, (int, float)) else x, 2)) < 1 else 1


def ci(lo, hi, nd: int = 1) -> str:
    return f"[{num(lo, nd)}, {num(hi, nd)}]"


def p95_class(lo_edge, width: float = 0.01, nd: int = 1) -> str:
    """P95 desde un histograma de clases [k w, (k+1) w): el borde inferior redondeado a nd decimales.

    Con clases de 0,01 los bordes x,x5 coinciden con bordes de clase, de modo que todo valor de la
    clase redondea igual que su borde inferior (mitad hacia arriba)."""
    edge = Decimal(repr(f(lo_edge))).quantize(Decimal(str(width)), rounding=ROUND_HALF_UP)
    return num(float(edge), nd)


def es_to_number(s: str) -> float:
    """'0,27' (decimal con coma) a 0.27."""
    return float(s.replace(".", "").replace(",", ".")) if "," in s else float(s)


def tex_name(s: str) -> str:
    """Nombre de sitio en ASCII para LaTeX (tildes con comandos)."""
    rep = {"á": "\\'a", "é": "\\'e", "í": "\\'{\\i}", "ó": "\\'o", "ú": "\\'u", "ñ": "\\~n",
           "Á": "\\'A", "É": "\\'E", "Í": "\\'I", "Ó": "\\'O", "Ú": "\\'U", "&": "\\&"}
    for k, v in rep.items():
        s = s.replace(k, v)
    if s.startswith("Sin identificar "):
        s = "unnamed site in " + s[len("Sin identificar "):]
    return s


def head(*lines: str) -> str:
    """Celda de encabezado de varias líneas, alineada abajo (tabular anidado, sin paquetes extra)."""
    safe = [("{}" + x) if x.startswith("[") else x for x in lines]
    return "\\begin{tabular}[b]{@{}c@{}}" + "\\\\".join(safe) + "\\end{tabular}"


def table(label: str, caption: str, colspec: str, body: list[str], note: str, tabcolsep: str = "4pt",
          tabularx: bool = False, parts: list[tuple[str, list[str]]] | None = None) -> str:
    env = "tabularx" if tabularx else "tabular*"
    width = "\\textwidth" if tabularx else "\\textwidth"
    spec = colspec if tabularx else "@{\\extracolsep{\\fill}}" + colspec
    out = [HEADER,
           "\\begin{table}[tbp]",
           "\\small\\sf\\centering",
           f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}",
           f"\\caption{{{caption}}}",
           f"\\label{{{label}}}",
           f"\\begin{{{env}}}{{{width}}}{{{spec}}}",
           "\\toprule"]
    out += body
    for spec2, body2 in parts or []:
        out += ["\\bottomrule", f"\\end{{{env}}}", "\\par\\medskip",
                f"\\begin{{{env}}}{{{width}}}{{{spec2 if tabularx else '@{\\extracolsep{\\fill}}' + spec2}}}",
                "\\toprule"] + body2
    out += ["\\bottomrule", f"\\end{{{env}}}",
            "\\par\\smallskip",
            "\\parbox{\\textwidth}{\\raggedright " + note + "}",
            "\\end{table}", ""]
    return "\n".join(out)


def panel(title: str, ncols: int) -> str:
    return f"\\multicolumn{{{ncols}}}{{@{{}}l}}{{\\textit{{{title}}}}}\\\\"


# --------------------------------------------------------------------------------------------
# Parámetros del nivel base (desde los CSV)
# --------------------------------------------------------------------------------------------


def base_params() -> dict:
    """q, rho, horas, SoC, orígenes, estados, energía por sesión, W barra, b_min y c0 del nivel base."""
    rq1 = read("table_rq1_empty_probability.csv")
    b = rq1[(rq1.level == "0")]
    q = sorted({f(x) for x in b.q})
    rho = sorted({f(x) for x in b.rho})
    assert len(q) == 1 and len(rho) == 1, (q, rho)
    hours = sorted({int(h) for h in b.hour if h.isdigit()})
    socs = sorted({f(s) for s in b.soc if s not in ("todos",)})
    sens = read("table_c9_sensitivity_long.csv")
    status = one(sens[(sens.network == "N5") & (sens.metric == "p_empty_all_soc_pct")], variant="base")["status"]
    m = re.fullmatch(r"q ([\d,]+); rho ([\d,]+); (\d+) kWh; W (\d+) min; b_min ([\d,]+); c0 ([\d,]+) con FABDEM", status)
    if not m:
        raise SystemExit(f"No se reconoce el estado de la base de C9: {status}")
    q_s, rho_s, session, wbar, bmin, c0 = m.groups()
    assert abs(es_to_number(q_s) - q[0]) < 1e-12 and abs(es_to_number(rho_s) - rho[0]) < 1e-12
    ba = read("table_before_after.csv")
    s5 = ba[ba.step.str.startswith("S5-")]
    origins = {int(f(x)) for x in s5.origins}
    states = {int(f(x)) for x in s5.monte_carlo_states}
    assert len(origins) == 1 and len(states) == 1
    return {
        "q": q[0], "rho": rho[0], "hours": hours, "socs": socs, "session_kwh": int(session),
        "wbar": int(wbar), "bmin": es_to_number(bmin), "c0": es_to_number(c0),
        "origins": origins.pop(), "states": states.pop(),
    }


def assumptions_note(p: dict) -> str:
    socs = p["socs"]
    return (f"Base level: $q={num(p['q'], 2)}$ (per-connector failure probability) and $\\rho={num(p['rho'], 1)}$ "
            f"(charger occupancy). Scenario assumptions, not calibrated with Bogot\\'a data: $q$, $\\rho$, the M/M/c "
            f"queues with {p['session_kwh']}~kWh per session, the maximum wait $\\bar{{W}}={p['wbar']}$~min, the reserve "
            f"$b_{{\\min}}={num(p['bmin'], 2)}$ and the initial SoC levels ({num(socs[0], 2)} to {num(socs[-1], 2)}); "
            f"see Table~\\ref{{tab:trr-assumptions}}.")


def design_note(p: dict) -> str:
    hrs = ", ".join(f"{h}:00" for h in p["hours"][:-1]) + f" and {p['hours'][-1]}:00"
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    nsoc = words.get(len(p["socs"]), str(len(p["socs"])))
    return (f"{p['origins']} origins; hours {hrs}; {nsoc} initial SoC levels pooled with equal weight; "
            f"{num(p['states'], 0)} Monte Carlo states with common random numbers; 95\\% CI by paired bootstrap over states.")


# --------------------------------------------------------------------------------------------
# 1. Antes y después
# --------------------------------------------------------------------------------------------


def build_before_after(p: dict) -> str:
    df = read("table_before_after.csv")
    s02 = read("table_before_after_S0_S2.csv")
    order = ["S0", "S1", "S2", "S2b", "S3", "S4", "S4'", "S4a", "S4b", "S4c", "S4d", "S5-N5", "S5-DC2025", "S5-DC2026"]
    if list(df.step) != order:
        raise SystemExit(f"Pasos inesperados en table_before_after.csv: {list(df.step)}")
    label = {s: s for s in order}
    label["S4'"] = "S4$'$"
    for n in NETWORKS:
        label[f"S5-{n}"] = f"S5, {NET[n]}"

    rows = []
    for _, r in df.iterrows():
        dps = f(r.decisions_per_state)
        per100 = f(r.empty_feasible_sets_per_100_decisions)
        assert abs(per100 - f(r.empty_feasible_sets) / f(r.decisions_per_rule) * 100) < 1e-9
        lo = f(r.empty_feasible_sets_per_state_ci_lo) * 100 / dps
        hi = f(r.empty_feasible_sets_per_state_ci_hi) * 100 / dps
        if r.empty_per_100_ci_lo != "":
            assert abs(lo - f(r.empty_per_100_ci_lo)) < 1e-9 and abs(hi - f(r.empty_per_100_ci_hi)) < 1e-9
        assert r.winner_time_rule == "min_tw_feasible", r.winner_time_rule
        # El ganador declarado debe ser de verdad el menor T+W de las reglas filtradas de la fila.
        tw_cols = [c for c in df.columns if c.endswith("_mean_TW_min") and r[c] != ""]
        best = min(tw_cols, key=lambda c: f(r[c]))
        assert best == "min_tw_feasible_mean_TW_min", (r.step, best)
        cells = [
            label[r.step],
            num(r.origins, 0),
            num(r.max_origin_snap_m, 1),
            num(r.monte_carlo_states, 0),
            f"{num(per100, 2)} {ci(lo, hi, 2)}",
            num(r.diagnostic_infeasible_per_100_decisions, 1),
            num(r.fastest_feasible_mean_TW_min, 1),
            num(r.composite_mean_TW_min, 1),
            num(r.min_tw_feasible_mean_TW_min, 1),
            num(r.composite_minus_min_tw_min, nd_min(r.composite_minus_min_tw_min), sign=True),
        ]
        assert abs(f(r.composite_minus_min_tw_min) - (f(r.composite_mean_TW_min) - f(r.min_tw_feasible_mean_TW_min))) < 1e-9
        line = " & ".join(cells) + " \\\\"
        if r.step in ("S3", "S4'", "S5-N5"):
            rows.append("\\addlinespace")
        rows.append(line)

    body = [
        " & & " + head("Max.", "snapping") + " & " + head("Monte", "Carlo") + " & " + head("Empty sets", "per 100 decisions")
        + " & " + head("Infeasible", "per 100") + " & \\multicolumn{3}{c}{Mean T+W (min)} & " + head("Composite", "$-$ min(T+W)")
        + " \\\\",
        "\\cmidrule(lr){7-9}",
        "Step & Origins & distance (m) & states & [95\\% CI] & decisions & Fastest & Composite & min(T+W) & (min) \\\\",
        "\\midrule",
    ] + rows

    s0 = one(s02, step="S0")
    s2 = one(df, step="S2")
    s3 = one(df, step="S3")
    s4p = one(df, step="S4'")
    snap_max = re.search(r"acople <= (\d+) m", s2.description)
    flat = re.search(r"energía plana de ([\d,]+) kWh/km", s3.description)
    if not (snap_max and flat):
        raise SystemExit("No se encontraron el umbral de acople o la energía plana en las descripciones")
    s4d, s5n5 = one(df, step="S4d"), one(df, step="S5-N5")
    identical = all(s4d[c] == s5n5[c] for c in df.columns if c not in ("step", "description", "source", "engine"))
    assert identical, "S4d y S5-N5 deberían coincidir en todas las cifras"

    note = (
        "\\textit{Note}: S0, submitted configuration reproduced: "
        f"{num(s0.origins, 0)} origins, {num(s0.origins_outside_bogota_dc, 0)} of them outside Bogot\\'a D.C., and the five "
        "District sites (N5). S1, corrected join of the freight-priority score; same selection rule. "
        "S2, every UTAM of Bogot\\'a D.C. whose centroid lies in the study area and snaps within "
        f"{snap_max.group(1)}~m to the largest strongly connected component. S2b, S2 without bus-only lanes. "
        "S3, new experiment code: one candidate set, N5, flat consumption of "
        f"{num(es_to_number(flat.group(1)), 2)}~kWh/km and the Monte Carlo assumptions of the submission. "
        "S4, S3 plus independent failures per connector and the initial SoC as a design factor. "
        f"S4$'$, S4 on the {num(s4p.monte_carlo_states, 0)} states of S5. S4a to S4d, S4$'$ plus, cumulatively, opening hours (a), "
        "M/M/c queue waits (b), measured traffic (c) and grade-aware energy (d); S4d equals S5 with N5. "
        f"S5, revision configuration at the base level ($q={num(p['q'], 2)}$, $\\rho={num(p['rho'], 1)}$, fixed queue demand). "
        "S0 to S2b run the scripts of the submission, and their composite is the submission's score; min(T+W) is computed "
        "on the same states. Empty sets per 100 decisions are given with two decimals; 95\\% CI by bootstrap over states. "
        "Infeasible: selections of the unfiltered fastest rule (diagnostic) that violate a feasibility condition. "
        "In every step, min(T+W) has the lowest mean T+W of the feasible rules, as it must by construction; "
        "the last column is the paired difference of the composite rule from it. "
        f"{assumptions_note(p)}"
    )
    return table("tab:r1-before-after",
                 "Results before and after the corrections, from the submitted configuration (S0) to the revision "
                 "configuration (S5).",
                 "@{}lrrrcrrrrr@{}", body, note, tabcolsep="3pt")


# --------------------------------------------------------------------------------------------
# 2. RQ1: conjunto factible vacío y descomposición de Shapley
# --------------------------------------------------------------------------------------------


def build_rq1(p: dict) -> str:
    db = read("table_rq1_demand_bounds.csv")
    base = db[(db.level == "0") & (db.hour == "todas")]
    body = [
        panel("Panel A. Probability of an empty feasible set (\\%) [95\\% CI]", 5),
        " & \\multicolumn{2}{c}{All SoC levels} & \\multicolumn{2}{c}{SoC 0.20} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Network & Fixed demand & Adapted demand & Fixed demand & Adapted demand \\\\",
        "\\midrule",
    ]
    for n in NETWORKS:
        cells = [NET[n]]
        for soc in ("todos", "0.20"):
            r = one(base, network=n, soc=soc)
            cells.append(f"{num(r.p_empty_fixed_pct)} {ci(r.fixed_ci_lo, r.fixed_ci_hi)}")
            cells.append(f"{num(r.p_empty_adaptive_pct)} {ci(r.adaptive_ci_lo, r.adaptive_ci_hi)}")
        # mismo orden de columnas que el encabezado: todos (fija, adaptada), 0,20 (fija, adaptada)
        body.append(" & ".join(cells) + " \\\\")

    # La probabilidad fija debe ser la de RQ1 (table_rq1_empty_probability.csv)
    ep = read("table_rq1_empty_probability.csv")
    for n in NETWORKS:
        for soc in ("todos", "0.20"):
            a = f(one(base, network=n, soc=soc).p_empty_fixed_pct)
            b = 100 * f(one(ep, network=n, level="0", hour="todas", soc=soc, stratum="todos").p_empty)
            assert abs(a - b) < 1e-9, (n, soc, a, b)

    de = read("table_s4_s5_decomposition_effects.csv")
    s4p = one(de, kind="cadena", step="S4'")
    s5 = one(de, kind="cadena", step="S4d")
    ingredients = ["hours", "waits", "traffic", "energy"]
    ing_label = {"hours": "Opening hours", "waits": "Queue waits", "traffic": "Measured traffic",
                 "energy": "Grade-aware energy"}
    total = f(s5.empty_per_100) - f(s4p.empty_per_100)
    shap_sum = sum(f(one(de, kind="Shapley", adds=i).change_vs_previous) for i in ingredients)
    share_sum = sum(f(one(de, kind="Shapley", adds=i).share_of_total_change) for i in ingredients)
    assert abs(shap_sum - total) < 1e-9 and abs(share_sum - 1) < 1e-9, (shap_sum, total, share_sum)

    body += [
        "\\midrule",
        panel(f"Panel B. Change in empty sets per 100 decisions from S4$'$, {num(s4p.empty_per_100)} "
              f"{ci(s4p.ci_lo, s4p.ci_hi)}, to S5 with N5, {num(s5.empty_per_100)} {ci(s5.ci_lo, s5.ci_hi)}", 5),
        "Ingredient & " + head("Shapley value", "[95\\% CI]") + " & " + head("Share of the", "change (\\%)") + " & "
        + head("Added alone", "to S4$'$ [95\\% CI]") + " & " + head("Added last", "to S5 [95\\% CI]") + " \\\\",
        "\\midrule",
    ]
    for i in ingredients:
        sh = one(de, kind="Shapley", adds=i)
        al = one(de, kind="solo sobre S4'", adds=i)
        la = one(de, kind="quitado de S5-N5", adds=i)
        body.append(" & ".join([
            ing_label[i],
            f"{num(sh.change_vs_previous, sign=True)} {ci(sh.change_ci_lo, sh.change_ci_hi)}",
            num(100 * f(sh.share_of_total_change), sign=False),
            f"{num(al.change_vs_previous, sign=True)} {ci(al.change_ci_lo, al.change_ci_hi)}",
            f"{num(la.change_vs_previous, sign=True)} {ci(la.change_ci_lo, la.change_ci_hi)}",
        ]) + " \\\\")
    body.append(f"Total & {num(total, sign=True)} & {num(100 * share_sum)} & & \\\\")

    note = (
        "\\textit{Note}: Panel A: share of decisions whose feasible set is empty. Fixed demand sets the queue arrival "
        "rate with all the connectors of a site; adapted demand sets it with the connectors that work in the state. "
        f"{design_note(p)} Panel B: network N5; Shapley values over the $2^4$ combinations of the four ingredients that "
        "separate S4$'$ from S5: opening hours; M/M/c queue waits in place of the submission's waits; measured traffic "
        "(Waze and Bitcarrier) in place of a common multiplier; grade-aware energy (FABDEM) in place of a flat consumption. "
        "Added last: S5 minus S5 without the ingredient. Shares add up to 100\\%; traffic and energy lower the rate. "
        f"{assumptions_note(p)}"
    )
    return table("tab:r1-rq1",
                 "Empty feasible sets by charger network under fixed and adapted queue demand (Panel A) and "
                 "decomposition of the change from S4$'$ to S5 (Panel B).",
                 "@{}lcccc@{}", body, note, tabcolsep="3pt")


# --------------------------------------------------------------------------------------------
# 3. RQ2: reglas sobre el mismo conjunto factible
# --------------------------------------------------------------------------------------------


def site_label(sites: pd.DataFrame, key: str) -> str:
    r = one(sites, site_key=key)
    assumed = []
    if r.hours_status.startswith("supuesto"):
        assumed.append("hours")
    if r.p_s_status.startswith("supuesto"):
        assumed.append("power")
    txt = tex_name(r.site_name)
    if assumed:
        txt += " (assumed " + " and ".join(assumed) + ")"
    return txt


def build_rq2(p: dict) -> str:
    rm = read("table_rq2_rule_metrics.csv")
    td = read("table_rq2_tw_differences.csv")
    sc = read("table_rq2_site_concentration.csv")
    sites = read("table_charger_networks_sites.csv")
    sp = read("table_c7_soft_penalty.csv")
    tw = read("table_rq2_time_winner.csv")
    assert set(tw.winner_rule) == {"min_tw"}, set(tw.winner_rule)

    body = [
        "Rule & " + head("Mean T+W", "(min)") + " & " + head("Mean energy", "(kWh)") + " & "
        + head("T+W minus min(T+W)", "(min) [95\\% CI]") + " & " + head("Regret > 0", "(\\% of decisions)")
        + " & " + head("P95 of", "regret (min)") + " & " + head("HHI") + " & " + head("Top site", "share (\\%)") + " \\\\",
        "\\midrule",
    ]
    top_sites: dict[str, list[tuple[str, list[str]]]] = {}
    for n in NETWORKS:
        nd = f(one(rm, network=n, soc="todos", rule="min_tw").decisions_nonempty)
        ns = int(f(one(sc, network=n, hour="todas", rule="min_tw").sites_in_network))
        if n != NETWORKS[0]:
            body.append("\\addlinespace")
        body.append(panel(f"{NET[n]} ({ns} sites; {num(nd, 0)} decisions with a nonempty feasible set)", 8))
        tws = []
        for rule in RULES:
            r = one(rm, network=n, soc="todos", rule=rule)
            d = one(td, network=n, soc="todos", rule=rule, reference="min_tw")
            c = one(sc, network=n, hour="todas", rule=rule)
            assert abs(f(r.regTW) - f(d.mean_TW_diff_min)) < 1e-9
            assert f(r.decisions_nonempty) == nd
            tws.append(f(r.TW))
            k = nd_min(d.mean_TW_diff_min)
            diff = "reference" if rule == "min_tw" else f"{num(d.mean_TW_diff_min, k)} {ci(d.ci_lo, d.ci_hi, k)}"
            body.append(" & ".join([
                RULE[rule], num(r.TW), num(r.E), diff, num(100 * f(r.regTW_pos)), p95_class(r.regTW_p95_class_lo),
                num(c.herfindahl, 3), num(100 * f(c.top_site_share)),
            ]) + " \\\\")
            top_sites.setdefault(n, [])
            keys = [k for k, _ in top_sites[n]]
            if c.top_site in keys:
                top_sites[n][keys.index(c.top_site)][1].append(rule)
            else:
                top_sites[n].append((c.top_site, [rule]))
        assert tws == sorted(tws), (n, tws)  # el orden de filas va de menor a mayor T+W

    # Sitio más usado: el que más reglas comparten, y las excepciones por regla
    top_txt = []
    for n in NETWORKS:
        main_key, main_rules = max(top_sites[n], key=lambda kv: len(kv[1]))
        t = f"{site_label(sites, main_key)} in {NET[n]}"
        others = [(k, rs) for k, rs in top_sites[n] if k != main_key]
        for k, rs in others:
            t += f" ({site_label(sites, k).split(' (')[0]} for " + ", ".join(RULE[x].lower() for x in rs) + ")"
        top_txt.append(t)

    def sp_val(n, policy, metric):
        return f(one(sp, network=n, soc="todos", policy=policy, metric=metric).value)

    m10 = [num(sp_val(n, "soft_penalty_m10", "infeasible_per_100")) for n in NETWORKS]
    m120 = [num(sp_val(n, "soft_penalty_m120", "infeasible_per_100")) for n in NETWORKS]
    for n in NETWORKS:
        a = sp_val(n, "soft_penalty_m120", "infeasible_per_100")
        b = sp_val(n, "soft_penalty_m120", "empty_set_per_100")
        assert abs(a - b) < 1e-9, (n, a, b)
        assert abs(sp_val(n, "soft_penalty_m120", "regret_TW_vs_min_tw_mean")
                   - sp_val(n, "hard_filter_composite", "regret_TW_vs_min_tw_mean")) < 1e-9
    unf = [num(sp_val(n, "unfiltered_fastest", "infeasible_per_100")) for n in NETWORKS]

    note = (
        "\\textit{Note}: All rules rank the same feasible set. Decisions with a nonempty feasible set at the base level, "
        "fixed queue demand, all SoC levels and hours; ranking with the realized state. Regret: T+W of the rule minus "
        "T+W of min(T+W) in the same decision; differences below 1~min with two decimals; P95 from histograms with "
        "0.01-min classes. HHI: Herfindahl index of the shares of selections by site. Top site: "
        + "; ".join(top_txt) + ". "
        "Soft penalty in place of the filter (composite score plus $M$~min per violated condition; it ranks every "
        "candidate and cannot abstain): infeasible selections per 100 decisions of "
        f"{', '.join(m10[:-1])} and {m10[-1]} with $M=10$ and {', '.join(m120[:-1])} and {m120[-1]} with $M=120$ "
        "(N5, DC-2025, DC-2026); with $M=120$ they occur only when the feasible set is empty, and its regret on "
        "feasible selections equals that of the filtered composite rule. Unfiltered fastest (diagnostic): "
        f"{', '.join(unf[:-1])} and {unf[-1]} per 100. {design_note(p)} {assumptions_note(p)}"
    )
    return table("tab:r1-rq2",
                 "Ranking rules on the same feasible set: time plus wait, energy, difference and regret with respect "
                 "to min(T+W), and concentration by charging site.",
                 "@{}lrrcrrrr@{}", body, note, tabcolsep="3pt")


# --------------------------------------------------------------------------------------------
# 4. RQ3: regímenes de información
# --------------------------------------------------------------------------------------------

REGIMES = ["static", "static_rank_only", "availability", "complete"]
REGIME = {"static": "Static, filtered", "static_rank_only": "Static, ranking only", "availability": "Availability",
          "complete": "Full"}


def build_rq3(p: dict) -> str:
    rg = read("table_rq3_regimes.csv")
    rd = read("table_rq3_regime_differences.csv")
    base = rg[(rg.level == "0") & (rg.soc == "todos") & (rg.rule == "min_tw")]
    dbase = rd[(rd.level == "0") & (rd.soc == "todos") & (rd.rule == "min_tw")]
    lv_metrics = ["charged_pct", "time_to_charge_min", "failed_arrivals_per_1000", "stranded_per_1000"]
    df_metrics = ["charged_pct_a_minus_b", "time_to_charge_min_a_minus_b_common",
                  "failed_arrivals_per_1000_a_minus_b", "stranded_per_1000_a_minus_b"]

    body = [
        "Network & Regime & " + head("Decisions that end", "charging (\\%)") + " & " + head("Time to start", "charging (min)")
        + " & " + head("Failed arrivals", "per 1,000 decisions") + " & " + head("Strandings per", "1,000 decisions") + " \\\\",
        "\\midrule",
        panel("Panel A. Levels, fixed queue demand", 6),
    ]
    for n in NETWORKS:
        if n != NETWORKS[0]:
            body.append("\\addlinespace")
        for k, reg in enumerate(REGIMES):
            vals = [num(one(base, demand="fixed", network=n, regime=reg, metric=m).value) for m in lv_metrics]
            body.append(" & ".join([NET[n] if k == 0 else "", REGIME[reg]] + vals) + " \\\\")
        # el régimen completo no tiene llegadas fallidas ni varamientos (por construcción)
        for m in ("failed_arrivals_per_1000", "stranded_per_1000"):
            assert f(one(base, demand="fixed", network=n, regime="complete", metric=m).value) == 0.0

    def diff_rows(demand: str, comps: list[tuple[str, str]]) -> list[str]:
        out = []
        for n in NETWORKS:
            if n != NETWORKS[0]:
                out.append("\\addlinespace")
            for k, (a, b) in enumerate(comps):
                vals, cis = [], []
                for m in df_metrics:
                    r = one(dbase, demand=demand, network=n, regime_a=a, regime_b=b, metric=m)
                    nd = nd_min(r.value) if m.startswith("time_") else 1
                    vals.append(num(r.value, nd, sign=True))
                    cis.append(ci(r.ci_lo, r.ci_hi, nd))
                lab = f"{REGIME[a]} $-$ {REGIME[b].lower()}"
                out.append(" & ".join([NET[n] if k == 0 else "", lab] + vals) + " \\\\")
                out.append(" & ".join(["", ""] + cis) + " \\\\")
        return out

    comps = [("static", "complete"), ("static_rank_only", "complete"), ("availability", "complete"),
             ("static", "availability")]
    body += ["\\midrule",
             panel("Panel B. Paired differences, fixed queue demand (charged in percentage points) [95\\% CI]", 6)]
    body += diff_rows("fixed", comps)

    # Demanda adaptada: a la nota
    def ad(n, a, m):
        r = one(dbase, demand="adaptive", network=n, regime_a=a, regime_b="complete", metric=m)
        k = nd_min(r.value) if m.startswith("time_") else 1
        return f"{num(r.value, k, sign=True)} {ci(r.ci_lo, r.ci_hi, k)}"

    def series(a, m):
        xs = [ad(n, a, m) for n in NETWORKS]
        return f"{xs[0]}, {xs[1]} and {xs[2]}"

    note = (
        "\\textit{Note}: Rule min(T+W) at the base level, all SoC levels and hours. All regimes know the realized traffic "
        "of the day. Static, filtered: knows the sites, opening hours and number of connectors, assumes every connector "
        f"works, and excludes sites whose expected M/M/c wait exceeds $\\bar{{W}}={p['wbar']}$~min; static, ranking only: "
        "uses the expected wait only to rank; availability: also knows which sites have a working connector; full: also "
        "knows the realized wait. Rates per 1,000 decisions use every decision of the cell as denominator, so failed "
        "arrivals can exceed 1,000. Time to start charging (travel, recourse and wait) is averaged over the decisions that "
        "end charging (Panel A) or that charge under both regimes (Panel B). Full information has no failed arrivals or "
        "strandings, so the differences from full in those columns equal the levels. Adapted queue demand, differences "
        "from full (N5, DC-2025, DC-2026): static, filtered, time "
        f"{series('static', 'time_to_charge_min_a_minus_b_common')} min and strandings "
        f"{series('static', 'stranded_per_1000_a_minus_b')} per 1,000; static, ranking only, time "
        f"{series('static_rank_only', 'time_to_charge_min_a_minus_b_common')} min. {design_note(p)} "
        f"{assumptions_note(p)} Expected and realized waits come from the assumed queues."
    )
    return table("tab:r1-rq3",
                 "Information regimes: decisions that end charging, time to start charging, failed arrivals and "
                 "strandings, and paired differences between regimes.",
                 "@{}llrrrr@{}", body, note, tabcolsep="3pt")


# --------------------------------------------------------------------------------------------
# 5. Sensibilidad (29 variantes)
# --------------------------------------------------------------------------------------------

# Etiqueta en inglés de cada grupo de C9 y base de su valor: a = supuesto de escenario,
# b = valor de la literatura, c = decisión de procesamiento de datos o de modelación.
GROUPS = [
    ("base", "Base case", ""),
    ("Ocupación rho", "Occupancy $\\rho$ ({v})", "a"),
    ("Falla por conector q", "Failure per connector $q$ ({v})", "a"),
    ("Energía por sesión", "Energy per session ({v})", "b"),
    ("W barra", "Maximum wait $\\bar{{W}}$ ({v})", "a"),
    ("Reserva b_min", "Reserve $b_{{\\min}}$ ({v})", "a"),
    ("Consumo en plano c0", "Flat-road consumption $c_0$ ({v})", "b"),
    ("Carga útil", "Payload ({v})", "b"),
    ("Modelo de energía", "No grade, flat consumption ({v})", "c"),
    ("Potencia GB/T (D24)", "Power of GB/T-only sites ({v})", "a"),
    ("Horario faltante", "Missing opening hours ({v})", "a"),
    ("Sitio más usado de DC2026 (horario y potencia supuestos)", "Most-used DC-2026 site ({v})", "a"),
    ("Días de tráfico", "Traffic days ({v})", "c"),
    ("Recorte de r", "Bitcarrier speed ratio ({v})", "c"),
    ("Pesos de la compuesta", "Composite weights ({v})", "a"),
    ("Tráfico que conocen los regímenes", "Traffic known by the regimes ({v})", "c"),
    ("Demanda de la cola", "Queue demand ({v})", "c"),
]
VARIANT = {
    "rho_0.30": "0.30", "rho_0.85": "0.85", "q_0.05": "0.05", "q_0.15": "0.15",
    "session_10.2kWh": "10.2~kWh", "wbar_10": "10", "wbar_30": "30~min", "bmin_0.10": "0.10", "bmin_0.20": "0.20",
    "c0_0.17": "0.17", "c0_0.38": "0.38~kWh/km", "payload_vacia": "empty", "payload_llena": "full",
    "energy_flat_0.24": "0.24~kWh/km", "gbt_15kW": "15", "gbt_75kW": "75", "gbt_150kW": "150~kW",
    "hours_missing_6_22": "6:00 to 22:00", "dc2026_25_hours_6_22": "hours 6:00 to 22:00",
    "dc2026_25_power_30kW": "30", "dc2026_25_power_150kW": "150~kW",
    "school_days_no_january": "school days, no January", "no_ratio_clip": "not clipped",
    "composite_wE_2": "$\\beta_E$ 2", "composite_wE_8": "8~min/kWh", "composite_wR_60": "$\\beta_R$ 60",
    "composite_wR_240": "240~min", "traffic_known_mean": "hourly mean", "demand_adaptive": "adapted",
}


def build_sensitivity(p: dict) -> str:
    sl = read("table_c9_sensitivity_long.csv")
    variants = [v for v in dict.fromkeys(sl.variant) if v != "base"]
    if set(variants) != set(VARIANT) or len(variants) != 29:
        raise SystemExit(f"Variantes de C9 inesperadas: {sorted(set(variants) ^ set(VARIANT))}")
    groups_csv = list(dict.fromkeys(sl.group))
    if groups_csv != [g for g, _, _ in GROUPS]:
        raise SystemExit(f"Grupos de C9 inesperados: {groups_csv}")

    def val(v, n, metric):
        return f(one(sl, variant=v, network=n, metric=metric).value)

    def winner(v, n):
        return one(sl, variant=v, network=n, metric="winner_TW_rule").value

    def rng(vs, nets, metric, nd=1):
        xs = [val(v, n, metric) for v in vs for n in nets]
        ok = [x for x in xs if not math.isnan(x)]
        mark = "$^{\\dagger}$" if len(ok) < len(xs) else ""
        if not ok:
            return "n.a."
        lo, hi = num(min(ok), nd), num(max(ok), nd)
        return (lo if lo == hi else f"{lo}--{hi}") + mark

    body = [
        " & \\multicolumn{3}{c}{P(empty set), all SoC (\\%)} & " + head("Composite", "$-$ min(T+W)") + " & "
        "\\multicolumn{3}{c}{Static $-$ full, time to charge (min)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){6-8}",
        "Assumption (variants) & N5 & DC-2025 & DC-2026 & (min) & N5 & DC-2025 & DC-2026 \\\\",
        "\\midrule",
    ]
    n_variants = 0
    for g, lab, basis in GROUPS:
        vs = list(dict.fromkeys(sl[sl.group == g].variant))
        n_variants += 0 if g == "base" else len(vs)
        text = lab if g == "base" else lab.format(v="; ".join(VARIANT[v] for v in vs))
        if basis:
            text += f"$^{{\\mathrm{{{basis}}}}}$"
        # min(T+W) tiene el menor T+W en todas las variantes y redes (por construcción): se comprueba aquí
        assert all(winner(v, n) == "min_tw" for v in vs for n in NETWORKS), g
        gaps = [val(v, n, "TW_composite_minus_min_tw_min") for v in vs for n in NETWORKS]
        assert all(0 <= x < 1 for x in gaps), (g, gaps)
        cells = [text]
        cells += [rng(vs, [n], "p_empty_all_soc_pct") for n in NETWORKS]
        cells += [rng(vs, NETWORKS, "TW_composite_minus_min_tw_min", nd=2)]
        cells += [rng(vs, [n], "static_minus_complete_time_common_min") for n in NETWORKS]
        body.append(" & ".join(cells) + " \\\\")
        if g == "base":
            body.append("\\midrule")
    assert n_variants == 29

    st = one(sl[(sl.network == "N5") & (sl.metric == "p_empty_all_soc_pct")], variant="base")
    note = (
        f"\\textit{{Note}}: One change at a time on the base case ($q={num(p['q'], 2)}$, $\\rho={num(p['rho'], 1)}$, "
        f"{p['session_kwh']}~kWh per session, $\\bar{{W}}={p['wbar']}$~min, $b_{{\\min}}={num(p['bmin'], 2)}$, "
        f"$c_0={num(p['c0'], 2)}$~kWh/km with FABDEM grade, fixed queue demand), on the same {num(p['states'], 0)} states; "
        f"{len(variants)} variants. Each cell gives the base value or the range over the variants of the row (and, for "
        "the composite rule, over the three networks). In every variant and network, min(T+W) has the lowest mean T+W "
        "of the six rules, as it must by construction; the composite column gives the paired difference of the "
        "composite rule from it. Static $-$ full: rule min(T+W), static (filtered) minus full information, time to "
        "start charging in the decisions that charge under both regimes. $^{\\dagger}$One variant of the row leaves no "
        "site with an expected wait within $\\bar{W}$, so the static regime never charges; the range covers the other "
        "variant. $^{\\mathrm{a}}$Scenario assumption. $^{\\mathrm{b}}$Value from the literature: energy per session "
        "from Wolbertus and van den Hoed (2019), $c_0$ from \\citet{kin2021charging} and payload from "
        "\\citet{cieslik2023load}. $^{\\mathrm{c}}$Data-processing or modeling choice. The 95\\% CI of every cell is "
        "in the replication files."
    )
    assert st.status.startswith("q ")
    return table("tab:r1-sensitivity",
                 "One-at-a-time sensitivity of the empty-set probability (RQ1), the distance of the composite rule "
                 "from min(T+W) (RQ2) and the value of charger information (RQ3).",
                 "@{}>{\\raggedright\\arraybackslash}Xrrrcrrr@{}", body, note, tabcolsep="3pt", tabularx=True)


# --------------------------------------------------------------------------------------------
# 6. Energía, CO2 y costo
# --------------------------------------------------------------------------------------------


def build_co2(p: dict) -> str:
    co = read("table_c11_co2_energy_cost_by_rule.csv")
    inf = read("table_c11_information_energy_co2.csv")
    par = read("table_c11_parameters.csv")
    tar = read("table_c11_site_tariffs.csv")
    base = co[co.soc == "todos"]

    P = {r.parameter: r for _, r in par.iterrows()}
    grid, grid_s = f(P["grid_factor_kg_per_kwh"].value), f(P["grid_factor_sensitivity_kg_per_kwh"].value)
    gal, lkm, lkm_s = f(P["diesel_kg_co2_per_gal"].value), f(P["diesel_l_per_km"].value), f(P["diesel_l_per_km_sensitivity"].value)
    trm = f(P["trm_cop_per_usd"].value)
    tariff_missing = f(P["tariff_missing_cop_per_kwh"].value)
    m = re.search(r"vigente (\d{4})-(\d{2})-(\d{2}) a (\d{4})-(\d{2})-(\d{2})", P["trm_cop_per_usd"].source)
    if not m:
        raise SystemExit("No se encontró la vigencia de la TRM en table_c11_parameters.csv")
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
              "November", "December"]
    y1, m1, d1, y2, m2, d2 = (int(x) for x in m.groups())
    assert (y1, m1) == (y2, m2)
    trm_dates = f"{months[m1 - 1]} {d1} to {d2}, {y1}"
    g_tag = f"grid{grid:.3f}"
    l_tag = f"{lkm:.3f}Lkm"
    g_tag_s = f"grid{grid_s:.3f}"
    l_tag_s = f"{lkm_s:.3f}Lkm"
    priced = tar[tar.price_cop_per_kwh != ""]
    prices = sorted({f(x) for x in priced.price_cop_per_kwh})
    n5_prices = {f(x) for x in tar[tar.network == "N5"].price_cop_per_kwh}
    assert n5_prices == {tariff_missing}, n5_prices

    def v(n, rule, metric, col="value"):
        return f(one(base, network=n, rule=rule, metric=metric)[col])

    body = [
        panel("Panel A. Ranking rules, full information", 8),
        "Rule & " + head("Detour", "energy", "(kWh)") + " & " + head("Electric", "CO$_2$", "(kg)") + " & "
        + head("Diesel", "CO$_2$", "(kg)") + " & " + head("Effect of", "electrifying,", "kg (\\%)") + " & "
        + head("Rule $-$", "min(T+W), kg", "[95\\% CI]") + " & " + head("Energy", "cost", "(COP)") + " & "
        + head("Energy", "cost", "(USD)") + " \\\\",
        "\\midrule",
    ]
    for n in NETWORKS:
        if n != NETWORKS[0]:
            body.append("\\addlinespace")
        body.append(panel(NET[n], 8))
        for rule in RULES:
            el = v(n, rule, f"co2_electric_kg_{g_tag}")
            di = v(n, rule, f"co2_diesel_same_paths_kg_{l_tag}")
            sav = v(n, rule, f"electrification_saving_kg_{l_tag}_{g_tag}")
            red = v(n, rule, f"electrification_reduction_pct_{l_tag}_{g_tag}")
            assert abs((di - el) - sav) < 1e-9 and abs(100 * sav / di - red) < 1e-9
            usd = v(n, rule, "energy_cost_usd")
            assert abs(v(n, rule, "energy_cost_cop") / trm - usd) < 1e-9
            if rule == "min_tw":
                eff = "reference"
            else:
                r = one(base, network=n, rule=rule, metric=f"rule_minus_min_tw_co2_electric_kg_{g_tag}")
                eff = f"{num(r.value, 3)} {ci(r.ci_lo, r.ci_hi, 3)}"
            body.append(" & ".join([
                RULE[rule], num(v(n, rule, "energy_kwh")), num(el, 3), num(di, 3),
                f"{num(sav, 3)} ({num(red)})", eff, num(v(n, rule, "energy_cost_cop"), 0), num(usd, 2),
            ]) + " \\\\")

    comps = [("static", "complete"), ("static_rank_only", "complete"), ("availability", "complete"),
             ("static", "availability")]
    body_b = [
        panel("Panel B. Information regimes: paired differences, rule min(T+W), fixed queue demand", 4),
        "Network & Comparison & " + head("Detour energy", "(kWh) [95\\% CI]") + " & "
        + head("Electric CO$_2$", "(kg) [95\\% CI]") + " \\\\",
        "\\midrule",
    ]
    for n in NETWORKS:
        if n != NETWORKS[0]:
            body_b.append("\\addlinespace")
        for k, (a, b) in enumerate(comps):
            e = one(inf, network=n, rule="min_tw", regime_a=a, regime_b=b, metric="energy_a_minus_b_kwh")
            c = one(inf, network=n, rule="min_tw", regime_a=a, regime_b=b, metric=f"co2_a_minus_b_kg_{g_tag}")
            lab = f"{REGIME[a]} $-$ {REGIME[b].lower()}"
            body_b.append(" & ".join([NET[n] if k == 0 else "", lab,
                                      f"{num(e.value, 1, sign=True)} {ci(e.ci_lo, e.ci_hi, 1)}",
                                      f"{num(c.value, 3, sign=True)} {ci(c.ci_lo, c.ci_hi, 3)}"]) + " \\\\")

    red_s_grid = [v(n, "min_tw", f"electrification_reduction_pct_{l_tag}_{g_tag_s}") for n in NETWORKS]
    red_s_van = [v(n, "min_tw", f"electrification_reduction_pct_{l_tag_s}_{g_tag}") for n in NETWORKS]
    other = [x for x in prices if x != tariff_missing]
    n_other = int((priced.price_cop_per_kwh.map(f) != tariff_missing).sum())
    n_other_txt = {2: "two", 3: "three", 4: "four", 5: "five"}.get(n_other, str(n_other))

    note = (
        "\\textit{Note}: Means per decision with a nonempty feasible set at the base level, fixed queue demand, all SoC "
        "levels and hours. Detour energy is energy to the battery, without charging losses. Electric CO$_2$: detour energy "
        f"times {num(grid, 3)}~kg CO$_2$e/kWh, the 2024 factor of the national grid for emission inventories "
        f"\\citep{{upme2024sinfe}}. Diesel CO$_2$: distance of the same paths times {num(lkm, 3)}~L/km, the large "
        f"conventional van of the cost scenarios of \\citet[Table~5]{{kin2021charging}}, times {num(gal, 3)}~kg CO$_2$ per "
        "gallon of diesel \\citep[Annex~IV]{decreto9262017carbon}. Electrification effect: diesel minus electric CO$_2$ on "
        "the same paths, an intensity per decision and not a fleet estimate; it comes from the vehicle, not from the "
        "ranking rule. "
        "Rule $-$ min(T+W): paired difference in the same decision. Panel B: decisions that charge under both "
        "regimes. Energy cost: detour energy times the tariff of the "
        f"selected site, {num(tariff_missing, 0)}~COP/kWh at the District sites (charging-infrastructure layer of the "
        f"Secretar\\'{{\\i}}a Distrital de Movilidad; {num(min(other), 0)} to {num(max(other), 0)} at {n_other_txt} other sites, "
        f"and {num(tariff_missing, 0)} assumed where the layer gives no price); it is not an operating cost. USD at the "
        f"representative market rate of {num(trm, 2)}~COP per USD in force from {trm_dates} (Superintendencia "
        "Financiera de Colombia, open-data set 32sa-8pi3 at datos.gov.co). For min(T+W), the electrification reduction "
        f"is {num(min(red_s_grid))} to {num(max(red_s_grid))}\\% with the combined-margin grid factor of "
        f"{num(grid_s, 3)}~kg/kWh \\citep{{upme2024sinfe}} and {num(min(red_s_van))} to {num(max(red_s_van))}\\% for a "
        f"small van at {num(lkm_s, 3)}~L/km \\citep{{kin2021charging}}. Factors, consumption and tariffs are scenario "
        "inputs; none is measured on Bogot\\'a freight vehicles."
    )
    return table("tab:r1-co2",
                 "Detour energy, CO$_2$ and energy cost per decision: electrification effect and ranking-rule effect "
                 "(Panel A) and information effect (Panel B).",
                 "@{}lrrrrcrr@{}", body, note, tabcolsep="3pt", parts=[("@{}llcc@{}", body_b)])


# --------------------------------------------------------------------------------------------


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="carpeta de salida de los .tex")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    args = ap.parse_args()

    p = base_params()
    builders = {
        "generated_r1_before_after.tex": build_before_after,
        "generated_r1_rq1.tex": build_rq1,
        "generated_r1_rq2.tex": build_rq2,
        "generated_r1_rq3.tex": build_rq3,
        "generated_r1_sensitivity.tex": build_sensitivity,
        "generated_r1_co2.tex": build_co2,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, fn in builders.items():
        tex = fn(p)
        if "\\scriptsize" in tex:
            raise SystemExit(f"{name}: no se admite \\scriptsize")
        path = args.out_dir / name
        path.write_text(tex, encoding="utf-8")
        outputs[name] = path
        print(f"escrito {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")

    manifest = {
        "script": "scripts/23_build_r1_latex_tables.py",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "base_parameters": p,
        "inputs": {str(path.relative_to(ROOT)): sha256(path) for _, path in sorted(READ_FILES.items())},
        "outputs": {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): sha256(path)
                    for path in outputs.values()},
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"manifiesto {args.manifest.relative_to(ROOT) if args.manifest.is_relative_to(ROOT) else args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
