"""Tabla de antes y después de la revisión R1 (C13; especificación de la fase 2, sección 12).

Pasos con la lógica del envío (02, 03 y 10 en su área de trabajo, [paths_r1].before_after_dirs):
- S0: envío reproducido (C3, `make repro-envio`).
- S1: unión de la prioridad corregida (configs/antes_despues_S1.toml).
- S2: orígenes de Bogotá D.C. acoplados a <= 500 m de la mayor componente fuerte (sin raceway).
- S2b (etapa 1): S2 con el grafo sin vías exclusivas de buses (configs/antes_despues_S2b.toml).
Para estos pasos, min(T+W)-feasible se calcula aquí sobre la tabla de candidatos del Monte Carlo de
cada paso (mismos filtros de batería, disponibilidad y espera; desempate T y luego energía).

Pasos con el motor nuevo (15; [before_after] y [experiment] del TOML):
- S3: conjunto único de candidatos, N5, energía plana, supuestos de Monte Carlo del envío y min(T+W).
- S4: S3 con fallas independientes por conector y SoC como factor de diseño.
- S5: configuración de la revisión, una fila por red (N5, DC2025, DC2026), nivel base de q y rho.
- Etapa 2 (si existen las salidas de `19 --tarea descomposicion`): pasos intermedios de S4 a S5 en N5 sobre
  los 1.000 estados de S5, cada uno con un ingrediente más en el orden de [stage2.decomposition].chain_order:
  S4' (S4 con los estados de S5), S4a (horarios), S4b (esperas M/M/c), S4c (tráfico medido) y S4d (energía
  con FABDEM, igual a S5-N5).

Por paso: conjuntos vacíos por estado y por 100 decisiones (IC 95 %), selecciones inviables del
diagnóstico por causa, tiempo (T+W) y energía medios de cada regla filtrada y la regla que gana en
tiempo. Escribe table_before_after_S0_S2.csv (pasos del envío) y table_before_after.csv (todos).
"""

from __future__ import annotations

from datetime import datetime, timezone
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

STEP_LABELS = {
    "S0": "Envío original reproducido (C3)",
    "S1": "Unión de la prioridad corregida (mismas reglas de 24 UTAM por puntaje)",
    "S2": "Orígenes: todas las UTAM de Bogotá D.C. con centroide en el recuadro, acople <= 500 m a la mayor componente fuerte (sin raceway)",
    "S2b": "S2 con el grafo sin vías exclusivas de buses (TransMilenio)",
}
FILTERED_RULES = ["fastest_feasible", "energy_feasible", "nearest_available", "safe_no_wait", "safe_graph_decision"]
DIAGNOSTIC_RULE = "fastest_unmasked"
COMPOSITE_RULE = "safe_graph_decision"
# Nombres comunes de las reglas en la tabla completa.
ENVIO_TO_COMMON = {
    "fastest_feasible": "fastest_feasible",
    "energy_feasible": "energy_feasible",
    "nearest_available": "nearest_feasible",
    "safe_graph_decision": "composite",
    "safe_no_wait": "safe_no_wait_envio",
}
ENGINE_TO_COMMON = {
    "fastest": "fastest_feasible",
    "energy": "energy_feasible",
    "nearest": "nearest_feasible",
    "min_tw": "min_tw_feasible",
    "composite": "composite",
    "replenish": "replenish",
}
COMMON_RULES = ["fastest_feasible", "energy_feasible", "nearest_feasible", "min_tw_feasible", "composite", "replenish", "safe_no_wait_envio"]


def _normalize_zone(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    match = re.match(r"^(UTAM|UPR)0*(\d+)$", text)
    return f"{match.group(1)}{int(match.group(2))}" if match else text


def min_tw_from_candidates(base: Path) -> dict[str, float]:
    """min(T+W)-feasible sobre la tabla de candidatos del Monte Carlo del envío (filtros del envío)."""
    c = pd.read_csv(
        base / "tables" / "table_graph_decision_monte_carlo_candidates.csv",
        usecols=["state_id", "zone_id", "charger_name", "route_mode", "dynamic_travel_min", "dynamic_energy_kwh", "waiting_min",
                 "charger_available", "wait_decision_feasible", "battery_decision_feasible"],
    )
    c["tw"] = c["dynamic_travel_min"] + c["waiting_min"]
    f = c.loc[c["battery_decision_feasible"] & c["charger_available"] & c["wait_decision_feasible"]]
    best = f.sort_values(["state_id", "zone_id", "tw", "dynamic_travel_min", "dynamic_energy_kwh", "charger_name", "route_mode"]).drop_duplicates(["state_id", "zone_id"])
    return {
        "served": int(len(best)),
        "time": float(best["tw"].mean()),
        "energy": float(best["dynamic_energy_kwh"].mean()),
        "wait": float(best["waiting_min"].mean()),
    }


def step_metrics(step: str, base: Path, utam: pd.DataFrame, max_snap: float) -> tuple[dict, pd.DataFrame]:
    origins = pd.read_csv(base / "processed" / "bogota_origin_nodes.csv")
    origins["zone_id"] = origins["zone_id"].map(_normalize_zone)
    coverage = pd.read_csv(base / "tables" / "table_graph_coverage_metrics.csv").set_index("metric")["value"]
    summary = pd.read_csv(base / "tables" / "table_graph_decision_monte_carlo_summary.csv").set_index("policy")
    ci = pd.read_csv(base / "tables" / "table_monte_carlo_robustness_ci.csv").set_index("policy")
    actions = pd.read_csv(
        base / "tables" / "table_graph_decision_monte_carlo_actions.csv",
        usecols=["state_id", "policy", "zone_id", "invalid_reason"],
    )
    origins = origins.drop(columns=[c for c in ("MUNCodigo", "MUNNombre") if c in origins.columns])
    origins = origins.merge(utam[["zone_id", "MUNCodigo", "MUNNombre"]], on="zone_id", how="left", validate="one_to_one")
    assert origins["MUNCodigo"].notna().all(), f"{step}: orígenes sin municipio en UTAM2023"
    in_dc = origins["MUNCodigo"].eq(11001)
    states = int(summary.loc[COMPOSITE_RULE, "states"])
    decisions = int(summary.loc[COMPOSITE_RULE, "decisions"])
    empty = int(summary.loc[COMPOSITE_RULE, "no_feasible_actions"])
    for rule in FILTERED_RULES:
        assert int(summary.loc[rule, "no_feasible_actions"]) == empty, "Las reglas filtradas no comparten el conjunto factible"
    empty_rows = actions.loc[actions["policy"].eq(COMPOSITE_RULE) & actions["invalid_reason"].eq("no_feasible_action")]
    empty_rows = empty_rows.assign(zone_id=empty_rows["zone_id"].map(_normalize_zone)).merge(
        origins[["zone_id", "MUNCodigo", "snap_distance_m"]], on="zone_id", how="left"
    )
    times = {rule: float(summary.loc[rule, "mean_operational_time_min"]) for rule in FILTERED_RULES}
    winner = min(times, key=times.get)
    mtw = min_tw_from_candidates(base)
    row = {
        "step": step,
        "description": STEP_LABELS[step],
        "work_dir": str(base.relative_to(ROOT)),
        "graph_nodes": int(coverage["nodes"]),
        "graph_directed_edges": int(coverage["directed_edges"]),
        "origins": int(len(origins)),
        "origins_in_bogota_dc": int(in_dc.sum()),
        "origins_outside_bogota_dc": int((~in_dc).sum()),
        "max_origin_snap_m": float(origins["snap_distance_m"].max()),
        "mean_origin_snap_m": float(origins["snap_distance_m"].mean()),
        "origins_snap_above_max": int(origins["snap_distance_m"].gt(max_snap).sum()),
        "monte_carlo_states": states,
        "decisions_per_rule": decisions,
        "empty_feasible_sets": empty,
        "empty_feasible_sets_per_state": empty / states,
        "empty_feasible_sets_per_state_ci_lo": float(ci.loc[COMPOSITE_RULE, "empty_feasible_set_per_state_lo"]),
        "empty_feasible_sets_per_state_ci_hi": float(ci.loc[COMPOSITE_RULE, "empty_feasible_set_per_state_hi"]),
        "empty_feasible_sets_per_100_decisions": 100.0 * empty / decisions,
        "empty_sets_from_origins_outside_dc": int((empty_rows["MUNCodigo"] != 11001).sum()),
        "empty_sets_from_origins_snap_above_max": int(empty_rows["snap_distance_m"].gt(max_snap).sum()),
        "states_with_empty_set": int(empty_rows["state_id"].nunique()),
        "diagnostic_infeasible_selections": int(summary.loc[DIAGNOSTIC_RULE, "invalid_decisions"]),
        "diagnostic_infeasible_per_state": float(summary.loc[DIAGNOSTIC_RULE, "invalid_decisions"]) / states,
        "diagnostic_infeasible_per_100_decisions": 100.0 * float(summary.loc[DIAGNOSTIC_RULE, "invalid_decisions"]) / decisions,
        "diagnostic_unavailable": int(summary.loc[DIAGNOSTIC_RULE, "unavailable_selections"]),
        "diagnostic_battery": int(summary.loc[DIAGNOSTIC_RULE, "battery_infeasible_selections"]),
        "diagnostic_wait": int(summary.loc[DIAGNOSTIC_RULE, "wait_exceeded_selections"]),
        "served_decisions_filtered_rules": int(summary.loc[COMPOSITE_RULE, "valid_decisions"]),
    }
    for rule in FILTERED_RULES:
        row[f"{rule}_mean_time_min"] = times[rule]
        row[f"{rule}_mean_energy_kwh"] = float(summary.loc[rule, "mean_energy_kwh"])
        row[f"{rule}_mean_wait_min"] = float(summary.loc[rule, "mean_waiting_min"])
    row["winner_time_rule"] = winner
    row["winner_time_mean_min"] = times[winner]
    row["composite_minus_fastest_feasible_min"] = times[COMPOSITE_RULE] - times["fastest_feasible"]
    # Etapa 1: min(T+W)-feasible sobre los candidatos del paso.
    assert mtw["served"] == int(summary.loc[COMPOSITE_RULE, "valid_decisions"]), f"{step}: min(T+W) no atiende las mismas decisiones"
    row["min_tw_mean_time_min"] = mtw["time"]
    row["min_tw_mean_energy_kwh"] = mtw["energy"]
    row["min_tw_mean_wait_min"] = mtw["wait"]
    all_times = {**times, "min_tw": mtw["time"]}
    row["winner_time_rule_with_min_tw"] = min(all_times, key=all_times.get)
    row["composite_minus_min_tw_min"] = times[COMPOSITE_RULE] - mtw["time"]
    origins_out = origins[["zone_id", "MUNCodigo", "MUNNombre", "node", "snap_distance_m"]].copy()
    origins_out["step"] = step
    return row, origins_out


def common_row_from_envio(row: dict) -> dict:
    out = {k: row[k] for k in (
        "step", "description", "graph_nodes", "graph_directed_edges", "origins", "max_origin_snap_m", "mean_origin_snap_m",
        "monte_carlo_states", "decisions_per_rule", "empty_feasible_sets", "empty_feasible_sets_per_state",
        "empty_feasible_sets_per_state_ci_lo", "empty_feasible_sets_per_state_ci_hi", "empty_feasible_sets_per_100_decisions",
        "states_with_empty_set", "diagnostic_infeasible_selections", "diagnostic_infeasible_per_state",
        "diagnostic_infeasible_per_100_decisions", "served_decisions_filtered_rules")}
    out.update({"source": row["work_dir"], "network": "N5 (envío)", "engine": "envío (03, 10)", "decisions_per_state": row["decisions_per_rule"] / row["monte_carlo_states"],
                "diagnostic_down": row["diagnostic_unavailable"], "diagnostic_closed": np.nan, "diagnostic_battery": row["diagnostic_battery"],
                "diagnostic_saturated": np.nan, "diagnostic_wait": row["diagnostic_wait"]})
    for old, new in ENVIO_TO_COMMON.items():
        out[f"{new}_mean_TW_min"] = row[f"{old}_mean_time_min"]
        out[f"{new}_mean_E_kwh"] = row[f"{old}_mean_energy_kwh"]
        out[f"{new}_mean_W_min"] = row[f"{old}_mean_wait_min"]
    out["min_tw_feasible_mean_TW_min"] = row["min_tw_mean_time_min"]
    out["min_tw_feasible_mean_E_kwh"] = row["min_tw_mean_energy_kwh"]
    out["min_tw_feasible_mean_W_min"] = row["min_tw_mean_wait_min"]
    return out


def engine_rows(step: str, a: dict, m: dict, boot, graph: pd.Series, origins: pd.DataFrame, description: str) -> list[dict]:
    rows = []
    rules, rs, causes = m["rules"], m["rule_sums"], m["causes"]
    S = a["n_dec"].shape[0]
    for n, net in enumerate(m["dims"]["network"]):
        dec = a["n_dec"][:, :, n, 0].sum((1, 2))
        ne = a["n_nonempty"][:, :, n, 0].sum((1, 2))
        emp = dec - ne
        p, lo, hi = boot.ratio(emp[:, None], np.ones((S, 1)))
        dg = a["diag"][:, :, n, 0].sum((1, 2))  # (S, causes)
        R = a["rule"][:, :, n, 0].sum((1, 2))  # (S, rules, sums)
        out = {
            "step": step if len(m["dims"]["network"]) == 1 else f"{step}-{net}",
            "description": description,
            "source": f"data/processed/r1/experiment_{step}_state_sums.npz",
            "engine": "motor nuevo (15)",
            "network": net,
            "graph_nodes": int(graph["nodes"]),
            "graph_directed_edges": int(graph["directed_edges"]),
            "origins": int(len(origins)),
            "max_origin_snap_m": float(origins["snap_distance_m"].max()),
            "mean_origin_snap_m": float(origins["snap_distance_m"].mean()),
            "monte_carlo_states": S,
            "decisions_per_state": float(dec.mean()),
            "decisions_per_rule": float(dec.sum()),
            "empty_feasible_sets": float(emp.sum()),
            "empty_feasible_sets_per_state": float(p[0]),
            "empty_feasible_sets_per_state_ci_lo": float(lo[0]),
            "empty_feasible_sets_per_state_ci_hi": float(hi[0]),
            "empty_feasible_sets_per_100_decisions": float(100 * emp.sum() / dec.sum()),
            "states_with_empty_set": int((emp > 0).sum()),
            "diagnostic_infeasible_selections": float(dg.sum()),
            "diagnostic_infeasible_per_state": float(dg.sum() / S),
            "diagnostic_infeasible_per_100_decisions": float(100 * dg.sum() / dec.sum()),
            "served_decisions_filtered_rules": float(ne.sum()),
        }
        # Etapa 2: IC de los vacíos por 100 decisiones y causa del vacío (secuencial) por 100 decisiones.
        p100, lo100, hi100 = boot.ratio(100 * emp[:, None], dec[:, None])
        out["empty_per_100_ci_lo"], out["empty_per_100_ci_hi"] = float(lo100[0]), float(hi100[0])
        ec = a["empty_cause"][:, :, n, 0].sum((0, 1, 2))
        for ci, cname in enumerate(causes):
            out[f"empty_cause_{cname}_per_100"] = float(100 * ec[ci] / dec.sum())
        for ci, cname in enumerate(causes):
            out[f"diagnostic_{cname}"] = float(dg[:, ci].sum())
        for ri, rule in enumerate(rules):
            name = ENGINE_TO_COMMON[rule]
            out[f"{name}_mean_TW_min"] = float(R[:, ri, rs.index("TW")].sum() / ne.sum())
            out[f"{name}_mean_E_kwh"] = float(R[:, ri, rs.index("E")].sum() / ne.sum())
            out[f"{name}_mean_W_min"] = float(R[:, ri, rs.index("W")].sum() / ne.sum())
        rows.append(out)
    return rows


def finish_common(table: pd.DataFrame) -> pd.DataFrame:
    rules = [r for r in COMMON_RULES if r != "safe_no_wait_envio"]
    tw = table[[f"{r}_mean_TW_min" for r in rules]]
    table["winner_time_rule"] = tw.idxmin(axis=1).str.replace("_mean_TW_min", "", regex=False)
    table["winner_time_mean_min"] = tw.min(axis=1)
    table["composite_minus_fastest_feasible_min"] = table["composite_mean_TW_min"] - table["fastest_feasible_mean_TW_min"]
    table["composite_minus_min_tw_min"] = table["composite_mean_TW_min"] - table["min_tw_feasible_mean_TW_min"]
    return table


def main() -> int:
    started = datetime.now(timezone.utc)
    cfg = load_config()
    paths = r1_paths(cfg)
    proc, tables = paths["processed_dir"], paths["tables_dir"]
    paths["tables_dir"].mkdir(parents=True, exist_ok=True)
    steps = dict(cfg["paths_r1"]["before_after_dirs"])
    max_snap = float(cfg["origins"]["max_snap_distance_m"])
    utam = gpd.read_file(ROOT / cfg["local_inputs"]["utam_shapefile_dir"])
    utam = pd.DataFrame(utam.drop(columns="geometry"))
    utam["zone_id"] = utam["UTAM"].map(_normalize_zone)
    utam["MUNCodigo"] = utam["MUNCodigo"].astype(float).astype(int)

    rows, origin_frames, inputs = [], [], [Path(__file__)]
    for step, rel in steps.items():
        base = ROOT / rel
        row, origins = step_metrics(step, base, utam, max_snap)
        rows.append(row)
        origin_frames.append(origins)
        inputs += [
            base / "processed" / "bogota_origin_nodes.csv",
            base / "tables" / "table_graph_coverage_metrics.csv",
            base / "tables" / "table_graph_decision_monte_carlo_summary.csv",
            base / "tables" / "table_monte_carlo_robustness_ci.csv",
            base / "tables" / "table_graph_decision_monte_carlo_actions.csv",
            base / "tables" / "table_graph_decision_monte_carlo_candidates.csv",
        ]
    table = pd.DataFrame(rows)
    zone_sets = {f["step"].iloc[0]: set(f["zone_id"]) for f in origin_frames}
    s0 = zone_sets.get("S0", set())
    table["origins_kept_from_S0"] = [len(zone_sets[s] & s0) for s in table["step"]]
    table["origins_new_vs_S0"] = [len(zone_sets[s] - s0) for s in table["step"]]
    table["origins_dropped_vs_S0"] = [len(s0 - zone_sets[s]) for s in table["step"]]

    long = pd.concat(origin_frames, ignore_index=True)
    wide = long.pivot_table(index="zone_id", columns="step", values="snap_distance_m", aggfunc="first")
    wide.columns = [f"snap_m_{c}" for c in wide.columns]
    changes = wide.reset_index().merge(utam[["zone_id", "UTAMNombre", "LOCNombre", "MUNCodigo", "MUNNombre"]], on="zone_id", how="left")
    for step in steps:
        changes[f"in_{step}"] = changes["zone_id"].isin(zone_sets[step])
    changes["pattern"] = changes[[f"in_{s}" for s in steps]].apply(lambda r: "+".join(s for s, flag in zip(steps, r) if flag), axis=1)
    changes = changes.sort_values(["pattern", "zone_id"]).reset_index(drop=True)

    out_s0s2 = tables / "table_before_after_S0_S2.csv"
    out_changes = tables / "table_origin_changes_S0_S1_S2.csv"
    table.to_csv(out_s0s2, index=False)
    changes.to_csv(out_changes, index=False)

    # Tabla completa: pasos del envío y pasos del motor nuevo.
    common = [common_row_from_envio(r) for r in rows]
    graph = pd.read_csv(tables / "table_graph_coverage_metrics.csv").set_index("metric")["value"]
    origins_r1 = pd.read_csv(proc / "bogota_origin_nodes.csv")
    inputs += [tables / "table_graph_coverage_metrics.csv", proc / "bogota_origin_nodes.csv"]
    bcfg = cfg["experiment"]["bootstrap"]
    for step in list(cfg["before_after"]["steps_new_engine"]) + ["S5"]:
        a, m = sum16.load(proc, step)
        boot = sum16.Boot(a["n_dec"].shape[0], int(bcfg["n"]), int(bcfg["seed"]), float(bcfg["confidence"]))
        desc = cfg["before_after"][step]["description"] if step in cfg["before_after"] else (
            "Configuración de la revisión: redes oficiales, Waze y Bitcarrier, energía según D23, horarios, fallas por conector, colas M/M/c; nivel base de q y rho; horas 7, 10, 13, 16 y 19; siete niveles de SoC")
        common += engine_rows(step, a, m, boot, graph, origins_r1, desc)
        inputs += [proc / f"experiment_{step}_state_sums.npz", proc / f"experiment_{step}_meta.json"]
    # Etapa 2: pasos intermedios de S4 a S5 (N5, estados de S5).
    if "stage2" in cfg:
        factors = list(cfg["stage2"]["decomposition"]["chain_order"])
        labels = {0: "S4'", 1: "S4a", 2: "S4b", 3: "S4c", 4: "S4d"}
        descs = {0: "S4 con los 1.000 estados de S5 (mismos días, conectores y uniformes de cola; multiplicador y esperas gamma del envío sorteados con [stage2.decomposition].envio_draws_seed)"}
        for k, f in enumerate(factors):
            descs[k + 1] = f"{labels[k]} más {f} (decisión de diseño de la revisión R1: un ingrediente a la vez, orden de [stage2.decomposition].chain_order)"
        for k in range(len(factors) + 1):
            on = set(factors[:k])
            code = "".join(f"{f[0]}{int(f in on)}" for f in factors)
            npz = proc / f"stage2_decomp_{code}_state_sums.npz"
            if not npz.exists():
                continue
            a = dict(np.load(npz))
            m = json.loads((proc / f"stage2_decomp_{code}_meta.json").read_text(encoding="utf-8"))
            boot = sum16.Boot(a["n_dec"].shape[0], int(bcfg["n"]), int(bcfg["seed"]), float(bcfg["confidence"]))
            rows_d = engine_rows(labels[k], a, m, boot, graph, origins_r1, descs[k])
            for r in rows_d:
                r["source"] = str(npz.relative_to(ROOT))
                r["engine"] = "motor nuevo (19, descomposición)"
            common += rows_d
            inputs += [npz, proc / f"stage2_decomp_{code}_meta.json"]
    order = ["S0", "S1", "S2", "S2b", "S3", "S4", "S4'", "S4a", "S4b", "S4c", "S4d", "S5-N5", "S5-DC2025", "S5-DC2026"]
    common = sorted(common, key=lambda r: order.index(r["step"]) if r["step"] in order else len(order))
    full = finish_common(pd.DataFrame(common))
    out_full = tables / "table_before_after.csv"
    full.to_csv(out_full, index=False)

    write_manifest(
        paths["logs_dir"] / "build_before_after_tables_manifest.json",
        script="scripts/18_build_before_after_tables.py",
        task="C4 y C13 (S0 a S5)",
        started=started,
        inputs=[*inputs, ROOT / "src/routing_ev/r1_io.py"],
        outputs=[out_s0s2, out_changes, out_full],
        seed=int(bcfg["seed"]),
        extra={"steps": steps, "pattern_counts": changes["pattern"].value_counts().to_dict()},
    )
    cols = ["step", "monte_carlo_states", "decisions_per_state", "empty_feasible_sets_per_100_decisions", "diagnostic_infeasible_per_100_decisions",
            "fastest_feasible_mean_TW_min", "min_tw_feasible_mean_TW_min", "composite_mean_TW_min", "energy_feasible_mean_E_kwh", "winner_time_rule"]
    print(full[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
