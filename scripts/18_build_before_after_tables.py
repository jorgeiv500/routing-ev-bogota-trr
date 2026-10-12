"""Tabla de antes y después de la revisión R1 (C13, por ahora pasos S0 a S2).

Especificación de la fase 2, sección 12. Cada paso es una corrida de la lógica del envío
(02, 03 y 10) en su área de trabajo ([paths_r1].before_after_dirs):
- S0: envío reproducido (C3, `make repro-envio`).
- S1: unión de la prioridad corregida (configs/antes_despues_S1.toml).
- S2: orígenes de Bogotá D.C. acoplados a <= 500 m de la mayor componente fuerte
  (configs/antes_despues_S2.toml).

Por paso: orígenes y cuáles cambian, acoples, conjuntos factibles vacíos, selecciones
inviables del diagnóstico (fastest_unmasked), tiempo y energía medios de las reglas filtradas
y la regla que gana en tiempo. Escribe en [paths_r1].tables_dir. C13 la extenderá con S3 a S5.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402
from routing_ev.r1_io import r1_paths, write_manifest  # noqa: E402

STEP_LABELS = {
    "S0": "Envío original reproducido (C3)",
    "S1": "Unión de la prioridad corregida (mismas reglas de 24 UTAM por puntaje)",
    "S2": "Orígenes: todas las UTAM de Bogotá D.C. con centroide en el recuadro, acople <= 500 m a la mayor componente fuerte (sin raceway)",
}
FILTERED_RULES = ["fastest_feasible", "energy_feasible", "nearest_available", "safe_no_wait", "safe_graph_decision"]
DIAGNOSTIC_RULE = "fastest_unmasked"
COMPOSITE_RULE = "safe_graph_decision"


def _normalize_zone(value: object) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    match = re.match(r"^(UTAM|UPR)0*(\d+)$", text)
    return f"{match.group(1)}{int(match.group(2))}" if match else text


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
    # Las tablas de S2 ya traen MUNCodigo y MUNNombre: se quitan antes de unir para no crear _x/_y.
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
    origins_out = origins[["zone_id", "MUNCodigo", "MUNNombre", "node", "snap_distance_m"]].copy()
    origins_out["step"] = step
    return row, origins_out


def main() -> int:
    started = datetime.now(timezone.utc)
    cfg = load_config()
    paths = r1_paths(cfg)
    paths["tables_dir"].mkdir(parents=True, exist_ok=True)
    steps = dict(cfg["paths_r1"]["before_after_dirs"])
    max_snap = float(cfg["origins"]["max_snap_distance_m"])
    utam = gpd.read_file(ROOT / cfg["local_inputs"]["utam_shapefile_dir"])
    utam = pd.DataFrame(utam.drop(columns="geometry"))
    utam["zone_id"] = utam["UTAM"].map(_normalize_zone)
    utam["MUNCodigo"] = utam["MUNCodigo"].astype(float).astype(int)

    rows, origin_frames, inputs = [], [], []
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
    changes["pattern"] = changes[[f"in_{s}" for s in steps]].apply(
        lambda r: "+".join(s for s, flag in zip(steps, r) if flag), axis=1
    )
    changes = changes.sort_values(["pattern", "zone_id"]).reset_index(drop=True)

    out_table = paths["tables_dir"] / "table_before_after_S0_S2.csv"
    out_changes = paths["tables_dir"] / "table_origin_changes_S0_S1_S2.csv"
    table.to_csv(out_table, index=False)
    changes.to_csv(out_changes, index=False)
    write_manifest(
        paths["logs_dir"] / "build_before_after_tables_manifest.json",
        script="scripts/18_build_before_after_tables.py",
        task="C4 y C13 (S0 a S2)",
        started=started,
        inputs=[Path(__file__), ROOT / "src/routing_ev/r1_io.py", *inputs],
        outputs=[out_table, out_changes],
        extra={"steps": steps, "pattern_counts": changes["pattern"].value_counts().to_dict()},
    )
    print(table.T.to_string())
    print(changes["pattern"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
