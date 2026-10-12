from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402


WAIT_LIMIT_MIN = 15.0
DIESEL_KG_CO2E_PER_GAL = 10.133
GAL_TO_L = 3.78541


def _latex_escape(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def _fmt(value: float | int | np.floating, digits: int = 2) -> str:
    if pd.isna(value):
        return "--"
    return f"{float(value):.{digits}f}"


def _fmt_int(value: float | int | np.floating) -> str:
    if pd.isna(value):
        return "--"
    return f"{int(round(float(value))):,}"


def _fmt_ci(row: pd.Series, metric: str, digits: int = 2) -> str:
    return (
        f"{row[f'{metric}_estimate']:.{digits}f}"
        f" [{row[f'{metric}_lo']:.{digits}f},{row[f'{metric}_hi']:.{digits}f}]"
    )


def _policy_label(policy: str) -> str:
    labels = {
        "fastest_unmasked": "Fastest unmasked",
        "energy_unmasked": "Energy unmasked",
        "nearest_route_unmasked": "Nearest-route unmasked",
        "battery_mask_only": "Battery mask only",
        "availability_mask_only": "Availability mask only",
        "fastest_feasible": "Fastest feasible",
        "energy_feasible": "Energy feasible",
        "nearest_available": "Nearest available",
        "safe_no_wait": "Safe no-wait",
        "safe_graph_decision": "Safe graph decision",
        "soft_penalty_m10": "Soft penalty",
        "soft_penalty_m30": "Soft penalty",
        "soft_penalty_m60": "Soft penalty",
        "soft_penalty_m120": "Soft penalty",
        "hard_mask_fastest": "Hard mask + fastest",
        "hard_mask_safe": "Hard mask + safe score",
    }
    return labels.get(policy, policy.replace("_", " ").title())


def _scenario_label(scenario: str) -> str:
    labels = {
        "nominal": "Nominal",
        "low_soc": "Low SoC",
        "charger_outage": "Charger outage",
        "charging_delay": "Charging delay",
        "compound_stress": "Compound stress",
        "monte_carlo": "Monte Carlo",
    }
    return labels.get(scenario, scenario.replace("_", " ").title())


def _failure_decomposition(actions: pd.DataFrame, scenario_name: str | None = None) -> pd.DataFrame:
    rows = []
    group_cols: str | list[str] = "policy" if scenario_name else ["scenario", "policy"]
    for keys, group in actions.groupby(group_cols):
        if scenario_name:
            scenario = scenario_name
            policy = str(keys)
        else:
            scenario, policy = keys
        invalid = ~group["valid_decision"].astype(bool)
        reason = group["invalid_reason"].fillna("")
        availability = int((reason == "charger_unavailable").sum())
        battery = int((reason == "battery_infeasible").sum())
        wait = int((reason == "wait_exceeded").sum())
        empty = int((reason == "no_feasible_action").sum())
        rows.append(
            {
                "scenario": scenario,
                "policy": policy,
                "decisions": int(len(group)),
                "unsafe_selected": int((invalid & reason.ne("no_feasible_action")).sum()),
                "empty_feasible_set": empty,
                "battery_violation": battery,
                "availability_violation": availability,
                "wait_violation": wait,
                "return_path_violation": 0,
                "valid_served": int(group["valid_decision"].astype(bool).sum()),
                "valid_served_pct": 100.0 * float(group["valid_decision"].astype(bool).mean()),
                "mean_feasible_actions_retained": float(group["masked_feasible_actions"].mean()),
            }
        )
    return pd.DataFrame(rows)


def build_failure_tables(tables_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    deterministic = pd.read_csv(tables_dir / "table_graph_decision_layer_actions.csv")
    monte_carlo = pd.read_csv(tables_dir / "table_graph_decision_monte_carlo_actions.csv")
    decomposition = pd.concat(
        [
            _failure_decomposition(deterministic),
            _failure_decomposition(monte_carlo, "monte_carlo"),
        ],
        ignore_index=True,
    )
    decomposition.to_csv(tables_dir / "table_feasibility_failure_decomposition.csv", index=False)

    reason = monte_carlo["invalid_reason"].fillna("")
    monte_state = (
        monte_carlo.assign(
            unsafe_selected=(~monte_carlo["valid_decision"].astype(bool)) & reason.ne("no_feasible_action"),
            empty_feasible_set=reason.eq("no_feasible_action"),
            valid=monte_carlo["valid_decision"].astype(bool),
        )
        .groupby(["policy", "state_id"], as_index=False)
        .agg(
            decisions=("zone_id", "count"),
            unsafe_selected=("unsafe_selected", "sum"),
            empty_feasible_set=("empty_feasible_set", "sum"),
            valid_served=("valid", "sum"),
            mean_feasible_actions_retained=("masked_feasible_actions", "mean"),
        )
    )
    monte_state["valid_served_pct"] = 100.0 * monte_state["valid_served"] / monte_state["decisions"]
    monte_state.to_csv(tables_dir / "table_feasibility_failure_by_monte_carlo_state.csv", index=False)
    return decomposition, monte_state


def _candidate_violations(candidates: pd.DataFrame) -> pd.DataFrame:
    work = candidates.copy()
    if "wait_decision_feasible" not in work.columns:
        work["wait_decision_feasible"] = work["waiting_min"].fillna(np.inf).le(WAIT_LIMIT_MIN)
    work["battery_violation"] = ~work["battery_decision_feasible"].astype(bool)
    work["availability_violation"] = ~work["charger_available"].astype(bool)
    work["wait_violation"] = ~work["wait_decision_feasible"].astype(bool)
    work["return_path_violation"] = False
    work["violation_count"] = (
        work["battery_violation"].astype(int)
        + work["availability_violation"].astype(int)
        + work["wait_violation"].astype(int)
        + work["return_path_violation"].astype(int)
    )
    work["operational_time_min"] = work["dynamic_travel_min"] + work["waiting_min"].fillna(0.0)
    work["score_base"] = (
        work["dynamic_travel_min"]
        + work["waiting_min"].fillna(0.0)
        + 4.0 * work["dynamic_energy_kwh"]
        + 120.0 * work["decision_low_soc_risk"]
    )
    return work


def _summarize_selection(selected: pd.DataFrame, total_decisions: int, states: int, policy: str, penalty_m: str) -> dict[str, object]:
    if selected.empty:
        valid = selected
    else:
        valid = selected.loc[selected["violation_count"].eq(0)].copy()
    unsafe = int(len(selected) - len(valid))
    empty = int(total_decisions - len(selected))
    return {
        "policy": policy,
        "penalty_m": penalty_m,
        "decisions": total_decisions,
        "unsafe_selected": unsafe,
        "empty_feasible_set": empty,
        "valid_served": int(len(valid)),
        "unsafe_selected_per_state": unsafe / states,
        "empty_feasible_set_per_state": empty / states,
        "valid_served_pct": 100.0 * len(valid) / total_decisions,
        "mean_operational_time_min": float(valid["operational_time_min"].mean()) if not valid.empty else np.nan,
        "mean_energy_kwh": float(valid["dynamic_energy_kwh"].mean()) if not valid.empty else np.nan,
        "p95_operational_time_min": float(np.quantile(valid["operational_time_min"], 0.95)) if not valid.empty else np.nan,
        "mean_feasible_actions_retained": float(
            selected.groupby(["state_id", "zone_id"]).size().mean()
        )
        if not selected.empty
        else 0.0,
    }


def build_soft_penalty_table(tables_dir: Path) -> pd.DataFrame:
    candidates = _candidate_violations(pd.read_csv(tables_dir / "table_graph_decision_monte_carlo_candidates.csv"))
    keys = ["state_id", "zone_id"]
    total_decisions = int(candidates[keys].drop_duplicates().shape[0])
    states = int(candidates["state_id"].nunique())
    rows: list[dict[str, object]] = []

    fastest = candidates.sort_values(keys + ["score_fastest"]).drop_duplicates(keys).copy()
    rows.append(_summarize_selection(fastest, total_decisions, states, "fastest_unmasked", "--"))

    for penalty in [10, 30, 60, 120]:
        pool = candidates.copy()
        pool["soft_score"] = pool["score_base"] + penalty * pool["violation_count"]
        selected = pool.sort_values(keys + ["soft_score"]).drop_duplicates(keys).copy()
        rows.append(_summarize_selection(selected, total_decisions, states, f"soft_penalty_m{penalty}", str(penalty)))

    hard = candidates.loc[candidates["violation_count"].eq(0)].copy()
    fastest_hard = hard.sort_values(keys + ["score_fastest"]).drop_duplicates(keys).copy()
    rows.append(_summarize_selection(fastest_hard, total_decisions, states, "hard_mask_fastest", r"$\infty$"))
    safe_hard = hard.sort_values(keys + ["score_base"]).drop_duplicates(keys).copy()
    rows.append(_summarize_selection(safe_hard, total_decisions, states, "hard_mask_safe", r"$\infty$"))
    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_soft_penalty_comparison.csv", index=False)
    return table


def build_monte_carlo_distribution_table(tables_dir: Path) -> pd.DataFrame:
    actions = pd.read_csv(tables_dir / "table_graph_decision_monte_carlo_actions.csv")
    states = actions.drop_duplicates("state_id")
    candidates = pd.read_csv(tables_dir / "table_graph_decision_monte_carlo_candidates.csv")
    available_waits = candidates.loc[candidates["charger_available"].astype(bool), "waiting_min"].dropna()
    rows = [
        {
            "variable": "Initial SoC",
            "distribution": "Uniform",
            "range_or_parameters": "0.22-0.85",
            "observed_summary": f"{states['initial_soc_fraction'].min():.3f}-{states['initial_soc_fraction'].max():.3f}",
            "applied_to": "Vehicle state",
        },
        {
            "variable": "Traffic multiplier",
            "distribution": "Clipped lognormal",
            "range_or_parameters": "mu=0, sigma=0.16, clipped 0.75-1.55",
            "observed_summary": f"{states['traffic_multiplier'].min():.3f}-{states['traffic_multiplier'].max():.3f}",
            "applied_to": "Route time and energy",
        },
        {
            "variable": "Charger outage",
            "distribution": "Bernoulli plus dominant-charger stress",
            "range_or_parameters": "p=0.08, plus 0.12 if SoC<0.35; dominant charger p=0.18",
            "observed_summary": f"{states['outage_count'].mean():.2f} mean outages/state",
            "applied_to": "Charger state",
        },
        {
            "variable": "Waiting time",
            "distribution": "Gamma with dominant-charger shift",
            "range_or_parameters": "shape=1.6, scale=3.2, plus 6 min for dominant charger",
            "observed_summary": f"{available_waits.mean():.2f} mean, {np.quantile(available_waits, 0.95):.2f} P95 min",
            "applied_to": "Available charger state",
        },
        {
            "variable": "Wait threshold",
            "distribution": "Fixed base, sensitivity grid",
            "range_or_parameters": f"{WAIT_LIMIT_MIN:.0f} min base; 10-30 min sensitivity",
            "observed_summary": f"{WAIT_LIMIT_MIN:.0f} min",
            "applied_to": "Feasibility mask",
        },
    ]
    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_monte_carlo_state_distributions.csv", index=False)
    return table


def _bootstrap_policy(group: pd.DataFrame, rng: np.random.Generator, n_bootstrap: int = 1000) -> dict[str, tuple[float, float, float]]:
    state_ids = sorted(group["state_id"].unique())
    position = {state_id: idx for idx, state_id in enumerate(state_ids)}
    n_states = len(state_ids)
    unsafe = np.zeros(n_states)
    empty = np.zeros(n_states)
    valid_count = np.zeros(n_states)
    decisions = np.zeros(n_states)
    time_sum = np.zeros(n_states)
    time_count = np.zeros(n_states)
    energy_sum = np.zeros(n_states)
    energy_count = np.zeros(n_states)
    time_values: list[np.ndarray] = [np.array([], dtype=float) for _ in range(n_states)]

    for state_id, state_group in group.groupby("state_id"):
        idx = position[state_id]
        reason = state_group["invalid_reason"].fillna("")
        valid = state_group["valid_decision"].astype(bool)
        unsafe[idx] = int((~valid & reason.ne("no_feasible_action")).sum())
        empty[idx] = int(reason.eq("no_feasible_action").sum())
        valid_count[idx] = int(valid.sum())
        decisions[idx] = int(len(state_group))
        valid_group = state_group.loc[valid]
        time = valid_group["operational_time_min"].dropna().to_numpy(dtype=float)
        energy = valid_group["energy_kwh"].dropna().to_numpy(dtype=float)
        time_values[idx] = time
        time_sum[idx] = time.sum()
        time_count[idx] = len(time)
        energy_sum[idx] = energy.sum()
        energy_count[idx] = len(energy)

    def calculate(indices: np.ndarray) -> dict[str, float]:
        valid_times = np.concatenate([time_values[i] for i in indices if len(time_values[i])])
        return {
            "unsafe_selected_per_state": float(unsafe[indices].sum() / len(indices)),
            "empty_feasible_set_per_state": float(empty[indices].sum() / len(indices)),
            "valid_served_pct": float(100.0 * valid_count[indices].sum() / decisions[indices].sum()),
            "mean_operational_time_min": float(time_sum[indices].sum() / max(time_count[indices].sum(), 1.0)),
            "p95_operational_time_min": float(np.quantile(valid_times, 0.95)) if len(valid_times) else np.nan,
            "mean_energy_kwh": float(energy_sum[indices].sum() / max(energy_count[indices].sum(), 1.0)),
        }

    actual = calculate(np.arange(n_states))
    samples: dict[str, list[float]] = {metric: [] for metric in actual}
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n_states, size=n_states)
        result = calculate(indices)
        for metric, value in result.items():
            samples[metric].append(value)

    intervals = {}
    for metric, estimate in actual.items():
        arr = np.asarray(samples[metric], dtype=float)
        intervals[metric] = (estimate, float(np.nanquantile(arr, 0.025)), float(np.nanquantile(arr, 0.975)))
    return intervals


def build_monte_carlo_ci_table(tables_dir: Path) -> pd.DataFrame:
    actions = pd.read_csv(tables_dir / "table_graph_decision_monte_carlo_actions.csv")
    rng = np.random.default_rng(20260425)
    rows = []
    for policy, group in actions.groupby("policy"):
        intervals = _bootstrap_policy(group, rng)
        row: dict[str, object] = {"policy": policy, "states": int(group["state_id"].nunique())}
        for metric, (estimate, lo, hi) in intervals.items():
            row[f"{metric}_estimate"] = estimate
            row[f"{metric}_lo"] = lo
            row[f"{metric}_hi"] = hi
        rows.append(row)
    order = {
        "fastest_unmasked": 0,
        "battery_mask_only": 1,
        "availability_mask_only": 2,
        "fastest_feasible": 3,
        "energy_feasible": 4,
        "nearest_available": 5,
        "safe_no_wait": 6,
        "safe_graph_decision": 7,
    }
    table = pd.DataFrame(rows).sort_values("policy", key=lambda values: values.map(order).fillna(99))
    table.to_csv(tables_dir / "table_monte_carlo_robustness_ci.csv", index=False)
    return table


def build_battery_binding_stress_table(tables_dir: Path, cfg: dict) -> pd.DataFrame:
    candidates = pd.read_csv(tables_dir / "table_safe_policy_candidate_actions.csv")
    candidates = candidates.loc[candidates["status"].eq("ok")].copy()
    battery_kwh = float(cfg["routing"]["van_battery_kwh"])
    rows = []
    for initial_soc in [0.15, 0.20, 0.25, 0.35]:
        for reserve_soc in [0.10, 0.15, 0.20]:
            for payload_multiplier in [1.0, 1.2, 1.4]:
                work = candidates.copy()
                work["stress_energy_kwh"] = work["energy_kwh"] * payload_multiplier
                work["soc_margin_fraction"] = initial_soc - work["stress_energy_kwh"] / battery_kwh - reserve_soc
                work["battery_feasible_stress"] = work["soc_margin_fraction"].ge(0.0)
                fastest = work.sort_values(["zone_id", "travel_min"]).drop_duplicates("zone_id")
                unsafe_fastest = int((~fastest["battery_feasible_stress"]).sum())
                selected = []
                for _zone, group in work.groupby("zone_id"):
                    feasible = group.loc[group["battery_feasible_stress"]].copy()
                    if feasible.empty:
                        continue
                    feasible["stress_low_soc_risk"] = np.maximum(0.0, 0.20 - feasible["soc_margin_fraction"])
                    feasible["stress_score"] = (
                        feasible["travel_min"] + 4.0 * feasible["stress_energy_kwh"] + 120.0 * feasible["stress_low_soc_risk"]
                    )
                    best = feasible.sort_values("stress_score").iloc[0].copy()
                    best["battery_feasible_actions"] = len(feasible)
                    selected.append(best)
                selected_df = pd.DataFrame(selected)
                origins = int(work["zone_id"].nunique())
                empty = origins - len(selected_df)
                rows.append(
                    {
                        "initial_soc_fraction": initial_soc,
                        "reserve_soc_fraction": reserve_soc,
                        "payload_multiplier": payload_multiplier,
                        "unsafe_battery_selected_fastest": unsafe_fastest,
                        "empty_feasible_set": int(empty),
                        "valid_served_pct": 100.0 * len(selected_df) / origins,
                        "mean_battery_feasible_actions_retained": float(
                            work.groupby("zone_id")["battery_feasible_stress"].sum().mean()
                        ),
                        "mean_operational_time_min": float(selected_df["travel_min"].mean()) if not selected_df.empty else np.nan,
                        "mean_energy_kwh": float(selected_df["stress_energy_kwh"].mean()) if not selected_df.empty else np.nan,
                        "min_soc_margin_fraction": float(selected_df["soc_margin_fraction"].min()) if not selected_df.empty else np.nan,
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_battery_binding_stress.csv", index=False)
    return table


def build_threshold_sensitivity_table(tables_dir: Path) -> pd.DataFrame:
    candidates = _candidate_violations(pd.read_csv(tables_dir / "table_graph_decision_monte_carlo_candidates.csv"))
    keys = ["state_id", "zone_id"]
    total_decisions = int(candidates[keys].drop_duplicates().shape[0])
    states = int(candidates["state_id"].nunique())
    rows = []
    for wait_limit in [10.0, 15.0, 20.0, 30.0]:
        pool = candidates.loc[
            candidates["battery_decision_feasible"].astype(bool)
            & candidates["charger_available"].astype(bool)
            & candidates["waiting_min"].fillna(np.inf).le(wait_limit)
        ].copy()
        pool["threshold_score"] = (
            pool["dynamic_travel_min"]
            + pool["waiting_min"].fillna(0.0)
            + 4.0 * pool["dynamic_energy_kwh"]
            + 120.0 * pool["decision_low_soc_risk"]
        )
        selected = pool.sort_values(keys + ["threshold_score"]).drop_duplicates(keys).copy()
        charger_share = selected["charger_name"].value_counts(normalize=True).max() if not selected.empty else np.nan
        rows.append(
            {
                "threshold_type": "wait_limit_min",
                "threshold_value": wait_limit,
                "valid_served_pct": 100.0 * len(selected) / total_decisions,
                "empty_feasible_set_per_state": (total_decisions - len(selected)) / states,
                "mean_feasible_actions_retained": float(pool.groupby(keys).size().mean()) if not pool.empty else 0.0,
                "mean_operational_time_min": float(selected["operational_time_min"].mean()) if not selected.empty else np.nan,
                "mean_energy_kwh": float(selected["dynamic_energy_kwh"].mean()) if not selected.empty else np.nan,
                "charger_concentration_max_share": float(charger_share),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_threshold_sensitivity.csv", index=False)
    return table


def build_environment_sensitivity_table(tables_dir: Path, cfg: dict | None = None) -> pd.DataFrame:
    safe = pd.read_csv(tables_dir / "table_seed_route_results.csv")
    safe = safe.loc[safe["strategy"].eq("safe_masked_policy")].copy()
    distance_km = float(safe["distance_km"].sum())
    base_energy = float(safe["energy_kwh"].sum())
    heavy_energy = base_energy
    # Revisión R1 (C12, D13): con energy.envio_heavy_payload_row_from_09 = false no se lee la tabla
    # que escribe 09 y la fila de carga pesada sale. Sin la clave (envío), todo sigue igual.
    use_09 = bool((cfg or {}).get("energy", {}).get("envio_heavy_payload_row_from_09", True))
    sensitivity_path = tables_dir / "table_operational_service_energy_sensitivity.csv"
    if use_09 and sensitivity_path.exists():
        sensitivity = pd.read_csv(sensitivity_path)
        heavy = sensitivity.loc[sensitivity["scenario"].eq("Heavy payload stress")]
        if not heavy.empty:
            heavy_energy = float(heavy["total_energy_kwh"].iloc[0])
    scenarios = [
        ("Conservative", base_energy, 0.09, 0.350, 1100.0, 8000.0),
        ("Base", base_energy, 0.12, 0.220, 882.2969, 9065.0),
        ("Heavy-payload base factors", heavy_energy, 0.12, 0.220, 882.2969, 9065.0),
        ("Optimistic", base_energy, 0.16, 0.120, 700.0, 11000.0),
    ]
    if not use_09:
        scenarios = [row for row in scenarios if row[0] != "Heavy-payload base factors"]
    rows = []
    for scenario, electric_energy, diesel_l_per_km, grid_factor, electricity_price, diesel_price in scenarios:
        diesel_gal = distance_km * diesel_l_per_km / GAL_TO_L
        diesel_co2e = diesel_gal * DIESEL_KG_CO2E_PER_GAL
        electric_co2e = electric_energy * grid_factor
        diesel_cost = diesel_gal * diesel_price
        electric_cost = electric_energy * electricity_price
        rows.append(
            {
                "scenario": scenario,
                "diesel_consumption_l_per_km": diesel_l_per_km,
                "grid_factor_kgco2e_per_kwh": grid_factor,
                "electricity_price_cop_per_kwh": electricity_price,
                "diesel_price_cop_per_gal": diesel_price,
                "electric_energy_kwh": electric_energy,
                "co2e_reduction_pct": 100.0 * (diesel_co2e - electric_co2e) / diesel_co2e,
                "cost_reduction_pct": 100.0 * (diesel_cost - electric_cost) / diesel_cost,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_environment_cost_sensitivity.csv", index=False)
    return table


def build_assumptions_table(tables_dir: Path, cfg: dict) -> pd.DataFrame:
    battery = float(cfg["routing"]["van_battery_kwh"])
    reserve = float(cfg["routing"]["soc_min_fraction"])
    consumption = float(cfg["routing"]["base_consumption_kwh_per_km"])
    rows = [
        ("Vehicle type", "Electric urban freight van/truck envelope", "Light-medium duty envelope", "Screening class"),
        ("Usable battery", f"{battery:.0f} kWh nominal", "Payload and SoC stress", "Feasibility"),
        ("Reserve SoC", f"{reserve:.0%}", "10-20%", "Hard mask"),
        ("Base energy per km", f"{consumption:.2f} kWh/km", "Payload multiplier 1.0-1.4", "Energy proxy"),
        ("Connector compatibility", "Public fast-charger compatibility assumed", "Incompatible sites filtered in scenario use", "Charger feasibility"),
        ("Charger power", "Public fast-charging site class", "Waiting-time scenarios instead of live telemetry", "Charging access"),
        ("Max acceptable wait", f"{WAIT_LIMIT_MIN:.0f} min", "10-30 min", "Hard mask and sensitivity"),
        ("Return/onward requirement", "Reserve-margin proxy in public benchmark", "Explicit depot return in future telemetry study", "Safety boundary"),
        (
            "Physical truck access",
            "Fast chargers assumed physically accessible to modeled class",
            "Not verified curb-level maneuverability",
            "Planning scenario",
        ),
    ]
    table = pd.DataFrame(rows, columns=["item", "base_value", "sensitivity", "source_or_role"])
    table.to_csv(tables_dir / "table_vehicle_charger_access_assumptions.csv", index=False)
    return table


def _latex_failure_table(decomposition: pd.DataFrame) -> str:
    selected = decomposition.loc[
        (
            decomposition["scenario"].isin(["charger_outage", "compound_stress"])
            & decomposition["policy"].isin(["fastest_unmasked", "fastest_feasible", "safe_graph_decision"])
        )
        | (
            decomposition["scenario"].eq("monte_carlo")
            & decomposition["policy"].isin(["fastest_unmasked", "fastest_feasible", "energy_feasible", "safe_graph_decision"])
        )
    ].copy()
    selected["scenario_label"] = selected["scenario"].map(_scenario_label)
    selected["policy_label"] = selected["policy"].map(_policy_label)
    lines = [
        "\\begin{table*}[tbp]",
        "\\scriptsize\\sf\\centering",
        "\\caption{Feasibility failure decomposition under deterministic and Monte Carlo states.}",
        "\\label{tab:failure-decomposition}",
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        "Scenario & Policy & Unsafe selected & Empty set & Battery & Availability & Wait & Return & Valid served & Feas. actions \\\\",
        "\\midrule",
    ]
    for row in selected.itertuples():
        lines.append(
            f"{_latex_escape(row.scenario_label)} & {_latex_escape(row.policy_label)} & "
            f"{_fmt_int(row.unsafe_selected)} & {_fmt_int(row.empty_feasible_set)} & "
            f"{_fmt_int(row.battery_violation)} & {_fmt_int(row.availability_violation)} & "
            f"{_fmt_int(row.wait_violation)} & {_fmt_int(row.return_path_violation)} & "
            f"{_fmt_int(row.valid_served)} & {_fmt(row.mean_feasible_actions_retained, 1)} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def _latex_soft_penalty_table(table: pd.DataFrame) -> str:
    lines = [
        "\\begin{table*}[tbp]",
        "\\scriptsize\\sf\\centering",
        "\\caption{Hard mask versus soft-penalty feasibility enforcement in Monte Carlo states.}",
        "\\label{tab:soft-penalty}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Policy & Penalty $M$ & Unsafe selected & Empty set & Valid served (\\%) & Mean time & Mean energy & P95 time \\\\",
        "\\midrule",
    ]
    for row in table.itertuples():
        lines.append(
            f"{_latex_escape(_policy_label(row.policy))} & {row.penalty_m} & "
            f"{_fmt_int(row.unsafe_selected)} & {_fmt_int(row.empty_feasible_set)} & "
            f"{_fmt(row.valid_served_pct, 1)} & {_fmt(row.mean_operational_time_min, 2)} & "
            f"{_fmt(row.mean_energy_kwh, 2)} & {_fmt(row.p95_operational_time_min, 2)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _latex_monte_carlo_ci_table(table: pd.DataFrame) -> str:
    selected = table.loc[table["policy"].isin(["fastest_unmasked", "fastest_feasible", "energy_feasible", "safe_graph_decision"])].copy()
    selected["policy_label"] = selected["policy"].map(_policy_label)
    lines = [
        "\\begin{table*}[tbp]",
        "\\scriptsize\\sf\\centering",
        "\\caption{Monte Carlo robustness with paired bootstrap 95\\% intervals.}",
        "\\label{tab:mc-ci}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Policy & Unsafe/state & Empty/state & Valid served (\\%) & Mean time & P95 time & Mean energy \\\\",
        "\\midrule",
    ]
    for _, row in selected.iterrows():
        lines.append(
            f"{_latex_escape(row['policy_label'])} & "
            f"{_fmt_ci(row, 'unsafe_selected_per_state', 2)} & "
            f"{_fmt_ci(row, 'empty_feasible_set_per_state', 2)} & "
            f"{_fmt_ci(row, 'valid_served_pct', 1)} & "
            f"{_fmt_ci(row, 'mean_operational_time_min', 2)} & "
            f"{_fmt_ci(row, 'p95_operational_time_min', 2)} & "
            f"{_fmt_ci(row, 'mean_energy_kwh', 2)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _latex_battery_stress_table(table: pd.DataFrame) -> str:
    cases = pd.DataFrame(
        [
            (0.35, 0.15, 1.0),
            (0.25, 0.15, 1.0),
            (0.25, 0.15, 1.4),
            (0.20, 0.15, 1.2),
            (0.20, 0.20, 1.4),
            (0.15, 0.10, 1.0),
        ],
        columns=["initial_soc_fraction", "reserve_soc_fraction", "payload_multiplier"],
    )
    selected = cases.merge(table, on=["initial_soc_fraction", "reserve_soc_fraction", "payload_multiplier"], how="left")
    lines = [
        "\\begin{table*}[tbp]",
        "\\small\\sf\\centering",
        "\\caption{Battery-binding stress grid for low-SoC, reserve, and payload conditions.}",
        "\\label{tab:battery-stress}",
        "\\begin{tabular}{rrrrrrrr}",
        "\\toprule",
        "Initial SoC & Reserve & Payload & Unsafe fastest & Empty set & Valid served (\\%) & Feas. actions & Min SoC margin \\\\",
        "\\midrule",
    ]
    for row in selected.itertuples():
        lines.append(
            f"{row.initial_soc_fraction:.2f} & {row.reserve_soc_fraction:.2f} & {row.payload_multiplier:.1f} & "
            f"{_fmt_int(row.unsafe_battery_selected_fastest)} & {_fmt_int(row.empty_feasible_set)} & "
            f"{_fmt(row.valid_served_pct, 1)} & {_fmt(row.mean_battery_feasible_actions_retained, 1)} & "
            f"{_fmt(row.min_soc_margin_fraction, 3)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _latex_distribution_table(table: pd.DataFrame) -> str:
    lines = [
        "\\begin{table*}[tbp]",
        "\\scriptsize\\sf\\centering",
        "\\caption{Monte Carlo state distributions used for paired policy evaluation.}",
        "\\label{tab:mc-distributions}",
        "\\begin{tabularx}{\\textwidth}{@{}L{0.18\\textwidth}L{0.23\\textwidth}Y L{0.17\\textwidth}@{}}",
        "\\toprule",
        "Variable & Distribution & Range / parameters & Applied to \\\\",
        "\\midrule",
    ]
    for row in table.itertuples():
        lines.append(
            f"{_latex_escape(row.variable)} & {_latex_escape(row.distribution)} & "
            f"{_latex_escape(row.range_or_parameters)}; observed {_latex_escape(row.observed_summary)} & "
            f"{_latex_escape(row.applied_to)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table*}", ""])
    return "\n".join(lines)


def _latex_environment_table(table: pd.DataFrame) -> str:
    lines = [
        "\\begin{table*}[tbp]",
        "\\small\\sf\\centering",
        "\\caption{Route-level CO$_2$e and operating-cost screening sensitivity.}",
        "\\label{tab:environment-sensitivity}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Scenario & Diesel L/km & Grid kg/kWh & Elec. COP/kWh & Diesel COP/gal & CO$_2$e red. (\\%) & Cost red. (\\%) \\\\",
        "\\midrule",
    ]
    for row in table.itertuples():
        lines.append(
            f"{_latex_escape(row.scenario)} & {_fmt(row.diesel_consumption_l_per_km, 2)} & "
            f"{_fmt(row.grid_factor_kgco2e_per_kwh, 3)} & {_fmt(row.electricity_price_cop_per_kwh, 0)} & "
            f"{_fmt(row.diesel_price_cop_per_gal, 0)} & {_fmt(row.co2e_reduction_pct, 1)} & "
            f"{_fmt(row.cost_reduction_pct, 1)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _latex_assumptions_table(table: pd.DataFrame) -> str:
    lines = [
        "\\begin{table*}[tbp]",
        "\\scriptsize\\sf\\centering",
        "\\caption{Vehicle, charger, and access assumptions for the charger-access benchmark.}",
        "\\label{tab:vehicle-charger-assumptions}",
        "\\begin{tabularx}{\\textwidth}{@{}L{0.20\\textwidth}Y Y L{0.18\\textwidth}@{}}",
        "\\toprule",
        "Item & Base value & Sensitivity & Role \\\\",
        "\\midrule",
    ]
    for row in table.itertuples():
        lines.append(
            f"{_latex_escape(row.item)} & {_latex_escape(row.base_value)} & "
            f"{_latex_escape(row.sensitivity)} & {_latex_escape(row.source_or_role)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table*}", ""])
    return "\n".join(lines)


def write_latex_tables(
    output: Path,
    decomposition: pd.DataFrame,
    soft_penalty: pd.DataFrame,
    mc_ci: pd.DataFrame,
    battery_stress: pd.DataFrame,
    distributions: pd.DataFrame,
    environment: pd.DataFrame,
    assumptions: pd.DataFrame,
) -> None:
    blocks = [
        _latex_distribution_table(distributions),
        _latex_failure_table(decomposition),
        _latex_soft_penalty_table(soft_penalty),
        _latex_monte_carlo_ci_table(mc_ci),
        _latex_battery_stress_table(battery_stress),
        _latex_environment_table(environment),
        _latex_assumptions_table(assumptions),
    ]
    output.write_text("\n\n".join(blocks), encoding="utf-8")


def write_individual_latex_tables(
    output_dir: Path,
    decomposition: pd.DataFrame,
    soft_penalty: pd.DataFrame,
    mc_ci: pd.DataFrame,
    battery_stress: pd.DataFrame,
    distributions: pd.DataFrame,
    environment: pd.DataFrame,
    assumptions: pd.DataFrame,
) -> None:
    blocks = {
        "generated_mc_distributions.tex": _latex_distribution_table(distributions),
        "generated_failure_decomposition.tex": _latex_failure_table(decomposition),
        "generated_soft_penalty.tex": _latex_soft_penalty_table(soft_penalty),
        "generated_monte_carlo_ci.tex": _latex_monte_carlo_ci_table(mc_ci),
        "generated_battery_stress.tex": _latex_battery_stress_table(battery_stress),
        "generated_environment_sensitivity.tex": _latex_environment_table(environment),
        "generated_vehicle_charger_assumptions.tex": _latex_assumptions_table(assumptions),
    }
    for filename, block in blocks.items():
        (output_dir / filename).write_text(block, encoding="utf-8")


def write_reproducibility_manifest(tables_dir: Path, logs_dir: Path) -> None:
    manifest = {
        "scope": "TRR charger-access decision-layer reproducibility package",
        "claim_boundary": (
            "Reproduces the public graph, route-charger candidates, deterministic stress tests, "
            "Monte Carlo states, robustness tables, sensitivity tables, and final figure assets. "
            "The anonymized operating archive is represented only by aggregate compatibility "
            "tables and schema-facing variables because private records cannot be redistributed."
        ),
        "make_targets": [
            "make stage-data",
            "make download-data",
            "make build-graph",
            "make run-routing",
            "make validation",
            "make trr-figures",
            "make robustness-tables",
        ],
        "core_scripts": [
            "scripts/00_stage_existing_bogota_inputs.py",
            "scripts/01_download_bogota_open_layers.py",
            "scripts/02_build_bogota_routing_graph.py",
            "scripts/03_run_seed_routing_experiment.py",
            "scripts/08_build_trr_assets.py",
            "scripts/09_build_operational_extensions.py",
            "scripts/10_build_robustness_and_sensitivity_tables.py",
        ],
        "generated_tables": sorted(path.name for path in tables_dir.glob("*.csv")),
        "source_manifests": sorted(
            path.name
            for path in logs_dir.glob("*manifest*.json")
            if path.name != "trr_reproducibility_manifest.json"
        ),
        "reviewer_checks": {
            "monte_carlo_states": 300,
            "candidate_actions": 360,
            "safe_graph_decision_unsafe_selected": 0,
            "safe_graph_decision_empty_feasible_sets": 88,
            "safe_graph_decision_mean_operational_time_min": 29.50,
            "fastest_feasible_mean_operational_time_min": 30.81,
            "energy_feasible_mean_operational_time_min": 32.22,
        },
    }
    (logs_dir / "trr_reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def main() -> int:
    cfg = load_config()
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    # Ruta configurable (paths.latex_dir); por defecto paper/trr, como antes.
    trr_dir = ROOT / cfg["paths"].get("latex_dir", "paper/trr")
    trr_dir.mkdir(parents=True, exist_ok=True)
    decomposition, _state = build_failure_tables(tables_dir)
    soft_penalty = build_soft_penalty_table(tables_dir)
    distributions = build_monte_carlo_distribution_table(tables_dir)
    mc_ci = build_monte_carlo_ci_table(tables_dir)
    battery_stress = build_battery_binding_stress_table(tables_dir, cfg)
    build_threshold_sensitivity_table(tables_dir)
    environment = build_environment_sensitivity_table(tables_dir, cfg)
    assumptions = build_assumptions_table(tables_dir, cfg)
    write_latex_tables(
        trr_dir / "generated_review_defense_tables.tex",
        decomposition,
        soft_penalty,
        mc_ci,
        battery_stress,
        distributions,
        environment,
        assumptions,
    )
    write_individual_latex_tables(
        trr_dir,
        decomposition,
        soft_penalty,
        mc_ci,
        battery_stress,
        distributions,
        environment,
        assumptions,
    )
    write_reproducibility_manifest(tables_dir, logs_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
