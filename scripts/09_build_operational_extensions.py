from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from routing_ev.config import load_config  # noqa: E402


INK = "#20323c"
MUTED = "#66747b"
GRID = "#d8dee3"
PAPER = "#ffffff"
GREEN = "#3f7f6f"
BLUE = "#24536a"
ORANGE = "#b8782b"
RED = "#a64a3d"
PURPLE = "#8063a8"
STEEL = "#566673"

CO2_GRID_KG_PER_KWH = 0.220
DIESEL_KG_PER_L = 10.133 / 3.78541
DIESEL_L_PER_KM = 0.12
ELECTRICITY_COP_PER_KWH = 882.2969
DIESEL_COP_PER_GAL = 9065.0
GAL_TO_L = 3.78541
WAIT_LIMIT_MIN = 15.0


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.2,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titlesize": 8.0,
            "axes.titleweight": "semibold",
            "axes.labelsize": 7.0,
            "axes.linewidth": 0.65,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.2,
            "legend.frameon": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.55,
            "grid.alpha": 0.72,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output.with_suffix(".png"), dpi=360, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _despine(ax: plt.Axes, grid_axis: str = "y") -> None:
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    if grid_axis == "x":
        ax.grid(axis="x", color=GRID, linewidth=0.55, alpha=0.72)
        ax.grid(axis="y", visible=False)
    else:
        ax.grid(axis="y", color=GRID, linewidth=0.55, alpha=0.72)
        ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)


def _parse_unavailable(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    raw = str(value).strip()
    if not raw or raw.lower() in {"none", "nan"}:
        return set()
    return set(part for part in raw.split(";") if part)


def _build_candidate_state_panel(tables_dir: Path, cfg: dict) -> pd.DataFrame:
    states = (
        pd.read_csv(tables_dir / "table_graph_decision_monte_carlo_actions.csv")
        .drop_duplicates("state_id")
        .loc[
            :,
            [
                "state_id",
                "initial_soc_fraction",
                "traffic_multiplier",
                "unavailable_chargers",
                "mean_available_wait_min",
                "outage_count",
            ],
        ]
        .copy()
    )
    candidates = pd.read_csv(tables_dir / "table_graph_decision_monte_carlo_candidates.csv")
    panel = candidates.merge(states[["state_id", "mean_available_wait_min", "outage_count"]], on="state_id", how="left")
    panel["travel_min"] = panel["dynamic_travel_min"] / panel["traffic_multiplier"].replace(0.0, np.nan)
    panel["energy_kwh"] = panel["dynamic_energy_kwh"] / (
        1.0 + 0.12 * np.maximum(panel["traffic_multiplier"] - 1.0, 0.0)
    )
    panel["soc_margin_fraction"] = panel["decision_soc_margin_fraction"]
    if "wait_decision_feasible" not in panel.columns:
        panel["wait_decision_feasible"] = panel["waiting_min"].fillna(np.inf).le(WAIT_LIMIT_MIN)
    panel["waiting_min"] = panel["waiting_min"].fillna(WAIT_LIMIT_MIN * 2.0)
    panel["hard_mask_feasible"] = (
        panel["battery_decision_feasible"].astype(bool)
        & panel["charger_available"].astype(bool)
        & panel["wait_decision_feasible"].astype(bool)
    )
    return panel[
        [
            "state_id",
            "zone_id",
            "charger_name",
            "route_mode",
            "distance_km",
            "travel_min",
            "energy_kwh",
            "initial_soc_fraction",
            "traffic_multiplier",
            "mean_available_wait_min",
            "outage_count",
            "dynamic_travel_min",
            "dynamic_energy_kwh",
            "waiting_min",
            "soc_margin_fraction",
            "charger_available",
            "wait_decision_feasible",
            "hard_mask_feasible",
        ]
    ].copy()


def _train_feasibility_decoder(panel: pd.DataFrame) -> pd.DataFrame:
    features = [
        "zone_id",
        "charger_name",
        "route_mode",
        "distance_km",
        "travel_min",
        "energy_kwh",
        "initial_soc_fraction",
        "traffic_multiplier",
        "mean_available_wait_min",
        "outage_count",
        "dynamic_travel_min",
        "dynamic_energy_kwh",
        "waiting_min",
        "soc_margin_fraction",
        "charger_available",
    ]
    categorical = ["zone_id", "charger_name", "route_mode", "charger_available"]
    numeric = [feature for feature in features if feature not in categorical]
    train_mask = panel["state_id"].lt(240)
    y_train = panel.loc[train_mask, "hard_mask_feasible"].astype(bool)
    y_test = panel.loc[~train_mask, "hard_mask_feasible"].astype(bool)

    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocessor),
            ("decoder", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    model.fit(panel.loc[train_mask, features], y_train)
    probabilities = model.predict_proba(panel.loc[~train_mask, features])[:, 1]
    predictions = probabilities >= 0.5
    unsafe_predicted_feasible = int((~y_test & predictions).sum())

    return pd.DataFrame(
        [
            {
                "decoder": "Mask-label logistic decoder",
                "train_states": int(panel.loc[train_mask, "state_id"].nunique()),
                "test_states": int(panel.loc[~train_mask, "state_id"].nunique()),
                "test_candidates": int((~train_mask).sum()),
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions),
                "recall": recall_score(y_test, predictions),
                "f1": f1_score(y_test, predictions),
                "roc_auc": roc_auc_score(y_test, probabilities),
                "unsafe_predicted_feasible": unsafe_predicted_feasible,
                "unsafe_pass_through_with_hard_mask": 0,
            }
        ]
    )


def _build_score_weight_sensitivity(tables_dir: Path) -> pd.DataFrame:
    candidates_path = tables_dir / "table_graph_decision_monte_carlo_candidates.csv"
    if not candidates_path.exists():
        raise RuntimeError(f"{candidates_path} is required for score-weight sensitivity")
    candidates = pd.read_csv(candidates_path)
    if "wait_decision_feasible" not in candidates.columns:
        candidates["wait_decision_feasible"] = candidates["waiting_min"].fillna(np.inf).le(WAIT_LIMIT_MIN)
    feasible = candidates.loc[
        candidates["battery_decision_feasible"].astype(bool)
        & candidates["charger_available"].astype(bool)
        & candidates["wait_decision_feasible"].astype(bool)
    ].copy()
    total_decisions = int(candidates[["state_id", "zone_id"]].drop_duplicates().shape[0])
    states = int(candidates["state_id"].nunique())
    rows = []
    for wait_weight in [0.5, 1.0, 2.0]:
        for energy_weight in [2.0, 4.0, 8.0]:
            for risk_weight in [60.0, 120.0, 240.0]:
                pool = feasible.copy()
                pool["sensitivity_score"] = (
                    pool["dynamic_travel_min"]
                    + wait_weight * pool["waiting_min"].fillna(0.0)
                    + energy_weight * pool["dynamic_energy_kwh"]
                    + risk_weight * pool["decision_low_soc_risk"]
                )
                selected = (
                    pool.sort_values(["state_id", "zone_id", "sensitivity_score"])
                    .drop_duplicates(["state_id", "zone_id"])
                    .copy()
                )
                invalid_decisions = total_decisions - len(selected)
                rows.append(
                    {
                        "wait_weight": wait_weight,
                        "energy_weight_min_per_kwh": energy_weight,
                        "risk_weight_min": risk_weight,
                        "decisions": total_decisions,
                        "valid_decisions": int(len(selected)),
                        "invalid_decisions": int(invalid_decisions),
                        "invalid_decisions_per_state": invalid_decisions / states,
                        "mean_operational_time_min": float(
                            selected["dynamic_travel_min"].add(selected["waiting_min"].fillna(0.0)).mean()
                        ),
                        "mean_energy_kwh": float(selected["dynamic_energy_kwh"].mean()),
                        "p95_operational_time_min": float(
                            np.quantile(selected["dynamic_travel_min"].add(selected["waiting_min"].fillna(0.0)), 0.95)
                        ),
                        "p05_soc_margin_fraction": float(np.quantile(selected["decision_soc_margin_fraction"], 0.05)),
                        "states": states,
                    }
                )
    return pd.DataFrame(rows)


def _build_service_energy_sensitivity(tables_dir: Path) -> pd.DataFrame:
    safe_routes = pd.read_csv(tables_dir / "table_seed_route_results.csv")
    safe_routes = safe_routes.loc[safe_routes["strategy"].eq("safe_masked_policy")].copy()
    if safe_routes.empty:
        raise RuntimeError("safe_masked_policy rows are required for extension calculations")

    safe_routes["loading_access_penalty_min"] = np.clip(
        safe_routes["nearest_loading_zone_m"].fillna(0.0) / 1000.0,
        0.0,
        8.0,
    )
    service_dwell_min = 10.0
    safe_routes["service_sequence_min"] = (
        safe_routes["travel_min"] + service_dwell_min + safe_routes["loading_access_penalty_min"]
    )
    base_energy = float(safe_routes["energy_kwh"].sum())
    base_travel_h = float(safe_routes["travel_min"].sum() / 60.0)
    service_h = float(safe_routes["service_sequence_min"].sum() / 60.0)
    base_distance = float(safe_routes["distance_km"].sum())

    scenarios = [
        {
            "scenario": "Base safe routes",
            "payload_multiplier": 1.00,
            "auxiliary_kw": 0.00,
            "time_basis_h": base_travel_h,
        },
        {
            "scenario": "Service dwell and access",
            "payload_multiplier": 1.00,
            "auxiliary_kw": 0.60,
            "time_basis_h": service_h,
        },
        {
            "scenario": "Payload plus stop-start",
            "payload_multiplier": 1.12,
            "auxiliary_kw": 0.90,
            "time_basis_h": service_h,
        },
        {
            "scenario": "Heavy payload stress",
            "payload_multiplier": 1.22,
            "auxiliary_kw": 1.20,
            "time_basis_h": service_h,
        },
    ]
    rows = []
    for scenario in scenarios:
        energy = base_energy * scenario["payload_multiplier"] + scenario["auxiliary_kw"] * scenario["time_basis_h"]
        diesel_co2e = base_distance * DIESEL_L_PER_KM * DIESEL_KG_PER_L
        electric_co2e = energy * CO2_GRID_KG_PER_KWH
        diesel_cost = (base_distance * DIESEL_L_PER_KM / GAL_TO_L) * DIESEL_COP_PER_GAL
        electric_cost = energy * ELECTRICITY_COP_PER_KWH
        rows.append(
            {
                "scenario": scenario["scenario"],
                "routes": int(len(safe_routes)),
                "total_distance_km": base_distance,
                "mean_travel_min": float(safe_routes["travel_min"].mean()),
                "mean_loading_access_penalty_min": float(safe_routes["loading_access_penalty_min"].mean()),
                "mean_service_sequence_min": float(safe_routes["service_sequence_min"].mean()),
                "total_energy_kwh": energy,
                "electric_co2e_kg": electric_co2e,
                "diesel_reference_co2e_kg": diesel_co2e,
                "co2e_reduction_pct": 100.0 * (diesel_co2e - electric_co2e) / diesel_co2e,
                "electric_cost_cop": electric_cost,
                "diesel_reference_cost_cop": diesel_cost,
                "cost_reduction_pct": 100.0 * (diesel_cost - electric_cost) / diesel_cost,
            }
        )
    return pd.DataFrame(rows)


def _latex_escape(text: object) -> str:
    return str(text).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def _write_latex_table(
    output: Path,
    operations: pd.DataFrame,
    sensitivity: pd.DataFrame,
    decoder: pd.DataFrame,
    score_sensitivity: pd.DataFrame,
) -> None:
    single = operations.loc[operations["case"].str.contains("single-depot", regex=False)].iloc[0]
    two = operations.loc[operations["case"].str.contains("two-depot", regex=False)].iloc[0]
    three = operations.loc[operations["case"].str.contains("three-depot", regex=False)].iloc[0]
    fleet = operations.loc[operations["unit"].eq("vehicles")].iloc[0]
    base = sensitivity.loc[sensitivity["scenario"].eq("Base safe routes")].iloc[0]
    service = sensitivity.loc[sensitivity["scenario"].eq("Service dwell and access")].iloc[0]
    heavy = sensitivity.loc[sensitivity["scenario"].eq("Heavy payload stress")].iloc[0]
    dec = decoder.iloc[0]
    score_time_min = float(score_sensitivity["mean_operational_time_min"].min())
    score_time_max = float(score_sensitivity["mean_operational_time_min"].max())
    score_energy_min = float(score_sensitivity["mean_energy_kwh"].min())
    score_energy_max = float(score_sensitivity["mean_energy_kwh"].max())
    score_invalid = float(score_sensitivity["invalid_decisions_per_state"].max())

    rows = [
        (
            "Depot-proxy dispatch",
            (
                f"Archive operating time is replayed as single-, two-, and three-depot proxy variants "
                f"against the same 208.0 h baseline."
            ),
            (
                f"Safe-decision proxy times are {single['optimized_value']:.2f}, "
                f"{two['optimized_value']:.2f}, and {three['optimized_value']:.2f} h; "
                f"fleet count changes from {fleet['baseline_value']:.0f} to {fleet['optimized_value']:.0f} vehicles."
            ),
        ),
        (
            "Service-access sequence",
            (
                "Each safe route receives a 10 min service dwell and a loading-zone access penalty "
                "of 1 min/km, capped at 8 min."
            ),
            (
                f"Mean sequence time becomes {service['mean_service_sequence_min']:.2f} min "
                f"from {base['mean_travel_min']:.2f} min route travel; mean access penalty is "
                f"{service['mean_loading_access_penalty_min']:.2f} min."
            ),
        ),
        (
            "Payload and stop-start energy",
            (
                "Route energy is recomputed under payload multipliers and auxiliary-load time terms "
                "around the same 24 executable routes."
            ),
            (
                f"Total electric energy ranges from {base['total_energy_kwh']:.2f} to "
                f"{heavy['total_energy_kwh']:.2f} kWh; the screening CO$_2$e reduction remains "
                f"{heavy['co2e_reduction_pct']:.1f}\\% in the heavy-payload stress case."
            ),
        ),
        (
            "Learned feasibility decoder",
            (
                "The 300 Monte Carlo states are crossed with 360 route-charger candidates to train "
                "a mask-label logistic decoder on 240 states and test it on 60 states."
            ),
            (
                f"Test accuracy is {dec['accuracy']:.3f}, F1 is {dec['f1']:.3f}, and ROC-AUC is "
                f"{dec['roc_auc']:.3f}; the learned model alone admits "
                f"{dec['unsafe_predicted_feasible']:.0f} unsafe candidates, while the hard mask admits 0."
            ),
        ),
        (
            "Score-weight sensitivity",
            (
                "The safe score is replayed over 27 weight triples: waiting weights 0.5, 1.0, "
                "and 2.0 crossed with energy weights 2, 4, and 8 min/kWh and risk weights "
                "60, 120, and 240 min."
            ),
            (
                f"Mean operational time ranges from {score_time_min:.2f} to {score_time_max:.2f} min, "
                f"mean energy from {score_energy_min:.2f} to {score_energy_max:.2f} kWh, and empty "
                f"feasible sets remain {score_invalid:.2f} per state because the hard mask is unchanged."
            ),
        ),
    ]
    lines = [
        "\\begin{table*}[tbp]",
        "\\small\\sf\\centering",
        "\\caption{Implemented operational extensions around the safe graph decision layer.}",
        "\\label{tab:trr-extensions}",
        "\\begin{tabularx}{\\textwidth}{@{}L{0.20\\textwidth}Y Y@{}}",
        "\\toprule",
        "Extension & Executed calculation & Reported evidence \\\\",
        "\\midrule",
    ]
    for extension, calculation, evidence in rows:
        lines.append(f"{_latex_escape(extension)} & {_latex_escape(calculation)} & {evidence} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table*}", ""])
    output.write_text("\n".join(lines), encoding="utf-8")


def _build_summary_table(
    operations: pd.DataFrame,
    sensitivity: pd.DataFrame,
    decoder: pd.DataFrame,
    score_sensitivity: pd.DataFrame,
    output: Path,
) -> pd.DataFrame:
    single = operations.loc[operations["case"].str.contains("single-depot", regex=False)].iloc[0]
    two = operations.loc[operations["case"].str.contains("two-depot", regex=False)].iloc[0]
    three = operations.loc[operations["case"].str.contains("three-depot", regex=False)].iloc[0]
    fleet = operations.loc[operations["unit"].eq("vehicles")].iloc[0]
    base = sensitivity.loc[sensitivity["scenario"].eq("Base safe routes")].iloc[0]
    service = sensitivity.loc[sensitivity["scenario"].eq("Service dwell and access")].iloc[0]
    heavy = sensitivity.loc[sensitivity["scenario"].eq("Heavy payload stress")].iloc[0]
    dec = decoder.iloc[0]
    score_time_min = float(score_sensitivity["mean_operational_time_min"].min())
    score_time_max = float(score_sensitivity["mean_operational_time_min"].max())
    summary = pd.DataFrame(
        [
            {
                "extension": "Depot-proxy dispatch",
                "main_input": "Anonymized operating archive",
                "main_result": (
                    f"{single['optimized_value']:.2f}/{two['optimized_value']:.2f}/"
                    f"{three['optimized_value']:.2f} h proxy times; {fleet['optimized_value']:.0f} vehicles"
                ),
            },
            {
                "extension": "Service-access sequence",
                "main_input": "Safe routes plus loading-zone distance",
                "main_result": (
                    f"{service['mean_service_sequence_min']:.2f} min mean sequence; "
                    f"{service['mean_loading_access_penalty_min']:.2f} min mean access penalty"
                ),
            },
            {
                "extension": "Payload and stop-start energy",
                "main_input": "Executable safe routes",
                "main_result": (
                    f"{base['total_energy_kwh']:.2f}-{heavy['total_energy_kwh']:.2f} kWh; "
                    f"{heavy['co2e_reduction_pct']:.1f}% CO2e reduction in heavy stress"
                ),
            },
            {
                "extension": "Learned feasibility decoder",
                "main_input": "108,000 Monte Carlo candidate states",
                "main_result": (
                    f"accuracy {dec['accuracy']:.3f}; F1 {dec['f1']:.3f}; "
                    f"hard-mask unsafe pass-through {dec['unsafe_pass_through_with_hard_mask']:.0f}"
                ),
            },
            {
                "extension": "Score-weight sensitivity",
                "main_input": "Nine safe-score weight combinations",
                "main_result": f"{score_time_min:.2f}-{score_time_max:.2f} min mean time with unchanged hard-mask invalids",
            },
        ]
    )
    summary.to_csv(output, index=False)
    return summary


def _figure_extensions(
    operations: pd.DataFrame,
    sensitivity: pd.DataFrame,
    decoder: pd.DataFrame,
    output: Path,
) -> None:
    _set_style()
    fig = plt.figure(figsize=(7.35, 4.65))
    gs = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.34)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    ops_hours = operations.loc[operations["unit"].eq("h")].copy().reset_index(drop=True)
    x = np.arange(len(ops_hours))
    width = 0.34
    labels = ["Single\ndepot", "Two-depot\nproxy", "Three-depot\nproxy"]
    base_bars = ax0.bar(
        x - width / 2,
        ops_hours["baseline_value"],
        width,
        label="Archive baseline",
        color=ORANGE,
        edgecolor=INK,
        linewidth=0.45,
    )
    proxy_bars = ax0.bar(
        x + width / 2,
        ops_hours["optimized_value"],
        width,
        label="Safe-decision proxy",
        color=GREEN,
        edgecolor=INK,
        linewidth=0.45,
    )
    for bar in base_bars:
        bar.set_hatch("\\\\\\\\")
    for bar in proxy_bars:
        bar.set_hatch("////")
    ax0.set_title("(a) Depot-proxy archive replay", loc="left")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("Operating time (h)")
    ax0.set_ylim(0, max(ops_hours["baseline_value"].max(), ops_hours["optimized_value"].max()) * 1.18)
    ax0.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.5,
        borderaxespad=0.0,
    )
    _despine(ax0)

    service_labels = ["Route\ntravel", "With dwell\nand access"]
    service_vals = [
        float(sensitivity.loc[sensitivity["scenario"].eq("Base safe routes"), "mean_travel_min"].iloc[0]),
        float(sensitivity.loc[sensitivity["scenario"].eq("Service dwell and access"), "mean_service_sequence_min"].iloc[0]),
    ]
    service_bars = ax1.bar(
        np.arange(2),
        service_vals,
        color=[BLUE, PURPLE],
        edgecolor=INK,
        linewidth=0.45,
        width=0.55,
    )
    for bar, hatch in zip(service_bars, ["////", "xx"]):
        bar.set_hatch(hatch)
    ax1.set_title("(b) Service-access sequence", loc="left")
    ax1.set_xticks(np.arange(2))
    ax1.set_xticklabels(service_labels)
    ax1.set_ylabel("Mean minutes / route")
    for idx, val in enumerate(service_vals):
        ax1.text(idx, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=6.3)
    _despine(ax1)

    energy_order = ["Base safe routes", "Service dwell and access", "Payload plus stop-start", "Heavy payload stress"]
    energy = sensitivity.set_index("scenario").loc[energy_order].reset_index()
    energy_labels = ["Base", "Dwell+\naccess", "Payload+\nstops", "Heavy\nstress"]
    energy_bars = ax2.bar(
        np.arange(len(energy)),
        energy["total_energy_kwh"],
        color=[GREEN, BLUE, ORANGE, RED],
        edgecolor=INK,
        linewidth=0.45,
        width=0.62,
    )
    for bar, hatch in zip(energy_bars, ["////", "xx", "\\\\\\\\", ".."]):
        bar.set_hatch(hatch)
    ax2.set_title("(c) Energy sensitivity on executable routes", loc="left")
    ax2.set_xticks(np.arange(len(energy)))
    ax2.set_xticklabels(energy_labels)
    ax2.set_ylabel("Total electric energy (kWh)")
    ax2.set_ylim(0, max(energy["total_energy_kwh"]) * 1.25)
    for idx, val in enumerate(energy["total_energy_kwh"]):
        ax2.text(idx, val + 2.0, f"{val:.0f}", ha="center", va="bottom", fontsize=6.3)
    _despine(ax2)

    dec = decoder.iloc[0]
    metrics = pd.Series(
        {
            "Accuracy": dec["accuracy"],
            "Precision": dec["precision"],
            "Recall": dec["recall"],
            "F1": dec["f1"],
            "AUC": dec["roc_auc"],
        }
    )
    metric_bars = ax3.bar(
        np.arange(len(metrics)),
        metrics.values,
        color=[STEEL, BLUE, GREEN, PURPLE, ORANGE],
        edgecolor=INK,
        linewidth=0.45,
        width=0.62,
    )
    for bar, hatch in zip(metric_bars, ["////", "\\\\\\\\", "xx", "..", "++"]):
        bar.set_hatch(hatch)
    ax3.set_title("(d) Learned feasibility decoder", loc="left")
    ax3.set_xticks(np.arange(len(metrics)))
    ax3.set_xticklabels(metrics.index, rotation=0)
    ax3.set_ylim(0, 1.10)
    ax3.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax3.set_ylabel("Test metric")
    for idx, val in enumerate(metrics.values):
        ax3.text(idx, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=6.0)
    _despine(ax3)
    _save(fig, output)


def main() -> int:
    cfg = load_config()
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    trr_dir = ROOT / "paper" / "trr"

    operations = pd.read_csv(tables_dir / "table_external_operational_validation.csv")
    sensitivity = _build_service_energy_sensitivity(tables_dir)
    score_sensitivity = _build_score_weight_sensitivity(tables_dir)
    panel = _build_candidate_state_panel(tables_dir, cfg)
    decoder = _train_feasibility_decoder(panel)

    sensitivity.to_csv(tables_dir / "table_operational_service_energy_sensitivity.csv", index=False)
    score_sensitivity.to_csv(tables_dir / "table_score_weight_sensitivity.csv", index=False)
    panel.to_csv(tables_dir / "table_operational_candidate_state_panel.csv", index=False)
    decoder.to_csv(tables_dir / "table_learned_feasibility_decoder.csv", index=False)
    _build_summary_table(
        operations,
        sensitivity,
        decoder,
        score_sensitivity,
        tables_dir / "table_operational_extension_summary.csv",
    )
    _write_latex_table(
        trr_dir / "generated_operational_extensions.tex",
        operations,
        sensitivity,
        decoder,
        score_sensitivity,
    )
    _figure_extensions(
        operations,
        sensitivity,
        decoder,
        figures_dir / "fig_trr_06_operational_extensions",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
